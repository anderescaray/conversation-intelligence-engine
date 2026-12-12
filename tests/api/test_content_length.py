"""The declared Content-Length is trusted only when it is a plain run of ASCII digits (#58).

Starlette decodes header bytes as latin-1, so `b"\\xb2"` reaches the app as `"²"`, which
`str.isdigit()` accepts and `int()` refuses. These tests call the ASGI app directly with raw
header bytes: the test client re-encodes header values and h11 would reject them before the app.
"""

import json
from typing import Any

import pytest
from api_support import SECRET, FakePipeline
from fastapi.testclient import TestClient
from test_conversations import body_of_size, chat

from convintel.api.limits import BODY_TOO_LARGE, INVALID_CONTENT_LENGTH, MAX_CONVERSATION_BYTES

CONVERSATIONS = "/v1/conversations"
SMS = "/v1/twilio/sms"
FORM = b"application/x-www-form-urlencoded"


def asgi_post(
    client: TestClient,
    path: str,
    content_length: bytes | list[bytes],
    body: bytes,
    content_type: bytes,
) -> tuple[int, Any]:
    """POST through the ASGI interface with `content_length` sent as raw header bytes.

    A list sends one `content-length` header entry per item, which h11 would merge or refuse.
    """
    lengths = content_length if isinstance(content_length, list) else [content_length]
    messages: list[dict[str, Any]] = []
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", content_type),
            *[(b"content-length", value) for value in lengths],
        ],
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
    }

    async def call() -> None:
        sent = False

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message: dict[str, Any]) -> None:
            messages.append(message)

        await client.app(scope, receive, send)  # pyright: ignore[reportArgumentType]

    assert client.portal is not None
    client.portal.call(call)
    (start,) = [m for m in messages if m["type"] == "http.response.start"]
    raw = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return start["status"], json.loads(raw)


def post_conversation(client: TestClient, content_length: bytes, body: bytes) -> tuple[int, Any]:
    return asgi_post(client, CONVERSATIONS, content_length, body, b"application/json")


INVALID_VALUES = [
    pytest.param(b"\xb2", id="superscript-two"),
    pytest.param(b"\xb9\xb3", id="superscript-one-three"),
    pytest.param(b"1\xb2", id="digit-then-superscript"),
    pytest.param("\uff11\uff12".encode(), id="fullwidth-digits-utf8"),
    pytest.param("\u0663".encode(), id="arabic-indic-digit-utf8"),
    pytest.param(b"", id="empty"),
    pytest.param(b" 12", id="leading-space"),
    pytest.param(b"12 ", id="trailing-space"),
    pytest.param(b"+12", id="plus-sign"),
    pytest.param(b"-1", id="negative"),
    pytest.param(b"1_000", id="underscore"),
    pytest.param(b"0x10", id="hex"),
    pytest.param(b"1e3", id="exponent"),
    pytest.param(b"12, 12", id="list"),
]


@pytest.mark.parametrize("value", INVALID_VALUES)
def test_conversations_reject_non_ascii_digit_content_length(
    client: TestClient, pipeline: FakePipeline, value: bytes
) -> None:
    status, body = post_conversation(client, value, json.dumps(chat()).encode())
    assert (status, body) == (400, {"detail": INVALID_CONTENT_LENGTH})
    assert SECRET not in json.dumps(body)
    assert not pipeline.seen


@pytest.mark.parametrize("value", INVALID_VALUES)
def test_twilio_rejects_non_ascii_digit_content_length(
    client: TestClient, pipeline: FakePipeline, value: bytes
) -> None:
    status, body = asgi_post(client, SMS, value, b"Body=hello", FORM)
    assert (status, body) == (400, {"detail": INVALID_CONTENT_LENGTH})
    assert not pipeline.seen


def test_declared_length_at_limit_is_accepted(client: TestClient, pipeline: FakePipeline) -> None:
    body = body_of_size(MAX_CONVERSATION_BYTES)
    status, _ = post_conversation(client, str(MAX_CONVERSATION_BYTES).encode(), body)
    assert status == 200
    assert len(pipeline.seen) == 1


def test_declared_length_with_leading_zeros_is_accepted(
    client: TestClient, pipeline: FakePipeline
) -> None:
    body = json.dumps(chat()).encode()
    status, _ = post_conversation(client, b"0" * 5000 + str(len(body)).encode(), body)
    assert status == 200
    assert len(pipeline.seen) == 1


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(str(MAX_CONVERSATION_BYTES + 1).encode(), id="limit-plus-one"),
        pytest.param(b"000" + str(MAX_CONVERSATION_BYTES + 1).encode(), id="leading-zeros"),
        # Longer than sys.get_int_max_str_digits(): int() would raise instead of comparing.
        pytest.param(b"9" * 5000, id="5000-digits"),
        pytest.param(b"0" * 5000 + str(MAX_CONVERSATION_BYTES + 1).encode(), id="zero-padded"),
    ],
)
def test_declared_length_over_limit_is_413(
    client: TestClient, pipeline: FakePipeline, value: bytes
) -> None:
    status, body = post_conversation(client, value, json.dumps(chat()).encode())
    assert (status, body) == (413, {"detail": BODY_TOO_LARGE})
    assert not pipeline.seen


@pytest.mark.parametrize("value", [b"0", b"0" * 5000], ids=["zero", "5000-zeros"])
def test_all_zero_declared_length_passes_the_guard(
    client: TestClient, pipeline: FakePipeline, value: bytes
) -> None:
    # lstrip("0") leaves "" here: the guard must compare 0, not call int("").
    status, body = post_conversation(client, value, b"")
    assert (status, body["detail"]) == (422, "Invalid request body.")
    status, body = asgi_post(client, SMS, value, b"", FORM)
    assert (status, body) == (403, {"detail": "Invalid Twilio webhook."})
    assert not pipeline.seen


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([b"10", b"10"], id="duplicate"),
        pytest.param([b"10", b"20"], id="conflicting"),
        pytest.param([b"10", b"\xb2"], id="valid-then-superscript"),
    ],
)
@pytest.mark.parametrize("path", [CONVERSATIONS, SMS])
def test_several_content_length_headers_are_400(
    client: TestClient, pipeline: FakePipeline, path: str, values: list[bytes]
) -> None:
    content_type = b"application/json" if path == CONVERSATIONS else FORM
    status, body = asgi_post(client, path, values, json.dumps(chat()).encode(), content_type)
    assert (status, body) == (400, {"detail": INVALID_CONTENT_LENGTH})
    assert not pipeline.seen
