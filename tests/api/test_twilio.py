import logging
import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlencode

import httpx2
import pytest
from api_support import (
    ACCOUNT,
    SECRET,
    TOKEN,
    FakeFetcher,
    FakePipeline,
    FakeTranscriber,
    sign,
    write_wav,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from prometheus_client import REGISTRY, generate_latest
from pydantic import SecretStr

from convintel.api import audio
from convintel.api import twilio as twilio_module
from convintel.api.twilio import EMPTY_TWIML, MAX_FORM_BYTES
from convintel.config import Settings
from convintel.contracts import Conversation
from convintel.errors import ConvIntelError, LLMError, OperatorError, TranscriptionError
from convintel.ingest.normalizers import normalize_twilio_sms

BASE = "http://testserver"
SMS = "/v1/twilio/sms"
RECORDING = "/v1/twilio/recording"
FORM = {"content-type": "application/x-www-form-urlencoded"}


@pytest.fixture
def sms() -> dict[str, str]:
    return {
        "AccountSid": ACCOUNT,
        "MessageSid": "SM" + "1" * 32,
        "From": "+15005550006",
        "To": "+15005550009",
        "Body": "Please check the synthetic order.",
        "NumMedia": "0",
    }


@pytest.fixture
def recording() -> dict[str, str]:
    return {
        "AccountSid": ACCOUNT,
        "CallSid": "CA" + "2" * 32,
        "RecordingSid": "RE" + "3" * 32,
        "RecordingUrl": f"https://api.twilio.com/2010-04-01/Accounts/{ACCOUNT}/Recordings/RE"
        + "3" * 32,
        "RecordingStatus": "completed",
        "RecordingDuration": "1",
        "RecordingChannels": "1",
    }


@pytest.fixture
def fetcher() -> FakeFetcher:
    return FakeFetcher(lambda spool: write_wav(spool / "RE-synthetic.wav", seconds=1))


@pytest.fixture
def twilio(make_app: Callable[..., FastAPI], fetcher: FakeFetcher) -> Iterator[TestClient]:
    with TestClient(make_app(fetcher=fetcher)) as client:
        yield client


def requests(route: str, status: int) -> float:
    labels = {"route": route, "status": str(status)}
    return REGISTRY.get_sample_value("convintel_requests_total", labels) or 0.0


def api_span(spans: InMemorySpanExporter, name: str) -> ReadableSpan:
    (span,) = [s for s in spans.get_finished_spans() if s.name == name]
    return span


def post(
    client: TestClient,
    path: str,
    params: dict[str, str],
    *,
    url: str | None = None,
    signature: str | None = None,
    body: str | None = None,
) -> httpx2.Response:
    signature = signature if signature is not None else sign(url or BASE + path, params)
    return client.post(
        path,
        content=body if body is not None else urlencode(params),
        headers={**FORM, "x-twilio-signature": signature},
    )


def test_sms_is_verified_normalized_and_analyzed(
    twilio: TestClient, pipeline: FakePipeline, sms: dict[str, str], spans: InMemorySpanExporter
) -> None:
    response = post(twilio, SMS, sms)
    assert response.status_code == 200
    assert response.text == EMPTY_TWIML
    (conversation,) = pipeline.seen
    assert conversation.id == sms["MessageSid"]
    assert conversation.turns[0].text == sms["Body"]
    (span,) = [s for s in spans.get_finished_spans() if s.name == "api.twilio.sms"]
    assert dict(span.attributes or {}) == {"conversation.id": sms["MessageSid"], "channel": "sms"}


def test_sms_reaches_the_pipeline_unredacted(
    twilio: TestClient,
    pipeline: FakePipeline,
    sms: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def claims_redacted(*args: Any, **kwargs: Any) -> Conversation:
        return normalize_twilio_sms(*args, **kwargs).model_copy(update={"redacted": True})

    monkeypatch.setattr(twilio_module, "normalize_twilio_sms", claims_redacted)
    assert post(twilio, SMS, {**sms, "redacted": "true"}).status_code == 200
    assert pipeline.seen[0].redacted is False


@pytest.mark.parametrize("tamper", ["signature", "body", "token"])
def test_rejects_bad_signatures(
    twilio: TestClient, pipeline: FakePipeline, sms: dict[str, str], tamper: str
) -> None:
    if tamper == "signature":
        response = post(twilio, SMS, sms, signature="")
    elif tamper == "body":
        response = post(twilio, SMS, {**sms, "Body": "changed"}, signature=sign(BASE + SMS, sms))
    else:
        response = post(twilio, SMS, sms, signature=sign(BASE + SMS, sms, token="other"))
    assert response.status_code == 403
    assert response.json() == {"detail": "Invalid Twilio webhook."}
    assert not pipeline.seen


def test_rejects_another_account(twilio: TestClient, sms: dict[str, str]) -> None:
    response = post(twilio, SMS, {**sms, "AccountSid": "AC" + "9" * 32})
    assert response.status_code == 403


@pytest.mark.parametrize(
    "creds",
    [
        {"twilio_auth_token": SecretStr(TOKEN)},
        {"twilio_auth_token": SecretStr(TOKEN), "twilio_account_sid": "not-a-sid"},
        {"twilio_account_sid": ACCOUNT},
    ],
)
def test_fails_closed_without_twilio_config(
    make_app: Callable[..., FastAPI],
    pipeline: FakePipeline,
    sms: dict[str, str],
    creds: dict[str, object],
) -> None:
    settings = Settings.model_validate({"_env_file": None, **creds})
    with TestClient(make_app(settings=settings)) as client:
        response = post(client, SMS, sms)
    assert response.status_code == 503
    assert response.json() == {"detail": "Service not configured."}
    assert not pipeline.seen


def test_signs_against_the_public_base_url(
    make_app: Callable[..., FastAPI], pipeline: FakePipeline, sms: dict[str, str]
) -> None:
    public = "https://api.example.test/hooks"
    with TestClient(make_app(public_base_url=public + "/")) as client:
        assert post(client, SMS, sms).status_code == 403
        ok = post(client, SMS, sms, url=public + SMS)
        assert ok.status_code == 200
    assert len(pipeline.seen) == 1


def test_rejects_repeated_fields(twilio: TestClient, sms: dict[str, str]) -> None:
    body = urlencode(sms) + "&Body=second"
    response = post(twilio, SMS, sms, body=body)
    assert response.status_code == 400
    assert "second" not in response.text


def test_rejects_oversized_bodies(twilio: TestClient, sms: dict[str, str]) -> None:
    big = {**sms, "Body": "x" * MAX_FORM_BYTES}
    assert post(twilio, SMS, big).status_code == 413


def test_rejects_other_content_types(twilio: TestClient, sms: dict[str, str]) -> None:
    response = twilio.post(SMS, json=sms, headers={"x-twilio-signature": "x"})
    assert response.status_code == 415


def test_signed_but_malformed_payload_is_400(
    twilio: TestClient, pipeline: FakePipeline, sms: dict[str, str]
) -> None:
    del sms["Body"]
    response = post(twilio, SMS, sms)
    assert response.status_code == 400
    assert not pipeline.seen


def test_recording_is_fetched_into_the_spool_and_transcribed(
    twilio: TestClient,
    pipeline: FakePipeline,
    transcriber: FakeTranscriber,
    fetcher: FakeFetcher,
    recording: dict[str, str],
    spool_dir: Path,
) -> None:
    response = post(twilio, RECORDING, recording)
    assert response.status_code == 204
    assert fetcher.calls == 1
    assert transcriber.calls == [
        (str((spool_dir / "RE-synthetic.wav").resolve()), recording["CallSid"])
    ]
    (conversation,) = pipeline.seen
    assert conversation.metadata["recording_sid"] == recording["RecordingSid"]
    assert conversation.metadata["asr_model"] == "fake"


def test_recording_reaches_the_pipeline_unredacted(
    make_app: Callable[..., FastAPI],
    pipeline: FakePipeline,
    fetcher: FakeFetcher,
    recording: dict[str, str],
) -> None:
    app = make_app(fetcher=fetcher, transcriber=FakeTranscriber(redacted=True))
    with TestClient(app) as client:
        assert post(client, RECORDING, recording).status_code == 204
    assert pipeline.seen[0].redacted is False


@pytest.mark.parametrize(
    ("outcome", "status"),
    [("ok", 204), ("transcription_fails", 500), ("audio_too_large", 413), ("pipeline_fails", 500)],
)
def test_fetched_recording_is_always_deleted(
    make_app: Callable[..., FastAPI],
    pipeline: FakePipeline,
    recording: dict[str, str],
    spool_dir: Path,
    outcome: str,
    status: int,
) -> None:
    fetched = spool_dir / "RE-synthetic.wav"
    fetcher = FakeFetcher(lambda spool: write_wav(fetched, seconds=1))
    transcriber = FakeTranscriber()
    if outcome == "transcription_fails":
        transcriber.error = TranscriptionError("synthetic")
    if outcome == "pipeline_fails":
        pipeline.error = OperatorError("sentiment", "synthetic")
    app = make_app(fetcher=fetcher, transcriber=transcriber)
    if outcome == "audio_too_large":
        app.state.convintel.spool.max_bytes = 100
    with TestClient(app) as client:
        assert post(client, RECORDING, recording).status_code == status
    assert fetcher.calls == 1
    assert not fetched.exists()


def test_recording_too_long_is_rejected_before_fetching(
    twilio: TestClient, fetcher: FakeFetcher, recording: dict[str, str]
) -> None:
    response = post(twilio, RECORDING, {**recording, "RecordingDuration": "7200"})
    assert response.status_code == 413
    assert fetcher.calls == 0


@pytest.mark.parametrize("duration", ["nan", "inf", "-inf", "-1"])
def test_recording_with_an_invalid_duration_is_400_before_fetching(
    twilio: TestClient, fetcher: FakeFetcher, recording: dict[str, str], duration: str
) -> None:
    # The ingest normalizer rejects these, so `check_duration` is defence in depth here.
    response = post(twilio, RECORDING, {**recording, "RecordingDuration": duration})
    assert response.status_code == 400
    assert fetcher.calls == 0


def test_recording_with_a_nan_header_duration_is_422_after_fetching(
    make_app: Callable[..., FastAPI],
    pipeline: FakePipeline,
    transcriber: FakeTranscriber,
    recording: dict[str, str],
    spool_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    spans: InMemorySpanExporter,
) -> None:
    # RecordingDuration is valid, so the normalizer passes; the guard runs on the header probe.
    fetched = spool_dir / "RE-synthetic.wav"
    fetcher = FakeFetcher(lambda spool: write_wav(fetched, seconds=1))
    monkeypatch.setattr(audio, "_probe_duration_s", lambda _path: math.nan)
    with TestClient(make_app(fetcher=fetcher)) as client:
        response = post(client, RECORDING, {**recording, "RecordingDuration": "1"})
    assert response.status_code == 422
    assert response.json() == {"detail": "Audio rejected.", "reason": "invalid_duration"}
    assert fetcher.calls == 1
    assert not transcriber.calls
    assert not pipeline.seen
    assert not fetched.exists()
    assert api_span(spans, "api.twilio.recording").status.status_code is StatusCode.ERROR


def test_fetched_file_outside_the_spool_is_rejected(
    make_app: Callable[..., FastAPI],
    transcriber: FakeTranscriber,
    recording: dict[str, str],
    tmp_path: Path,
    spans: InMemorySpanExporter,
) -> None:
    escape = FakeFetcher(lambda spool: write_wav(tmp_path / "escape.wav"))
    with TestClient(make_app(fetcher=escape)) as client:
        response = post(client, RECORDING, recording)
    assert response.status_code == 422
    # Our fetcher misbehaved, not the caller: the 4xx must not hide the fault from traces.
    span = api_span(spans, "api.twilio.recording")
    assert span.status.status_code is StatusCode.ERROR
    assert (span.attributes or {})["error.type"] == "AudioRejectedError"
    assert not transcriber.calls
    # Cleanup never reaches outside the spool, even for a path the fetcher returned.
    assert (tmp_path / "escape.wav").exists()


@pytest.mark.parametrize(("signed", "status"), [(False, 403), (True, 503)])
def test_recording_without_a_fetcher_checks_the_signature_first(
    client: TestClient, pipeline: FakePipeline, recording: dict[str, str], signed: bool, status: int
) -> None:
    response = post(client, RECORDING, recording, signature=None if signed else "bad")
    assert response.status_code == status
    assert not pipeline.seen


@pytest.mark.parametrize(("signed", "status"), [(False, 403), (True, 503)])
def test_sms_without_a_pipeline_checks_the_signature_first(
    twilio: TestClient, sms: dict[str, str], signed: bool, status: int
) -> None:
    cast(FastAPI, twilio.app).state.convintel.pipeline = None
    response = post(twilio, SMS, sms, signature=None if signed else "bad")
    assert response.status_code == status


def test_pipeline_never_sees_the_deleted_recording_path(
    twilio: TestClient, pipeline: FakePipeline, recording: dict[str, str]
) -> None:
    assert post(twilio, RECORDING, recording).status_code == 204
    assert pipeline.seen[0].audio_uri is None


def test_recording_span_carries_ids_only(
    twilio: TestClient, recording: dict[str, str], spans: InMemorySpanExporter
) -> None:
    assert post(twilio, RECORDING, recording).status_code == 204
    span = api_span(spans, "api.twilio.recording")
    assert dict(span.attributes or {}) == {
        "conversation.id": recording["CallSid"],
        "channel": "voice",
    }
    assert span.status.status_code is StatusCode.UNSET


@pytest.mark.parametrize(
    ("route", "change", "status"),
    [
        (SMS, {"Body": None}, 400),
        (RECORDING, {"RecordingUrl": "http://api.twilio.com/insecure"}, 400),
        (RECORDING, {"RecordingDuration": "7200"}, 413),
    ],
    ids=["sms_malformed", "recording_malformed", "recording_too_long"],
)
def test_signed_payload_is_validated_before_services_are_resolved(
    client: TestClient,
    sms: dict[str, str],
    recording: dict[str, str],
    route: str,
    change: dict[str, str | None],
    status: int,
) -> None:
    # Neither a pipeline nor a fetcher: a 503 here would blame the deployment for a bad payload.
    cast(FastAPI, client.app).state.convintel.pipeline = None
    params = {**(sms if route == SMS else recording), **change}
    params = {key: value for key, value in params.items() if value is not None}
    assert post(client, route, params).status_code == status


def test_valid_recording_without_a_pipeline_is_503_before_fetching(
    twilio: TestClient, fetcher: FakeFetcher, recording: dict[str, str]
) -> None:
    cast(FastAPI, twilio.app).state.convintel.pipeline = None
    assert post(twilio, RECORDING, recording).status_code == 503
    assert fetcher.calls == 0


@pytest.mark.parametrize(
    ("route", "tamper", "status"),
    [
        (SMS, None, 200),
        (SMS, "signature", 403),
        (SMS, "payload", 400),
        (RECORDING, None, 204),
        (RECORDING, "signature", 403),
        (RECORDING, "too_long", 413),
    ],
)
def test_twilio_requests_are_counted_and_4xx_leave_the_span_unset(
    twilio: TestClient,
    sms: dict[str, str],
    recording: dict[str, str],
    spans: InMemorySpanExporter,
    route: str,
    tamper: str | None,
    status: int,
) -> None:
    params = dict(sms if route == SMS else recording)
    signature = "bad" if tamper == "signature" else None
    if tamper == "payload":
        del params["Body"]
    if tamper == "too_long":
        params["RecordingDuration"] = "7200"
    before = requests(route, status)
    assert post(twilio, route, params, signature=signature).status_code == status
    assert requests(route, status) == before + 1
    span = api_span(spans, "api.twilio." + route.rsplit("/", 1)[1])
    assert span.status.status_code is StatusCode.UNSET
    assert "error.type" not in (span.attributes or {})


def test_twilio_server_errors_mark_the_span_as_error(
    client: TestClient, recording: dict[str, str], spans: InMemorySpanExporter
) -> None:
    before = requests(RECORDING, 503)
    assert post(client, RECORDING, recording).status_code == 503
    assert requests(RECORDING, 503) == before + 1
    span = api_span(spans, "api.twilio.recording")
    assert span.status.status_code is StatusCode.ERROR
    assert (span.attributes or {})["error.type"] == "ServiceNotConfiguredError"


@pytest.mark.parametrize(
    ("route", "failure", "status"),
    [
        (SMS, OperatorError("sentiment", f"failed on {SECRET}"), 500),
        (SMS, LLMError(f"provider said {SECRET}"), 502),
        (SMS, RuntimeError(SECRET), 500),
        (SMS, "malformed", 400),
        (SMS, "unsigned", 403),
        (RECORDING, TranscriptionError(SECRET), 500),
        (RECORDING, ConvIntelError(SECRET), 500),
        (RECORDING, "malformed", 400),
        (RECORDING, "unsigned", 403),
    ],
    ids=[
        "sms_operator",
        "sms_llm",
        "sms_unexpected",
        "sms_malformed",
        "sms_unsigned",
        "recording_transcription",
        "recording_pipeline",
        "recording_malformed",
        "recording_unsigned",
    ],
)
def test_twilio_failures_leak_nothing(
    make_app: Callable[..., FastAPI],
    pipeline: FakePipeline,
    fetcher: FakeFetcher,
    sms: dict[str, str],
    recording: dict[str, str],
    spans: InMemorySpanExporter,
    caplog: pytest.LogCaptureFixture,
    route: str,
    failure: Exception | str,
    status: int,
) -> None:
    transcriber = FakeTranscriber()
    if isinstance(failure, TranscriptionError):
        transcriber.error = failure
    elif isinstance(failure, Exception):
        pipeline.error = failure
    # The marker rides in a signed form value on every case, and in the error message on most.
    params = {**sms, "Body": f"My card ends 4242. {SECRET}"} if route == SMS else dict(recording)
    if route == RECORDING:
        params["RecordingUrl"] += f"?note={SECRET}" if failure != "malformed" else ""
    if failure == "malformed":
        params["MessageSid" if route == SMS else "RecordingUrl"] = SECRET
    caplog.set_level(logging.DEBUG)
    with TestClient(make_app(fetcher=fetcher, transcriber=transcriber)) as client:
        response = post(client, route, params, signature="bad" if failure == "unsigned" else None)
    assert response.status_code == status

    assert SECRET not in response.text
    for record in caplog.records:
        assert SECRET not in record.getMessage()
        assert record.exc_info is None
    for span in spans.get_finished_spans():
        assert SECRET not in str(dict(span.attributes or {}))
        assert not span.events
    assert SECRET not in generate_latest(REGISTRY).decode()
