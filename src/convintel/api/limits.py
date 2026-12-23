"""Request body caps enforced before any parsing, so a huge body never reaches pydantic."""

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute
from starlette.types import Message

# A long chat transcript is tens of KB; 1 MiB leaves headroom without letting one request
# pin the worker's memory or CPU in JSON parsing. Audio travels by spool path, not in the body.
MAX_CONVERSATION_BYTES = 1024 * 1024
BODY_TOO_LARGE = "Request body too large."
INVALID_CONTENT_LENGTH = "Invalid Content-Length header."


async def read_capped_body(request: Request, limit: int) -> bytes:
    """Read the body, failing with 413 as soon as it exceeds `limit` (declared or streamed).

    A declared Content-Length must be a single header of ASCII digits only: Starlette decodes
    headers as latin-1, so `str.isdigit()` alone would accept `"²"`, which `int()` then refuses
    (a 500).
    """
    # More than one entry is ambiguous (h11 merges or refuses them before the app; other servers
    # or direct ASGI callers may not), so only a single header is trusted.
    values = request.headers.getlist("content-length")
    if len(values) > 1:
        raise HTTPException(400, INVALID_CONTENT_LENGTH)
    if values:
        declared = values[0]
        if not (declared.isascii() and declared.isdigit()):
            raise HTTPException(400, INVALID_CONTENT_LENGTH)
        # int() refuses strings longer than sys.get_int_max_str_digits(); a value with more
        # significant digits than the limit is over it, so compare lengths before converting.
        digits = declared.lstrip("0")
        if len(digits) > len(str(limit)) or int(digits or "0") > limit:
            raise HTTPException(413, BODY_TOO_LARGE)
    body = bytearray()
    async for chunk in request.stream():
        # Checked before copying: the buffer never grows past `limit`. On rejection the chunk
        # that crosses it is already in memory (the server read it), so the peak is `limit` plus
        # that one chunk, and nothing after it is read. uvicorn's flow control bounds the chunk
        # size; another ASGI server may not.
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, BODY_TOO_LARGE)
        body += chunk
    return bytes(body)


class CappedBodyRoute(APIRoute):
    """Route that reads its body under `MAX_CONVERSATION_BYTES` before FastAPI parses it.

    FastAPI reads and decodes the body before any dependency runs, so the cap has to wrap the
    route handler; the checked bytes are then replayed to it.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def capped(request: Request) -> Response:
            body = await read_capped_body(request, MAX_CONVERSATION_BYTES)
            replayed = False

            async def replay() -> Message:
                nonlocal replayed
                if replayed:
                    return await request.receive()
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}

            return await handler(Request(request.scope, replay))

        return capped
