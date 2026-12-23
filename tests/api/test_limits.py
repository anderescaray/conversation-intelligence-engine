"""`read_capped_body` in isolation: what it buffers and reads when a body crosses the limit."""

import asyncio
import tracemalloc
from typing import Any

import pytest
from fastapi import HTTPException, Request

from convintel.api.limits import BODY_TOO_LARGE, read_capped_body

LIMIT = 1024


def streamed(chunks: list[bytes], *, ends: bool = False) -> tuple[Request, list[int]]:
    """A request without Content-Length whose body arrives as `chunks`; reading past them fails.

    Unless `ends`, the last chunk still announces more body, so only the cap can stop the read.
    """
    reads = [0]

    async def receive() -> dict[str, Any]:
        if reads[0] == len(chunks):
            raise AssertionError("read past the chunk that crossed the limit")
        reads[0] += 1
        last = reads[0] == len(chunks)
        return {
            "type": "http.request",
            "body": chunks[reads[0] - 1],
            "more_body": not (ends and last),
        }

    return Request({"type": "http", "method": "POST", "headers": []}, receive), reads


def test_the_chunk_crossing_the_limit_is_never_copied_into_the_buffer() -> None:
    # Allocated before tracing starts: only what the reader itself allocates is measured.
    crossing = b"x" * (8 * 1024 * 1024)
    request, reads = streamed([b"a" * LIMIT, crossing])
    tracemalloc.start()
    try:
        with pytest.raises(HTTPException) as caught:
            asyncio.run(read_capped_body(request, LIMIT))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert (caught.value.status_code, caught.value.detail) == (413, BODY_TOO_LARGE)
    assert reads[0] == 2
    # Appending first would copy the 8 MiB chunk into the buffer before checking.
    assert peak < len(crossing) // 2


def test_a_body_exactly_at_the_limit_across_chunks_is_returned() -> None:
    request, reads = streamed([b"a" * (LIMIT - 1), b"b"], ends=True)
    assert asyncio.run(read_capped_body(request, LIMIT)) == b"a" * (LIMIT - 1) + b"b"
    assert reads[0] == 2
