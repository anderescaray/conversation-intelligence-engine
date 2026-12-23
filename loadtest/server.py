"""Loopback-only FastAPI and LangGraph with synthetic operators."""

import argparse
import asyncio
import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from statistics import quantiles
from tempfile import TemporaryDirectory

import uvicorn
from langsmith import tracing_context
from opentelemetry import trace
from pydantic import BaseModel
from starlette.types import Receive, Scope, Send

from convintel.api import create_app
from convintel.config import Settings, get_settings
from convintel.contracts.schemas import (
    Conversation,
    IntentOutput,
    OperatorResult,
    PIIOutput,
    Sentiment,
    SentimentOutput,
    SummaryOutput,
)
from convintel.pipeline.pipeline import Pipeline


class Stub[T: BaseModel]:
    version = "stub"
    threshold = 0.5

    def __init__(self, name: str, output: Callable[[Conversation], T], inline: bool = False):
        self.name = name
        self.output = output
        self.inline = inline

    async def warmup(self) -> None:
        with trace.get_tracer(__name__).start_as_current_span(f"operator.{self.name}.warmup"):
            pass

    async def run(self, conversation: Conversation) -> OperatorResult[T]:
        start = time.perf_counter()
        if self.name == "summary":
            await asyncio.sleep(0.1)
        elif self.name == "pii":
            # Fixed native CPU work releases the GIL, as many inference kernels do.
            if self.inline:
                cpu_work()
            else:
                await asyncio.to_thread(cpu_work)
        output = self.output(conversation)
        return OperatorResult[T](
            operator=self.name,
            operator_version=self.version,
            model_id="stub",
            output=output,
            latency_ms=(time.perf_counter() - start) * 1000,
            cost_usd=0,
        )


def cpu_work() -> None:
    hashlib.pbkdf2_hmac("sha256", b"synthetic", b"load", 50000)


def redact(c: Conversation) -> PIIOutput:
    turns = tuple(t.model_copy(update={"text": "[synthetic]"}) for t in c.turns)
    return PIIOutput(
        entities=[], redacted_conversation=c.model_copy(update={"turns": turns, "redacted": True})
    )


async def serve(port: int, inline: bool) -> None:
    get_settings.cache_clear()
    pipeline = Pipeline(
        redactor=Stub("pii", redact, inline),
        sentiment=Stub("sentiment", lambda _: SentimentOutput(overall=Sentiment.NEUTRAL)),
        intent=Stub(
            "intent",
            lambda _: IntentOutput(label="card_arrival", confidence=1, source="classifier"),
        ),
        summary=Stub(
            "summary",
            lambda _: SummaryOutput(
                summary="Card delayed",
                reason_for_contact="Delivery",
                resolved=False,
                escalation_risk=0,
            ),
        ),
        warmup_timeout_s=10,
        version="loadtest",
    )
    with TemporaryDirectory() as spool:
        app = create_app(
            pipeline=pipeline,
            spool_dir=Path(spool),
            settings=Settings(_env_file=None),  # pyright: ignore[reportCallIssue]
            telemetry_setup=lambda: None,
        )

        # Production has no such path. Keep Locust posts harmless on a port mix-up.
        async def local(scope: Scope, receive: Receive, send: Send) -> None:
            if scope.get("path") == "/_loadtest/v1/conversations":
                scope = {**scope, "path": "/v1/conversations", "raw_path": b"/v1/conversations"}
            await app(scope, receive, send)

        server = uvicorn.Server(
            uvicorn.Config(local, host="127.0.0.1", port=port, access_log=False)
        )
        samples: list[float] = []
        try:
            async with asyncio.TaskGroup() as group:
                task = group.create_task(server.serve())
                while not task.done():
                    start = time.perf_counter()
                    await asyncio.sleep(0.01)
                    if server.started:
                        samples.append((time.perf_counter() - start) * 1000 - 10)
        finally:
            if len(samples) > 1:
                cuts = quantiles(samples, n=100, method="inclusive")
                print(
                    "10ms timer lag ms p50/p95/p99/max:", cuts[49], cuts[94], cuts[98], max(samples)
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--inline", action="store_true")
    args = parser.parse_args()
    with tracing_context(enabled=False):
        asyncio.run(serve(args.port, args.inline))
