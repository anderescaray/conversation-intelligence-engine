"""What the exported traces contain: no payload by default, everything when asked for.

The real graph, summary operator, LLM verifier, client and `ChatAnthropic` run under the real
`telemetry.setup()` and OpenInference instrumentation. Only the Anthropic HTTP transport and the
local models are faked, so the spans are the ones production exports.

Each kind of payload has its own sentinel, and every test runs with the setting on and off: a
scenario that stops producing a payload fails the "shown" half instead of passing in silence.
"""

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, fields
from typing import Any

import anthropic
import httpx2
import pytest
from langchain_anthropic import ChatAnthropic
from openinference.instrumentation import TraceConfig
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pipeline_fakes import FakeIntentClassifier, FakeOperator, as_result, make_conversation
from pydantic import SecretStr

from convintel.config import Settings
from convintel.contracts import Conversation, ConversationInsights
from convintel.contracts.schemas import (
    IntentOutput,
    OperatorResult,
    PIIOutput,
    Sentiment,
    SentimentOutput,
)
from convintel.llm import LLMClient, build_chat_model
from convintel.llm.testing import no_sleep
from convintel.operators.intent.descriptions import intent_descriptions
from convintel.operators.intent.operator import CLASSIFIER_SOURCE
from convintel.operators.llm import SummaryOperator
from convintel.pipeline import pipeline as pipeline_module
from convintel.pipeline.pipeline import Pipeline
from convintel.pipeline.verifier import LLMIntentVerifier
from convintel.telemetry import setup, tracing

MODEL = "claude-haiku-4-5"
CONVERSATION = "SENTINELconversation"
SUMMARY = "SENTINELsummary"
ACTION = "SENTINELaction"
REASONING = "SENTINELreasoning"
REJECTED_REASONING = "SENTINELrejected"  # in the answer that needs a repair
PROVIDER_ERROR = "SENTINELprovider"
BUG = "SENTINELbug"
# The real prompts and answer schema: their own words are the sentinel.
SUMMARY_PROMPT = "You are a quality analyst for a customer contact center"
VERIFIER_PROMPT = "You are a quality analyst for a bank's customer contact center"
CANDIDATE = intent_descriptions(3)["card_arrival"]
SCHEMA = "One or two short sentences explaining the choice."
REPAIR = "Your previous answer did not match"

LLM_PAYLOADS = {
    CONVERSATION,
    SUMMARY,
    ACTION,
    REASONING,
    REJECTED_REASONING,
    SUMMARY_PROMPT,
    VERIFIER_PROMPT,
    CANDIDATE,
    SCHEMA,
    REPAIR,
}
ALL_PAYLOADS = LLM_PAYLOADS | {PROVIDER_ERROR, BUG}

type Handler = Callable[[httpx2.Request], httpx2.Response]


def _answer(tool: str, args: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [{"type": "tool_use", "id": "toolu_1", "name": tool, "input": args}],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        },
    )


def _provider(request: httpx2.Request) -> httpx2.Response:
    """Answers the summary; the verifier's first answer lacks `choice` and needs the repair."""
    body = request.content.decode()
    if json.loads(body)["tools"][0]["name"] == "SummaryOutput":
        return _answer(
            "SummaryOutput",
            {
                "summary": SUMMARY,
                "reason_for_contact": "late card",
                "resolved": False,
                "action_items": [ACTION],
                "escalation_risk": 0.1,
            },
        )
    if REPAIR in body:
        return _answer("IntentVerdict", {"reasoning": REASONING, "choice": "A"})
    # pydantic quotes the input in its error: this reasoning also travels in the exception.
    return _answer("IntentVerdict", {"reasoning": REJECTED_REASONING})


def _failing_provider(request: httpx2.Request) -> httpx2.Response:
    error = {"type": "invalid_request_error", "message": f"cannot process {PROVIDER_ERROR}"}
    return httpx2.Response(400, json={"type": "error", "error": error})


class _Redactor:
    """Marks the conversation as redacted and keeps its text, so the sentinel reaches the graph."""

    name = "pii"
    version = "test"

    async def warmup(self) -> None: ...

    async def run(self, conversation: Conversation) -> OperatorResult[PIIOutput]:
        redacted = conversation.model_copy(update={"redacted": True})
        return as_result("pii", PIIOutput(entities=[], redacted_conversation=redacted))


class _BuggySentiment(FakeOperator[SentimentOutput]):
    async def run(self, conversation: Conversation) -> OperatorResult[SentimentOutput]:
        raise RuntimeError(f"{BUG}: {conversation.text}")


def _settings(*, hide: bool | None) -> Settings:
    values: dict[str, Any] = {} if hide is None else {"telemetry_hide_llm_payloads": hide}
    return Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        llm_provider="anthropic",
        llm_model=MODEL,
        anthropic_api_key=SecretStr("test-key"),
        **values,
    )


def _pipeline(settings: Settings, handler: Handler, *, buggy_sentiment: bool) -> Pipeline:
    chat = build_chat_model(settings, temperature=0)
    assert isinstance(chat, ChatAnthropic)
    # Fills the cached property: the model stays the production one, with no network under it.
    transport = httpx2.MockTransport(handler)  # httpx2: the Anthropic SDK's own HTTP library
    fake = anthropic.AsyncAnthropic(
        api_key="test-key",
        max_retries=0,
        timeout=None,  # as ChatAnthropic builds it; the SDK default refuses its max_tokens
        http_client=httpx2.AsyncClient(transport=transport),
    )
    object.__setattr__(chat, "_async_client", fake)
    client = LLMClient(settings, chat_model=chat, sleep=no_sleep)
    sentiment = _BuggySentiment if buggy_sentiment else FakeOperator[SentimentOutput]
    return Pipeline(
        redactor=_Redactor(),
        sentiment=sentiment("sentiment", SentimentOutput(overall=Sentiment.NEUTRAL)),
        summary=SummaryOperator(client=client),
        intent=FakeIntentClassifier(
            IntentOutput(
                label="card_arrival",
                confidence=0.4,
                source=CLASSIFIER_SOURCE,
                top_k=[("card_arrival", 0.4), ("lost_or_stolen_card", 0.3)],
            )
        ),
        warmup_timeout_s=10,
        verify=LLMIntentVerifier(client),
    )


@dataclass
class Traces:
    monkeypatch: pytest.MonkeyPatch

    async def record(
        self,
        *,
        hide: bool | None = None,
        handler: Handler = _provider,
        buggy_sentiment: bool = False,
    ) -> tuple[tuple[ReadableSpan, ...], ConversationInsights | None]:
        """Analyze one conversation; returns what the OTLP exporter was handed."""
        settings = _settings(hide=hide)
        exported = InMemorySpanExporter()
        # Replaces the exporter `setup()` builds for Phoenix, so production's branch is tested.
        self.monkeypatch.setattr(tracing, "OTLPSpanExporter", lambda **_: exported)
        provider = setup(settings=settings)
        self.monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
        self.monkeypatch.setattr(pipeline_module, "_tracer", provider.get_tracer("pipeline"))

        pipeline = _pipeline(settings, handler, buggy_sentiment=buggy_sentiment)
        await pipeline.warmup()
        insights = None
        with pytest.raises(RuntimeError) if buggy_sentiment else nullcontext():
            insights = await pipeline.analyze(make_conversation(CONVERSATION))
        provider.shutdown()
        return exported.get_finished_spans(), insights


@pytest.fixture
def traces(monkeypatch: pytest.MonkeyPatch) -> Iterator[Traces]:
    """A fresh `setup()`: the tracer provider and the instrumentation are process-wide."""
    instrumentor = LangChainInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()
    monkeypatch.delenv("TELEMETRY_HIDE_LLM_PAYLOADS", raising=False)
    monkeypatch.setattr(tracing, "_provider", None)
    monkeypatch.setattr(trace, "set_tracer_provider", lambda _: None)
    yield Traces(monkeypatch)
    instrumentor.uninstrument()


def _payloads_in(spans: Sequence[ReadableSpan]) -> set[str]:
    """The sentinels found anywhere in the spans: name, attributes, events, status, links."""
    assert spans
    exported = "\n".join(span.to_json() for span in spans)
    return {payload for payload in ALL_PAYLOADS if payload in exported}


def _named(spans: Sequence[ReadableSpan], name: str) -> list[ReadableSpan]:
    return [span for span in spans if span.name == name]


def _ancestors(span: ReadableSpan, by_id: dict[int, ReadableSpan]) -> list[str]:
    """Names from the parent up to the root; fails if a parent was not exported."""
    names: list[str] = []
    while span.parent is not None:
        span = by_id[span.parent.span_id]
        names.append(span.name)
    return names


async def test_payloads_are_hidden_by_default(traces: Traces) -> None:
    spans, insights = await traces.record()

    assert insights is not None and insights.summary is not None and insights.intent is not None
    assert insights.summary.output.summary == SUMMARY  # hidden from traces, not from the result
    assert insights.intent.output.source == "llm_verifier"
    assert insights.errors == []
    assert _payloads_in(spans) == set()
    # The LangGraph nodes and the three LLM calls (summary, verifier, repair) were traced.
    assert {"LangGraph", "run_summary", "run_intent", "verify_intent"} <= {s.name for s in spans}
    assert len(_named(spans, "ChatAnthropic")) == 3


async def test_the_same_run_shows_every_payload_when_the_setting_is_off(traces: Traces) -> None:
    spans, _ = await traces.record(hide=False)
    assert _payloads_in(spans) == LLM_PAYLOADS


async def test_accounting_survives_hiding(traces: Traces) -> None:
    spans, _ = await traces.record()

    for call in _named(spans, "ChatAnthropic"):
        assert call.attributes is not None
        assert call.attributes["llm.model_name"] == MODEL
        assert call.attributes["llm.token_count.prompt"] == 100
        assert call.attributes["llm.token_count.completion"] == 20
        assert call.attributes["input.value"] == "__REDACTED__"
    for name, tokens in (("operator.summary", 100), ("operator.intent_verifier", 200)):
        (span,) = _named(spans, name)
        assert span.attributes is not None
        assert span.attributes["model.id"] == f"anthropic:{MODEL}"
        assert span.attributes["llm.tokens.input"] == tokens
        cost = span.attributes["llm.cost_usd"]
        assert isinstance(cost, float) and cost > 0
    assert all(s.start_time and s.end_time and s.end_time >= s.start_time for s in spans)
    # One trace and one tree under `pipeline.analyze` (each warmup is a trace of its own), with
    # every LLM call still below the node that made it.
    analysis = [s for s in spans if not s.name.endswith(".warmup")]
    assert len({s.context.trace_id for s in analysis if s.context}) == 1
    by_id = {s.context.span_id: s for s in analysis if s.context}
    assert [s.name for s in analysis if s.parent is None] == ["pipeline.analyze"]
    assert {_ancestors(s, by_id)[-1] for s in analysis if s.parent} == {"pipeline.analyze"}
    calls = [_ancestors(call, by_id) for call in _named(spans, "ChatAnthropic")]
    assert sorted(names[-3] for names in calls) == ["run_summary", "verify_intent", "verify_intent"]
    assert {tuple(names[-2:]) for names in calls} == {("LangGraph", "pipeline.analyze")}
    # The copies are valid for the real OTLP encoder.
    (resource_spans,) = encode_spans(spans).resource_spans
    assert sum(len(scope.spans) for scope in resource_spans.scope_spans) == len(spans)


_each_error = pytest.mark.parametrize(
    ("scenario", "leaked", "error_type"),
    [
        pytest.param(
            {"handler": _failing_provider},
            PROVIDER_ERROR,
            "langchain_anthropic.chat_models.AnthropicInvalidRequestError",
            id="provider-error",
        ),
        pytest.param({"buggy_sentiment": True}, BUG, "RuntimeError", id="bug-in-a-node"),
        pytest.param(
            {},
            REJECTED_REASONING,
            "pydantic_core._pydantic_core.ValidationError",
            id="invalid-answer",
        ),
    ],
)


@_each_error
async def test_errors_keep_only_their_type(
    traces: Traces, scenario: dict[str, Any], leaked: str, error_type: str
) -> None:
    spans, _ = await traces.record(**scenario)

    assert leaked in ALL_PAYLOADS and _payloads_in(spans) == set()
    failed = [s for s in spans if s.events]
    assert {s.status.status_code for s in failed} == {StatusCode.ERROR}
    assert {s.status.description for s in spans} == {None}
    recorded = [(e.name, dict(e.attributes or {})) for s in failed for e in s.events]
    assert ("exception", {"exception.type": error_type}) in recorded


@_each_error
async def test_the_same_errors_show_their_message_when_the_setting_is_off(
    traces: Traces, scenario: dict[str, Any], leaked: str, error_type: str
) -> None:
    spans, _ = await traces.record(hide=False, **scenario)

    events = [dict(e.attributes or {}) for s in spans for e in s.events]
    assert any(
        e["exception.type"] == error_type and leaked in str(e["exception.message"]) for e in events
    )
    assert any(leaked in (s.status.description or "") for s in spans)


@pytest.mark.parametrize("hide", [True, False])
def test_trace_config_sets_every_hide_flag(monkeypatch: pytest.MonkeyPatch, hide: bool) -> None:
    # Read from the installed class, so a flag added by an upgrade is covered. The environment
    # asks for the opposite: a flag that `_trace_config` leaves out takes that value.
    flags = [field for field in fields(TraceConfig) if field.name.startswith("hide_")]
    assert flags
    for flag in flags:
        monkeypatch.setenv(flag.metadata["env_var"], str(not hide).lower())

    config = tracing._trace_config(hide_payloads=hide)  # pyright: ignore[reportPrivateUsage]

    assert {f.name: getattr(config, f.name) for f in flags} == {f.name: hide for f in flags}


@pytest.mark.parametrize("hide", [True, False])
async def test_openinference_variables_have_no_effect(
    traces: Traces, monkeypatch: pytest.MonkeyPatch, hide: bool
) -> None:
    for flag in (
        "INPUTS",
        "OUTPUTS",
        "INPUT_MESSAGES",
        "OUTPUT_MESSAGES",
        "INPUT_TEXT",
        "OUTPUT_TEXT",
        "PROMPTS",
        "CHOICES",
        "LLM_TOOLS",
        "LLM_INVOCATION_PARAMETERS",
    ):
        monkeypatch.setenv(f"OPENINFERENCE_HIDE_{flag}", "false" if hide else "true")

    spans, _ = await traces.record(hide=hide)

    assert _payloads_in(spans) == (set() if hide else LLM_PAYLOADS)
