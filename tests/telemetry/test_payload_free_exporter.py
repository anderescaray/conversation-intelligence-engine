"""`PayloadFreeExporter` alone: no `TraceConfig` masks anything before it."""

from collections.abc import Mapping, Sequence

import pytest
from openinference.instrumentation import REDACTED_VALUE
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Link, SpanContext
from opentelemetry.util.types import AttributeValue

from convintel.telemetry.tracing import PayloadFreeExporter

SECRET = "SENTINEL"
OPENINFERENCE = "openinference.instrumentation.langchain"


def _export_span(
    scope: str, attributes: Mapping[str, AttributeValue], links: Sequence[Link] = ()
) -> ReadableSpan:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(PayloadFreeExporter(exporter)))
    provider.get_tracer(scope).start_span("work", attributes=attributes, links=links).end()
    (exported,) = exporter.get_finished_spans()
    return exported


def _export_failing_span(scope: str) -> ReadableSpan:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(PayloadFreeExporter(exporter)))
    with (
        pytest.raises(ValueError),
        provider.get_tracer(scope).start_as_current_span("work") as span,
    ):
        span.set_attribute("conversation.id", "conv-1")
        span.set_attribute("llm.function_call", SECRET)
        span.add_event("note", {"text": SECRET})
        raise ValueError(SECRET)
    (exported,) = exporter.get_finished_spans()
    return exported


def test_unknown_openinference_attributes_are_dropped() -> None:
    # TraceConfig has no flag for llm.function_call, which carries the model's answer.
    span = _export_failing_span(OPENINFERENCE)
    assert dict(span.attributes or {}) == {}
    assert SECRET not in span.to_json()


def test_any_span_loses_error_messages_but_our_attributes_stay() -> None:
    # The SDK records str(exc) on its own when a span is opened without opting out.
    span = _export_failing_span("convintel.anything")
    assert (span.attributes or {})["conversation.id"] == "conv-1"
    assert [(e.name, dict(e.attributes or {})) for e in span.events] == [
        ("note", {}),
        ("exception", {"exception.type": "ValueError"}),
    ]
    assert span.status.description is None


def test_unmasked_inputs_and_outputs_are_masked() -> None:
    span = _export_span(OPENINFERENCE, {"input.value": SECRET, "output.value": SECRET})
    assert dict(span.attributes or {}) == {
        "input.value": REDACTED_VALUE,
        "output.value": REDACTED_VALUE,
    }
    assert SECRET not in span.to_json()


def test_the_marker_is_not_added_where_there_was_no_payload() -> None:
    span = _export_span(OPENINFERENCE, {"output.value": SECRET})
    assert dict(span.attributes or {}) == {"output.value": REDACTED_VALUE}


def test_model_and_cost_attributes_survive() -> None:
    kept: dict[str, AttributeValue] = {
        "llm.provider": "anthropic",
        "llm.system": "anthropic",
        "llm.finish_reason": "tool_use",
        "llm.cost.prompt": 0.001,
        "llm.cost.total": 0.002,
    }
    assert dict(_export_span(OPENINFERENCE, kept).attributes or {}) == kept


@pytest.mark.parametrize("scope", [OPENINFERENCE, "convintel.anything"])
def test_links_keep_their_target_but_not_their_attributes(scope: str) -> None:
    target = SpanContext(trace_id=1, span_id=2, is_remote=False)
    span = _export_span(scope, {}, links=[Link(target, {"text": SECRET})])
    assert [(link.context, dict(link.attributes or {})) for link in span.links] == [(target, {})]
    assert SECRET not in span.to_json()


class _RecordingExporter(SpanExporter):
    def __init__(self, *, flushed: bool = True) -> None:
        self.flushed = flushed
        self.calls: list[str] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self.calls.append("shutdown")

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        self.calls.append(f"force_flush({timeout_millis})")
        return self.flushed


@pytest.mark.parametrize("flushed", [True, False])
def test_force_flush_is_delegated(flushed: bool) -> None:
    inner = _RecordingExporter(flushed=flushed)
    assert PayloadFreeExporter(inner).force_flush(123) is flushed
    assert inner.calls == ["force_flush(123)"]


def test_shutdown_is_delegated() -> None:
    inner = _RecordingExporter()
    PayloadFreeExporter(inner).shutdown()
    assert inner.calls == ["shutdown"]
