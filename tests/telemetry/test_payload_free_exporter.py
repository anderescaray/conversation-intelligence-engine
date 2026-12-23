"""`PayloadFreeExporter` alone, on spans the LangChain instrumentation does not produce today."""

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from convintel.telemetry.tracing import PayloadFreeExporter

SECRET = "SENTINEL"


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
    span = _export_failing_span("openinference.instrumentation.langchain")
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
