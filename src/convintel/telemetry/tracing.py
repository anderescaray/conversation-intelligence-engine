"""OpenTelemetry setup and the `traced` helper every operator uses.

`setup()` exports spans to Phoenix over OTLP/HTTP and turns on OpenInference
auto-instrumentation for LangChain/LangGraph, so `llm.call` spans appear without
extra work in the LLM client. `traced("operator.<name>")` is both a decorator
(sync and async) and a context manager: it wraps the block in a span, records
latency into `convintel_operator_latency_seconds` and failures into
`convintel_operator_errors_total`, then re-raises.

Span content: with `Settings.telemetry_hide_llm_payloads` (the default) no conversation
text, prompt, model answer or error message leaves the process on a span; model id, token
counts, cost and timings do. OpenInference records all of those payloads otherwise, on the
LLM call and on every LangGraph node, so two layers remove them:

- an explicit `TraceConfig` masks inputs, outputs, messages, tools and parameters at the
  source. Every hide flag is set from `Settings`, so `OPENINFERENCE_HIDE_*` variables have no
  effect in either direction (OpenInference reads an unparseable value, "1" included, as false);
- `PayloadFreeExporter` handles what `TraceConfig` cannot: exception events, status
  descriptions (LangChain puts the whole traceback there), link attributes and, on OpenInference
  spans only, any attribute outside a short allowlist. It also masks inputs and outputs again,
  in case the instrumentation runs without our `TraceConfig`.

With the setting off, spans carry the redacted conversation (never raw PII: redaction runs
before the graph). Use it for local debugging only. See infra/README.md.
"""

import functools
import inspect
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from types import TracebackType
from typing import TYPE_CHECKING, Any, cast

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Link, Span, Status, StatusCode
from opentelemetry.util.types import AttributeValue

from convintel.config import Settings, get_settings
from convintel.telemetry.metrics import OPERATOR_ERRORS_TOTAL, OPERATOR_LATENCY_SECONDS

if TYPE_CHECKING:
    from openinference.instrumentation import TraceConfig

_SERVICE_NAME = "convintel"
_OPERATOR_PREFIX = "operator."

_OPENINFERENCE_SCOPE = "openinference."
_SAFE_OPENINFERENCE_ATTRIBUTES = frozenset(
    {
        "openinference.span.kind",
        "llm.model_name",
        "llm.provider",
        "llm.system",
        "llm.finish_reason",
    }
)
_SAFE_OPENINFERENCE_PREFIXES = ("llm.token_count.", "llm.cost.")
# Kept only as a marker, which shows that a payload was hidden.
_MASKED_OPENINFERENCE_ATTRIBUTES = frozenset({"input.value", "output.value"})

_logger = logging.getLogger(__name__)
_provider: TracerProvider | None = None


def _trace_config(*, hide_payloads: bool) -> "TraceConfig":
    """OpenInference's masking, decided only by our setting.

    Every hide flag is passed, also when false: `TraceConfig` reads the environment for each
    flag left out.
    """
    from openinference.instrumentation import TraceConfig

    return TraceConfig(
        hide_inputs=hide_payloads,
        hide_outputs=hide_payloads,
        hide_input_messages=hide_payloads,
        hide_output_messages=hide_payloads,
        hide_input_images=hide_payloads,
        hide_input_text=hide_payloads,
        hide_output_text=hide_payloads,
        hide_prompts=hide_payloads,
        hide_choices=hide_payloads,
        hide_llm_tools=hide_payloads,
        hide_llm_invocation_parameters=hide_payloads,
        hide_embedding_vectors=hide_payloads,
        hide_embeddings_vectors=hide_payloads,
        hide_embeddings_text=hide_payloads,
    )


class PayloadFreeExporter(SpanExporter):
    """Exports copies of the spans without payloads, whether or not `TraceConfig` masked them.

    Errors are reduced to their type and links to their target on every span, whoever opened it.
    OpenInference spans also get their input and output masked and lose every attribute outside
    the allowlist, so an attribute added by an upgrade stays out of the traces until someone
    reviews it. Our own spans keep theirs: our code chooses them.

    Known limitation: the SDK's `dropped_*` counters (attributes, events and links discarded over
    its limits) are 0 on the copies, which are rebuilt from plain collections.
    """

    def __init__(self, exporter: SpanExporter) -> None:
        self._exporter = exporter

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._exporter.export([_without_payloads(span) for span in spans])

    def shutdown(self) -> None:
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._exporter.force_flush(timeout_millis)


def _without_payloads(span: ReadableSpan) -> ReadableSpan:
    attributes: Mapping[str, AttributeValue] = span.attributes or {}
    scope = span.instrumentation_scope
    if scope is not None and scope.name.startswith(_OPENINFERENCE_SCOPE):
        # Imported here for the same reason as in `setup()`.
        from openinference.instrumentation import REDACTED_VALUE

        attributes = {
            key: REDACTED_VALUE if key in _MASKED_OPENINFERENCE_ATTRIBUTES else value
            for key, value in attributes.items()
            if key in _SAFE_OPENINFERENCE_ATTRIBUTES
            or key in _MASKED_OPENINFERENCE_ATTRIBUTES
            or key.startswith(_SAFE_OPENINFERENCE_PREFIXES)
        }
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=[
            Event(
                event.name,
                {k: v for k, v in (event.attributes or {}).items() if k == "exception.type"},
                event.timestamp,
            )
            for event in span.events
        ],
        links=[Link(link.context) for link in span.links],
        kind=span.kind,
        status=Status(span.status.status_code),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=scope,
    )


def setup(
    *,
    settings: Settings | None = None,
    exporter: SpanExporter | None = None,
) -> TracerProvider:
    """Configure the global tracer provider and OpenInference instrumentation.

    Idempotent: later calls return the provider built by the first. `exporter`
    exists for tests, which inject an in-memory exporter instead of opening a
    connection to Phoenix; it receives exactly the spans Phoenix would.
    """
    global _provider
    if _provider is not None:
        return _provider

    # Imported here so `traced` (and tests) don't pay for wrapt/langchain patching.
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from openinference.semconv.resource import ResourceAttributes

    settings = settings or get_settings()
    provider = TracerProvider(
        resource=Resource(
            {
                "service.name": _SERVICE_NAME,
                # Phoenix groups spans into projects by this attribute.
                ResourceAttributes.PROJECT_NAME: _SERVICE_NAME,
            }
        )
    )

    hide_payloads = settings.telemetry_hide_llm_payloads
    # An injected exporter is a test's: export at once instead of batching.
    processor_type = BatchSpanProcessor if exporter is None else SimpleSpanProcessor
    if exporter is None:
        endpoint = f"{settings.phoenix_collector_endpoint.rstrip('/')}/v1/traces"
        exporter = OTLPSpanExporter(endpoint=endpoint)
    if hide_payloads:
        exporter = PayloadFreeExporter(exporter)
    processor = processor_type(exporter)
    provider.add_span_processor(processor)

    trace.set_tracer_provider(provider)
    try:
        LangChainInstrumentor().instrument(
            tracer_provider=provider, config=_trace_config(hide_payloads=hide_payloads)
        )
    except Exception:
        # Tracing must never take the app down: spans still flow, just without
        # LangChain auto-instrumentation.
        _logger.warning("LangChain OpenInference instrumentation failed", exc_info=True)
    _provider = provider
    return provider


class Traced(AbstractContextManager[Span]):
    """Result of `traced("operator.<name>")`: decorator (sync/async) and context manager."""

    def __init__(self, name: str, *, version: str | None = None) -> None:
        self.name = name
        self.operator = name.removeprefix(_OPERATOR_PREFIX)
        self._version = version
        self._tracer = trace.get_tracer("convintel.telemetry")
        self._span_cm: AbstractContextManager[Span] | None = None

    def _resolve_version(self, args: tuple[object, ...]) -> str:
        # Decorating a method defaults `version` to the instance's own `version`
        # attribute, which every Operator implementation exposes per the protocol.
        if self._version is not None:
            return self._version
        if args and isinstance(v := getattr(args[0], "version", None), str):
            return v
        return "unknown"

    def _observe(self, version: str, exc: BaseException | None, elapsed: float) -> None:
        OPERATOR_LATENCY_SECONDS.labels(operator=self.operator, version=version).observe(elapsed)
        if exc is not None:
            OPERATOR_ERRORS_TOTAL.labels(
                operator=self.operator, error_type=type(exc).__name__
            ).inc()

    @contextmanager
    def _span_and_metrics(self, version: str) -> Iterator[Span]:
        # record_exception=False and set_status_on_exception=False are deliberate:
        # the defaults attach str(exc) to the span, and exception messages can
        # carry PII. We only ever write type(exc).__name__ (error.type, and the
        # error_type metric label), never the message.
        start = time.perf_counter()
        with self._tracer.start_as_current_span(
            self.name, record_exception=False, set_status_on_exception=False
        ) as span:
            span.set_attribute("operator.version", version)
            try:
                yield span
            except BaseException as exc:
                span.set_attribute("error.type", type(exc).__name__)
                span.set_status(Status(StatusCode.ERROR))
                self._observe(version, exc, time.perf_counter() - start)
                raise
        self._observe(version, None, time.perf_counter() - start)

    def __call__[F: Callable[..., Any]](self, fn: F) -> F:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with self._span_and_metrics(self._resolve_version(args)):
                    return await fn(*args, **kwargs)

            return cast(F, async_wrapper)

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            with self._span_and_metrics(self._resolve_version(args)):
                return fn(*args, **kwargs)

        return cast(F, sync_wrapper)

    def __enter__(self) -> Span:
        self._span_cm = self._span_and_metrics(self._resolve_version(()))
        return self._span_cm.__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._span_cm is not None:
            self._span_cm.__exit__(exc_type, exc_value, traceback)
            self._span_cm = None


def traced(name: str, *, version: str | None = None) -> Traced:
    """Wrap a callable or block in an OTel span and record operator metrics.

    Usage: `@traced("operator.intent")` on a function (sync or async), or
    `with traced("operator.intent"):`. The metric `operator` label is `name`
    minus the `operator.` prefix.
    """
    return Traced(name, version=version)
