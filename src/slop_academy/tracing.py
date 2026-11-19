"""OpenTelemetry tracing: off by default, Arize Phoenix or any OTLP/HTTP collector when on.

`SLOP_TRACING=phoenix` sends spans to a local Phoenix (`make phoenix-up`); `otlp` sends them to
`SLOP_OTEL_ENDPOINT`. Each framework is instrumented with its OpenInference instrumentor (LangChain
and LangGraph, Google ADK, LiteLLM) or its own OpenTelemetry support (PydanticAI, converted to
OpenInference attributes by a span processor). On top of those, the app opens its own spans:

- `engine.answer` around every engine run, with the engine, model, case id, status and usage;
- `retrieval` around every retriever call, with the query length, k and the chunk ids returned;
- `guard.input`, `guard.context`, `guard.output` around the guardrail checks, with the verdicts;
- `screener.step` around every screener graph invocation.

Each of them carries an OpenInference span kind (RETRIEVER for retrieval, GUARDRAIL for the
guards, CHAIN for the rest) so Phoenix files them with the framework spans instead of as
"unknown".

Everything here is a no-op when tracing is off: no provider, no instrumentors, no imports of the
exporters, and `current_trace_id()` returns None.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import time
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from .logs import get_logger

if TYPE_CHECKING:
    from .config import Settings
    from .schemas import EmittedToolCall

log = get_logger("tracing")

SERVICE_NAME = "slop-academy"
DEFAULT_PHOENIX_URL = "http://localhost:6006"
PHOENIX_TRACES_PATH = "/v1/traces"

_provider: Any = None
_instrumentors: list[Any] = []
_mode: str = "off"
_case_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("slop_case_id", default=None)


def enabled() -> bool:
    return _provider is not None


def mode() -> str:
    return _mode


def otlp_endpoint(settings: Settings) -> str:
    """Where spans go: the explicit endpoint, else Phoenix's OTLP/HTTP path."""
    if settings.otel_endpoint:
        return settings.otel_endpoint
    return settings.phoenix_url.rstrip("/") + PHOENIX_TRACES_PATH


def configure_tracing(settings: Settings, exporter: Any = None) -> bool:
    """Set tracing up from the settings. Returns True when spans will be recorded.

    `exporter` lets tests pass an in-memory exporter (spans are then exported synchronously);
    otherwise an OTLP/HTTP exporter is built from the settings and spans are batched. Calling
    this again replaces the previous configuration, so a process can switch exporters.
    """
    global _provider, _mode
    shutdown_tracing()
    if settings.tracing == "off" and exporter is None:
        return False

    from openinference.semconv.resource import ResourceAttributes
    from opentelemetry.sdk import resources
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    resource = resources.Resource.create(
        {
            resources.SERVICE_NAME: SERVICE_NAME,
            # Phoenix files spans under this project name.
            ResourceAttributes.PROJECT_NAME: settings.trace_project,
        }
    )
    # The app shuts its provider down itself (`shutdown_tracing`, from the CLI's atexit hook
    # and the web app's lifespan). The SDK's own atexit hook would hold on to every provider a
    # reconfiguration replaced and shut each one down a second time at exit.
    provider = TracerProvider(resource=resource, shutdown_on_exit=False)
    # First, so the span processors that rewrite attributes in place run before the export
    # processor below: the SDK calls on_end in registration order on the same span.
    _instrument_frameworks(provider)
    if exporter is None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(endpoint=otlp_endpoint(settings), timeout=5)
        provider.add_span_processor(BatchSpanProcessor(exporter))
    else:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    _provider = provider
    _mode = settings.tracing if settings.tracing != "off" else "memory"
    # Nothing in the app is allowed to crash because the collector is down: the exporter logs
    # a line and drops the batch, and that line is noise for a user who stopped Phoenix.
    logging.getLogger("opentelemetry.exporter.otlp.proto.http.trace_exporter").setLevel(
        logging.CRITICAL
    )
    logging.getLogger("opentelemetry.sdk.trace.export").setLevel(logging.CRITICAL)
    log.info("event=tracing.on mode=%s endpoint=%s", _mode, otlp_endpoint(settings))
    return True


def _instrument_frameworks(provider: Any) -> None:
    """Attach every framework's instrumentation to this provider.

    LangChain's instrumentor also covers LangGraph (graphs run through the LangChain callback
    system), so the chain, langgraph and lc-agent engines and the screener graph all report
    through it. PydanticAI emits its own spans once `instrument_all` is on; the OpenInference
    span processor rewrites their attributes so Phoenix shows them as LLM and agent spans.
    Google ADK's instrumentor wraps the runner, agents, model calls and tools; LiteLLM's wraps
    the completion call underneath, so an Ollama-backed ADK run shows the provider-level call
    (model tag, request parameters) inside ADK's model span. The token counts stay on ADK's
    span only, so they are not counted twice.
    """
    # Importing litellm fetches its model price table unless told to use the bundled copy;
    # tracing must never open a connection the app itself would not.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
    from openinference.instrumentation.google_adk import GoogleADKInstrumentor
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from openinference.instrumentation.litellm import LiteLLMInstrumentor
    from openinference.instrumentation.pydantic_ai import OpenInferenceSpanProcessor
    from pydantic_ai import Agent
    from pydantic_ai.models.instrumented import InstrumentationSettings

    provider.add_span_processor(OpenInferenceSpanProcessor())
    provider.add_span_processor(_nested_token_count_stripper())
    provider.add_span_processor(_framework_pii_redactor())
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
    for cls in (LangChainInstrumentor, GoogleADKInstrumentor, LiteLLMInstrumentor):
        inst = cls()
        if inst.is_instrumented_by_opentelemetry:
            inst.uninstrument()
        inst.instrument(tracer_provider=provider)
        _instrumentors.append(inst)


_LITELLM_SCOPE = "openinference.instrumentation.litellm"
_TOKEN_COUNT_PREFIX = "llm.token_count."


def _nested_token_count_stripper() -> Any:
    """A span processor that drops the token counts from LiteLLM's `acompletion` spans.

    LiteLLM is only reached through ADK's `LiteLlm` here, so every `acompletion` span sits
    inside ADK's `call_llm` span, which already carries the same `llm.token_count.*` values.
    Phoenix sums token counts over every LLM span in a trace, so keeping both would double
    the adk engine's totals. The span keeps its model tag, messages and parameters.
    """
    from opentelemetry.sdk.trace import SpanProcessor

    class NestedTokenCountStripper(SpanProcessor):
        def on_end(self, span: Any) -> None:
            scope = span.instrumentation_scope
            if scope is None or scope.name != _LITELLM_SCOPE or not span.attributes:
                return
            span._attributes = {
                k: v for k, v in span.attributes.items() if not k.startswith(_TOKEN_COUNT_PREFIX)
            }

    return NestedTokenCountStripper()


def _framework_pii_redactor() -> Any:
    """A span processor that redacts PII in the text the framework spans carry.

    The frameworks record each model call as it happens: the reply, any thinking that came
    with it, and the messages of the next call, which repeat both. The output guard only runs
    once the reply is back, so what it redacts in the result is still raw on those spans.
    This applies the same `redact_pii` to the name, every string attribute, event attribute
    and link attribute, and the status description of a span the app did not open itself.
    The frameworks also record the messages as JSON (`input.value`, `output.value`), where a
    line break is an escape and would hide whatever starts the line, so an attribute holding
    JSON is redacted string by string, each string that changes written back in place: the
    attribute still parses, with its numbers, keys and spacing as the framework wrote them.

    The app's own spans keep their attributes as the app set them: guarding a value before it
    goes on a span is the app's job. Their event attributes (a recorded exception's message),
    link attributes and status description come from exception text the app never chose, so
    those are redacted on every span.

    The system prompt, canary included, stays: it is part of the request each LLM span
    records, so withholding a reply that repeats it would hide nothing.
    """
    from opentelemetry.sdk.trace import Event, SpanProcessor
    from opentelemetry.trace import Link, Status

    from .guardrails.checks import redact_pii_values

    def redact(value: Any) -> Any:
        # An attribute is a string, a number or a sequence of those; a string may hold JSON.
        return redact_pii_values(value)

    def redact_all(attributes: Any) -> dict[str, Any]:
        return {k: redact(v) for k, v in (attributes or {}).items()}

    class FrameworkPiiRedactor(SpanProcessor):
        def on_end(self, span: Any) -> None:
            scope = span.instrumentation_scope
            if scope is None or scope.name != SERVICE_NAME:
                span._name = redact(span.name)
                if span.attributes:
                    span._attributes = redact_all(span.attributes)
            if any(e.attributes for e in span.events):
                span._events = [
                    Event(e.name, redact_all(e.attributes), e.timestamp) for e in span.events
                ]
            if any(link.attributes for link in span.links):
                span._links = tuple(
                    Link(link.context, redact_all(link.attributes)) for link in span.links
                )
            status = span.status
            if status.description:
                span._status = Status(status.status_code, redact(status.description))

    return FrameworkPiiRedactor()


def shutdown_tracing() -> None:
    """Flush and drop the provider; detach the framework instrumentors."""
    global _provider, _mode
    if _provider is None:
        return
    for inst in _instrumentors:
        with contextlib.suppress(Exception):
            inst.uninstrument()
    _instrumentors.clear()
    with contextlib.suppress(Exception):
        from pydantic_ai import Agent

        Agent.instrument_all(False)
    with contextlib.suppress(Exception):
        _provider.force_flush(timeout_millis=5000)
        _provider.shutdown()
    _provider = None
    _mode = "off"


def flush() -> None:
    """Push any batched spans out now (end of an eval run, before the process exits)."""
    if _provider is not None:
        with contextlib.suppress(Exception):
            _provider.force_flush(timeout_millis=5000)


# --- spans ------------------------------------------------------------------------------------


def _tracer() -> Any:
    return _provider.get_tracer(SERVICE_NAME) if _provider is not None else None


_PRIMITIVES = (str, bool, int, float)


def _clean(attrs: dict[str, Any]) -> dict[str, Any]:
    """Attribute values the SDK accepts: a primitive, or a list of one primitive type.

    The SDK drops a whole list (with a warning) when its items mix types, `True` and `1`
    included, so such a list is sent as strings instead. None values are left out.
    """
    out: dict[str, Any] = {}
    for k, v in attrs.items():
        if v is None:
            continue
        if isinstance(v, _PRIMITIVES):
            out[k] = v
        elif isinstance(v, (list, tuple)):
            types = {type(x) for x in v}
            if len(types) <= 1 and types <= set(_PRIMITIVES):
                out[k] = list(v)
            else:
                out[k] = [str(x) for x in v]
        else:
            out[k] = str(v)
    return out


def _span_kind(name: str) -> str:
    """The OpenInference span kind an app span gets from its name. `llm.*` and `tool.*` are
    for code that makes model calls and runs tools itself instead of through a framework (an
    engine written against the raw model API, lab 66), so its calls show up in Phoenix as the
    framework instrumentors' LLM and TOOL spans do."""
    if name == "retrieval":
        return "RETRIEVER"
    if name.startswith("guard."):
        return "GUARDRAIL"
    if name.startswith("llm."):
        return "LLM"
    if name.startswith("tool."):
        return "TOOL"
    return "CHAIN"


@contextlib.contextmanager
def span(name: str, **attributes: Any) -> Iterator[Any]:
    """Open a span when tracing is on; yield a no-op otherwise. Attribute values that are not
    primitives are stringified; None values are dropped. An exception leaving the block is
    recorded on the span and marks it as failed.

    The name sets the span's OpenInference kind (`_span_kind`): `retrieval`, `guard.*`,
    `llm.*`, `tool.*`, and CHAIN for anything else. An app span's attributes are exported as
    they are set, with no PII redaction, so record sizes and counts on it, not the prompt."""
    tracer = _tracer()
    if tracer is None:
        yield _NoSpan()
        return
    from openinference.semconv.trace import SpanAttributes

    attrs = {SpanAttributes.OPENINFERENCE_SPAN_KIND: _span_kind(name), **_clean(attributes)}
    with tracer.start_as_current_span(name, attributes=attrs) as s:
        yield s


class _NoSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        pass

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        pass

    def set_status(self, status: Any, description: str | None = None) -> None:
        pass

    def get_span_context(self) -> None:
        return None


def set_attributes(s: Any, **attributes: Any) -> None:
    s.set_attributes(_clean(attributes))


def set_error(s: Any, description: str | None) -> None:
    """Mark a span as failed for an error the code handled itself (no exception left the
    span, so the SDK would otherwise leave its status unset)."""
    if isinstance(s, _NoSpan):
        return
    from opentelemetry.trace import Status, StatusCode

    s.set_status(Status(StatusCode.ERROR, description))


def current_trace_id() -> str | None:
    """Hex trace id of the active span, or None when tracing is off or no span is open."""
    if _provider is None:
        return None
    from opentelemetry import trace

    ctx = trace.get_current_span().get_span_context()
    if not ctx.is_valid:
        return None
    return trace.format_trace_id(ctx.trace_id)


# --- the case id an eval run is on, read by the engine span -----------------------------------


def set_case_id(case_id: str | None) -> contextvars.Token:
    return _case_id.set(case_id)


def reset_case_id(token: contextvars.Token) -> None:
    _case_id.reset(token)


def current_case_id() -> str | None:
    return _case_id.get()


# --- tool calls a model emitted, for a tool-calling benchmark ---------------------------------
#
# `report_tool_call()` is the hook a benchmark harness (or a framework adapter) records each
# emitted call through; `capture_tool_calls()` collects them. Both work with tracing off: the
# span event is extra, the capture lists are the record.

# One list per open `capture_tool_calls()` block, innermost last. A tuple, so a block opened in
# a copied context (an asyncio task, `contextvars.copy_context().run`) appends to the same
# lists without touching the outer context's value.
_captures: contextvars.ContextVar[tuple[list[EmittedToolCall], ...]] = contextvars.ContextVar(
    "slop_tool_call_captures", default=()
)
TOOL_CALL_EVENT = "tool_call.emitted"


@contextlib.contextmanager
def capture_tool_calls() -> Iterator[list[EmittedToolCall]]:
    """Collect every call `report_tool_call()` reports inside the block, in order.

    Blocks nest: a call lands in every open block, so a harness can capture per case inside a
    capture for the whole run. The capture follows the context, which asyncio tasks inherit;
    a thread pool does not, so report from the thread that opened the block or run the worker
    in a copied context.
    """
    calls: list[EmittedToolCall] = []
    token = _captures.set((*_captures.get(), calls))
    try:
        yield calls
    finally:
        _captures.reset(token)


def report_tool_call(name: str, arguments: Any = None, *, source: str = "") -> EmittedToolCall:
    """Record one tool call a model emitted: in every open `capture_tool_calls()` block and,
    when tracing is on, as a `tool_call.emitted` event on the current span.

    `arguments` is taken as the reporter found it: a JSON string, a mapping, or None (or an
    empty string) for a call without arguments. A string is parsed with `json.loads` and
    nothing else, so a framework's repaired arguments and the raw ones it repaired can be
    told apart. Never raises on bad arguments; the problem goes into the record's `error`.
    """
    from .schemas import EmittedToolCall

    parsed, raw, error = _parse_arguments(arguments)
    call = EmittedToolCall(
        name=name,
        arguments=parsed,
        raw_arguments=raw,
        error=error,
        source=source,
        case_id=current_case_id(),
    )
    for calls in _captures.get():
        calls.append(call)
    if _provider is not None:
        from opentelemetry import trace

        trace.get_current_span().add_event(
            TOOL_CALL_EVENT,
            _clean(
                {
                    "tool.name": name,
                    "tool.arguments": raw,
                    "tool.arguments_error": error or None,
                    "tool.source": source or None,
                }
            ),
        )
    return call


def _parse_arguments(arguments: Any) -> tuple[dict[str, Any] | None, str, str]:
    """(the arguments as an object or None, the raw text, why they are not an object)."""
    if arguments is None or arguments == "":
        return {}, "", ""
    if isinstance(arguments, Mapping):
        obj = dict(arguments)
        try:
            return obj, json.dumps(obj, ensure_ascii=False), ""
        except (TypeError, ValueError) as exc:
            return None, repr(obj), f"arguments are not JSON-serialisable: {exc}"
    if isinstance(arguments, (bytes, bytearray)):
        arguments = arguments.decode("utf-8", errors="replace")
    if not isinstance(arguments, str):
        return (
            None,
            repr(arguments),
            f"arguments are a {type(arguments).__name__}, not a JSON object",
        )
    try:
        value = json.loads(arguments)
    except json.JSONDecodeError as exc:
        return None, arguments, f"arguments are not valid JSON: {exc}"
    if not isinstance(value, dict):
        kind = "null" if value is None else type(value).__name__
        return None, arguments, f"arguments are a JSON {kind}, not an object"
    return value, arguments, ""


# --- Phoenix links ----------------------------------------------------------------------------

_project_ids: dict[str, str | None] = {}
# When each project's last lookup failed (monotonic seconds), so a Phoenix that is down or
# has not created the project yet is asked again only every LOOKUP_RETRY_S, not per render.
_lookup_failed_at: dict[str, float] = {}
LOOKUP_RETRY_S = 30.0


def phoenix_trace_url(settings: Settings, trace_id: str | None) -> str | None:
    """A link into the Phoenix UI for a trace, or None when tracing is not sent to Phoenix.

    Phoenix addresses traces by its own project id, looked up by project name through its
    REST API and kept once found; while the lookup fails the link opens the projects list.
    """
    if settings.tracing != "phoenix" or not trace_id:
        return None
    base = settings.phoenix_url.rstrip("/")
    name = settings.trace_project
    # Only a found id is cached: Phoenix creates the project when its first spans arrive, so
    # a lookup made before the first batch is exported (or while Phoenix is down) is retried,
    # after a pause.
    project_id = _project_ids.get(name)
    if project_id is None and (
        time.monotonic() - _lookup_failed_at.get(name, float("-inf")) >= LOOKUP_RETRY_S
    ):
        project_id = _lookup_project_id(base, name)
        if project_id is None:
            _lookup_failed_at[name] = time.monotonic()
        else:
            _project_ids[name] = project_id
    if project_id is None:
        return f"{base}/projects"
    return f"{base}/projects/{project_id}/traces/{trace_id}"


def _lookup_project_id(base: str, name: str) -> str | None:
    import httpx

    try:
        res = httpx.get(f"{base}/v1/projects", timeout=1)
        res.raise_for_status()
        for project in res.json().get("data", []):
            if project.get("name") == name:
                return project.get("id")
    except (httpx.HTTPError, ValueError):
        return None
    return None


def forget_project_ids() -> None:
    _project_ids.clear()
    _lookup_failed_at.clear()
