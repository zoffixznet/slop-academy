# Reading the source: OpenTelemetry and the OpenInference instrumentors

Read against `opentelemetry-api==1.45.2`, `opentelemetry-sdk==1.45.2`,
`opentelemetry-exporter-otlp-proto-http==1.45.2`, `opentelemetry-instrumentation==0.66b2`,
`openinference-instrumentation==0.1.79`, `openinference-semantic-conventions==0.1.46`,
`openinference-instrumentation-langchain==0.1.87`,
`openinference-instrumentation-google-adk==1.1.6`,
`openinference-instrumentation-litellm==0.1.58` and
`openinference-instrumentation-pydantic-ai==0.1.30`. Paths are relative to site-packages
(`uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`).

OpenTelemetry is two packages that are easy to blur: the API (`opentelemetry/trace`,
`opentelemetry/context`), which libraries call and which does nothing until something is
installed behind it, and the SDK (`opentelemetry/sdk`), which records, samples, processes and
exports. OpenInference is a set of attribute conventions (`openinference.span.kind`,
`input.value`, `llm.token_count.prompt`, ...) plus one instrumentor per framework, and each
instrumentor is a monkey patch with a different strategy. Reading them side by side is the
fastest way to understand why a trace looks the way it does.

## The model to hold while reading

The current span is one key in an immutable `Context` held in a `contextvars.ContextVar`.
`Tracer.start_span` reads the parent from a context (the current one unless you pass one),
asks the sampler, builds a `Span`, and calls every processor's `on_start`. `Span.end` stamps
the end time and calls every processor's `on_end` in registration order, all on the thread
that ended the span, with one `ReadableSpan` that shares the span's attribute mapping. A
`SimpleSpanProcessor` exports right there; a `BatchSpanProcessor` puts the span on a bounded
deque that a worker thread drains to the exporter every few seconds. The exporter serialises
to OTLP protobuf and POSTs it, retrying with backoff inside its timeout.

Instrumentors subclass `BaseInstrumentor` (a per-class singleton) and patch the framework in
`_instrument`. LangChain's adds a callback handler to every callback manager; ADK's wraps the
runner and agent generators and swaps ADK's own tracer objects; LiteLLM's replaces module
functions; PydanticAI needs no patch at all because it emits OpenTelemetry spans itself, and
the OpenInference package for it is a span processor that rewrites attributes at `on_end`.
Exporters set a "suppress instrumentation" context key while they export, and every
instrumentor checks it, so exporting a span never creates spans.

This repository never calls `trace.set_tracer_provider`. It builds its own `TracerProvider`
and passes it to every instrumentor and to `pydantic_ai`, so the global provider stays a no-op
proxy and nothing else in the process is traced by accident.

## Reading order

1. `opentelemetry/context/__init__.py`, `opentelemetry/context/contextvars_context.py`,
   `opentelemetry/context/context.py`.
   `Context` is a read-only dict; `set_value` returns a new one; `attach` makes a context
   current and returns a token; `detach(token)` restores the previous one and logs "Failed to
   detach context" when the token belongs to another `contextvars` context. That last case is
   what happens when a span is attached in one asyncio task (or generator frame) and detached
   in another, and it is why the LangChain tracer refuses to attach at all (item 10).
2. `opentelemetry/trace/__init__.py`, then `opentelemetry/trace/propagation/__init__.py` and
   `opentelemetry/trace/span.py`.
   The API surface: `get_tracer` and `ProxyTracerProvider` (a tracer obtained before a provider
   is set forwards to it later), `set_tracer_provider` (set once; a second call only logs),
   `use_span` (attach, and on an `Exception` record it and set status ERROR before
   re-raising; `BaseException` such as `GeneratorExit` is deliberately left alone),
   `get_current_span` and `set_span_in_context` (the span is stored under one context key),
   and `SpanContext`, `TraceFlags`, `NonRecordingSpan` and `INVALID_SPAN` in `span.py`.
3. `opentelemetry/sdk/trace/__init__.py`.
   `TracerProvider.__init__` (sampler from `OTEL_TRACES_SAMPLER`, `OTEL_SDK_DISABLED`, an
   `atexit` shutdown hook, `SynchronousMultiSpanProcessor` by default), `get_tracer`,
   `add_span_processor`; `Tracer.start_span` (parent from context, a new trace id for a root,
   sampler decision, `_Span` or `NonRecordingSpan`) and `start_as_current_span` (start plus
   `use_span`); `Span.start`, `Span.end` and `_readable_span` (note that it passes
   `self._attributes` itself, not a copy); `Span.__exit__`; `SpanLimits` (128 attributes per
   span by default, oldest dropped first). `SynchronousMultiSpanProcessor.on_end` is a plain
   loop: one slow or blocking processor delays the thread that ended the span.
4. `opentelemetry/sdk/trace/sampling.py`.
   `ParentBased` around `ALWAYS_ON` is the default (`parentbased_always_on`). Sampling is
   decided once, at the root, from the trace id; children follow the parent's sampled flag.
   An unsampled span is a `NonRecordingSpan`, so attributes set on it vanish silently.
5. `opentelemetry/sdk/trace/export/__init__.py` and `opentelemetry/sdk/_shared_internal/__init__.py`.
   `SpanExporter`, `SimpleSpanProcessor.on_end` (exports synchronously, with the suppression
   key attached), and `BatchSpanProcessor`, whose defaults (`_DEFAULT_SCHEDULE_DELAY_MILLIS`
   5000, `_DEFAULT_MAX_EXPORT_BATCH_SIZE` 512, `_DEFAULT_MAX_QUEUE_SIZE` 2048) come from
   `OTEL_BSP_*` variables. The work is in `BatchProcessor`: `emit` appends to a
   `collections.deque` with a maximum length, so when it is full the *oldest* span falls off
   the far end; `worker` wakes on the schedule or when a batch fills; `_export` pops batches
   under a lock; `shutdown` joins the worker, which exports everything left; `force_flush`
   exports everything synchronously and ignores its `timeout_millis` (there is a TODO saying
   so). `os.register_at_fork` re-creates the worker thread in a forked child.
6. `opentelemetry/sdk/trace/export/in_memory_span_exporter.py`.
   A few dozen lines, and the tool the repository's tracing tests use: `get_finished_spans`
   after a run, with a `SimpleSpanProcessor` so the spans are there the moment they end.
7. `opentelemetry/exporter/otlp/proto/http/trace_exporter/__init__.py`, then
   `opentelemetry/exporter/otlp/proto/http/_common/__init__.py` and
   `opentelemetry/exporter/otlp/common/http.py`.
   `OTLPSpanExporter.__init__` only resolves settings and hands the sending to a shared
   client. Endpoint resolution is `_resolve_endpoint` in the second file (an explicit
   `endpoint` is used as given; `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` is used as given; the
   generic `OTEL_EXPORTER_OTLP_ENDPOINT` gets `/v1/traces` appended); headers, compression
   and the timeout come from the environment too, and `_build_transport` wraps a
   `requests.Session`. The retry policy lives in the third file, `_OTLPHTTPClient.export`:
   up to `_MAX_RETRIES` attempts with exponential backoff and jitter, but never beyond
   `timeout` seconds from the start of the call. A connection error is retryable, and so are
   the statuses `_is_retryable` accepts (429, 502, 503 and 504, with a `Retry-After` header
   honoured in place of the backoff); any other failure ends the export at once. `_submit`
   retries a dropped keep-alive connection once on its own.
8. `opentelemetry/sdk/resources/__init__.py`, `Resource.create`.
   Detectors, then `OTEL_RESOURCE_ATTRIBUTES` and `OTEL_SERVICE_NAME`, merged with the
   attributes you pass. The resource is per provider, not per span, which is why the Phoenix
   project name is set here and not on spans.
9. `opentelemetry/instrumentation/instrumentor.py`, `BaseInstrumentor`.
   `__new__` returns one instance per class, so `LangChainInstrumentor()` anywhere is the
   same object. `instrument` returns early when already instrumented, and on a dependency
   version conflict it logs an error and returns without instrumenting: the only symptom is
   missing spans. `uninstrument` calls `_uninstrument` and clears the flag.
10. `openinference/instrumentation/_tracers.py` (`OITracer.start_span`),
    `openinference/instrumentation/_spans.py` (`OpenInferenceSpan`),
    `openinference/instrumentation/config.py` (`TraceConfig`, `suppress_tracing`) and
    `openinference/instrumentation/context_attributes.py` (`using_session`,
    `using_metadata`, `get_attributes_from_context`).
    The shared layer every OpenInference instrumentor uses: context attributes such as a
    session id are copied onto every span started inside `using_session`, and every attribute
    passes through `TraceConfig.mask`, which reads `OPENINFERENCE_HIDE_INPUTS`,
    `OPENINFERENCE_HIDE_OUTPUTS` and friends from the environment. The attribute names
    themselves are constants in `openinference/semconv/trace/__init__.py` (`SpanAttributes`,
    `OpenInferenceSpanKindValues`).
11. `openinference/instrumentation/langchain/__init__.py`, then
    `openinference/instrumentation/langchain/_tracer.py`.
    `_instrument` wraps `BaseCallbackManager.__init__` so every callback manager LangChain
    creates gets the one `OpenInferenceTracer` as an inheritable handler. The tracer is a
    LangChain `BaseTracer`: `_start_trace` finds the parent span by `run.parent_run_id` in
    `_spans_by_run` (falling back to the current OpenTelemetry context), starts a span with
    the run's own start time, and, as the long comment explains, never attaches it as the
    current span. `_end_trace` fills the span from the finished run in `_update_span` (span
    kind from the run type, messages, token counts from `usage_metadata`) and ends it with the
    run's end time. `on_interrupt` and `on_resume` mark LangGraph pauses.
12. `openinference/instrumentation/google_adk/__init__.py`, then
    `openinference/instrumentation/google_adk/_wrappers.py`.
    `Runner.run_async` and `BaseAgent.run_async` are wrapped with `_RunnerRunAsync` and
    `_BaseAgentRunAsync`, which return proxy async generators that hold a current span across
    every `yield` and take the output from the final-response event, and
    `NodeRunner._execute_node` with `_NodeRunnerExecuteNode`, which writes a workflow node's
    input and output onto the `invoke_node` span ADK opened for it. ADK's own
    `trace_call_llm` and `trace_tool_call` are replaced (`_TraceCallLlm` writes LLM attributes
    onto the `call_llm` span, once per streamed chunk, with the bookkeeping its docstring
    explains; from ADK 2.13 the instrumentor also replaces `_start_call_llm_span`, so that
    span is always opened), and `_disable_existing_tracers` swaps ADK's own tracers: the
    runner module's `tracer` becomes a `_PassthroughTracer`, and the shared
    `google.adk.telemetry.tracing.tracer`, the merged-tool-span module binding and the
    workflow-span module's binding become a `_SelectiveExecuteToolTracer`, which emits
    OpenInference spans for `execute_tool *`, `compact_events *`, `invoke_workflow *` and
    `invoke_node *` and passes everything else through, so the agent and LLM work is not
    reported twice. `_patch_record_invocation` drops the `invoke_workflow` span ADK opens
    for a root that is a plain agent; a `Workflow` root, as in this repository, keeps it.
13. `openinference/instrumentation/litellm/__init__.py`, `LiteLLMInstrumentor._instrument` and
    `_acompletion_wrapper`.
    `setattr(litellm, "acompletion", wrapper)`: the module attribute is replaced, so code that
    copied the function earlier keeps the original. Read `_ensure_litellm_imported` in
    `google/adk/models/lite_llm.py` next to it: ADK copies `litellm.acompletion` into its own
    module globals on first use. A non-streaming call is a current span around the call; a
    streaming one starts a span that is not current and ends it when the stream is drained.
14. `openinference/instrumentation/pydantic_ai/span_processor.py`, then `get_attributes` in
    `openinference/instrumentation/pydantic_ai/semantic_conventions.py`, and
    `InstrumentationSettings` in `pydantic_ai/models/instrumented.py`.
    PydanticAI emits `gen_ai.*` spans itself once `Agent.instrument_all` is on.
    `OpenInferenceSpanProcessor.on_end` computes OpenInference attributes from them and
    assigns `span._attributes` on the `ReadableSpan` in place. That only reaches the exporter
    if this processor runs before the exporting one, which is the point of registration order.

## How to read it

Run `uv run pytest tests/test_tracing.py -x -q` with a breakpoint in
`SynchronousMultiSpanProcessor.on_end` and step through one span's end: the repository's
rewriting processors, then the in-memory exporter. Then call
`configure_tracing(settings, exporter=InMemorySpanExporter())` yourself, answer one question
with the chain engine and the adk engine against a running model, and print, for every finished
span, its name, `instrumentation_scope.name`, span id and parent span id. Draw the tree by hand
and label which package created each node.

## Where this repo meets it

- `src/slop_academy/tracing.py`: `configure_tracing` (resource, provider, processor order,
  the in-memory path for tests, silencing the exporter's loggers), `_instrument_frameworks`
  (one call per instrumentor, `instrument_all` for PydanticAI, the cost-map environment
  variable set before LiteLLM is imported), `_nested_token_count_stripper`, `span()` (which
  gives every app span an `openinference.span.kind` from `_span_kind()`), `set_error()` (an
  error status for a failure the code handled itself, so no exception ever reached the span),
  `current_trace_id()` and `shutdown_tracing()`.
- `tests/test_tracing.py`: every engine emits app and framework spans, PydanticAI spans are
  converted before export, LiteLLM spans lose their duplicate token counts, and raw PII in a
  question never reaches a span, all asserted against an in-memory exporter.
- `scripts/capture_trace.py`: how the engine walkthroughs captured their traces.
- [Tracing page](../tracing.md) and [Lab 8](../../labs/08-opentelemetry-tracing.md).

## Questions to answer after reading

1. `configure_tracing` registers `OpenInferenceSpanProcessor` and the token-count stripper
   before the exporting processor. Swap the order. With `SimpleSpanProcessor`, what does the
   exporter receive? With `BatchSpanProcessor`, why might the rewritten attributes still
   arrive most of the time, and why is that worse than a deterministic failure?
2. In a chain-engine trace, which span is the parent of the app's own `retrieval` span: the
   LangChain run that called the retriever, or `engine.answer`? Explain it from item 11, and
   say what LangChain does with `contextvars` when `RunnablePassthrough.assign` runs its
   branch in a worker thread.
3. Turn tracing on in a process that has already answered one question with the adk engine.
   Which spans are missing from the next adk trace, and why? What happens to LiteLLM spans
   after `shutdown_tracing()` if the adk engine runs again?
4. The collector is down at the end of an eval run. How long can `tracing.flush()` block,
   given the exporter's 5 second timeout, the batch size, and what `force_flush` does with its
   timeout argument? Which spans are lost if a run produces more than 2048 spans faster than
   the worker can export them?
5. You want prompts and answers out of exported traces but token counts and latencies kept.
   Which `TraceConfig` settings do that for the spans written through `OITracer`, which spans
   in this repository's traces are not written through it, and what controls their content
   instead?
