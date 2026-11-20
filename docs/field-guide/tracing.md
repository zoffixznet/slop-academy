# Tracing with OpenTelemetry

## The concept

A trace is the record of one request as a tree of spans. A span is a named, timed unit of
work (a model call, a retriever search, a guard check) with a start and end time, a parent,
a status and a set of key/value attributes. Every span in one request shares a trace id, and
each child carries its parent's span id, which is what turns a flat stream of events into a
tree a viewer can draw as a waterfall. OpenTelemetry is the vendor-neutral API and SDK for
producing spans, OTLP is its wire protocol, and a backend (Arize Phoenix here) stores and
renders them. OpenInference is a set of attribute conventions on top of OpenTelemetry for LLM
applications (which span is an LLM call, a tool call or an agent run; what the prompt, the
output and the token counts were), and the OpenInference instrumentors are the libraries that
emit those spans for a given framework.

Structured logs record that something happened and with which values. They do not record
how long it took relative to everything else, or which outer operation it belonged to. This
codebase already had `log_event()` lines for every LLM call, retrieval and guard verdict,
and `RunState.trace` as a flat list of step names. Neither can answer "of the 14 seconds
this answer took, how much went to the second retrieval and how much to the retry after
it", or show that a framework made three model calls where the engine counted one. Spans
answer those questions because duration and nesting are part of the data, and because the
framework's own instrumentation and the app's spans land in the same tree.

## Where this repo uses it

### Turning it on

Four settings in `src/slop_academy/config.py`, all read from the environment or `.env`:

- `tracing` (`SLOP_TRACING`): `off` (the default), `phoenix` or `otlp`.
- `phoenix_url` (`SLOP_PHOENIX_URL`, default `http://localhost:6006`) and `otel_endpoint`
  (`SLOP_OTEL_ENDPOINT`, empty by default). `tracing.otlp_endpoint()` uses the explicit
  endpoint when set and otherwise `phoenix_url` plus `/v1/traces`, so the two modes differ
  only in the default target and in whether the web app can link into the Phoenix UI.
- `trace_project` (`SLOP_TRACE_PROJECT`, default `slop-academy`), exported as the
  `openinference.project.name` resource attribute that Phoenix files traces under.

`make phoenix-up` runs `arizephoenix/phoenix:version-20.23.0@sha256:c542e7de1dc1fdd0f938de337d44ebefa7266e91391eed6e7978523d7f6e1f2f` in docker as `slop-phoenix`,
published on `127.0.0.1` only: the UI and OTLP/HTTP on `http://localhost:6006`, OTLP gRPC on
4317. `PHOENIX_WORKING_DIR` is a bind mount of `<data dir>/phoenix`, so traces survive
`make phoenix-down`, which removes the container and leaves the directory. The CLI's root
callback (`src/slop_academy/cli.py:_root`) calls `configure_tracing(settings)` when `tracing`
is not `off` and registers `shutdown_tracing` with `atexit`; the web app does the same in its
lifespan (`src/slop_academy/web/app.py:create_app`). Both do it before any engine runs, for a
reason given under common mistakes. Nothing else in the code checks whether tracing is on.
The compose stack (`docs/deploying.md`) sets `SLOP_TRACING=phoenix` unless told otherwise,
with Phoenix as a service of its own.

### One provider, one exporter

`src/slop_academy/tracing.py:configure_tracing` builds one `TracerProvider` with a
`Resource` naming the service (`slop-academy`) and the project, adds an `OTLPSpanExporter`
(HTTP, 5 second timeout) behind a `BatchSpanProcessor`, and hands that provider to every
instrumentor explicitly (`instrument(tracer_provider=provider)`,
`InstrumentationSettings(tracer_provider=provider)`). It never sets the global OpenTelemetry
provider, which is why calling it again cleanly replaces the previous configuration:
`shutdown_tracing()` detaches the instrumentors, flushes, drops the provider, and the new one
takes over (`tests/test_tracing.py:test_phoenix_links_and_reconfiguration`). Tests pass an
`InMemorySpanExporter`, which goes behind a `SimpleSpanProcessor` so spans are visible
synchronously; `mode()` then reports `memory`. The OTLP exporter's own loggers are raised to
`CRITICAL`: when Phoenix is not running the exporter drops the batch and the app carries on,
without a stack trace per batch for a user who stopped the container.

When tracing is off there is no provider, no exporter import and no instrumentor. `span()`
yields a `_NoSpan` that accepts attributes and does nothing, and `current_trace_id()` returns
`None`. The unit tests build a `Runtime` with fakes and no network and run with tracing off,
except the ones in `tests/test_tracing.py` that opt in with the in-memory exporter.

### Instrumentors per framework

`src/slop_academy/tracing.py:_instrument_frameworks` attaches exactly one instrumentation
per framework:

| Framework (engines) | Instrumentation | Spans it emits |
|---|---|---|
| LangChain and LangGraph (`chain`, `langgraph`, `lc-agent`, the screener graph) | `LangChainInstrumentor` | `RunnableSequence`, `ChatPromptTemplate`, the chat model class, the output parser, `LangGraph` with one span per node named after the node (`retrieve`, `grade_documents`, `rewrite_query`, `generate`, `validate`, ...), and `create_agent`'s middleware hooks |
| PydanticAI (`pydantic-ai`, and the eval judge) | `Agent.instrument_all(InstrumentationSettings(...))` plus `OpenInferenceSpanProcessor` | PydanticAI's own spans, already named `invoke_agent <agent>`, `chat <model>` and `execute_tool search_docs` (GenAI semantic conventions, instrumentation version 5); the processor only adds the OpenInference attributes (`openinference.span.kind`, `input.value`, `llm.token_count.*`) that Phoenix reads |
| Google ADK (`adk`) | `GoogleADKInstrumentor` | `invocation [slop_academy]` (the `APP_NAME` in `engines/adk/engine.py`), ADK's own `invoke_workflow slop_study_workflow` and one `invoke_node <name>` per function node (with the node's input and output), `agent_run [slop_study_agent]`, `call_llm`, `execute_tool` |
| LiteLLM (the provider call underneath ADK) | `LiteLLMInstrumentor` | `acompletion`, with the model tag and the request parameters (its token counts are removed, see below) |

LangGraph runs through LangChain's callback system, so one instrumentor covers three engines
and the screener. The ADK engine's model is a `LiteLlm` (`llm.py`, `adk_model`, model
`ollama_chat/<tag>` for Ollama), so the LiteLLM span sits inside ADK's `call_llm` and appears
nowhere else: the other engines reach Ollama through LangChain's and PydanticAI's own
clients. ADK's `call_llm` and LiteLLM's `acompletion` are two levels of the same call, not
a duplicate: the outer one is what the agent asked for, the inner one is what went over the
wire. Both are LLM spans, though, and both instrumentors write the call's `llm.token_count.*`
attributes. Phoenix sums token counts over every LLM span in a trace, so the adk engine's
totals would come out doubled; a small span processor
(`src/slop_academy/tracing.py:_nested_token_count_stripper`) removes them from `acompletion`
and leaves them on `call_llm`. It and `OpenInferenceSpanProcessor` are registered before the
export processor, because the SDK calls processors in registration order and both edit the
span in place. Each instrumentor is uninstrumented first when it reports being already
attached, so a reconfigure never stacks wrappers.

### The app's own spans

The frameworks see model calls and tools. They do not see the retriever, the guardrails, or
the boundary of one answer, so the app opens its own spans with the `span()` helper in
`tracing.py`:

| Span | Opened in | Attributes at start | Attributes set at the end |
|---|---|---|---|
| `engine.answer` | `src/slop_academy/engines/base.py:_traced` | `engine`, `model` (the chat model setting), `case_id` (the eval case, absent outside an eval), `question_chars` | `status`, `llm_calls`, `tool_calls`, `retries`, `latency_s`, `citations` (count), `cache_hit`, `answered_by` (the model that produced the answer, from `EngineResult.model`), `flagged` (every non-pass verdict as `stage/check:status`), `steps` (`RunState.trace` in order) |
| `retrieval` | `src/slop_academy/store/retriever.py:Retriever.search` | `query_chars`, `k`, `source`, `queries` (1 unless a query transform fans out) | `expanded` (hits added by an expander), `hits`, `chunk_ids`, `top_dense` |
| `guard.input` | `src/slop_academy/guardrails/policy.py:Guardrails.check_input` | `chars` | `blocked`, `verdicts` (`check:status` per check) |
| `guard.context` | `src/slop_academy/guardrails/policy.py:Guardrails.check_context` | `chunks` | `kept`, `dropped`, `verdicts` |
| `guard.output` | `src/slop_academy/guardrails/policy.py:Guardrails.check_output` | `citations`, `refused` | `blocked`, `verdicts` |
| `screener.step` | `src/slop_academy/screener/session.py:ScreenerSession.pending` and `ScreenerSession.answer`, around each `graph.invoke` | `session_id`, `step` (`start`, `continue` or `answer`), `chars` for an answer | |

`engine.answer` is installed by `Engine.__init_subclass__`: any subclass that defines
`answer` gets it wrapped once, so no engine imports `tracing` for the span and a subclass
that inherits `answer` without redefining it is not wrapped twice. The wrapper sits outside
the answer-cache wrapper (`_cached`), so a cache hit still opens an `engine.answer` span, with
`cache_hit=true`, no children and its own trace id. The wrapper reads the result after the
engine returns, so the end attributes come straight from `EngineResult`: `usage`, `verdicts`,
`trace`, `model`. The retrieval span records chunk ids and the best dense score, never chunk
text, which keeps a trace readable and keeps the backend's storage proportional to the number
of searches rather than the size of the corpus. The embedding call to Ollama and both Qdrant
searches run inside `retrieval` with no child span of their own (as do the extra searches of a
multi-query transform and an expander's lookups), so its duration is the whole cost of one
search; likewise the optional Llama Guard classifier call runs inside `guard.input`.
Attribute values pass through `_clean()`: `None` is dropped, primitives and lists of one
primitive type pass, anything else is stringified, because OpenTelemetry attributes must be
primitives or homogeneous lists. A list that mixes types (`True` and `1` count as two) is sent
as a list of strings, since the SDK would otherwise drop the whole attribute with a warning.

Every app span carries an `openinference.span.kind` (`_span_kind()`: `RETRIEVER` for
`retrieval`, `GUARDRAIL` for the `guard.*` spans, `LLM` and `TOOL` for `llm.*` and `tool.*`
spans, which code that calls a model or runs a tool without a framework opens itself, and
`CHAIN` for the rest), so Phoenix files them with the framework spans instead of as unknown. An exception leaving a span is recorded on it
and sets its status to error; an engine that handles its own failure and returns
`status: error` gets the same mark from `_traced` through
`src/slop_academy/tracing.py:set_error`, so failed answers can be filtered by span status in
Phoenix without reading attributes.

### Trace ids on results and eval rows

`EngineResult.trace_id` (`schemas.py`) is set by the wrapper from `current_trace_id()` while
the span is open. `src/slop_academy/evals/runner.py` wraps each case's `engine.answer` in
`tracing.set_case_id(case.id)`, a `contextvars.ContextVar`, which is how the span gets its
`case_id` without threading an argument through five engines (it also survives the
`PoisonedRetriever` path, which builds a second engine instance). `_summary_row` writes
`trace_id` on every case row of `report.json`, and `run_eval` calls `tracing.flush()` at the
end so the last batch reaches the collector before the report is written. The eval page in
the web app (`web/templates/eval_run.html`) shows the id per case; the answer page's Usage
panel (`_answer.html`) shows its first 16 hex characters and an "Open in Phoenix" link.

That link comes from `src/slop_academy/tracing.py:phoenix_trace_url`. Phoenix addresses a
trace by its own project id, not the project name, so the function looks the id up with
`GET /v1/projects` (1 second timeout) and falls back to the projects list when the lookup
fails. A found id is cached in `_project_ids` (cleared by `forget_project_ids()`); a failed
lookup is not, because Phoenix only creates the project when the first batch of spans
arrives, but it is remembered for `LOOKUP_RETRY_S` (30 s) so a Phoenix that is down costs
one blocking request per half minute, not one per rendered link. It returns `None` unless
`tracing` is `phoenix`: an OTLP collector has no URL scheme the app could guess.

### What a trace looks like

The ADK engine on Ollama:

```
engine.answer                      engine=adk status=answered llm_calls=... flagged=[]
  invocation [slop_academy]
    invoke_workflow slop_study_workflow
      invoke_node guard_input
        guard.input                blocked=false verdicts=[length:pass, ..., topic_scope:pass]
      invoke_node retrieve
        retrieval                  k=5 hits=5 chunk_ids=[...] top_dense=0.71
        guard.context              chunks=5 kept=5 dropped=0
      agent_run [slop_study_agent]
        call_llm
          acompletion              model=ollama_chat/slop-qwen3-4b-instruct, request parameters
      invoke_node validate
        guard.output               citations=2 blocked=false verdicts=[prompt_leak:pass, citations:pass, grounding:pass, pii:pass]
      invoke_node finalize
```

If the agent decides to search again, an `execute_tool` span appears under `agent_run`, beside
the `call_llm` that asked for it, with its own `retrieval` and `guard.context` inside. The `pydantic-ai` engine shows `guard.input`
before `invoke_agent` (the input guard runs before `agent.run_sync`), then `chat <model>`,
`execute_tool search_docs` wrapping a `retrieval` and a `guard.context`, further `chat`
spans for the answer and any validator retry, and `guard.output` last. The LangChain-based
engines show a `RunnableSequence` (or a `LangGraph` root with node spans) whose children are
the prompt template, the chat model and the parser, with the app's spans nested under
whichever runnable or node called them. A blocked question is the shortest trace: an
`engine.answer` with `status=blocked`, one `guard.input` with `blocked=true`, and no
retrieval or LLM span at all (`tests/test_tracing.py:test_blocked_input_is_visible_on_the_spans`).
`scripts/capture_trace.py` prints exactly this tree for any question or screener turn
without a collector, with durations and the attributes worth reading, and `--json <file>`
writes every span with every attribute; the [walkthroughs](walkthroughs/README.md) were written from
such captures.

## How to read a trace

**Where the time goes.** The duration of `engine.answer` is the whole answer; its children
partition it. With a local model the LLM spans dominate, and a 4B model generating a
structured answer is seconds per call. A `retrieval` span is usually tens to a few hundred
milliseconds, nearly all of it the embedding request; the guard spans are sub-millisecond
regex and string work unless `guard_classifier` is on, in which case `guard.input` contains
a second model load. Gaps between children are the engine's own Python: formatting the
context, parsing the output, building messages. Sort the trace list in Phoenix by latency
and open the slowest; if the slow ones share a long tail of `chat` spans the model is the
cost, if they share repeated `retrieval` spans the loop is.

**Repeats.** A corrective-RAG rewrite in `langgraph` is a second `retrieve` node span with
its own `retrieval` child, after a `rewrite_query` span; compare their `chunk_ids` to see
whether the rewrite found anything new. A citation retry in `chain` is another chat model
span under the same `RunnableSequence` with a longer prompt (the feedback message is appended
to a prompt that still carries the full `<documents>` block). An agentic engine that searches
twice has two `execute_tool` spans. The `steps` attribute on `engine.answer` lists
`RunState.trace`, so you can match the engine's idea of what happened (`retrieve`,
`generate`, `generate_retry`, `fallback_search`) against what the frameworks recorded; the
web inspector highlights repeated steps, and the trace shows what each repeat cost.

**Tokens.** The OpenInference LLM spans (`chat <model>`, `call_llm`, the LangChain chat model
span) carry `llm.token_count.prompt`, `llm.token_count.completion` and
`llm.token_count.total`, which Phoenix sums per trace and shows next to latency. Prompt
tokens stepping up across consecutive LLM spans in one trace mean context is being re-sent:
retry feedback, a merged chunk pool, a grading prompt that grows with every rewrite.
`EngineResult.usage` carries the engine's own count of the same thing (`input_tokens`,
`output_tokens`, also on each eval row, with `peak_input_tokens` for the largest single
prompt); when the two disagree, the trace is usually right and the engine missed a call. The
LLM span also carries the prompt and the output themselves, so the question "did the model
actually see the right chunk" is answered by reading the span, not by guessing.

## Debugging a bad answer

Start at `engine.answer`:

1. `status` and `flagged`. `flagged` empty and `status=answered` but the answer is wrong
   points at retrieval or generation, not the guards. `output/citations:warn` means a quote
   the output guard could not find in the cited chunk and blanked. `output/citations:block`
   is an unknown chunk id, `output/grounding:block` is retrieval that scored under
   `min_dense_score`; both became a refusal. `input/topic_scope:block` on a legitimate
   question is the topic guard's false positive, the eval's `not_blocked` failure.
2. `retrieval.chunk_ids` against the citations. The ids the answer cites are on the eval row
   (`citations`, next to `retrieved` in `source:locator` form); a cited id that appears in no
   `retrieval` span of the trace was invented by the model, which the output guard already
   turned into a refusal. The expected source missing from every `chunk_ids` list is a
   retrieval miss, reproducible with `slop search "<the question>"`. A `top_dense` just
   above the floor says the hits were weak even if present.
3. `guard.context.dropped` above zero: a chunk was removed for looking like an injection and
   the model never saw it. The `verdicts` attribute says which check fired.
4. The LLM span's input. Was the right chunk in the prompt, or was it graded out
   (`langgraph` keeps only chunks its grader marked relevant) or never merged into the pool
   (an agentic engine that searched with a poor query)? Then the output: did the model cite
   the chunk it quoted from, or a neighbour?
5. From an eval run, go the other way: `jq '.cases[] | {id, status, flagged, trace_id}'
   report.json`, pick the failing case and paste the trace id into Phoenix's search.

## Design trade-offs and alternatives

**App spans at the boundaries, instrumentors for the calls.** The alternative to the
OpenInference instrumentors is hand-written spans around every model call in every engine,
which would mean five framework-specific ways to get token counts and prompts out and a
permanent risk of counting a call twice. The alternative to the app's own spans is relying
on the frameworks alone, which would lose the retriever, the guardrails and the engine
boundary, exactly the parts that differ between engines. The split here is: instrumentors
for what the framework owns, `span()` for what the app owns, one `_traced` wrapper for the
boundary.

**Phoenix** (used here) is open source, one container, no account, and OpenInference-native,
so the spans these instrumentors produce render as LLM, tool and agent spans with prompts,
outputs and tokens without any mapping. **Langfuse** is self-hostable (a compose stack of
several services) or hosted, adds prompt management and scores on top of tracing, and takes
OTLP. **Logfire** is Pydantic's hosted service with the tightest PydanticAI integration and
SQL over spans; it is hosted only. **LangSmith** is LangChain's, with the deepest view of
LangChain and LangGraph runs, hosted (self-hosting is an enterprise offering), with its own
SDK and an OTLP endpoint. **OpenLLMetry** (Traceloop) is not a backend but a rival set of
instrumentors with its own attribute conventions; it would replace the OpenInference ones
and render with less detail in Phoenix, more in Traceloop's own product. Because all of them
accept OTLP, `SLOP_TRACING=otlp` with `SLOP_OTEL_ENDPOINT` pointed at any of them works
without a code change (the exporter is built with only an endpoint and a timeout; the
OpenTelemetry SDK's standard `OTEL_EXPORTER_OTLP_HEADERS` variable is the place for an
authentication header). What differs is how well each backend understands the OpenInference
attributes, and whether the web app can link to a trace, which it only does for Phoenix.

## In production

What changes when traces come from many users and go to a shared backend:

- **A collector in the middle.** The app exports straight to Phoenix; a service exports to an
  OpenTelemetry Collector, which batches, retries, fans out to more than one backend and runs
  processors (attribute redaction, tail sampling) that no application should have to carry.
  `SLOP_TRACING=otlp` with `SLOP_OTEL_ENDPOINT` pointed at the collector is that change.
- **Sampling.** Every answer is traced here because one user produces a few traces a minute.
  At volume, head sampling (keep a fixed fraction, decided when the trace starts) bounds cost
  but drops the rare slow or failed request you wanted; tail sampling in the collector (keep
  every trace with an error span or a duration over a threshold, plus a fraction of the rest)
  keeps those at the price of buffering whole traces. Eval runs should stay unsampled: the
  case id on the span is only useful if the span exists.
- **Content capture is a decision, not a default.** The LLM spans carry prompts, retrieved
  chunks and outputs in full. With real users that is personal data in a third system with
  its own retention. The OpenInference instrumentors honour `OPENINFERENCE_HIDE_INPUTS`,
  `OPENINFERENCE_HIDE_OUTPUTS` and the finer `OPENINFERENCE_HIDE_INPUT_MESSAGES` family, which
  keep the span and the token counts and drop the text; the app's own spans already carry
  lengths and ids rather than text, the agentic engines hand the frameworks the redacted
  question, and a span processor redacts PII in what the framework spans recorded of the
  model's replies, so PII in a format `redact_pii` knows is redacted before any span is
  exported (formats it has no pattern for still reach the spans; see the residual risk in the
  [security model](../security-model.md))
  (`tests/test_tracing.py:test_raw_pii_in_the_question_never_reaches_a_span` and
  `test_raw_pii_in_the_thinking_never_reaches_a_span`).
- **Context propagation.** One process means one trace; with a gateway, the app and a model
  server as separate services, the W3C `traceparent` header has to travel on every hop or the
  model server's spans land in their own trace. The instrumented HTTP clients and FastAPI's
  OpenTelemetry middleware do this; the job queue would have to carry the context from the
  request thread to the worker thread, which `contextvars` does for `case_id` today and
  would do for the span context the same way.
- **Back-pressure and cost.** `BatchSpanProcessor` drops spans when its queue (2048 by
  default) is full rather than blocking the request, which is the right failure but a silent
  one; its drop counter is the metric to export. Storage is dominated by prompt text, so
  retention is set in days and trace volume, not span count, drives the bill.
- **Traces next to metrics and logs.** The trace id on every eval row and every answer is the
  join key: a log line carrying it, a latency histogram labelled by engine, and the trace
  itself answer "what happened to this request" from three directions. The structured log
  events the web app already streams as progress are the natural place to add the id.
- **Authentication on both ends.** Phoenix's `PHOENIX_ENABLE_AUTH` and `PHOENIX_SECRET`, and
  the exporter's `OTEL_EXPORTER_OTLP_HEADERS`, are the minimum before the collector listens on
  anything but loopback.

## Common mistakes

Each of these was made here and fixed; the tests named are the ones that now pin the fix.

- **Counting a nested LLM call twice.** ADK's `call_llm` and LiteLLM's `acompletion` are
  parent and child for the same request, and both instrumentors wrote the token counts, so
  Phoenix reported about twice the tokens for every `adk` trace. The fix is a span processor
  that strips the counts from the inner span, not from the outer, because the outer is what
  the agent asked for (`test_litellm_spans_do_not_repeat_the_token_counts`). The general
  form: whenever two instrumentors cover one call at different levels, decide which level
  owns each attribute.
- **Registering the exporter first.** `OpenInferenceSpanProcessor` rewrites PydanticAI span
  attributes in `on_end`, and the SDK calls processors in registration order on the same span
  object. With the export processor registered first, a serialising exporter could send the
  span unconverted. Instrumentation and rewriting processors go on the provider before the
  exporter (`test_pydantic_ai_spans_are_converted_before_they_are_exported`).
- **Instrumenting after the first call.** ADK binds `litellm.acompletion` when it first
  builds a model, so a `LiteLLMInstrumentor` attached later never sees an ADK call in that
  process. Both the CLI root callback and the web app's lifespan configure tracing before any
  engine runs, and the comment at each site says why.
- **Caching a failed lookup.** The first version of `phoenix_trace_url()` cached whatever
  the project lookup returned, including `None` when Phoenix had not yet received a span or
  was down, so a long-running `slop serve` linked every trace to the projects list until it
  restarted. Only a found id is cached now; a failed lookup is remembered for
  `LOOKUP_RETRY_S` (30 s) so that a Phoenix that is down does not cost every answer render a
  blocking request (`test_a_failed_project_lookup_is_retried_after_a_pause`).
- **Letting raw personal data into span attributes.** The question with an email address or
  an API key in it is exactly what the LangChain and ADK instrumentors record as the LLM
  span's input. The `lc-agent` and `adk` engines hand their frameworks the guard's redacted
  text rather than the original, and the app's own spans carry `question_chars`, not the
  question (`test_raw_pii_in_the_question_never_reaches_a_span`). The model's side needs a
  second measure: the instrumentors record each reply, and any thinking that came with it,
  before the output guard has read it, and an agent loop records both again as input to the
  next call. `src/slop_academy/tracing.py:_framework_pii_redactor` is a span processor that
  runs the guard's `redact_pii()` over the name, every string attribute, event attribute and
  link attribute, and the status description of the framework spans before they are exported
  (`test_raw_pii_in_the_thinking_never_reaches_a_span`). An attribute holding JSON is read
  string by string and each string that changes is replaced in place, as is a number that
  spells a card number, so the rest of the attribute (other numbers such as `1.50`,
  duplicate keys, spacing) reaches the backend as the framework wrote it. On the app's own spans it leaves the
  attributes as the app set them, since guarding those is the app's job, and redacts the
  event and link attributes and the status description, where a raised exception's message
  lands (the engine also redacts the error it records on `engine.answer`). It does not
  withhold the system prompt: the prompt, canary included, is the input of every LLM span, so
  a backend that holds traces holds the prompt. A span attribute is a record in another
  system; treat it like a log line.
- **Opening a network connection at import time.** Importing LiteLLM's instrumentor imports
  LiteLLM, which fetches its model price table unless `LITELLM_LOCAL_MODEL_COST_MAP` is set.
  Tracing must never add a connection the app would not otherwise make; the environment
  variables are set before the import.
- **Setting the global tracer provider.** It can be set once per process, so tests could not
  swap exporters and a reconfigure would stack instrumentors. The provider here is passed
  explicitly to every instrumentor, and each is uninstrumented before being attached again.
- **A list attribute that mixes types.** The SDK drops a list attribute whose items are not
  all one type (`True` and `1` included) with a warning, so an attribute such as a list of
  verdict values could vanish from the span. `_clean()` now sends such a list as strings.
- **Letting the SDK shut providers down at exit.** Its own `atexit` hook keeps every provider a
  reconfiguration replaced and shuts each one down a second time when the process ends. The
  provider is built with `shutdown_on_exit=False`, and the app shuts it down itself
  (`shutdown_tracing`, from the CLI's `atexit` hook and the web app's lifespan).
- **Trusting the engine's counters over the trace.** `llm_calls` on the engine span is the
  engine's own bookkeeping; the LLM spans under it are what happened. When the two differ,
  the trace is the one to believe, and the engine has a missed `usage.add_tokens()` call.

## How to debug it

When the tracing itself is the problem, in the order the symptoms usually appear:

- **No traces arrive.** `slop --verbose` prints `event=tracing.on mode=phoenix
  endpoint=http://localhost:6006/v1/traces` at startup when tracing is configured; without
  that line `SLOP_TRACING` is not set where the process reads it. Both front ends read `.env`
  from the app's home (`src/slop_academy/config.py:slop_home`: `SLOP_HOME`, else the source
  checkout, else the XDG data dir), never from the current directory, and a server started
  by a process manager sees only the environment that manager passed it. Then `docker ps`
  for `slop-phoenix` and `curl http://localhost:6006/v1/projects`: a collector that is down
  is silent by design, so the exporter's dropped batches never show in the app's output.
- **The tree is wrong, or you want it without Phoenix.** `uv run python
  scripts/capture_trace.py chain "<question>"` runs the real engine with an in-memory
  exporter and prints the span tree; `--json <file>` writes every attribute, prompts included. The
  same mechanism is what `tests/test_tracing.py` uses:
  `configure_tracing(settings, exporter=InMemorySpanExporter())`, `mode()` returns `memory`,
  and `test_every_engine_emits_app_and_framework_spans` asserts the shape for each engine.
- **Token totals look doubled for `adk`.** Open the `acompletion` span under `call_llm`: it
  must carry no `llm.token_count.*` attributes
  (`tests/test_tracing.py:test_litellm_spans_do_not_repeat_the_token_counts`). If it does,
  the stripping processor was registered after the exporter, or not at all.
- **PydanticAI spans named `invoke_agent ...` carry no `openinference.span.kind`** (Phoenix
  lists them as unknown kinds, with no input or output): the `OpenInferenceSpanProcessor` ran
  after the export processor, so the exporter serialised the span before the attributes were
  added
  (`tests/test_tracing.py:test_pydantic_ai_spans_are_converted_before_they_are_exported`).
- **ADK traces have no `acompletion` span.** Tracing was configured after the first ADK call
  in the process; see common mistakes.
- **The tail of a CLI run is missing.** The batch processor exports on a background thread;
  the root callback's `atexit` hook and `run_eval`'s explicit `tracing.flush()` push the last
  spans out, and a process killed hard loses them. A script that drives engines directly must
  call `tracing.flush()` or `shutdown_tracing()` itself.
- **A case row has `trace_id: null`.** Tracing was off for that run (the span wrapper sets the
  id only when a provider exists). A cache hit has an id of its own, from the near-empty
  `engine.answer` span it still opens.
- **"Open in Phoenix" opens the projects list.** The project id lookup failed: Phoenix was
  down, or no span had reached it yet so the project did not exist. The lookup is retried on
  the next link rendered 30 s or more later
  (`tests/test_tracing.py:test_a_failed_project_lookup_is_retried_after_a_pause`). Inside the
  compose stack the app reaches Phoenix as `http://phoenix:6006`, so the link carries that
  host name; open the same path under `http://127.0.0.1:6006`.
- **The web app traces nothing.** `tests/test_web_jobs.py:test_tracing_starts_with_the_app`
  pins that the lifespan configures tracing before the first job; when running under a
  process manager, check the environment that process actually received.

## Gotchas actually hit in this codebase

- **The OpenTelemetry SDK is pinned at 1.45.2 and the ADK instrumentor at 1.1.6, both by ADK.**
  `google-adk==2.14.1` caps `opentelemetry-api` and `opentelemetry-sdk` at 1.45.2 (2.9.1
  capped them at 1.42.1), so the SDK and the OTLP exporter
  (`opentelemetry-exporter-otlp-proto-http`) are pinned together at 1.45.2 in
  `pyproject.toml`, and the resolver refuses a newer SDK until ADK lifts its cap.
  `openinference-instrumentation-google-adk` follows ADK's module layout: the 0.1.x line
  matched ADK 2.9, and the 1.x line (1.1.6 here) patches modules only the newer layout has
  (`google/adk/flows/llm_flows/core/_model_call.py`), so it moves in the same commit as ADK.
  A mismatch fails as soon as tracing is switched on, when `instrument()` imports the modules
  it patches, not halfway through a run.
- **Importing LiteLLM's instrumentor imports LiteLLM, which fetches a price table.**
  `_instrument_frameworks()` sets `LITELLM_LOCAL_MODEL_COST_MAP=True` and
  `LITELLM_MODE=PRODUCTION` before the import so LiteLLM uses its bundled cost map and never
  opens a connection the app itself would not. Tracing must not add network calls.
- **Phoenix stores every prompt and every answer.** The traces contain the retrieved chunks,
  the questions and the model's output in full. That is why `make phoenix-up` binds to
  `127.0.0.1` only. Exposing it beyond the local machine needs `PHOENIX_ENABLE_AUTH=true`
  and a `PHOENIX_SECRET` on the container at least, and the OTLP exporter configured with
  the matching credentials; the default setup sends none.
- **The last spans of a CLI run are flushed at exit.** `BatchSpanProcessor` buffers spans
  and exports them from a background thread, so `slop ask` returns before its spans have
  left the process. `_root` registers `shutdown_tracing` with `atexit`, which calls
  `force_flush(timeout_millis=5000)`; `run_eval` also flushes explicitly at the end of a
  run. A process killed hard loses the tail of its trace. Tests use a `SimpleSpanProcessor`
  so assertions see spans immediately.
- **A collector that is down is silent.** Nothing in the app may fail because Phoenix
  stopped, so the exporter's error logging is suppressed and the batch is dropped. If traces
  are missing, check with `slop --verbose` for the `event=tracing.on mode=phoenix
  endpoint=...` line and `docker ps` for `slop-phoenix`.
- **The Phoenix project id is cached per process.** A Phoenix restarted with an empty data
  directory assigns new ids; a long-running `slop serve` keeps linking to the old one until
  it restarts (or `forget_project_ids()` is called).
- **The judge is traced too.** `Agent.instrument_all` covers every PydanticAI agent in the
  process, including the eval judge, whose run happens after the case's `engine.answer` has
  closed. It shows up as its own `invoke_agent` trace, not as a child of the case.

## Questions you should be able to answer

- **What is the difference between logging and tracing, and when do you need tracing?**
  A log line records an event and its values; a span records an operation with its duration
  and its parent. Tracing is needed when the question is about time or structure: which
  part of a request was slow, what happened inside a framework call the app did not write,
  how many times a loop really ran.
- **How did you instrument five frameworks without double counting?** One OpenInference
  instrumentor per framework (LangChain's also covers LangGraph), PydanticAI's own
  instrumentation with a span processor that rewrites its attributes, and LiteLLM's for the
  provider call under ADK, all attached to one explicitly passed `TracerProvider`. The app
  adds spans only at boundaries the frameworks cannot see: the engine run, retrieval, the
  three guard stages, a screener step. Where two instrumentors cover one call at two levels,
  a processor decides which level keeps the token counts.
- **What goes on the engine span and why not the chunk text?** Engine, model, case id,
  status, call and retry counts, latency, citation count, the non-pass verdicts and the
  step list: everything needed to triage from the trace list without opening the trace.
  Retrieval records chunk ids and the best dense score; chunk text would multiply storage by
  the context size on every search and bury the attributes that matter.
- **How do you get from a failing eval case to its trace?** The runner sets the case id in
  a context variable around each engine call, the engine span records it, and the case row
  in `report.json` records the trace id; the web app links the trace id to Phoenix's trace
  page through its project id.
- **How do you tell slow retrieval from slow generation?** The `retrieval` spans and the
  LLM spans are siblings under `engine.answer`; their durations partition the answer's time.
  Repeated retrievals with overlapping `chunk_ids`, or prompt tokens that grow across
  consecutive LLM spans, are the two usual shapes of wasted time.
- **Why is tracing off by default, and what does it cost when on?** It is opt-in so tests
  and a plain install never import the SDK or open a connection; when on, spans are batched
  on a background thread and exported over HTTP, and the only synchronous cost is attribute
  bookkeeping on each span. If the collector is down the batch is dropped silently.
- **Why pin the OpenTelemetry SDK?** A dependency (google-adk) caps it, and the OpenInference
  instrumentor for that same dependency has to match its module layout. Both are pinned
  explicitly so an upgrade of one is a deliberate decision that moves the other.
- **What would you change before pointing this at a shared collector?** Authentication on
  the backend and on the exporter, and a decision about what the LLM spans may carry: with
  real user questions the prompt and output attributes are personal data, and the
  instrumentors would need their content capture turned off or redacted.
- **Why does the order of span processors matter?** The SDK calls each processor's `on_end`
  in registration order on the same span object, so a processor that rewrites attributes
  must run before the one that hands the span to the exporter; otherwise the backend receives
  the span as it was before the rewrite.
- **Why not set the global tracer provider?** It can only be set once per process, which
  makes reconfiguration (a test swapping in an in-memory exporter, a server switching
  backends) impossible without stacking instrumentors. Passing the provider explicitly to
  every instrumentor keeps tracing a value the app owns rather than process-wide state.
- **What does a blocked question look like in a trace, and a cache hit?** Blocked: one
  `engine.answer` with `status=blocked` over a single `guard.input` with `blocked=true`, and
  no retrieval or LLM span. Cached: an `engine.answer` with `cache_hit=true`, no children and
  near-zero duration, still with its own trace id so the row is linkable.
- **How would you keep personal data out of traces?** Redact before the framework sees the
  text (the engines pass the guard's redacted question), redact what the framework recorded
  of the model's replies before export (a span processor, `_framework_pii_redactor`), keep
  the app's own attributes to lengths, ids and verdicts, and turn the instrumentors' content capture off or on per
  deployment with the `OPENINFERENCE_HIDE_*` settings; then treat the backend as a store of
  personal data anyway, with authentication and retention.
- **How would you sample, and what would you lose?** Head sampling keeps a fraction decided
  at the trace's start and loses the rare failures you wanted; tail sampling in a collector
  keeps every trace with an error or a long duration plus a fraction of the rest, at the cost
  of buffering. Eval runs stay unsampled, because the case id is only useful on a span that
  exists.
