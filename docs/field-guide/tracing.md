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

`make phoenix-up` runs `arizephoenix/phoenix:version-20.23.0` in docker as `slop-phoenix`,
published on `127.0.0.1` only: the UI and OTLP/HTTP on `http://localhost:6006`, OTLP gRPC on
4317. `PHOENIX_WORKING_DIR` is a bind mount of `<data dir>/phoenix`, so traces survive
`make phoenix-down`, which removes the container and leaves the directory. The CLI's root
callback (`cli.py`, `_root`) calls `configure_tracing(settings)` when `tracing` is not `off`
and registers `shutdown_tracing` with `atexit`; the web app does the same in its lifespan
(`web/app.py`, `create_app`). Nothing else in the code checks whether tracing is on.

### One provider, one exporter

`configure_tracing()` in `src/slop_academy/tracing.py` builds one `TracerProvider` with a
`Resource` naming the service (`slop-academy`) and the project, adds an `OTLPSpanExporter`
(HTTP, 5 second timeout) behind a `BatchSpanProcessor`, and hands that provider to every
instrumentor explicitly (`instrument(tracer_provider=provider)`,
`InstrumentationSettings(tracer_provider=provider)`). It never sets the global OpenTelemetry
provider, which is why calling it again cleanly replaces the previous configuration:
`shutdown_tracing()` detaches the instrumentors, flushes, drops the provider, and the new one
takes over (`tests/test_tracing.py`, `test_phoenix_links_and_reconfiguration`). Tests pass an
`InMemorySpanExporter`, which goes behind a `SimpleSpanProcessor` so spans are visible
synchronously; `mode()` then reports `memory`. The OTLP exporter's own loggers are raised to
`CRITICAL`: when Phoenix is not running the exporter drops the batch and the app carries on,
without a stack trace per batch for a user who stopped the container.

When tracing is off there is no provider, no exporter import and no instrumentor. `span()`
yields a `_NoSpan` that accepts attributes and does nothing, and `current_trace_id()` returns
`None`. The unit tests build a `Runtime` with fakes and no network and run with tracing off,
except the ones in `tests/test_tracing.py` that opt in with the in-memory exporter.

### Instrumentors per framework

`_instrument_frameworks()` attaches exactly one instrumentation per framework:

| Framework (engines) | Instrumentation | Spans it emits |
|---|---|---|
| LangChain and LangGraph (`chain`, `langgraph`, `lc-agent`, the screener graph) | `LangChainInstrumentor` | `RunnableSequence`, `ChatPromptTemplate`, the chat model class, the output parser, `LangGraph` with one span per node named after the node (`retrieve`, `grade_documents`, `rewrite_query`, `generate`, `validate`, ...), and `create_agent`'s middleware hooks |
| PydanticAI (`pydantic-ai`, and the eval judge) | `Agent.instrument_all(InstrumentationSettings(...))` plus `OpenInferenceSpanProcessor` | PydanticAI's own spans (`agent run`, model request, tool execution), rewritten by the processor so Phoenix shows `invoke_agent`, `chat <model>` and `execute_tool search_docs` |
| Google ADK (`adk`) | `GoogleADKInstrumentor` | `invocation [slop_academy]` (the `APP_NAME` in `engines/adk/engine.py`), `agent_run [slop_study_agent]`, `call_llm`, `execute_tool` |
| LiteLLM (the provider call underneath ADK) | `LiteLLMInstrumentor` | `acompletion`, with the model tag and the request parameters (its token counts are removed, see below) |

LangGraph runs through LangChain's callback system, so one instrumentor covers three engines
and the screener. The ADK engine's model is a `LiteLlm` (`llm.py`, `adk_model`, model
`ollama_chat/<tag>` for Ollama), so the LiteLLM span sits inside ADK's `call_llm` and appears
nowhere else: the other engines reach Ollama through LangChain's and PydanticAI's own
clients. ADK's `call_llm` and LiteLLM's `acompletion` are two levels of the same call, not
a duplicate: the outer one is what the agent asked for, the inner one is what went over the
wire. Both are LLM spans, though, and both instrumentors write the call's `llm.token_count.*`
attributes. Phoenix sums token counts over every LLM span in a trace, so the adk engine's
totals would come out doubled; a small span processor (`_nested_token_count_stripper()` in
`tracing.py`) removes them from `acompletion` and leaves them on `call_llm`. It and
`OpenInferenceSpanProcessor` are registered before the export processor, because the SDK
calls processors in registration order and both edit the span in place. Each instrumentor
is uninstrumented first when it reports being already attached, so a reconfigure never
stacks wrappers.

### The app's own spans

The frameworks see model calls and tools. They do not see the retriever, the guardrails, or
the boundary of one answer, so the app opens its own spans with the `span()` helper in
`tracing.py`:

| Span | Opened in | Attributes at start | Attributes set at the end |
|---|---|---|---|
| `engine.answer` | `engines/base.py`, `_traced` | `engine`, `model` (the chat model setting), `case_id` (the eval case, absent outside an eval), `question_chars` | `status`, `llm_calls`, `tool_calls`, `retries`, `latency_s`, `citations` (count), `flagged` (every non-pass verdict as `stage/check:status`), `steps` (`RunState.trace` in order) |
| `retrieval` | `store/retriever.py`, `Retriever.search` | `query_chars`, `k`, `source` | `hits`, `chunk_ids`, `top_dense` |
| `guard.input` | `guardrails/policy.py`, `check_input` | `chars` | `blocked`, `verdicts` (`check:status` per check) |
| `guard.context` | `guardrails/policy.py`, `check_context` | `chunks` | `kept`, `dropped`, `verdicts` |
| `guard.output` | `guardrails/policy.py`, `check_output` | `citations`, `refused` | `blocked`, `verdicts` |
| `screener.step` | `screener/session.py`, around each `graph.invoke` | `session_id`, `step` (`start`, `continue` or `answer`), `chars` for an answer | |

`engine.answer` is installed by `Engine.__init_subclass__`: any subclass that defines
`answer` gets it wrapped once, so no engine imports `tracing` for the span and a subclass
that inherits `answer` without redefining it is not wrapped twice. The wrapper reads the
result after the engine returns, so the end attributes come straight from `EngineResult`:
`usage`, `verdicts`, `trace`. The retrieval span records chunk ids and the best dense score,
never chunk text, which keeps a trace readable and keeps the backend's storage proportional
to the number of searches rather than the size of the corpus. The embedding call to Ollama
and both Qdrant searches run inside `retrieval` with no child span of their own, so its
duration is the whole cost of one search; likewise the optional Llama Guard classifier call
runs inside `guard.input`. Attribute values pass through `_clean()`: `None` is dropped,
primitives and lists of primitives pass, anything else is stringified, because OpenTelemetry
attributes must be primitives or homogeneous lists.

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

That link comes from `phoenix_trace_url()`. Phoenix addresses a trace by its own project id,
not the project name, so the function looks the id up with `GET /v1/projects` (3 second
timeout) and falls back to the projects list when the lookup fails. A found id is cached in
`_project_ids` (cleared by `forget_project_ids()`); a failed lookup is not, because Phoenix
only creates the project when the first batch of spans arrives. It returns `None` unless
`tracing` is `phoenix`: an OTLP collector has no URL scheme the app could guess.

### What a trace looks like

The ADK engine on Ollama:

```
engine.answer                      engine=adk status=answered llm_calls=... flagged=[]
  invocation [slop_academy]
    guard.input                    blocked=false verdicts=[length:pass, ..., topic_scope:pass]
    retrieval                      k=5 hits=5 chunk_ids=[...] top_dense=0.71
    guard.context                  chunks=5 kept=5 dropped=0
    agent_run [slop_study_agent]
      call_llm
        acompletion                model=ollama_chat/slop-qwen3-4b-instruct, request parameters
    guard.output                   citations=2 blocked=false verdicts=[canary:pass, citations:pass, support:pass, pii:pass]
```

If the agent decides to search again, an `execute_tool` span appears under `agent_run` with
its own `retrieval` and `guard.context` inside. The `pydantic-ai` engine shows `guard.input`
before `invoke_agent` (the input guard runs before `agent.run_stream_events`), then `chat <model>`,
`execute_tool search_docs` wrapping a `retrieval` and a `guard.context`, further `chat`
spans for the answer and any validator retry, and `guard.output` last. The LangChain-based
engines show a `RunnableSequence` (or a `LangGraph` root with node spans) whose children are
the prompt template, the chat model and the parser, with the app's spans nested under
whichever runnable or node called them.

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
`output_tokens`, also on each eval row); when the two disagree, the trace is usually right
and the engine missed a call. The LLM span also carries the prompt and the output
themselves, so the question "did the model actually see the right chunk" is answered by
reading the span, not by guessing.

## Debugging a bad answer

Start at `engine.answer`:

1. `status` and `flagged`. `flagged` empty and `status=answered` but the answer is wrong
   points at retrieval or generation, not the guards. `output/citations:warn` means a quote
   the output guard could not find in the cited chunk and blanked. `output/citations:block`
   is an unknown chunk id, `output/support:block` is retrieval that scored under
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

## Gotchas actually hit in this codebase

- **The OpenTelemetry SDK is pinned at 1.42.1 and the ADK instrumentor at 0.1.28.**
  `google-adk==2.9.1` caps `opentelemetry-sdk` at 1.42.1, so the SDK and the OTLP exporter
  (`opentelemetry-exporter-otlp-proto-http`) are pinned together at that version in
  `pyproject.toml`. `openinference-instrumentation-google-adk` stays on 0.1.28 because its
  1.0.x line targets a newer ADK module layout than 2.9.1 ships. Upgrading either without
  the other breaks at import time, not at runtime.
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
  three guard stages, a screener step.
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
