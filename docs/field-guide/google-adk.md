# Google ADK

## The concept

Google's Agent Development Kit (ADK) 2.x has two layers. An `Agent` is a model plus tools
plus callback hooks at fixed points in the model/tool call cycle
(`before_model_callback`, `before_tool_callback`, `after_model_callback`,
`after_tool_callback`), run through a `Runner` bound to a `session_service`. ADK 2.0 added a
graph-based **Workflow** runtime on top of that: a `Workflow` is a directed graph where
agents, tools and plain functions are all nodes, wired together with `edges`; a router node
returns an `Event(route=...)` and the edge table maps that route value to the next node. Each
node's return value becomes the next node's input. A `Runner` can drive either a bare `Agent`
or a `Workflow` (anything that subclasses `BaseNode`) the same way.

## Where this repo uses it

### The Agent: a search tool and three native callbacks

`src/slop_academy/engines/adk/agent.py`'s `build_agent()` constructs the `Agent`:

```python
return Agent(
    name="slop_study_agent",
    model=model,
    instruction=_instruction(engine.rt.guardrails, engine.settings),
    tools=[search_docs],
    before_model_callback=before_model_callback,
    before_tool_callback=before_tool_callback,
    after_model_callback=after_model_callback,
)
```

`search_docs` is a plain function tool that calls the shared `Retriever`, merges new hits
into the run's accumulated retrieved set (deduped by chunk id), and returns formatted
context. The three callbacks are where the guardrail layer plugs into ADK's own mechanism
rather than wrapping the agent from outside:

- `before_model_callback` is a fallback input guard for when the bare `Agent` runs without
  the Workflow: it begins a fresh run for each user turn (each ADK invocation) from the
  request's latest user turn, withholds earlier user turns the guard blocked or would block
  now (`_withhold_unguarded_history`), PII-redacts the user turns the model is sent, and
  returning a non-`None` `LlmResponse` short-circuits the model call. Inside the
  Workflow, the `guard_input` node is the operative input guard (a blocked question routes to
  `refuse` and costs zero model calls), and it marks the question as checked so the callback
  doesn't run the same checks again.
- `before_tool_callback` validates `search_docs`'s `query` argument (a string at all, then
  length, then an injection scan) before the tool runs, and can substitute a rejection message
  for the tool's real return value. The type check matters: ADK hands a plain-function tool the
  model's arguments without coercing them, so a number or a list would otherwise reach the
  retriever and fail the run.
- `after_model_callback` counts the model call, records token usage from
  `llm_response.usage_metadata`, and scans the response text for the system-prompt canary,
  substituting a safe refusal (as a fresh `LlmResponse`) if it leaked.

### The Workflow: guard, retrieve, run the agent, validate, retry or finalize

`build_workflow()` wires a six-node graph:

```python
return Workflow(
    name="slop_study_workflow",
    edges=[
        (START, guard_input),
        (guard_input, {"blocked": refuse, "ok": retrieve}),
        (retrieve, agent),
        (refuse, finalize),
        (agent, validate),
        (validate, {"done": finalize, "retry": agent}),
    ],
)
```

`guard_input` returns `Event(route="blocked" | "ok", output=...)`. `retrieve` is a
deterministic function node that always pre-fetches excerpts before the agent runs, because
small local models often skip the search tool and refuse from an empty context; `search_docs`
stays available for follow-up searches. This is also why the ADK engine makes fewer LLM calls
than the other agentic engines. `validate` parses the agent's final text as JSON against the
`Answer` schema, runs the same citation checks every other engine runs
(`citation_problems()` from `citations.py`), and routes to `"retry"` (loop back into the
agent with the validation problem as feedback, bounded by `settings.output_retries`) or
`"done"`. ADK 2.14.1 rejects two routes from one node to the same target ("Duplicate edge
found"), so success and a spent retry budget share the single `"done"` route. The agent node itself is a node in this
graph, not a separate framework object being driven from outside it. `finalize` reads
whatever `engine.final` was set to by whichever terminal node ran (`refuse` or `validate`)
and returns the text ADK expects as the workflow's output.

`src/slop_academy/engines/adk/engine.py`'s `ADKEngine` owns the per-run state the callbacks
and node closures read and write (`self.run`, `self.final`, `self.input_guard_ran`,
`self.canary_leak`, all reset by `begin()`, which `answer()` calls, or the `guard_input` node
when the graph is driven directly, or `before_model_callback` when the bare `Agent` runs
alone), builds the `Agent` and `Workflow` once in `__init__`, wraps the workflow in the `App`
the `Runner` is built around, and drives one question through it, deleting the session in a
`finally` once the question is answered. The message it sends is already PII-redacted, because
ADK's instrumentation records the runner's input on the trace; the `guard_input` node still
checks the original question:

```python
self.app = App(name=APP_NAME, root_agent=self.workflow)
self.runner = Runner(app=self.app, session_service=self.session_service)
...
async for _event in self.runner.run_async(
    user_id=_USER,
    session_id=session.id,
    new_message=message,
    run_config=RunConfig(max_llm_calls=_REQUEST_LIMIT),
):
    pass  # the run's outcome is collected on self.final by the workflow's own nodes
```

`RunConfig(max_llm_calls=12)` is the same budget as the PydanticAI engine's `UsageLimits`.
ADK's own default is 500 model calls per run (`ADK_MAX_LLM_CALLS` overrides it), which at
local-model speeds looks like a hang rather than a failure; past the cap ADK raises
`LlmCallsLimitExceededError`, which `answer()` turns into a structured `status: error` ("usage
limit exceeded"). `answering` is set while `answer()` drives the graph, so the `guard_input`
node knows whether to begin the run itself, as it must under `adk web`, where nothing else does.
`after_model_callback` is where each model call is counted and its `usage_metadata` token
counts recorded.

### `output_schema` was deliberately left unset

`build_agent()`'s comment explains the choice. ADK asks the model whether one request can
carry `output_schema` and tools together (`BaseLlm.capabilities`). In ADK 2.14.1 `LiteLlm`
resolves that per provider and reports `output_schema_and_tools=False` for an Ollama model
(ADK 2.9.1 reported `True` for every model). With `False`, ADK injects a synthetic "set model
response" tool beside `search_docs` and tells the model to answer through it, so the answer
would hinge on a second tool round
(`google/adk/flows/llm_flows/prompt/_schema.py:_OutputSchemaRequestProcessor`). With `True`,
ADK would send the schema with the request, but Ollama does not enforce a JSON schema while
tools are in the request (the same limit the PydanticAI engine works around), so the schema
would promise more than the model delivers. A test fake picks either path by overriding
`BaseLlm.capabilities`. Under either answer, the agent is prompted for the exact JSON shape
(`ANSWER_FORMAT_HINT`, from `engines/common.py`) and the Workflow's `validate` node parses and
checks it explicitly, with a bounded retry, the same guarantee the other engines get some
other way (`tests/test_adk_idioms.py:test_an_ollama_model_cannot_take_a_schema_and_tools_so_the_agent_sets_none`).

### Local models through LiteLLM

`src/slop_academy/llm.py`'s `adk_model()` builds the Ollama connector as
`LiteLlm(model=f"ollama_chat/{settings.ollama_tag(spec.name)}", api_base=..., think=False,
...)`. The `ollama_chat/` prefix (not `ollama/`) is what routes LiteLLM through Ollama's
chat-completions-shaped endpoint with correct tool-calling and context handling; `think=False`
disables Qwen3's thinking mode over that path. The engine passes `SLOP_REASONING`, so `think`
can also be `True` or a level, or be left out (see
[reasoning models](reasoning-models.md#where-this-repo-uses-it)). The temperature, the timeout, `keep_alive` and
`num_ctx` travel in the `LiteLlm` object too (this path forwards the two Ollama options the
PydanticAI path cannot). A `google:` model takes a different route: `adk_model()` returns the
bare model name, ADK talks to Gemini natively, and `build_agent()` passes the temperature and
an `HttpOptions` timeout through a `GenerateContentConfig` instead. Any other provider goes
through `LiteLlm(model=f"{provider}/{name}")`.


### `adk web`

`src/slop_academy/engines/adk/web/slop_study/agent.py` exposes `root_agent`, built from
`Settings` (the same configuration the CLI reads) by constructing an `ADKEngine` and taking
its `.workflow`. `root_agent` is a `Workflow`, not a bare `Agent`, because ADK 2.14.1's agent
loader accepts any `BaseNode` (which `Workflow` subclasses) as the root, so the guarded graph
runs under `adk web` exactly as it does everywhere else, not a stripped-down agent-only
fallback. Building it does not itself talk to Ollama (constructing the `Agent`/`Workflow`
graph and the LiteLLM model object is pure Python); answering a question through the web UI
does reach the configured Ollama server and vector store. Launch with `make adk-web`, which
keeps the dev UI's sessions in memory rather than writing them next to the source.

`adk web` serves one question at a time. The per-run state (`run`, `final`,
`input_guard_ran`, `canary_leak`) lives on the one shared `ADKEngine`, so two browser
sessions asking at the same moment would overwrite each other's run. The idiomatic ADK fix
is per-invocation state: keep it in a dict keyed by `ctx.invocation_id` (callbacks and tools
see the same id through their context) or in `ctx.state` under `temp:` keys.

## Design trade-offs and alternatives

**A Workflow graph vs. a bare `Agent`.** A bare `Agent` alone can't express "validate the
output and loop back on failure" or "route around a blocked input without ever calling the
model" as a first-class part of its own structure; those become ad hoc Python around the
`Runner` call instead. Wrapping the agent inside a small `Workflow` (guard, agent, validate,
finalize) makes that control flow a visible part of the graph, the same argument LangGraph
makes for corrective RAG, expressed through ADK's own graph primitive instead of LangGraph's.

**ADK vs. LangGraph vs. PydanticAI vs. LangChain's `create_agent`**, for the same study-agent
task, is the whole point of building all four against one `Engine` interface: ADK's callback
model (`before_model_callback` et al.) is close in spirit to `create_agent`'s middleware
hooks, its Workflow graph is close in spirit to LangGraph's `StateGraph`, but the concrete
mechanics (how a route is chosen, how output validation loops back, how a blocked call
short-circuits) differ enough between all four that only reading each one's actual code shows
the real trade-offs. See the other engine pages for the direct comparison.

## Gotchas actually hit in this codebase

- **`output_schema` plus tools isn't enforced on Ollama.** ADK passes the schema through
  when the model reports `output_schema_and_tools=True` (as `LiteLlm` does), but Ollama
  ignores a JSON schema while tools are in the request. Prompted JSON plus explicit validation
  in the `validate` node is what actually holds the model to the shape.
- **Check the input once per run.** The `guard_input` node sets `engine.input_guard_ran` and
  records its invocation in `engine.guard_invocation`. `before_model_callback` begins a new
  run whenever a model call belongs to an invocation nothing has checked (the bare `Agent`
  without the Workflow, one invocation per user turn), and checks only on that invocation's
  first model call: later calls in the same run (after a tool call, or a validation retry)
  are not fresh user input. Without the node setting that flag,
  every question would run the input checks, and the optional Llama Guard classifier, twice.
- **A response part can be a thinking trace, not the real answer.** `_response_text()` skips
  any part with `.thought` set when assembling the visible text of a model response, so a
  thinking model's reasoning trace doesn't get parsed as the answer or scanned in place of it.
- **The `ollama_chat/` prefix is not interchangeable with `ollama/`.** `adk_model()` builds
  the LiteLLM connector with `ollama_chat/`, the prefix that routes through Ollama's
  chat-completions endpoint with correct tool-calling and context handling.
- **Models sometimes wrap JSON in a markdown fence anyway.** `_strip_code_fence()` in
  `agent.py` tolerates a ```` ``` ````-wrapped response despite the prompt asking for plain
  JSON, before handing it to `Answer.model_validate_json()`.

## Common mistakes

Each of these was made here first and then fixed or measured; the pointers show the fix.

- **Running the input guard on every model call.** `before_model_callback` fires before each
  model request, including the ones after a tool result or a validation retry. Until the
  Workflow's `guard_input` node set `input_guard_ran`, every question ran the input checks, and
  the optional classifier, at least twice. The rule in
  `src/slop_academy/engines/adk/agent.py:build_agent.before_model_callback` is: check only when
  nothing has checked this invocation yet, and only once per run.
- **Leaving ADK's call cap at its default.** 500 model calls per run, and a small model stuck
  calling `search_docs` ran until the timeout. `RunConfig(max_llm_calls=12)` in
  `src/slop_academy/engines/adk/engine.py:ADKEngine._drive` ends it with
  `LlmCallsLimitExceededError`, which `answer()` reports as a structured error
  (`tests/test_engine_adk.py:test_looping_model_is_stopped_by_the_call_limit`).
- **Handing the raw question to the runner.** ADK's instrumentation records `new_message` on
  the root span, so a question with an email address in it reached the trace before the guard
  redacted it. The runner now gets `redact_pii(question)` and the `guard_input` node still
  checks the original, so the `pii` verdict is kept.
- **Two routes to one target.** `validate` first had a success route and a spent-budget route
  both pointing at `finalize`; ADK 2.9.1's graph validation rejects that ("Duplicate edge
  found"). The graph only needs "loop back" versus "stop", so both terminal outcomes share
  `done` and `engine.final` records which one happened
  (`src/slop_academy/engines/adk/agent.py:build_workflow.validate`).
- **Retrying without the documents.** Each visit to the agent node is a fresh turn with no
  replayed history, so a retry that carried only the validation complaint had the model fix
  citations to excerpts it could no longer see. The `retry` route resends `format_context`, the
  question and `retry_feedback` together.
- **`output_schema` on an agent with tools.** Lab 21's experiment: 40 of 40 cases crashed, not
  because the model's output was wrong but because ADK handed back an already-parsed dict where
  the workflow's `validate` node expected a string. Glue code, and on Ollama the schema was not
  enforced anyway.
- **Parsing a thinking part as the answer.** A thinking model's reasoning arrives as a part
  with `thought` set; without `_response_text()` skipping it, the "JSON" the validate node sees
  is a paragraph of reasoning, and the canary scan reads reasoning instead of the reply.
  `partial` responses are skipped the same way.
- **Counting tokens twice.** ADK's `call_llm` span and LiteLLM's nested `acompletion` span both
  carry `llm.token_count.*`, and Phoenix sums over every LLM span, so `adk` traces reported
  about twice the tokens. `src/slop_academy/tracing.py:_nested_token_count_stripper` drops the
  counts from the LiteLLM span; see [tracing.md](tracing.md).
- **`ollama/` instead of `ollama_chat/`.** The two LiteLLM prefixes hit different Ollama
  endpoints; only `ollama_chat/` carries tool calls and the chat context correctly.
- **Shared per-run state.** `run`, `final`, `input_guard_ran` and `canary_leak` live on the
  one `ADKEngine`. Fine for the CLI and the eval runner, which ask one question at a time, and
  wrong for two `adk web` sessions at once. ADK's answer is per-invocation state: a dict keyed
  by `ctx.invocation_id`, or `ctx.state` under `temp:` keys.
- **Guarding a tool the model made up.** ADK runs `before_tool_callback` before it looks the
  tool up, so a call to an invented tool name reached the search guard, which answered it as a
  rejected search with a length verdict. The callback now returns `None` for any tool other
  than `search_docs`, and ADK tells the model which tools exist
  (`src/slop_academy/engines/adk/agent.py:build_agent.before_tool_callback`).
- **Counting every streamed chunk as a model call.** Under SSE streaming (`adk web`'s toggle,
  or `StreamingMode.SSE`) `after_model_callback` sees each partial chunk and then the
  aggregated response. Counting them all inflated `llm_calls`, and a leaked canary streamed to
  the client before the final response was replaced. Partial chunks are now only scanned
  (`_guard_partial` blanks the one that completes the canary) and only the final response is
  counted.
- **A reply with no content.** A reply cut off by the token limit or a provider error reported
  as an `error_code` reaches the `validate` node as `None`; annotated as plain `str`, the
  function node's input coercion turned that into a pydantic error that ended the run. The
  node now takes `str | None` and sends an empty reply through the bounded retry with the
  `error_code` in the feedback (`engine.model_error`).
- **Malformed JSON that no retry fixes.** The one `adk` error on `golden-hard`, and a first
  red-team case with a card number, ended after both retries with JSON cut off mid-string
  ("expected `,` or `}` at line 1 column 508"). `_strip_code_fence()` tolerates a fence; nothing
  repairs a truncated object, and the case ends as `status: error` with `schema_valid` false.

## How to debug it

- **The node path.** `trace` on an `EngineResult` is the list of nodes and hooks that ran:
  `input_guard`, `retrieve`, `search_docs` per tool call, `validate`, `agent_retry`,
  `output_guard`, `finalize`, plus `model_guard_blocked`, `tool_guard_blocked` and
  `canary_leak_replaced` when a callback intervened.
  `tests/test_engine_adk.py:test_workflow_trace_shows_the_node_path` pins the happy path.
  `./slop ask -e adk --json` prints it with the verdicts, `tool_log`, `llm_calls` (counted in
  `after_model_callback`), `retries` and the token counts from `usage_metadata`.
- **Which guard spoke.** `verdicts` carry `stage`, `check`, `status` and `reason`; `flagged` in
  a report row or on the `engine.answer` span is the short form (`input/pii:warn`,
  `output/citations:warn`). A `blocked` status with `model_guard_blocked` in the trace means the
  bare-agent fallback guard ran, which should not happen inside the Workflow.
- **A trace.** `GoogleADKInstrumentor` emits `invocation [slop_academy]` (the `APP_NAME`),
  `agent_run [slop_study_agent]`, `call_llm` and `execute_tool`, and passes through ADK's own
  `invoke_workflow` span and one `invoke_node` span per function node, with the node's input
  and output; inside them sit the `retrieval`, `guard.context` and `guard.output` spans this
  project adds. In the
  [walkthrough](walkthroughs/adk.md)'s run the one model call was 93% of 2.5 s, and the gap
  between `agent_run` and `call_llm` starting (about 45 ms) was ADK building the request.
- **The dev UI.** `make adk-web` runs the same Workflow under `adk web` with in-memory sessions,
  which shows every event, the state and the function calls per turn. One question at a time.
- **In an eval report.** `.cases[] | select(.trace | index("agent_retry")) | .id` finds the
  validation retries; `.cases[] | select(.status=="error") | .error` shows JSON failures and
  usage-limit stops. `adk` is usually the cheapest engine (about 1.6 calls and 3 s per question
  in the baselines), so a rise in `mean_llm_calls` points at retries.
- **In a test.** `tests/test_engine_adk.py:ScriptedAdkModel` replays one `LlmResponse` per
  `generate_content_async` call and `tests/test_engine_adk.py:ExplodingModel` fails if the model
  is reached at all, which is how a callback short-circuit is proven. A fake can declare
  `LlmCapabilities(output_schema_and_tools=True)` through `capabilities` to behave like
  `LiteLlm`.
- **LiteLLM's own noise.** `quiet_litellm()` sets `LITELLM_MODE=PRODUCTION` and
  `suppress_debug_info` before a run; without it, a mapped error prints LiteLLM's feedback
  banner to stdout in the middle of JSON output.

## In production

- **Sessions.** `InMemorySessionService` forgets everything when the process ends. ADK ships
  `SqliteSessionService`, `DatabaseSessionService` and `VertexAiSessionService` behind the same
  `BaseSessionService` interface, and `adk web` takes them as `--session_service_uri`. Per-run
  state has to leave the engine object first (the shared-state mistake above); `ctx.state` is
  what a session service persists.
- **Gemini natively.** A `google:` model makes `adk_model()` return the bare model name and
  ADK talk to Gemini without LiteLLM; `build_agent()` then passes the temperature and an
  `HttpOptions` timeout through `GenerateContentConfig`. Whether `output_schema` plus tools is
  enforced becomes the model's capability rather than Ollama's limit, which turns the
  prompted-JSON-plus-validate design from a workaround into a choice to re-measure (lab 21).
- **Other providers through LiteLLM.** `LiteLlm(model=f"{provider}/{name}")` is the generic
  path; LiteLLM keeps its own `num_retries`, timeout and fallback settings, so a retry policy
  (lab 18) has to count that layer. The exact `litellm==1.110.0` pin and the lockfile are there
  for the supply-chain reason in [guardrails-and-safety.md](guardrails-and-safety.md).
- **Budgets and timeouts.** `RunConfig(max_llm_calls=...)` per run, `ADK_MAX_LLM_CALLS` for a
  process-wide default, the model's own timeout for a hung call. A token budget is not an ADK
  concept; `after_model_callback` is where `usage_metadata` is read, so it is also where a
  spend cap would go.
- **Concurrency.** With per-invocation state in place, one `Runner` serves many sessions; the
  callbacks and tools of one invocation see the same `invocation_id` through their context.
  Throughput is then the model server's: the `adk` engine makes about as few calls per
  question as the fixed `chain` pipeline, so it gains the most from a server that batches
  requests.
- **Evaluating trajectories.** ADK's own evalsets score tool-call sequences, not just final
  answers; this repository's `evals/datasets/trajectories.yaml` and
  `src/slop_academy/evals/trajectories.py` (lab 36) carry the same idea for every engine, with
  match modes named after ADK's tool trajectory criterion.

## Questions you should be able to answer

- **Tell me about something you built with Google ADK.** A study-answering agent with a
  retrieval tool and guardrails wired through ADK's native callback hooks
  (`before_model_callback`, `before_tool_callback`, `after_model_callback`), run inside a 2.x
  graph Workflow (guard input, retrieve, run the agent, validate and retry the structured
  output, finalize) rather than as a bare agent loop.
- **What's new in ADK 2.0?** A graph-based Workflow runtime: agents, tools and plain
  functions become nodes in an explicit graph with routing, retries, and human-in-the-loop
  support, alongside the existing `Agent`/callback model from 1.x.
- **How do you run a local model through ADK?** Through the LiteLLM connector
  (`google.adk.models.lite_llm.LiteLlm`), with the `ollama_chat/<model>` prefix and `api_base`
  set to the Ollama base URL (`SLOP_OLLAMA_BASE_URL`), since that's the prefix that routes tool
  calls and context correctly against Ollama.
- **How do ADK's callbacks compare to LangChain middleware or LangGraph nodes?** All three
  are native hook points for cross-cutting behavior (guardrails, usage tracking) at fixed
  points in a model/tool call cycle; ADK's are named callbacks on the `Agent`
  (`before_model_callback` and friends) rather than either a middleware stack or graph nodes,
  and a short-circuit is expressed by returning a non-`None` response from the callback
  rather than routing to a different node.
- **Why didn't you set `output_schema` on the agent?** The agent also has a search tool, and
  Ollama doesn't enforce a JSON schema while tools are in the request, so the schema would be
  a promise the model doesn't keep. Prompting for the JSON shape and validating it explicitly
  in the Workflow's `validate` node, with a bounded retry, is the check that actually holds.
  (Test fakes aren't the reason: a `BaseLlm` subclass can declare
  `LlmCapabilities(output_schema_and_tools=True)` through its `capabilities` property.)
- **How do you test an ADK agent without hitting a real model?** A `BaseLlm` subclass that
  replays a scripted sequence of `LlmResponse` objects from `generate_content_async`, injected
  through the engine's `model` constructor argument, drives both the `Agent` and the
  `Workflow` exactly as a real model would, with no network involved.
- **How do you cap a runaway agent loop in ADK, and what is the default?**
  `RunConfig(max_llm_calls=N)` on `run_async`; the default is 500 (or `ADK_MAX_LLM_CALLS`).
  Past the cap ADK raises `LlmCallsLimitExceededError`, which the engine turns into a
  structured "usage limit exceeded" error instead of a hang.
- **What does a `before_tool_callback` return to veto a tool call?** A dict: ADK uses it as the
  tool's result and never runs the tool. `None` lets the call through. The engine returns a
  rejection message as the `context` and logs the call as rejected.
- **Why does the retry route resend the excerpts?** Each visit to the agent node is a fresh
  turn without replayed history; a retry carrying only the validation complaint would ask the
  model to fix citations to documents it no longer sees.
- **How do you keep PII out of ADK's traces?** Redact before the framework sees the text: the
  runner's `new_message` is the PII-redacted question, since instrumentation records it on the
  root span, and the guard node checks the original to keep the `pii` verdict.
- **Why do success and a spent retry budget share one route?** ADK 2.14.1 rejects two edges
  from one node to the same target. The graph only needs to distinguish "loop back" from
  "stop", and `engine.final` records which terminal outcome it was.
- **What would you change to let `adk web` serve concurrent sessions?** Move the per-run state
  off the engine: key it by `ctx.invocation_id` or keep it in `ctx.state` under `temp:` keys,
  so the callbacks and nodes of one invocation share it without touching another's.
- **How do thinking traces show up, and what happens if you do not filter them?** As response
  parts with `thought` set. Unfiltered, the validate node tries to parse reasoning as JSON and
  the canary scan reads the wrong text; `_response_text()` keeps only the visible text parts.
