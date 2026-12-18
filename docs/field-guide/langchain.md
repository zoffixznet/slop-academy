# LangChain

## The concept

LangChain (1.x) is two things bundled under one name. **LangChain Expression Language
(LCEL)**, from `langchain-core`, is a small composition algebra for runnables: prompts,
chat models, output parsers and plain functions all implement the same `Runnable` interface
(`invoke`, `batch`, `stream`) and compose with `|`. There's no agent loop here; a chain runs
its steps once, in the order they're piped together. **`create_agent`**, LangChain 1.x's
newer agent API, is the other half: a model calling tools in a loop until the task is
complete, configured with `middleware` that hooks into fixed points in that loop
(`before_agent`, `before_model`, `after_model`, `after_agent`) or wraps a call entirely
(`wrap_model_call`, `wrap_tool_call`), each with an async twin (`abefore_agent`, and so on).
LangChain 1.0 moved legacy chains, several retrievers and the indexing API into a separate
`langchain-classic` package. This project depends on `langchain` (1.5.2, for `create_agent`,
its middleware and `init_chat_model`), `langchain-core` (1.8.3, the LCEL primitives and
message types), `langchain-text-splitters` and `langchain-ollama`, and not on
`langchain-classic`. `langchain-qdrant` is pinned as well but nothing imports it: the store
talks to `qdrant-client` directly (see the RAG page), so no LangChain vector-store wrapper
sits in the retrieval path.

## Where this repo uses it

### LCEL, in the `chain` engine

`src/slop_academy/engines/chain.py` is the LCEL baseline: guard input, retrieve, one
structured-output generation, validate. The retrieval pipeline is itself a small LCEL
composition, kept that way on purpose (the module says it can be "inspected, batched and
streamed like any other runnable"):

```python
self.prepare: Runnable = RunnablePassthrough.assign(
    retrieved=RunnableLambda(self._retrieve, name="retrieve")
) | RunnablePassthrough.assign(
    context=RunnableLambda(lambda x: format_context(x["retrieved"]), name="format_context")
)
```

and the generation step is a `ChatPromptTemplate` piped into
`llm.with_structured_output(Answer, method="json_schema", include_raw=True)`. This is the
"retrieve then generate, no agent loop" version of the study agent; every other engine adds
a loop (an agentic tool call, a graph with conditional edges) around the same underlying
idea.

The input is data only (`{"question": ...}`); the run's `RunState` is passed as
`config={"configurable": {"run": run}}`, so tracers record the question instead of the whole
run (plain runnables have no equivalent of LangGraph's `context=`).

### `create_agent`, in `lc-agent`

`src/slop_academy/engines/lc_agent.py` builds the same study agent with LangChain 1.x's
`create_agent(model, tools=[search_docs], system_prompt=..., middleware=[...],
response_format=ToolStrategy(Answer))`, and rebuilds it on every `answer()` call: the
`search_docs` tool and the guardrail middleware both close over the `RunState` of the question
being answered, and compiling the small graph `create_agent` returns (a LangGraph
`CompiledStateGraph`) is cheap next to one model round trip.

Middleware does the framework-native guardrail wiring. `GuardrailMiddleware` (defined in the
same file) implements `before_agent` (the input guard; `hook_config(can_jump_to=["end"])` lets
it jump straight to `end` on a block, so a bad question costs zero model calls, and otherwise
it replaces the user's message with the redacted text by returning a `HumanMessage` with the
same id, which the `add_messages` reducer treats as a replacement), `after_model` (a canary
scan of the model's own last `AIMessage`, content and tool-call arguments together, with the
same jump to `end` on a leak) and `wrap_model_call` (one call counted per model round trip,
tokens read from `usage_metadata`) and its async twin `awrap_model_call`, without which
`ainvoke`/`astream` on the agent raise `NotImplementedError`. It is stacked between LangChain's
built-in `PIIMiddleware("email", strategy="redact", apply_to_input=True)` plus a second
`PIIMiddleware` for credit cards in front (in list order only: `before_agent` runs before any
`before_model`, so the two built-in middlewares see the already-redacted question and find
nothing), and `ToolCallLimitMiddleware(tool_name="search_docs", run_limit=6)` plus
`ModelCallLimitMiddleware(run_limit=12, exit_behavior="error")` behind: `create_agent` compiles
its graph with a recursion limit of 9,999, so without those two a small model stuck calling
`search_docs` would run for thousands of rounds. Past the tool limit the tool answers with an
error message; past the model limit the run raises `ModelCallLimitExceededError`, which the
engine turns into a structured `error` result (or, when a citation retry ran out of calls, into
the earlier attempt's schema-valid answer). Two overridable methods are the lab hooks:
`extra_middleware(run)` (lab 35 adds `SummarizationMiddleware` or a tool-result trimmer there)
and `response_format()` (lab 21 swaps `ToolStrategy` for `ProviderStrategy`). See the
guardrails field guide page for how these middleware hooks compare with the other engines'
native hook points.

### Text splitting and Ollama integration, shared by every engine

`src/slop_academy/corpus/chunk.py` uses `langchain_text_splitters`' `MarkdownHeaderTextSplitter`
and `RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, ...)`, independent of
which engine later answers a question. `src/slop_academy/llm.py`'s `langchain_chat_model()`
builds `ChatOllama` for every LangChain-based engine (`chain`, `langgraph`, `lc-agent`), the
screener graph and `./slop eval synth` (at temperature 0.4 instead of the default 0.1); the
eval judge is a PydanticAI agent instead. The `ChatOllama` it builds carries the settings
that matter on a local model: `num_predict=2048` (the output cap that ends a runaway
generation), `reasoning=False` (sent as `think: false`, because Qwen3's thinking slows every
call and can break JSON parsing; the engines pass `SLOP_REASONING` instead, off by default, see
[reasoning models](reasoning-models.md)), `num_ctx` when `SLOP_NUM_CTX` is set, `keep_alive`, and
`client_kwargs={"timeout": llm_timeout_s}` (120 s per call). A cloud provider goes through
`init_chat_model(name, model_provider=...)` from `langchain.chat_models` instead and needs the
provider package (`langchain-openai`, `langchain-anthropic`, `langchain-google-genai`), which
the factory names in its error when it is missing.

### LangGraph is LangChain's graph runtime

The `langgraph` engine and the mock screener both build on LangGraph, which shares
`langchain-core`'s message types (`AIMessage`, `HumanMessage`) and is documented on its own
page; see `docs/field-guide/langgraph.md`.

## Design trade-offs and alternatives

**LCEL vs. `create_agent`.** LCEL is the right shape for a fixed pipeline with a bounded,
Python-level retry loop (the `chain` engine): predictable, easy to trace, no framework-owned
control flow deciding what happens next. `create_agent` is the right shape when the model
itself should decide whether and how many times to call a tool; the cost is less control over
exactly when each step runs, and (on Ollama specifically) losing the ability to force a tool
call via `tool_choice`. This project deliberately keeps one non-agentic baseline (`chain`)
next to the agentic and graph-based engines so their eval numbers (LLM calls, latency,
citation validity) are directly comparable against a simplest-possible implementation.

**LangChain's own agent vs. LangGraph vs. PydanticAI vs. ADK.** All four ultimately do "a
model that can call tools, with some orchestration around it," and this codebase implements
the same study agent in each specifically to make the differences concrete rather than
theoretical: `create_agent`'s middleware hooks are fixed points in one loop;
LangGraph's `StateGraph` is an explicit graph with named nodes and edges you control
directly (corrective RAG with a rewrite-and-retry loop, in this codebase); PydanticAI leans
on typed dependency injection and output validators; ADK's Workflow is a graph runtime with
its own callback model. None is strictly better; the field guide pages for each make the
concrete comparison for the same task.

## Gotchas actually hit in this codebase

- **`json_schema` is the `with_structured_output` method that works on Ollama.** Documented
  in `chain.py` and `langgraph_rag.py`; other methods exist but this is the one that actually
  constrains Ollama's decoder to the schema. See the structured-output field guide page.
- **Ollama ignores `tool_choice`.** `lc_agent.py`: `ChatOllama` accepts `create_agent`'s
  `tool_choice="any"` but `bind_tools` doesn't forward it on Ollama, so the model can't be
  forced to call the `Answer` tool. The fix here is a system-prompt instruction
  (`FINAL_STEP_HINT`) plus a fallback structuring call (`_structure_prose`) for when the
  model answers in prose instead.
- **`langchain-classic` is out of scope.** LangChain 1.0 moved legacy chains, several
  retrievers (including `MultiQueryRetriever`), the indexing API and community exports into
  `langchain-classic`; this project's dependency list has no such package, and every chain
  here is built from `langchain-core` primitives directly.
- **A canary can hide inside a tool call's arguments, not just the visible text.**
  `lc_agent.py`'s `_message_text()` concatenates a message's content *and* its tool-call
  arguments before scanning for the canary, specifically so a leak hidden inside a structured
  tool call is caught as reliably as one written in plain prose.

## Common mistakes

- **An agent with no fallback for prose.** The first `lc-agent` ended 10 of 32 cases of an
  early compare with "the agent finished without calling the Answer tool". The fix was
  `_structure_prose`: one `with_structured_output(method="json_schema")` call that turns the
  draft into an `Answer`, still subject to the citation checks. Across every recorded run
  since, 30% of `lc-agent` cases (73 of 241) still go through `fallback_search`, and
  `usage.tool_calls` counts the search the engine made on the model's behalf (`by="engine"` on
  the `ToolCall`), so the count alone does not say whether the model used its tool
  ([failure mode 5](failure-modes.md#5-tool-not-called)).
- **An agent loop with no ceiling.** Before `ToolCallLimitMiddleware` and
  `ModelCallLimitMiddleware` were added, the only bound was `create_agent`'s recursion limit
  of 9,999; lab runs saw single `lc-agent` cases take 80 to 93 s, and the slowest of the
  first 40 golden cases took 27.1 s over nine model calls (three agent turns, each followed
  by a structuring call). `tests/test_engine_lc_agent.py` keeps
  `test_looping_model_is_stopped_by_the_call_limits`
  ([failure mode 12](failure-modes.md#12-latency-outliers)).
- **Scanning `messages[-1]` for the canary.** For a structured `Answer`, `create_agent`
  appends a synthetic `ToolMessage` after the `AIMessage` that carries the tool call, so the
  last message is not the model's turn. `after_model` walks back to the last `AIMessage`, and
  `_message_text()` includes its tool-call arguments; exercise 02 plants the version that
  reads only the content (`docs/exercises/02-canary-hook-arguments.md`).
- **Letting the model see the raw question.** The guard redacted a copy while the agent's
  first `HumanMessage` was the original text, and the trace spans recorded that input before
  any middleware ran. Now `answer()` starts from `redact_pii(question)` and `before_agent`
  swaps in the guard's fuller redaction (phone numbers, API keys) under the same message id,
  so neither the model nor the trace sees the raw text
  (`src/slop_academy/engines/lc_agent.py:GuardrailMiddleware._redacted_question`).
- **Trusting a structured-output mode because it works on another provider.** In lab 21's
  runs on the local model, `ProviderStrategy` on `lc-agent` crashed 29 of 40 cases ("Native
  structured output expected valid JSON ... Expecting value: line 1 column 1"), and
  `with_structured_output(method="function_calling")` on `chain` failed 39 of 40 because the
  model answered without calling the function
  ([failure mode 6](failure-modes.md#6-malformed-structured-output-after-retries)).
- **Streaming a chain that ends in `with_structured_output`.** Lab 16's notes:
  `with_structured_output(include_raw=True)` does not stream. Its parser is a
  `RunnablePassthrough.assign(...).with_fallbacks(...)`, and `RunnableWithFallbacks` has
  `stream` but no `transform`, so `.stream()` on the chain's runnable returned the whole
  output in one piece. Bind the schema (`llm.bind(format=...)`) and parse afterwards
  (`docs/labs/solutions/16-streaming.md`).
- **Discarding a valid answer because the last retry was malformed.** The `chain` loop used
  to end as a schema failure when the final retry came back unparseable, even though an
  earlier attempt had produced a schema-valid answer with a bad quote; it now keeps
  `last_valid` and hands it to the output guard, which blanks the quote
  (`tests/test_engine_chain.py:test_a_malformed_last_retry_keeps_the_earlier_schema_valid_answer`).
  `lc-agent` had the same hole twice over (a retry whose prose the structuring call could not
  parse, and a retry that ran into the model-call limit) and keeps `last_valid` the same way.
- **A runaway generation read as a schema problem.** A golden question about `ToolStrategy`
  versus `ProviderStrategy` sent `chain` to the 2,048-token cap on each of three attempts
  (6,144 output tokens, 55 to 57 s) before the JSON closed, twice in separate runs. When a
  row's `output_tokens` is close to `llm_calls × 2048`, the model hit `num_predict`; the
  schema is not what to fix.

## How to debug it

- **The result itself.** `./slop ask -e lc-agent --json "<question>" | jq '{status, error,
  trace, tool_log, usage}'`. The `trace` lists the steps in order (`input_guard`,
  `agent_turn`, `fallback_search`, `structure_answer`, `agent_turn_retry`, `output_guard`);
  `tool_log[].by == "engine"` marks a search the engine ran for the model; `usage.llm_calls`
  comes from `wrap_model_call` and `usage.retries` from the citation loop. For `chain`, the
  trace is `input_guard`, `retrieve`, `generate`, `generate_retry`, `output_guard`.
- **The spans.** With `SLOP_TRACING=phoenix` (or `scripts/capture_trace.py` without a
  collector), the LangChain instrumentor records every runnable: for `chain`,
  `RunnableSequence (prepare)` with its `RunnableAssign` children, then `ChatPromptTemplate`,
  `ChatOllama` (prompt and completion token counts, and the exact messages the model saw) and
  `RunnableWithFallbacks > PydanticOutputParser`; for `lc-agent`, the agent graph's nodes with a
  `ChatOllama` span per model call. The app's own spans (`guard.input`, `retrieval`,
  `guard.context`, `guard.output`) sit beside them under `engine.answer`; line them up by start
  time. `docs/field-guide/walkthroughs/chain.md` and
  `docs/field-guide/walkthroughs/lc-agent.md` read one real trace each.
- **The agent's shape.** `create_agent` returns a compiled LangGraph graph, so
  `agent.get_graph().draw_mermaid()` shows the nodes the middleware added and the order they
  run in; `tests/fakes.py:FakeStructuredChat` scripts a `ChatOllama`-shaped model for a test
  that wants to see one run without Ollama.
- **The eval columns.** `llm_calls`, `tool_calls`, `retries`, `output_tokens` and `latency_s`
  on every row; `.cases[] | select(.trace | index("fallback_search")) | .id` finds the cases
  where the model never searched, `.cases | sort_by(-.latency_s) | .[:5][] | "\(.id)
  \(.latency_s)s calls=\(.llm_calls)"` finds the loops, and `.cases[] |
  select(.status=="error") | .error` shows the limit or schema failures.
- **The log.** `./slop --debug` prints every `engine.step` as it happens, which is what the
  web app streams as progress; `logs/slop.log` keeps them with the `retrieval` and
  `engine.result` records (status, calls, retries, latency) per question.
- **A middleware in isolation.** A node-style hook is a method taking `state` and `runtime`
  and returning a dict of state updates or `None`, so it can be called directly with a
  hand-built `{"messages": [...]}`; `tests/test_engine_lc_agent.py` does this through the whole
  agent with a fake model (`test_pii_redacted_before_model_sees_it`,
  `test_injection_blocked_with_zero_model_calls`).

## In production

- **A cloud model changes the trade-offs.** Through `init_chat_model`, `tool_choice` is
  honoured and native structured output (`ProviderStrategy`) is reliable, so the prose
  fallback becomes rare and `response_format()` is where to switch; lab 17 measures the same
  engines on a cloud provider and lab 21 compares the modes. The mechanical citation check
  stays either way: a provider enforces shape, not whether a chunk id was ever retrieved.
- **Budgets are per call, per run and per request.** `llm_timeout_s` bounds one model call
  (120 s), the two limit middleware bound one run (12 model calls, 6 searches),
  `output_retries` bounds the citation loop (2). Transport retries are deliberately absent on
  the Ollama path; lab 18 adds them with backoff for connection errors and 5xx only (retry
  layers multiply, and a retried read timeout turns one two-minute wait into eight), and lab
  32 puts a cost cap on top.
- **The context window is the agent's memory.** Every `search_docs` result is appended to the
  message list, so three searches put three sets of chunks in the prompt; `peak_input_tokens`
  on the result records the largest single prompt. Inside an 8K window that is where lab 35
  works, through `extra_middleware`: `SummarizationMiddleware`, trimming old tool results, or
  returning fewer chunks per search.
- **Streaming.** `Engine.stream()` (`src/slop_academy/engines/base.py:Engine.stream`) yields
  only the final result by default; an override yields `("token", str)` and `("step", str)`
  as they happen, which is what lab 16 adds with LangChain's native streaming. A streamed
  draft is text the citation check and the output guard have not seen
  yet, so the client must replace it with the final result, and the `with_structured_output`
  parser has to move out of the streamed runnable.
- **Share the client, rebuild the graph.** The `ChatOllama` (or cloud) client holds the HTTP
  connection pool and should be built once per process; the agent graph can still be
  rebuilt per request, which is what makes per-request closures (the `RunState`, the tool)
  cheap and safe under concurrency. The web app runs one job at a time for a different reason
  (the VRAM budget), so this is not exercised locally.
- **Multi-turn.** `create_agent` compiles a LangGraph graph, so it takes a checkpointer and a
  `thread_id` the same way the screener does; lab 14 adds memory across sessions. Without one,
  each `answer()` is a fresh conversation, which is what the eval harness wants.
- **Observability.** `openinference-instrumentation-langchain` (0.1.87) produces the spans;
  LangGraph nodes recorded from callbacks are not the active OpenTelemetry span for app code,
  so app spans attach to the engine span. Trace ids land on eval rows (`trace_id`) and
  Phoenix or any OTLP collector receives them (`docs/field-guide/tracing.md`).
- **Upgrades.** The pins (`langchain==1.5.2`, `langchain-core==1.8.3`,
  `langchain-ollama==1.1.0`) are exact on purpose; `create_agent`, the middleware hook names
  and `ToolStrategy` all moved during the 1.0 line. Lab 20 is the refresh drill: bump, run
  the suite, read what broke.

## Questions you should be able to answer

- **When did you last use LangChain, and for what?** Building a RAG study assistant with two
  separate implementations: an LCEL pipeline (retrieve, then one structured-output
  generation call) as a baseline, and a `create_agent`-based tool-calling agent with custom
  and built-in middleware for guardrails.
- **What's the difference between LCEL and `create_agent`?** LCEL composes runnables into a
  fixed pipeline that runs once through; `create_agent` runs a model-driven loop (call tools,
  observe results, decide whether to continue) configured with middleware hooks at fixed
  points in that loop, and returns a compiled LangGraph graph.
- **What did LangChain 1.0 change?** Legacy chains, several retrievers, the indexing API and
  community exports moved out of core LangChain into `langchain-classic`; the modern
  `create_agent` API replaced the older agent constructors.
- **What's LangChain middleware, concretely?** Either a node-style hook
  (`before_agent`/`before_model`/`after_model`/`after_agent`) that runs at a fixed point and
  returns a dict of state updates, or a wrap-style hook (`wrap_model_call`/`wrap_tool_call`)
  that wraps a call and decides whether the handler runs zero times (short-circuit), once, or
  more than once.
- **How do you stop an agent from looping?** `ToolCallLimitMiddleware` for a named tool and
  `ModelCallLimitMiddleware` with `exit_behavior="error"` for model calls; the graph's own
  recursion limit (9,999 as compiled by `create_agent`) is not a budget. Catch the limit
  error and return a structured failure rather than a traceback.
- **Where do the input checks run, and why there?** In `before_agent`, before the first model
  call: a block jumps to `end` and costs zero model calls, and a redaction replaces the user's
  message in state by returning a `HumanMessage` with the same id. Checking after the model
  has seen the text would be too late for both.
- **How does the model's output become a typed object in `lc-agent`?** `ToolStrategy(Answer)`
  adds an `Answer` tool; when the model calls it, `result["structured_response"]` is the
  object. When it answers in prose instead (common on a small local model), one
  `with_structured_output(Answer, method="json_schema")` call structures the draft, and the
  same citation checks run on the result.
- **Have you hit a case where a framework feature didn't work the way the docs implied on a
  local model?** Yes: `tool_choice` is accepted by `ChatOllama`/`create_agent` but silently
  has no effect against Ollama, since `bind_tools` doesn't forward it on that backend; the
  system prompt has to ask for the final tool call instead.
- **Why rebuild the agent on every call?** The tool and the middleware close over the
  `RunState` of that question (verdicts, usage, retrieved chunks); building once would share
  mutable state across questions. Compiling the small graph costs far less than a model call.
- **How do you count model calls and tokens across middleware?** `wrap_model_call` runs
  around every model round trip; count one call there and read `usage_metadata` off each
  `AIMessage` in the response. Tool calls are counted inside the tool, where the engine can
  also record who asked for the search.
- **What is `include_raw=True` for?** It makes `with_structured_output` return `{"raw",
  "parsed", "parsing_error"}` instead of raising on a parse failure, so the failure is data
  the retry loop can feed back to the model as the next message.
- **How would you stream a chain that ends in structured output?** Not through
  `with_structured_output(include_raw=True)`: its fallback-wrapped parser collects the whole
  output. Bind the schema on the model (`llm.bind(format=...)`), stream the tokens, and parse
  the complete text afterwards; the parsed object still goes through the citation check.
- **Why would you use a plain LCEL chain instead of an agent for a RAG use case?** When the
  steps are fixed (always retrieve, then always generate) and you want full control over
  retry behavior in your own code rather than delegating "should I call a tool again" to the
  model; it's also a useful floor to compare an agentic implementation's cost and behavior
  against.
- **How do LangChain's spans show up in a trace, and what is the catch?** The OpenInference
  instrumentor records every runnable, with the prompt and completion token counts and the
  messages on the `ChatOllama` span. LangGraph nodes it records from callbacks are not the
  active OpenTelemetry span, so spans the application opens inside a node attach to the
  nearest real parent; line them up by start time.
