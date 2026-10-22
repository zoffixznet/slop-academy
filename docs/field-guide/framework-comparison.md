# Framework comparison: LangChain, LangGraph, PydanticAI and Google ADK

The five engines answer the same question through the same `Engine` interface, the same
`RunState`, the same guardrails and the same citation check
(`src/slop_academy/engines/common.py:RunState`). What differs is the framework underneath, so
this repository is a controlled experiment in how four frameworks do the same jobs. This page
lines them up feature by feature, as they are used here:

| Framework | Where it runs in this repository |
|---|---|
| LangChain | The `chain` engine (LCEL) and the `lc-agent` engine (`create_agent` with middleware) |
| LangGraph | The `langgraph` engine (corrective RAG) and the mock screener (checkpointed, interruptible) |
| PydanticAI | The `pydantic-ai` engine and the eval judge |
| Google ADK | The `adk` engine: an `Agent` inside a 2.x `Workflow`, also served by `adk web` |

Every cell names the code that shows it. `src/...:Name` is a symbol in this repository
(dotted for methods and nested functions); a path without `src/`, such as
`langgraph/types.py:interrupt`, is a file inside the installed package. The package pointers
were read against `langchain==1.4.1`, `langchain-core==1.6.3`, `langgraph==1.2.11`,
`pydantic-ai-slim==2.31.1`, `pydantic-evals==2.31.1` and `google-adk==2.9.1`; a test checks
that every pointer still resolves and that those are the installed versions, so a dependency
bump that moves something fails loudly instead of leaving this page wrong. "Not used here"
means the framework has it and the repository does not wire it in; the lab named in the
details section is where you do.

## The matrix

| Feature | LangChain | LangGraph | PydanticAI | Google ADK |
|---|---|---|---|---|
| State and sessions | No run state in LCEL: a dict flows through `RunnablePassthrough.assign` (`src/slop_academy/engines/chain.py:ChainEngine.__init__`); `create_agent` keeps a message list, `langchain/agents/middleware/types.py:AgentState` | Typed `src/slop_academy/engines/langgraph_rag.py:GraphState`, run-scoped deps outside it via `context_schema` (`src/slop_academy/engines/langgraph_rag.py:RunContext`); a session is a `thread_id` (`src/slop_academy/screener/graph.py:session_config`) | No state object: a typed deps dataclass per run (`src/slop_academy/engines/pydantic_ai.py:Deps`) read through `pydantic_ai/_run_context.py:RunContext`; the message history is the state | A `SessionService` owns sessions, events and state (`google/adk/sessions/in_memory_session_service.py:InMemorySessionService`); one fresh session per question (`src/slop_academy/engines/adk/engine.py:ADKEngine._events`) |
| Human-in-the-loop | Middleware that interrupts before chosen tool calls, `langchain/agents/middleware/human_in_the_loop.py:HumanInTheLoopMiddleware` (needs a checkpointer; not used here) | `interrupt()` inside a node (`src/slop_academy/screener/graph.py:_build_graph_def.ask`), resumed with `Command(resume=...)` (`src/slop_academy/screener/session.py:ScreenerSession.answer`) | Tools marked `requires_approval` end the run with `pydantic_ai/_deferred.py:DeferredToolRequests`; you resume with the results (not used here) | Tool confirmation, `google/adk/agents/context.py:Context.request_confirmation`, and `google/adk/tools/long_running_tool.py:LongRunningFunctionTool` (not used here) |
| Streaming | `langchain_core/runnables/base.py:Runnable.stream`, `Runnable.astream_events`; the chain streams its schema-bound model call and parses after the stream (`src/slop_academy/engines/streaming.py:stream_structured`), because `with_structured_output` wraps its parser in a fallback that buffers | Stream modes on `langgraph/pregel/main.py:Pregel.stream` (updates, messages, custom); the RAG engine streams `messages` and `updates` (`src/slop_academy/engines/langgraph_rag.py:LangGraphEngine.stream`), the lc-agent engine `messages` and `values` (`src/slop_academy/engines/lc_agent.py:LCAgentEngine.stream`) | `pydantic_ai/agent/abstract.py:AbstractAgent.run_stream` stops at the first final result; `pydantic_ai/agent/abstract.py:AbstractAgent.run_stream_events` runs the graph to completion (`src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine.stream`) | Events always stream from `Runner.run_async`; token partials need `google/adk/agents/_streaming_mode.py:StreamingMode` SSE (`src/slop_academy/engines/adk/engine.py:ADKEngine.stream`). Async-only, like PydanticAI's: `src/slop_academy/engines/streaming.py:drive` bridges both to the synchronous engines |
| Structured output modes | `with_structured_output` method `json_schema`, `function_calling` or `json_mode` (`src/slop_academy/engines/chain.py:ChainEngine.structured_method`); agents use `ToolStrategy` or `ProviderStrategy` (`src/slop_academy/engines/lc_agent.py:LCAgentEngine.response_format`) | None of its own: nodes use LangChain's `with_structured_output` (`src/slop_academy/engines/langgraph_rag.py:DocGrade`, `src/slop_academy/screener/graph.py:_structured_call`) | `ToolOutput`, `NativeOutput`, `PromptedOutput` and unions with `str` (`src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine.output_type`, `src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine.structurer_output_type`) | `google/adk/agents/llm_agent.py:LlmAgent.output_schema`, deliberately unset here: the JSON shape is prompted (`src/slop_academy/engines/common.py:ANSWER_FORMAT_HINT`) and parsed in `src/slop_academy/engines/adk/agent.py:build_workflow.validate` |
| Tool definition and validation | A typed, docstringed function becomes a `langchain_core/tools/structured.py:StructuredTool` (`src/slop_academy/engines/lc_agent.py:LCAgentEngine._search_docs_tool`); bad arguments return to the model via `langgraph/prebuilt/tool_node.py:_default_handle_tool_errors` | No tool in the RAG graph: retrieval is a deterministic node (`src/slop_academy/engines/langgraph_rag.py:LangGraphEngine._retrieve_node`); agent tools run in `langgraph/prebuilt/tool_node.py:ToolNode` | `@agent.tool` with `RunContext[Deps]`, arguments validated by pydantic, guard rejections raised as `ModelRetry` (`src/slop_academy/engines/pydantic_ai.py:_build_agent.search_docs`) | A plain function becomes `google/adk/tools/function_tool.py:FunctionTool`; arguments checked in `src/slop_academy/engines/adk/agent.py:build_agent.before_tool_callback`, whose returned dict replaces the call |
| Retries | A Python loop with errors kept as data by `include_raw=True` (`src/slop_academy/engines/chain.py:ChainEngine.answer`); `langchain/agents/middleware/model_retry.py:ModelRetryMiddleware` for transient errors (not used here) | A retry is an edge (`src/slop_academy/engines/langgraph_rag.py:LangGraphEngine._route_validate`), bounded by `src/slop_academy/engines/langgraph_rag.py:RECURSION_LIMIT`; `langgraph/types.py:RetryPolicy` for exceptions (not used here) | `ModelRetry` from the output validator (`src/slop_academy/engines/pydantic_ai.py:_build_agent.validate_output`) against the `retries={"output": n}` budget; `pydantic_ai/exceptions.py:ModelRetry` | The workflow routes back to the agent (`src/slop_academy/engines/adk/agent.py:build_workflow.validate`); `google/adk/plugins/reflect_retry_tool_plugin.py:ReflectAndRetryToolPlugin` for tool errors (not used here) |
| Memory | `create_agent` takes a checkpointer and a store (`langchain/agents/factory.py:create_agent`), neither passed here (`src/slop_academy/engines/lc_agent.py:LCAgentEngine._build_agent`); `langchain/agents/middleware/summarization.py:SummarizationMiddleware` trims long histories | Thread memory is the checkpointer, cross-thread memory an optional store (`src/slop_academy/screener/graph.py:build_graph`, `langgraph/store/base/__init__.py:BaseStore`) | `message_history` in, `result.all_messages()` out, persisted with `pydantic_ai/messages.py:ModelMessagesTypeAdapter`; each run starts empty here (`src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine.answer`) | Session state, plus a separate `google/adk/memory/in_memory_memory_service.py:InMemoryMemoryService` searched by `google/adk/tools/load_memory_tool.py:load_memory` (not used here) |
| Tracing hooks | The callback system (`langchain_core/callbacks/base.py:BaseCallbackHandler`), turned into OpenTelemetry spans by the LangChain instrumentor in `src/slop_academy/tracing.py:_instrument_frameworks` | The same callbacks: every node is a chain run (`src/slop_academy/tracing.py:_instrument_frameworks`; `tests/test_tracing.py:test_screener_step_span_wraps_the_graph`) | Native OpenTelemetry through `Agent.instrument_all` and `pydantic_ai/models/instrumented.py:InstrumentationSettings` (`src/slop_academy/tracing.py:_instrument_frameworks`) | Built-in OpenTelemetry spans (`google/adk/telemetry/tracing.py:trace_call_llm`), plus the ADK and LiteLLM instrumentors; plugins (`google/adk/plugins/base_plugin.py:BasePlugin`) see every event |
| Eval support | LangSmith's `langsmith/evaluation/_runner.py:evaluate` (a hosted service; not used here); this repository evaluates every engine from outside through `src/slop_academy/evals/runner.py:run_eval` | As LangChain; the node path an eval row records comes from `src/slop_academy/engines/common.py:RunState.step` | pydantic-evals is the harness here: `pydantic_evals/dataset.py:Dataset`, `src/slop_academy/evals/evaluators.py:RetrievalMetrics`, and the judge is a PydanticAI agent (`src/slop_academy/evals/judge.py:build_judge_agent`) | `google/adk/evaluation/agent_evaluator.py:AgentEvaluator` scores trajectories and final responses from eval sets (`adk eval`; not used here) |
| Testing with fakes | `FakeMessagesListChatModel` subclasses: `tests/fakes.py:FakeStructuredChat`, `tests/test_engine_lc_agent.py:FakeToolCallingChat` | The same LangChain fakes drive the nodes; the shape is testable with no model at all (`src/slop_academy/engines/langgraph_rag.py:mermaid`) | `pydantic_ai/models/function.py:FunctionModel` and `pydantic_ai/models/test.py:TestModel`, with `pydantic_ai/models/__init__.py:ALLOW_MODEL_REQUESTS` off in `tests/conftest.py:_isolated_env` | A scripted `google/adk/models/base_llm.py:BaseLlm` subclass, `tests/test_engine_adk.py:ScriptedAdkModel` |
| Deployment story | No server of its own in use: the FastAPI app wraps every engine (`src/slop_academy/web/app.py:create_app`) | A compiled graph with a checkpointer is the unit LangGraph Server deploys (`src/slop_academy/screener/graph.py:build_graph`); the client is `langgraph_sdk/_async/client.py:get_client` (server not installed) | `pydantic_ai/agent/__init__.py:Agent.to_web`, `pydantic_ai/ui/ag_ui/_adapter.py:AGUIAdapter`, and durable runs via `pydantic_ai/durable_exec/temporal/_agent.py:TemporalAgent` (not used here) | `adk web` and `adk api_server` load `src/slop_academy/engines/adk/web/slop_study/agent.py:root_agent`; `google/adk/cli/cli_deploy.py:to_cloud_run` deploys |
| Guardrail hook points | Plain code around the chain (`src/slop_academy/engines/chain.py:ChainEngine.answer`); agent middleware (`src/slop_academy/engines/lc_agent.py:GuardrailMiddleware.before_agent`, `src/slop_academy/engines/lc_agent.py:GuardrailMiddleware.after_model`) | Guards are nodes (`src/slop_academy/engines/langgraph_rag.py:LangGraphEngine._input_guard_node`, `src/slop_academy/engines/langgraph_rag.py:LangGraphEngine._output_guard_node`) | Input guard before `agent.run` by choice, tool-argument checks in the tool, citations in the output validator (`src/slop_academy/engines/pydantic_ai.py:_build_agent.validate_output`) | Native callbacks (`src/slop_academy/engines/adk/agent.py:build_agent.before_model_callback`, `src/slop_academy/engines/adk/agent.py:build_agent.after_model_callback`) and a guard node (`src/slop_academy/engines/adk/agent.py:build_workflow.guard_input`) |
| When the model misbehaves | Prose instead of the Answer tool: one constrained call structures it (`src/slop_academy/engines/lc_agent.py:LCAgentEngine._structure_prose`); a schema never met ends in `src/slop_academy/engines/common.py:RunState.schema_failure` | An unparseable grade counts as "nothing relevant" and quietly triggers rewrites (`src/slop_academy/engines/langgraph_rag.py:LangGraphEngine._grade_node`); a broken loop raises `langgraph/errors.py:GraphRecursionError` | Exhausted retries raise `pydantic_ai/exceptions.py:UnexpectedModelBehavior`, tool loops `UsageLimitExceeded`; both caught in `src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine.answer` | Nothing enforces the JSON, so fences are stripped (`src/slop_academy/engines/adk/agent.py:_strip_code_fence`) and parse errors become a retry route; LiteLLM repairs tool-call JSON (`google/adk/models/lite_llm.py:_parse_tool_call_arguments`) |

## Row by row

### State and sessions

LCEL has no notion of a run: the `chain` engine pushes a dict through
`RunnablePassthrough.assign` and keeps its own bookkeeping on `RunState`, passed in the input
dict. `create_agent` compiles a small LangGraph graph whose state is `AgentState` (messages
plus the structured response). The `lc-agent` engine rebuilds that graph on every question
(`src/slop_academy/engines/lc_agent.py:LCAgentEngine._build_agent`), because its tool and
middleware close over the run.

LangGraph makes state explicit and typed (`GraphState`), merges each node's returned dict
into it, and keeps run-scoped dependencies out of it with `context_schema`, so state stays
serialisable. A session exists only once you compile with a checkpointer: the screener keys
its checkpoints by `thread_id`, one per session.

PydanticAI has no state object at all. Dependencies arrive through `deps_type` and
`RunContext`, and anything conversational is the message list you pass back in.

ADK is the most opinionated: a `Runner` always works against a `SessionService`, every
step is an `Event` appended to the session, and state changes travel as `state_delta` on
those events. The engine still creates a throwaway session per question, so the engines stay
comparable.

### Human-in-the-loop

Only LangGraph's version is wired in: the screener's `ask` node calls `interrupt(payload)`,
the run stops with the payload in `__interrupt__`, and `Command(resume=text)` on the same
thread continues it. On resume the interrupted node runs again from its top, which is why the
`ask` node does nothing expensive before `interrupt()`
(`tests/test_screener.py:test_interrupt_then_resume_in_a_fresh_graph_object_continues_the_session`).
LangChain's middleware is that same mechanism packaged for tool calls. PydanticAI ends the
run with a `DeferredToolRequests` output and expects a new run with `deferred_tool_results`:
no checkpointer, you persist the messages. ADK pauses on a confirmation request from a tool
and resumes from the session. [Lab 15](../labs/15-human-in-the-loop-tool-approval.md) builds
tool approval in all four; [lab 7](../labs/07-adk-workflow-screener.md) rebuilds the screener
in ADK.

### Streaming

Every engine streams "in the loosest sense": `Engine.stream` yields only the final result,
and the web app streams progress lines around it. The four token paths are different
shapes: LangChain streams events from any runnable, LangGraph multiplexes several stream
modes from one run, PydanticAI streams the output once the model commits to it (with
structured output, partial objects validated as they grow), and ADK already streams events
and adds token partials with `StreamingMode.SSE`. [Lab 16](../labs/16-streaming.md) wires
each one into `Engine.stream`; [lab 9](../labs/09-fastapi-streaming.md) serves the stream.

### Structured output modes

The same schema can be requested three ways: the provider's JSON schema (constrained
decoding on Ollama), a tool whose arguments are the schema, or instructions in the prompt.
LangChain and PydanticAI expose all three by name; LangGraph inherits LangChain's; ADK has
`output_schema` but this repository leaves it unset, because with tools in the request
Ollama does not enforce the schema, and a prompted shape validated by the workflow is an
honest guarantee where the unenforced schema is not. Read the comment at the end of
`src/slop_academy/engines/adk/agent.py:build_agent`, then
[lab 21](../labs/21-structured-output-modes.md), which measures the modes against each other,
and the [structured output page](structured-output.md).

### Tool definition and validation

All four turn a typed Python function plus its docstring into a JSON schema the model sees;
they differ in what happens to a bad call. LangChain's `ToolNode` returns argument
validation errors to the model as a tool message but lets an exception from the tool body
propagate. PydanticAI validates arguments with pydantic and lets the tool itself raise
`ModelRetry`, which reaches the model as a retry prompt and counts against a budget. ADK's
`FunctionTool` reports missing arguments back as an `{"error": ...}` result, and a
`before_tool_callback` that returns a dict replaces the call entirely, which is how the
`adk` engine rejects injected queries. The `lc-agent` engine has no argument check on
`search_docs` at all; `wrap_tool_call` on the middleware is where one would go.
[Lab 26](../labs/26-tool-calling-reliability.md) measures how often each model calls the tool
correctly.

### Retries

Two different things share the word. Validation retries (the model's output was wrong, so
tell it why and ask again) are written out here in all four styles: a loop in Python, an
edge in a graph, an exception the framework catches, and a workflow route. Transport retries
(timeouts, rate limits) are a framework feature in three of them and unused on the Ollama
paths here (the OpenAI SDK's own default of two retries under PydanticAI is switched off in
`llm.py`); [lab 18](../labs/18-production-concerns.md) adds them. Both kinds need a bound:
count the attempts in state, cap the graph's recursion, or set usage limits
(`src/slop_academy/engines/pydantic_ai.py:_REQUEST_LIMIT`).

### Memory

Short-term memory is the conversation of one session; long-term memory survives across
sessions. LangGraph separates them cleanly (checkpointer per thread, store shared by all
threads) and `create_agent` inherits both. PydanticAI leaves both to you. ADK has the same
split as session state versus a memory service the agent searches with a tool. Every engine
here answers one question with no memory, deliberately, so evals measure the engine and not
its history. [Lab 14](../labs/14-agent-memory.md) adds both kinds.

### Tracing hooks

One OpenTelemetry provider collects everything (`src/slop_academy/tracing.py`), and every
engine's `answer()` runs inside one `engine.answer` span added by
`src/slop_academy/engines/base.py:_traced`. Underneath, LangChain and LangGraph report
through callbacks translated by an instrumentor, PydanticAI and ADK emit OpenTelemetry
natively. Expect the trees to look different for the same question: the
[walkthroughs](walkthroughs/README.md) show all five side by side, and
[lab 8](../labs/08-opentelemetry-tracing.md) uses them to find a real inefficiency.

### Eval support

The harness here is framework-neutral on purpose: pydantic-evals drives `Engine.answer`, so
every engine is scored by the same evaluators and the same judge. Each framework's own eval
story pulls in a direction: LangSmith towards a hosted dataset and experiment store, ADK
towards trajectory matching (did the agent call the expected tools in the expected order),
pydantic-evals towards code-defined datasets and evaluators. See the
[evals page](evals.md), [lab 11](../labs/11-ragas-or-deepeval.md) for a second library, and
the [pydantic-evals reading guide](reading-the-source/pydantic-evals.md).

### Testing with fakes

The deciding question is where the fake plugs in. LangChain and LangGraph take any chat
model, so a scripted message list is enough, but the fake must implement whatever the engine
calls (`with_structured_output`, `bind_tools`). PydanticAI ships the best tools for this:
`FunctionModel` sees the real request (tools, output schema) and scripts a reply, and
`ALLOW_MODEL_REQUESTS = False` turns any forgotten real model into a test failure. ADK's
contract is `BaseLlm.generate_content_async`, so a fake is a subclass that replays
`LlmResponse` objects.

### Deployment story

LangChain and PydanticAI are libraries: you deploy your own web app around them (here, one
FastAPI app and a job queue, described in the [serving layer page](serving-layer.md)), though
PydanticAI also ships a chat UI, protocol adapters and durable-execution wrappers. LangGraph
and ADK each come with a server: LangGraph Server runs compiled graphs with persistence and
background runs, and ADK's CLI serves agents locally (`make adk-web`) and deploys them to
Google Cloud. The trade is the usual one: a vendor's server gives you sessions, streaming
and a UI for free and ties your deployment to its model of a run.

### Guardrail hook points

The guard checks are shared (`src/slop_academy/guardrails/checks.py`); where they attach is
the framework's personality. A pipeline puts them in plain code, a graph makes them nodes
you can see in the diagram, PydanticAI puts them in tools and validators, and ADK and
LangChain's agents use callbacks and middleware that can short-circuit the model call. The
[guardrails page](guardrails-and-safety.md) lists every check at every hook.

### When the model misbehaves

Small local models misbehave in predictable ways: answering in prose when a tool call was
expected, skipping the search, wrapping JSON in a code fence, emitting malformed tool-call
JSON, looping on tool calls. The engines show four philosophies. LangChain hands you the raw
message and the parse error (`include_raw=True`) and leaves the decision to you. LangGraph
does whatever the edges say, which includes silently treating a failed grading call as weak
retrieval: a bug here looks like a retrieval problem in the metrics. PydanticAI raises typed
exceptions once its budgets run out, so the failure is loud and specific. ADK, without an
enforced schema, gives you text and makes validation your job. Every engine ends in one of
the same structured outcomes (`answered`, `refused`, `blocked`, `error`), so these
differences show up in eval reports as rates, not crashes; connection and timeout errors from
any framework are mapped to the same user-facing errors by
`src/slop_academy/llm.py:classify_error`.

## Choosing between them

- A fixed pipeline with one model call: LCEL, or no framework. Nothing here needs a graph.
- Explicit control flow, bounded loops, pausing for a person, durable sessions: LangGraph.
  It costs boilerplate and makes the flow inspectable.
- Typed agents, validation-driven retries and the best test fakes: PydanticAI. You build
  persistence and pausing around it yourself.
- A managed runtime with sessions, events, a dev UI and a deploy path, especially on Google
  Cloud or with Gemini: ADK. Its loop and its callbacks are the API; expect to read its
  source ([reading guide](reading-the-source/google-adk.md)).

## Questions to answer

1. The screener's `ask` node runs again on resume. What breaks if it called the model
   before `interrupt()`, and how do the other three frameworks avoid the same problem?
2. Why does the `adk` engine leave `output_schema` unset while the `chain` engine relies on
   `json_schema`, and what would you measure to decide whether that is still the right call
   for a different model?
3. A failed grading call in the `langgraph` engine looks like weak retrieval. Which eval
   metric would move, and what would you add so the two are told apart?
4. Which of the four would you pick to add human approval before a destructive tool runs, in
   a service that must survive a restart mid-approval, and what does each alternative make
   you build yourself?
5. If you added transport retries to the `pydantic-ai` engine (lab 18), how many model calls
   could one bad question cost in the worst case, given its output retry budget, its usage
   limits and the prose-structuring fallback?
