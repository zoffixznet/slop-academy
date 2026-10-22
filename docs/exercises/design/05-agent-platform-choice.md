# Design 05: An agent platform choice across four frameworks

"Which framework" is a requirements question wearing a popularity contest's clothes. The
answer that holds up is a matrix: for each thing the product must do, what does each
framework give you, what do you build yourself, and what does it cost to leave. This
repository built the same agent in LangChain, LangGraph, PydanticAI and Google ADK behind one
interface, so the comparison can be read from code rather than from documentation claims.

## The prompt

> Your team is building a support agent that answers from documentation with citations,
> calls five internal tools (three reads, two writes), must pause for a human approval before
> either write runs, must resume a conversation after a deploy or a crash (an approval can
> take hours), streams tokens to the UI, returns typed results to downstream services, and
> must run on two model providers: a hosted one and a self-hosted one. Choose between
> LangChain's `create_agent`, LangGraph, PydanticAI and Google ADK, justify the choice against
> each requirement, and say what you would build around it and how you would get out if you
> had to.

**Constraints.**

- Durability: conversation state must survive process restarts; an approval may arrive
  hours later, from a different process than the one that asked.
- Streaming of tokens to the UI; typed, validated outputs to the services that consume them;
  the same code on a hosted provider and a self-hosted model server.
- Testability: the agent loop, the approval flow and the tool errors must be unit-tested
  without a model and in CI without a GPU.
- Observability: OpenTelemetry spans to the company's existing collector, including model
  calls, tool calls and the pause.
- Team and horizon: six engineers, Python, some LangChain experience, no Google Cloud; the
  system is maintained for at least 18 months through framework releases that move fast.
- Bounds: a hard limit on model calls and tool calls per turn, so a confused model cannot run
  up a bill or a wait.

## What a good answer must cover

- A requirements matrix, filled from evidence: for durable state, pausing and resuming,
  streaming, structured output, tools and argument validation, retries and limits, provider
  abstraction, testing with fakes, and tracing, what each framework provides natively, what
  the team builds, and where the known sharp edges are.
- Durability and pause as one problem: the checkpointer and thread id model (LangGraph),
  session and event services (ADK), message history the team persists (PydanticAI),
  `create_agent` running on LangGraph's runtime with a checkpointer; and the replay rule that
  a node interrupted for approval re-runs from its start on resume, so nothing with side
  effects or cost may sit before the pause.
- Human approval before a write: an interrupt with a payload and a resume with a decision,
  an idempotency key on the write so a double resume cannot double-execute, and what the
  approval UI needs from the checkpoint.
- Structured output across two providers: constrained JSON decoding where the provider offers
  it, tool-based output where it does not, prompted JSON as the last resort, a structuring
  call after prose as the fallback, with the modes measured rather than assumed.
- Tool definition, argument validation and the tool-gating hook each framework exposes, and
  where the authorisation check lives (not in the prompt).
- Bounds: request limits, tool-call limits, recursion limits and output retries, and the
  worst-case number of calls one turn can cost.
- Provider abstraction and its leaks: which per-request options reach the self-hosted server
  on each framework's API path (context length and keep-alive do not on an OpenAI-compatible
  path), and model profiles chosen by name prefix.
- Testing: scripted fake chat models, a test model that calls every tool, in-memory
  checkpointers, running the graph to the interrupt and asserting on the checkpoint.
- Observability: native OpenTelemetry versus an instrumentor per framework, and whether the
  pause is visible as a span.
- The exit plan: a framework-free domain layer (retriever, tools, guardrails, schemas) and a
  thin orchestration layer, so a migration is a port of the loop with the evals as the proof
  that behaviour held; and the decision criteria that would trigger it.

## Trade-offs a strong candidate names

- Explicit control flow against boilerplate: a graph with named nodes and typed state is
  inspectable and resumable, and every node is code you own.
- Typed agents with validation-driven retries and the best fakes against building persistence
  and pausing yourself.
- A managed runtime with sessions, events, a dev UI and a deploy path against reading its
  source to learn what the loop does, a Gemini-first model story, and glue code around its
  structured output.
- The fastest start (`create_agent` with middleware, including a human-in-the-loop
  middleware) against control over the state shape when the approval flow stops being the
  default one.
- One framework against two composed: typed agents inside graph nodes is a real option and a
  second dependency to keep in step.
- Dependency churn: pins, a refresh routine, and the cost of a breaking release across 18
  months; the repository's own pin bump is a lab for a reason.
- Lock-in against ergonomics: the more a framework's abstractions reach into the domain
  (its message types in your schemas, its tool decorators on your functions), the more a
  migration costs.
- A local model's habits: skipping the tool, answering in prose instead of calling the output
  tool, breaking JSON; the framework that handles these best for your model is the one to
  measure, not assume.
- No framework at all: five tools and one approval flow is within reach of a plain loop and a
  database, and then streaming, retries, limits, tracing and fakes are all yours.
- The team: six engineers with LangChain experience are a fact about the system.

## How this repository's design relates

The repository is the matrix with the cells filled in by code.
[Framework comparison](../../field-guide/framework-comparison.md) lines the four up row by
row, each cell pointing at the file and symbol, and ends with a short "choosing between them";
the [design rationale](../../design-rationale.md) explains the shared interface that makes the
comparison fair. The screener is the durable, pausing graph the exercise asks about.

- **The thin interface.** `src/slop_academy/engines/base.py:Engine` has one required method
  and a `src/slop_academy/engines/base.py:Engine.stream` hook;
  `src/slop_academy/engines/base.py:REGISTRY` names the five implementations, and
  `src/slop_academy/engines/common.py:RunState` keeps the bookkeeping and the guard calls
  outside every framework. That is the exit plan in code, and lab
  [31](../../labs/31-framework-migration.md) measures a port across it.
- **Durable pause and resume.** `src/slop_academy/screener/graph.py:build_graph` compiles the
  screener with a SQLite checkpointer keyed by thread id
  (`src/slop_academy/screener/graph.py:session_config`), and
  `src/slop_academy/screener/graph.py:_build_graph_def.ask` calls `interrupt()` with a payload
  after nothing but a side-effect-free reconstruction from state, with the comment that says
  why. `src/slop_academy/screener/session.py:ScreenerSession.resume` reopens a session from
  another process. Lab [15](../../labs/15-human-in-the-loop-tool-approval.md) builds the tool
  approval in all four frameworks and lab [14](../../labs/14-agent-memory.md) separates
  session state from long-term stores.
- **LangGraph as an engine.** `src/slop_academy/engines/langgraph_rag.py:LangGraphEngine`
  with `src/slop_academy/engines/langgraph_rag.py:_build_graph`, bounded by
  `src/slop_academy/engines/langgraph_rag.py:MAX_REWRITES` and
  `src/slop_academy/engines/langgraph_rag.py:RECURSION_LIMIT`.
- **PydanticAI.** `src/slop_academy/engines/pydantic_ai.py:_build_agent` with the
  `src/slop_academy/engines/pydantic_ai.py:_build_agent.validate_output` validator,
  `src/slop_academy/engines/pydantic_ai.py:_REQUEST_LIMIT` and
  `src/slop_academy/engines/pydantic_ai.py:_TOOL_CALLS_LIMIT` as usage limits, and a prose
  path when the local model does not call the output tool. `tests/test_engine_pydantic_ai.py`
  shows its fakes.
- **Google ADK.** `src/slop_academy/engines/adk/agent.py:build_agent` (tool, callbacks) and
  `src/slop_academy/engines/adk/agent.py:build_workflow` (the graph runtime with a validate
  node), `src/slop_academy/engines/adk/engine.py:ADKEngine` around them. The failure-modes
  page records the `output_schema` glue problem that crashed 40 of 40 cases in a lab run.
- **LangChain `create_agent`.** `src/slop_academy/engines/lc_agent.py:LCAgentEngine` with
  `src/slop_academy/engines/lc_agent.py:GuardrailMiddleware` as the hook mechanism and
  `src/slop_academy/engines/lc_agent.py:LCAgentEngine._structure_prose` as the structuring
  fallback when the model answers in prose.
- **Providers.** `src/slop_academy/llm.py:langchain_chat_model`,
  `src/slop_academy/llm.py:pydantic_ai_model` and `src/slop_academy/llm.py:adk_model` build
  the same model for three APIs, and `src/slop_academy/llm.py:DERIVED_TAG_BASES` is the
  profile-by-name-prefix leak. The [VRAM budget](../../field-guide/vram-budget.md) page lists
  which per-request options reach the server on which path. Lab
  [17](../../labs/17-provider-swap.md) runs every engine on a hosted model.
- **Tracing.** `src/slop_academy/tracing.py:_instrument_frameworks` attaches an OpenInference
  instrumentor per framework (and PydanticAI's own OpenTelemetry support);
  `tests/test_tracing.py:test_every_engine_emits_app_and_framework_spans` is the test the
  exercise's observability requirement would keep.
- **Fakes.** `tests/fakes.py:FakeStructuredChat` scripts a LangChain model; the ADK and
  PydanticAI engine tests show the other two shapes.
- **Measured habits.** The [failure-modes catalogue](../../field-guide/failure-modes.md): the
  local model skipped the search tool in 15% of PydanticAI cases and 30% of `create_agent`
  cases; alternative output modes failed 29 to 40 of 40 cases. Labs
  [21](../../labs/21-structured-output-modes.md) and
  [26](../../labs/26-tool-calling-reliability.md) are the measurements; lab
  [16](../../labs/16-streaming.md) wires streaming through every framework and lab
  [20](../../labs/20-dependency-refresh.md) is the pin bump.

The [solution note](solutions/05-agent-platform-choice.md) makes one choice and defends it
per requirement. Write yours first.
