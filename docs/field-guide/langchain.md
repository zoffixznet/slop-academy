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
(`wrap_model_call`, `wrap_tool_call`). LangChain 1.0 moved legacy chains, several retrievers
and the indexing API into a separate `langchain-classic` package; this project depends only
on `langchain-core` LCEL primitives, `langchain-text-splitters`, `langchain-ollama`, and
`langchain-qdrant`, not `langchain-classic`.

## Where this repo uses it

### LCEL, in the `chain` engine

`src/slop_academy/engines/chain.py` is the LCEL baseline: guard input, retrieve, one
structured-output generation, validate. The retrieval pipeline is itself a small LCEL
composition, kept that way on purpose (the module says it can be "inspected, batched and
streamed like any other runnable"):

```python
self.prepare: Runnable = RunnablePassthrough.assign(
    retrieved=RunnableLambda(lambda x: x["run"].set_retrieved(self.rt.retriever.search(x["question"])))
) | RunnablePassthrough.assign(
    context=RunnableLambda(lambda x: format_context(x["retrieved"]))
)
```

and the generation step is a `ChatPromptTemplate` piped into
`llm.with_structured_output(Answer, method="json_schema", include_raw=True)`. This is the
"retrieve then generate, no agent loop" version of the study agent; every other engine adds
a loop (an agentic tool call, a graph with conditional edges) around the same underlying
idea.

### `create_agent`, in `lc-agent`

`src/slop_academy/engines/lc_agent.py` builds the same study agent with LangChain 1.x's
`create_agent(model, tools=[search_docs], middleware=[...], response_format=ToolStrategy(Answer))`.
Middleware does the framework-native guardrail wiring: `GuardrailMiddleware` (defined in the
same file) implements `before_agent` (input guard, jumps to `end` on a block via
`hook_config(can_jump_to=["end"])`, and otherwise replaces the user's message with the
redacted text by returning a `HumanMessage` with the same id), `after_model` (canary scan), and `wrap_model_call`
(usage counting), stacked alongside LangChain's built-in `PIIMiddleware("email",
strategy="redact", apply_to_input=True)` and a second `PIIMiddleware` for credit cards. See
the guardrails field guide page for how these middleware hooks compare with the other
engines' native hook points.

### Text splitting and Ollama integration, shared by every engine

`src/slop_academy/corpus/chunk.py` uses `langchain_text_splitters`' `MarkdownHeaderTextSplitter`
and `RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, ...)`, independent of
which engine later answers a question. `src/slop_academy/llm.py`'s `langchain_chat_model()`
builds `ChatOllama` for every LangChain-based engine (`chain`, `langgraph`, `lc-agent`), the
screener graph and `slop eval synth`; the eval judge is a PydanticAI agent instead.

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

## Questions you should be able to answer

- **When did you last use LangChain, and for what?** Building a RAG study assistant with two
  separate implementations: an LCEL pipeline (retrieve, then one structured-output
  generation call) as a baseline, and a `create_agent`-based tool-calling agent with custom
  and built-in middleware for guardrails.
- **What's the difference between LCEL and `create_agent`?** LCEL composes runnables into a
  fixed pipeline that runs once through; `create_agent` runs a model-driven loop (call tools,
  observe results, decide whether to continue) configured with middleware hooks at fixed
  points in that loop.
- **What did LangChain 1.0 change?** Legacy chains, several retrievers, the indexing API and
  community exports moved out of core LangChain into `langchain-classic`; the modern
  `create_agent` API replaced the older agent constructors.
- **What's LangChain middleware, concretely?** Either a node-style hook
  (`before_agent`/`before_model`/`after_model`/`after_agent`) that runs at a fixed point and
  returns a dict of state updates, or a wrap-style hook (`wrap_model_call`/`wrap_tool_call`)
  that wraps a call and decides whether the handler runs zero times (short-circuit), once, or
  more than once.
- **Have you hit a case where a framework feature didn't work the way the docs implied on a
  local model?** Yes: `tool_choice` is accepted by `ChatOllama`/`create_agent` but silently
  has no effect against Ollama, since `bind_tools` doesn't forward it on that backend.
- **Why would you use a plain LCEL chain instead of an agent for a RAG use case?** When the
  steps are fixed (always retrieve, then always generate) and you want full control over
  retry behavior in your own code rather than delegating "should I call a tool again" to the
  model; it's also a useful floor to compare an agentic implementation's cost and behavior
  against.
