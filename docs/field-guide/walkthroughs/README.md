# Engine walkthroughs

Each page follows one real run through one engine (or the screener graph), span by span, from
a trace captured with tracing on: what each node or hook did, the prompt the model actually
saw (trimmed), tool calls and retries, the guard verdicts, where the time went, and which code
or setting to change to make it behave differently. Read one after the
[tracing page](../tracing.md) and next to the engine's source; the
[field guide pages](../README.md) explain the frameworks, these show them running.

| Page | What it shows |
|---|---|
| [chain](chain.md) | The baseline: one retrieval, one schema-constrained generation, the citation check and the guards. Start here. |
| [langgraph](langgraph.md) | Corrective RAG as a graph: a grading call, conditional edges, why app spans sit beside graph nodes. |
| [pydantic-ai](pydantic-ai.md) | A model-chosen search tool, `ToolOutput`, the output validator, and the prose fallback costing a second answer. |
| [adk](adk.md) | An ADK 2.x Workflow around an Agent: callbacks as guardrails, LiteLLM underneath, a prompted (not enforced) JSON shape. |
| [lc-agent](lc-agent.md) | `create_agent` with middleware: hook order, `jump_to`, the Answer tool the model did not call. |
| [screener](screener.md) | A checkpointed graph across three traces: `interrupt()`, resume re-running a node, the grader's limits. |

## The same question through all five engines

All five engine pages trace the same question, "How do you pause a LangGraph graph to wait for
human input, and how do you resume it?", with the default local 4B chat model already loaded.
Every run answered with verbatim citations and all guard checks passing; they differ in how
they got there.

| Engine | Model calls | Tool calls | Prompt / completion tokens | Total time | Where the time went |
|---|---|---|---|---|---|
| `adk` | 1 | 0 | 1623 / 229 | 2.5 s | One generation, excerpts retrieved before the agent ran |
| `chain` | 1 | 0 | 1423 / 289 | 3.0 s | One generation |
| `langgraph` | 2 | 0 | 2371 / 352 | 3.8 s | Grading call (1.0 s) plus generation |
| `pydantic-ai` | 3 | 1 | 4174 / 453 | 4.7 s | Search decision, answer as text, then structured again |
| `lc-agent` | 3 | 1 | 4280 / 642 | 6.3 s | Search decision, prose answer, then structured |

Three things stand out. Retrieval is about 100 ms everywhere and never the bottleneck; model
calls are everything. The two agent engines pay for letting the model choose: a cheap call to
decide to search, and, when the small model writes its answer as text instead of calling the
answer tool, a whole second answer to get it into the schema. And none of the guards catches
an answer that cites real quotes but says something the quotes do not (the pydantic-ai run's
"`resume=True`"): quote checks prove the quotes exist, not that the prose follows from them.

These are single runs. To compare engines properly, run them on a dataset (`./slop compare`)
and read the intervals, as [lab 19](../../labs/19-judge-statistics.md) explains.

## Capturing your own

```sh
uv run python scripts/capture_trace.py <engine> "<question>" [--json spans.json]
uv run python scripts/capture_trace.py screener --topic rag --answer "..." --answer "..."
```

`scripts/capture_trace.py` turns tracing on with an in-memory exporter, so no collector is
needed, and prints the span tree with durations and the attributes worth reading; `--json`
keeps every attribute, including full prompts and tool definitions. For a waterfall view, run
the same question with `SLOP_TRACING=phoenix` and open it in Phoenix (`make phoenix-up`).
Try a question that should be refused, an injection, or one with weak retrieval, and compare
the trees with the ones here.
