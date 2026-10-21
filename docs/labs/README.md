# Labs

Hands-on exercises against the real codebase. Each lab names a goal, the background you need,
the extension point in the code where the work happens, a few hints (not a solution), the eval
command that measures whether it worked, and a stretch goal. None of these are solved in the
codebase; the point is to do them yourself and watch the numbers move.

Read the matching [field guide](../field-guide/README.md) page first if you haven't: it
explains the concept and how the unmodified code already uses it, which is the starting point
for every lab below.

To see how a framework behaves underneath the extension point, the [source reading
guides](../field-guide/reading-the-source/README.md) walk through its installed code, and the
[concepts map](../field-guide/concepts-map.md) shows which lab goes with which job-description
term.

1. [Tune chunking and measure retrieval recall](01-tune-chunking-and-recall.md)
2. [Add a cross-encoder reranker and measure it](02-cross-encoder-reranker.md)
3. [Swap the vector store to pgvector](03-pgvector-store.md)
4. [Calibrate the LLM judge against your own hand labels](04-calibrate-the-judge.md)
5. [Add a model-based safety classifier and red-team cases](05-model-based-safety-classifier.md)
6. [Defend against indirect injection from a poisoned doc](06-indirect-injection-defense.md)
7. [Rebuild the screener as an ADK 2.x Workflow with human-in-the-loop](07-adk-workflow-screener.md)
8. [Use traces to find and fix a real inefficiency](08-opentelemetry-tracing.md)
9. [Token streaming, a token budget and an OpenAI-compatible endpoint](09-fastapi-streaming.md)
10. [Expose search_docs as an MCP server](10-mcp-search-docs.md)
11. [Run the same eval with RAGAS or DeepEval](11-ragas-or-deepeval.md)
12. [Fit a bigger model into the VRAM budget](12-vram-budget-bigger-model.md)
13. [Multi-agent orchestration: a supervisor, fan-out workers and synthesis](13-multi-agent-orchestration.md)
14. [Agent memory: session state versus long-term stores](14-agent-memory.md)
15. [Human-in-the-loop tool approval in every framework](15-human-in-the-loop-tool-approval.md)
16. [Streaming tokens and events from every framework](16-streaming.md)
17. [Provider swap: the same engines on Gemini and a cloud model](17-provider-swap.md)
18. [Production concerns: async, rate limits, retries, timeouts and cost](18-production-concerns.md)
19. [Judge statistics: sample sizes, pairwise scoring and agreement with hand labels](19-judge-statistics.md)
20. [Dependency refresh: bump the framework pins and fix what breaks](20-dependency-refresh.md)
