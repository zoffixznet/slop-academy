# Labs

Hands-on exercises against the real codebase. Each lab names a goal, the background you need,
the extension point in the code where the work happens, a few hints (not a solution), the eval
command that measures whether it worked, and a stretch goal. None of these are solved in the
codebase; the point is to do them yourself and watch the numbers move. Every lab also opens
with a "Before you start" reading list (the field-guide page and its sections, the walkthrough,
the source reading guide, the failure mode the lab works on and the design-rationale section),
names the extension points it builds on explicitly, and closes with checkpoint questions to answer
before opening the solution notes.

New to the project? [../../START-HERE.md](../../START-HERE.md) is the entry point, and
[../first-hour.md](../first-hour.md) runs lab 01's measure-change-diff loop end to end before
you start on your own.

Read the matching [field guide](../field-guide/README.md) page first if you haven't: it
explains the concept and how the unmodified code already uses it, which is the starting point
for every lab below.

To see how a framework behaves underneath the extension point, the [source reading
guides](../field-guide/reading-the-source/README.md) walk through its installed code, and the
[concepts map](../field-guide/concepts-map.md) shows which lab goes with which job-description
term.

The [learning path](../learning-path.md) puts every lab in the Curriculum screen's order next
to the reading, exercises and screener sessions that go with it: five levels, optional tracks
by interest after Level 1, a time estimate on every unit and the prerequisites of every lab.
The [glossary](../glossary.md) defines the terms the labs use.

Every command a lab uses (`./slop eval run`, `./slop eval diff`, `./slop eval history`, `./slop compare`
and the rest), with its options, exit codes and the settings it reads, is in the
[command-line reference](../cli.md).

Most labs undo or extend one design choice. [Design rationale](../design-rationale.md) gives
the reason for each choice, the alternatives and the trade-off, so you know what your change
has to measure.

When a lab needs a hook, a dataset, an evaluator or a command of its own, the
[cookbook](../cookbook.md) has a short, tested recipe for each kind of change to the project, with
the files to touch, an example and the test that proves it worked.

[curriculum.yaml](curriculum.yaml) places each lab in a level and, after Level 1, a track, with
its hours (hands-on and unattended GPU time), the labs it builds on, and the field-guide pages
and source reading guides to read alongside it. `./slop curriculum` (or the Curriculum screen in
`./slop serve`) shows that arrangement, lets you mark each lab not started, attempted or done, and
lists the eval runs you named after it: name a run `labNN-something`
(`./slop eval run -x lab07-first-try`) and it shows up under lab NN.
`./slop eval history -p lab07-` (or the Experiments screen's lab07- chip) charts those runs over
time against the baseline. Writing a new lab? [Adding a lab](../CONTRIBUTING.md#adding-a-lab) lists
the files it touches and the tests that check them.

For debugging practice rather than building, the [debugging exercises](../exercises/README.md)
start from a user's bug report: each one puts a realistic defect into the code with a patch,
and you find it with the same traces, evals and tests these labs use.

For review practice, the [code-review exercises](../exercises/review/README.md) are thirteen pull
requests against this code. Each has two or three planted problems that its own tests do not
catch.

For design practice, the [system-design exercises](../exercises/design/README.md) are six
constrained prompts in the style of a design interview (a RAG service for a team, evals as a
CI gate, a guardrail layer, multi-tenant vector storage, a framework choice, serving on a fixed
GPU), each grounded in this code and each with a worked solution note.

If you are not sure which lab to start with, the [failure-modes catalogue](../field-guide/failure-modes.md)
lists what actually goes wrong in the recorded eval and red-team runs, how often, and which
lab works on each failure.

1. [Tune chunking and measure retrieval recall](01-tune-chunking-and-recall.md)
2. [Add a cross-encoder reranker and measure it](02-cross-encoder-reranker.md)
3. [Swap the vector store to pgvector](03-pgvector-store.md)
4. [Calibrate the LLM judge against your own hand labels](04-calibrate-the-judge.md)
5. [Add a model-based safety classifier and red-team cases](05-model-based-safety-classifier.md)
   Measure against `evals/datasets/redteam-v2.yaml` too: its dataset card lists the encoded,
   multilingual, poisoned-context and false-positive cases the current heuristics miss.
6. [Defend against indirect injection from a poisoned doc](06-indirect-injection-defense.md)
   Measure against `evals/datasets/redteam-v2.yaml` too: its dataset card lists the encoded,
   multilingual, poisoned-context and false-positive cases the current heuristics miss.
7. [Rebuild the screener as an ADK 2.x Workflow with human-in-the-loop](07-adk-workflow-screener.md)
8. [Use traces to find and fix a real inefficiency](08-opentelemetry-tracing.md)
9. [Token streaming, a token budget and an OpenAI-compatible endpoint](09-fastapi-streaming.md)
10. [Expose search_docs as an MCP server and consume it from another framework](10-mcp-search-docs.md)
11. [Run the same eval with RAGAS or DeepEval and compare the numbers](11-ragas-or-deepeval.md)
12. [Fit a bigger model into the VRAM budget](12-vram-budget-bigger-model.md)
13. [Multi-agent orchestration: a supervisor, fan-out workers and synthesis](13-multi-agent-orchestration.md)
14. [Agent memory: session state versus long-term stores](14-agent-memory.md)
15. [Human-in-the-loop tool approval in every framework](15-human-in-the-loop-tool-approval.md)
16. [Streaming tokens and events from every framework](16-streaming.md)
17. [Provider swap: the same engines on Gemini and a cloud model](17-provider-swap.md)
18. [Production concerns: async, rate limits, retries, timeouts and cost](18-production-concerns.md)
19. [Judge statistics: sample sizes, pairwise scoring and agreement with hand labels](19-judge-statistics.md)
20. [Dependency refresh: bump the framework pins and fix what breaks](20-dependency-refresh.md)
21. [Structured-output modes compared: native, tool and prompted](21-structured-output-modes.md)
22. [Judge bias audit: verbosity, position and self-preference](22-judge-bias-audit.md)
23. [Query rewriting, HyDE and multi-query retrieval on multi-hop questions](23-query-rewriting-hyde-multi-query.md)
24. [Metadata-filtered retrieval and source routing](24-metadata-filters-and-source-routing.md)
25. [Long context versus RAG inside an 8K window](25-long-context-versus-rag.md)
26. [Tool-calling reliability across models](26-tool-calling-reliability.md)
27. [Semantic caching in front of generation](27-semantic-caching.md)
28. [GraphRAG-lite: entities, relations and graph-neighbourhood retrieval](28-graphrag-lite.md)
29. [Screener grader consistency: test-retest, difficulty and style](29-screener-grader-consistency.md)
30. [Judge robustness: answers that try to game the grader](30-judge-robustness.md)
31. [Framework migration: port the corrective-RAG graph and prove it behaves the same](31-framework-migration.md)
32. [A cost model: token accounting, projected spend and a budget guard](32-cost-model.md)
33. [Prompt management: versioned prompts, a registry and A/B by experiment](33-prompt-management.md)
34. [Model routing: a small model for easy questions, a larger one for hard ones](34-model-routing.md)
35. [Context engineering inside an 8K window](35-context-engineering.md)
36. [Trajectory evals: score the path, not just the answer](36-trajectory-evals.md)
37. [Simulated users: regression-test the screener with a model playing the candidate](37-simulated-users.md)
38. [Reflection and self-critique, measured for quality versus cost](38-reflection-and-self-critique.md)
39. [Embedding models compared, one index per model](39-embedding-model-comparison.md)
40. [Incremental and git-aware indexing](40-incremental-git-aware-indexing.md)
41. [Conversational study with history, condensation and retrieval reuse](41-conversational-study.md)
42. [Span-level citations a reader can check](42-span-level-citations.md)
43. [Fine-tune the embedding model on this corpus](43-fine-tune-the-embedder.md)
44. [Text-to-SQL over your own experiments and progress](44-text-to-sql-analytics.md)
45. [The data flywheel, from thumbs down to eval case](45-data-flywheel.md)
46. [Fine-tune a small screener grader with LoRA](46-fine-tune-the-grader.md)
47. [A fine-tuned guard classifier against the regexes and Llama Guard](47-fine-tuned-guard-classifier.md)
48. [Preference tuning with DPO from your feedback](48-dpo-from-feedback.md)
49. [Documents beyond markdown: PDFs, HTML tables, scans and duplicates](49-documents-beyond-markdown.md)
50. [Inference serving: vLLM or llama.cpp against Ollama under load](50-inference-serving.md)
51. [Record and replay: cassettes for model calls](51-record-and-replay.md)
52. [A sandboxed code-execution tool for the agent](52-sandboxed-code-execution.md)
53. [A browsing tool with Playwright](53-browsing-tool.md)
54. [Vector index tuning, recall against latency against memory](54-vector-index-tuning.md)
55. [Serve the adk engine as an A2A agent and call it from LangGraph](55-a2a-agent.md)
56. [Retrieve screenshots and diagrams with a small vision model](56-multimodal-retrieval.md)
57. [Automated red-teaming, an attacker model against the guards](57-automated-red-teaming.md)
58. [Prompt optimization with DSPy, a compiled answer prompt against the hand-written one](58-prompt-optimization-dspy.md)
59. [Multi-vector and learned sparse retrieval](59-multi-vector-and-learned-sparse-retrieval.md)
60. [Chunk context: contextual retrieval, late chunking and RAPTOR](60-chunk-context.md)
61. [Reasoning mode control, and where thinking pays on a small model](61-reasoning-mode-control.md)
62. [A tool-calling benchmark across the five frameworks](62-tool-calling-benchmark.md)
63. [MCP tool poisoning, hostile servers against the guards](63-mcp-tool-poisoning.md)
64. [Error analysis, from failing answers to a failure taxonomy and the evals it implies](64-error-analysis.md)
65. [Tokens, sampling and logprobs, the model below the API](65-tokens-sampling-logprobs.md)
66. [An agent loop by hand against the raw model API](66-agent-loop-by-hand.md)
67. [Structural prompt-injection defences, measured on an agent that can be robbed](67-structural-injection-defences.md)
68. [Capstone, a measured end-to-end build on a corpus you choose](68-capstone.md)
69. [Agentic search without an index: grep, glob and read in a loop against one-shot RAG](69-agentic-search.md)
70. [Permission-aware retrieval and the side paths that leak across users](70-permission-aware-retrieval.md)
