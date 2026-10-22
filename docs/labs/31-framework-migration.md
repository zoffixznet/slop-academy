# Lab 31: framework migration: port the corrective-RAG graph and prove it behaves the same

## Goal

Port the `langgraph` engine (corrective RAG: grade the retrieved chunks, rewrite the query
and search again when too few are relevant, generate, validate citations, retry) to a second
framework: an ADK 2.x `Workflow` or a PydanticAI graph (`pydantic_graph`). Register the port
as its own engine and show with a paired diff on `golden-hard` and `golden` that it is a
migration and not a rewrite: the same scores within their intervals, the same step path on
most cases, and an explanation for every case whose path differs.

## Background

The original is `LangGraphEngine` in `src/slop_academy/engines/langgraph_rag.py`. Read its
module docstring and `_build_graph()` first: eight nodes, three conditional edges, two
budgets (`MAX_REWRITES` rewrite rounds and `settings.output_retries` citation retries), and
three structured outputs (`DocGrade`, `RewriteQuery`, `Answer`) from three prompts. The
routing rules sit in `_route_grade()` and `_route_validate()`: two or more relevant chunks
generate, fewer rewrite while the budget lasts, and after the budget one relevant chunk still
answers while none refuses. The [langgraph walkthrough](../field-guide/walkthroughs/langgraph.md)
traces one real question through it.

Everything that is not orchestration is already framework-neutral and should be reused, not
ported: `RunState` in `src/slop_academy/engines/common.py` (guards, `step()`, usage,
`finish()`), `citation_problems()` in `src/slop_academy/citations.py`, the retriever, the
prompts and the schemas. The ADK engine (`build_workflow()` in
`src/slop_academy/engines/adk/agent.py`) already shows a 2.x `Workflow` with function nodes and
routed edges (`Event(route=...)`), and `src/slop_academy/engines/pydantic_ai.py` shows how
the project builds PydanticAI models from the settings. The corpus has the target frameworks'
own docs: `data/corpus/adk/docs/graphs/` (routes, data handling, dynamic graphs) and
`data/corpus/pydantic-ai/docs/graph/`. The
[framework comparison](../field-guide/framework-comparison.md) lines the three up row by row.

Every eval row stores the steps the engine took (`trace`, the names passed to
`RunState.step()`), and `slop eval diff` lists the cases whose step path changed between the
two runs under "Path changes" (all of them in `--json`). If the port names its steps the way
the original names its nodes, that table is a behavioural diff of the two graphs.

## Where to work

- A new engine module in `src/slop_academy/engines/`, for example `crag_adk.py` or
  `crag_pydantic_graph.py`, with an `Engine` subclass whose `answer()` builds a `RunState`,
  runs the graph and returns `run.finish(...)`, `run.blocked(...)` or `run.schema_failure(...)`
  the way the original does.
- `REGISTRY` in `src/slop_academy/engines/base.py`: one line, and the port is available to
  `slop ask -e`, `slop eval run -e` and `slop compare -e`.
- `tests/test_engine_langgraph.py`: the original's behaviour as tests with a scripted fake
  model (happy path, rewrite then success, rewrite budget then refusal, citation retry,
  blocked injection, off-topic, canary leak). Write the same seven for the port, with that
  framework's fake: PydanticAI's `FunctionModel` (see `tests/test_engine_pydantic_ai.py`) or
  `ScriptedAdkModel` in `tests/test_engine_adk.py`.

## Hints

- Port the decisions before the plumbing. Write down the state the graph carries
  (`GraphState`), which node reads and writes each field, and the three routing functions;
  then decide where each lives in the target. LangGraph's state is a typed dict merged after
  every node; an ADK `Workflow` passes one node's output to the next and routes on an
  `Event`; a `pydantic_graph` node returns the next node. Where does the rewrite counter live
  when there is no shared state dict?
- Keep the budgets identical, including the corner cases: the last grading round after the
  final rewrite, a grade that names ids that were never retrieved (the original drops them),
  a rewrite that comes back empty (the original keeps the old query). These are where ports
  quietly differ.
- Keep the call shape identical too: one grading call per round over all chunks, not one per
  chunk. `mean_llm_calls` is in every diff; a port that grades per chunk will show it there
  long before the quality numbers move.
- ADK's model layer goes through LiteLLM and PydanticAI through its OpenAI-compatible client,
  while the original uses `ChatOllama`. The same model behind a different client can format
  structured output differently; if the diff shows a schema-validity drop, that is the first
  suspect, and `llm.py` has the factory for each framework.
- Read the "Path changes" table case by case. Expect a few differences from sampling alone
  (run the original twice and diff those two runs to see the noise floor); a difference that
  repeats on the same case across reruns is a port bug or a real framework difference, and
  the write-up says which.
- Tracing (`SLOP_TRACING=phoenix`) shows both runs' spans side by side; the framework's own
  spans tell you what the port does between your nodes.

## Eval command

```sh
slop eval run -e langgraph -d golden-hard -x lab31-original
slop eval run -e langgraph -d golden-hard -x lab31-original-rerun
slop eval run -e crag-adk -d golden-hard -x lab31-port --note "ADK Workflow port"
slop eval diff <lab31-original run> <lab31-original-rerun run>   # the noise floor
slop eval diff <lab31-original run> <lab31-port run>
slop eval run -e langgraph -n 60 -x lab31-original-main
slop eval run -e crag-adk -n 60 -x lab31-port-main
slop eval diff <lab31-original-main run> <lab31-port-main run>
```

(`crag-adk` is whatever name you register.) Success is two diffs whose quality rows all read
"no detectable difference", whose `mean_llm_calls` row does too, and whose "Path changes"
table is no longer than the original-versus-rerun table, with every remaining row explained.
The seven ported unit tests pass with the same assertions as the original's.

## Stretch goal

Port it the other way as well: one framework's version as a `pydantic_graph` and one as an ADK
`Workflow`, three implementations of one graph. Then add a parity test that runs all three
with the same scripted decisions (grade, rewrite, answer) through their own fakes and asserts
the same `trace`, `usage.llm_calls` and status, so a later change to one of them cannot drift
silently. Finish with a short migration note: what took longest, what the target framework
made easier, and what it could not express directly.
