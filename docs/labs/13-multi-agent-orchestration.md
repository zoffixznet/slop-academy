# Lab 13: multi-agent orchestration: a supervisor, fan-out workers and synthesis

## Goal

Build the same orchestration twice, once as a LangGraph graph and once as an ADK 2.x
Workflow: a supervisor decomposes a broad question into sub-questions, retrieval workers run
one per sub-question, and a synthesis step writes one cited `Answer` from the pooled
excerpts. Register both as engines so `slop eval` and `slop compare` see them, then show on
the coverage dataset that they cover more key points than `chain` and `langgraph`, and what
that costs in LLM calls and latency.

## Background

Every engine answers one question with one retrieval pass over it, and `langgraph` rewrites
the query only when grading finds fewer than two relevant chunks
(`src/slop_academy/engines/langgraph_rag.py`, `_route_grade`). `evals/datasets/coverage.yaml`
exists to measure what that misses: six broad questions whose key points come from three or
more pages, so a single top-k pass rarely sees them all. `coverage` (the judge's fraction of
key points found) is the metric; `recall@5` is the retrieval side of the same story.

The engine contract is `src/slop_academy/engines/base.py`: `REGISTRY` maps a name to
`module:Class`, imported lazily; `Engine.answer()` returns an `EngineResult`, wrapped in an
`engine.answer` span. `src/slop_academy/engines/common.py`'s `RunState` carries everything
an engine needs to end a run the same way as the others: `guard_input()`, `set_retrieved()`
(the context guard; it also records `first_retrieval` on its first call), `finish()` (the
output guard), and `usage` (`llm_calls`, `tool_calls`, `retries`, tokens). The CLI's engine
option is an `Enum` built from `REGISTRY` (`EngineName` in `src/slop_academy/cli.py`), and
the web app's `ENGINES` list and `ENGINE_NOTES` in `src/slop_academy/web/app.py` read it
too, so a registered engine shows up everywhere.

The LangGraph pieces are in the corpus: `langgraph.types.Send` for fanning out from a
conditional edge (`data/corpus/langchain/src/oss/langgraph/graph-api.mdx`, the `Send`
section, and "Map-reduce and the Send API" in `use-graph-api.mdx`), and a reducer
(`Annotated[list, operator.add]`) on the state key the workers write to. The ADK pieces are
under `data/corpus/adk/docs/graphs/`: a router returning `Event(route=[...])` dispatches to
every listed branch (`index.md`, "Build processes with graphs"), `JoinNode` from
`google.adk.workflow` waits for the parallel branches and hands their outputs on
(`routes.md`, "Parallel tasks: fan out and join paths"), and `dynamic.md` covers a variable
number of workers with `@node` and `ctx.run_node`. See the
[LangGraph](../field-guide/langgraph.md) and [Google ADK](../field-guide/google-adk.md)
pages for how the shipped graphs are wired.

## Where to work

- A new module next to `src/slop_academy/engines/langgraph_rag.py` for the LangGraph
  version, and one next to `src/slop_academy/engines/adk/agent.py` for the ADK version.
- `src/slop_academy/engines/base.py`: two new `REGISTRY` entries.
- `src/slop_academy/engines/langgraph_rag.py`: `_build_graph()`, `_validate_node`,
  `_output_guard_node`, `_route_validate` and the `RunContext` pattern are reusable as-is.
- `src/slop_academy/engines/adk/agent.py` and `engine.py`: `build_workflow()`'s
  `guard_input`, `validate` and `finalize` nodes and the `engine.run` / `engine.final`
  per-run state are the shape to copy.
- `src/slop_academy/web/app.py`: `ENGINE_NOTES`, one line per new engine.
- `tests/test_engine_langgraph.py` and `tests/test_engine_adk.py`: the fakes
  (`FakeStructuredChat` in `tests/fakes.py`, `ScriptedAdkModel`) script model turns in order.

## Hints

- Decompose with structured output, not prose: a `SubQuestions(questions: list[str])` model
  through `with_structured_output(..., method="json_schema", include_raw=True)` the way
  `_grade_chain` does, capped at three or four. One supervisor call plus the workers plus
  one synthesis call is the budget; count every one on `run.usage.llm_calls`.
- Workers need no model. A worker that only retrieves (`self.rt.retriever.search(sub_q)`)
  and runs the context guard keeps the fan-out cheap; grading each worker's hits is an
  option the trade-off table will price for you.
- In LangGraph the conditional edge after the supervisor returns
  `[Send("worker", {"sub_question": q}) for q in ...]`; each worker returns its kept chunks
  into a key declared with a reducer, and the synthesis node runs after all of them. Dedupe
  the pool by chunk id (`_merge_chunks`) before formatting the context.
- In ADK the fan-out width is fixed by the edges: write three worker function nodes, route
  to all of them every time (a worker with no sub-question returns an empty context, which
  keeps the join's predecessor set fixed), and join with `JoinNode`. Every node feeding the
  join must produce an output; the docs warn about this. For a variable width, read
  `dynamic.md`.
- `hit@5`, `recall@5` and `MRR` score `first_retrieval` (`ranked_sources()` in
  `src/slop_academy/evals/evaluators.py`): the first `set_retrieved()` call, sorted by
  `rank`, top k. Decide what that means for an orchestrator and write it in the note: keep
  the original question as the first search (recall stays comparable, only `coverage` can
  move), or set `run.first_retrieval` to the fan-in pool interleaved by worker rank, so
  recall measures what synthesis saw.
- The synthesis prompt sees a pool several times larger than one top-k; watch
  `input_tokens` on the rows and `num_ctx`. If the model starts dropping citations,
  `citations ok` will tell you before `coverage` does.
- Six cases make wide brackets. Add cases in the shape of `evals/datasets/coverage.yaml`
  (several `expected_sources`, key points spread across them) before trusting a verdict;
  `slop eval synth` can draft candidates to rewrite. Both runs of a diff must use the same
  dataset version, or the diff warns and pairs only shared ids.

## Eval command

```sh
slop eval run -d coverage -e chain -x cov-chain --note "one retrieval pass"
slop eval run -d coverage -e langgraph -x cov-langgraph --note "corrective RAG"
slop eval run -d coverage -e lg-multi -x cov-lg-multi --note "supervisor + Send workers"
slop eval run -d coverage -e adk-multi -x cov-adk-multi --note "router, 3 workers, JoinNode"
slop eval list
slop eval diff <cov-chain run> <cov-lg-multi run>
slop eval diff <cov-langgraph run> <cov-adk-multi run>
```

`slop eval diff` pairs the two runs by case id, so any two engines on the same dataset pair
completely. Success is a diff whose `coverage` row reads "B better by ..." with both ends of
the bracket above zero (and `recall@5` too, if you chose the pooled `first_retrieval`),
whose `mean_llm_calls` and `mean_latency_s` rows read "B worse by ..." with the bracket on
the other side of zero, and whose `citations_valid`, `faithfulness` and `schema_valid` rows
read "no detectable difference" with no error rows in "Status changes". That is the
trade-off the lab is about; a diff that only shows the cost side means the pool never
reached the synthesis prompt. Then run the new engines on the golden set (`-n 40`) and
check they do not lose to `chain` on single-page questions.

## Stretch goal

Make the supervisor adaptive: have it decide between one worker and several per question,
and show with two diffs (coverage set and golden set) that it pays the fan-out cost only
where coverage gains. Then try running the LangGraph workers truly in parallel and watch
`mean_latency_s` on a single local model server: the request queue there decides whether
parallel means faster.

---

Solution notes: [solutions/13-multi-agent-orchestration.md](solutions/13-multi-agent-orchestration.md). Open them only after attempting the lab.
