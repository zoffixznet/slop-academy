# Lab 08: use traces to find and fix a real inefficiency

## Goal

Pick one engine, trace a handful of golden questions into Phoenix, find one measurable
inefficiency in how that engine spends retrieval calls, model calls or prompt tokens, fix it,
and prove the gain with two named experiment runs and `slop eval diff`: a lower `mean_llm_calls`
or `mean_latency_s` whose paired interval excludes zero, with every quality metric reading
"no detectable difference".

## Background

Tracing is wired in (`src/slop_academy/tracing.py`, the
[tracing field guide](../field-guide/tracing.md)): `SLOP_TRACING=phoenix` sends every engine's
spans to a local Phoenix, each framework through its OpenInference instrumentor, and the app
adds `engine.answer`, `retrieval`, `guard.input`, `guard.context` and `guard.output` spans with
the attributes that matter for this lab: `chunk_ids` and `k` on every retrieval, `kept` and
`dropped` on every context guard, `llm_calls`, `retries` and `steps` on the engine span. Every
case row in an eval's `report.json` carries its `trace_id`, so a slow or expensive case in the
report leads straight to its trace.

The eval harness measures cost as well as quality: `mean_latency_s` and `mean_llm_calls` carry
95% bootstrap intervals like every other metric, and `slop eval diff` runs a paired bootstrap
on the per-case differences between two runs, so a change in cost can be shown to be real with
the same rigour as a change in recall. Each run named with `-x` gets an experiment record (git
commit, dirty flag, effective settings, dataset hash) that the diff checks before pairing. See
"Confidence intervals and experiment discipline" on the [evals page](../field-guide/evals.md).

## Where to work

- The engine you pick: `src/slop_academy/engines/chain.py`,
  `src/slop_academy/engines/langgraph_rag.py`, `src/slop_academy/engines/pydantic_ai.py`,
  `src/slop_academy/engines/lc_agent.py`, or `src/slop_academy/engines/adk/agent.py` with
  `src/slop_academy/engines/adk/engine.py`.
- `src/slop_academy/engines/common.py`: `RunState.set_retrieved()` (every engine's path from
  a search result to the context the model sees), `format_context()` (what one chunk costs in
  the prompt), `retry_feedback()` (what a retry adds to the conversation).
- `src/slop_academy/guardrails/policy.py`: the three guard stages and what each one scans.
- `src/slop_academy/store/retriever.py`: `Retriever.search()`, the one place every retrieval
  goes through.
- The matching `tests/test_engine_*.py`: each engine is scripted with fakes that count tool
  and model calls, so a fix that changes how many calls an engine makes has to change those
  expectations too.

## Hints

- Find the candidates in the data, not by reading code first. Open the `before-fix` run's
  `report.md`, sort the case table by `calls` and `latency s`, and open the traces of the
  worst three. In Phoenix, count spans per trace by name: two or more `retrieval` spans whose
  `chunk_ids` overlap, more `guard.context` spans than searches, prompt token counts that step
  up across consecutive LLM spans, or more LLM spans than the engine's `llm_calls` attribute
  claims.
- Candidates worth looking at (none of these is solved here; some may turn out to be
  justified once you read the trace):
  - Redundant retrieval in the agentic engines. `lc_agent.py` and `pydantic_ai.py` both have a
    `fallback_search` step; the ADK workflow has a deterministic `retrieve` node and gives the
    agent a `search_docs` tool as well. Compare the `chunk_ids` of the `retrieval` spans in one
    trace and ask what the second search added.
  - A rewrite loop that re-retrieves the same chunks. `langgraph_rag.py`'s `_retrieve_node`
    runs again after `rewrite_query`; `_merge_chunks` dedupes the pool, but the search, the
    context guard and the grading call all happen again, and the grade prompt grows with the
    pool. Look at the `retrieval` spans either side of the `rewrite_query` node span.
  - Retries that resend the whole context. `chain.py`'s citation retry appends feedback to a
    prompt that already contains the full `<documents>` block; the second chat model span's
    prompt tokens show what that costs, and the `langgraph` `validate` edge back to `generate`
    has the same shape.
  - Guard checks run twice. `RunState.set_retrieved()` runs `check_context` on everything it is
    given, including chunks a previous call already kept, so engines that merge pools re-scan
    them on every search; `guard.context` spans and their `chunks` attribute make this
    countable. The ADK engine's `input_guard_ran` flag shows what avoiding a repeat looks like
    on the input side.
  - Oversized prompts from duplicate chunks. A merged pool handed to `format_context()` can
    contain near-duplicates (overlapping markdown pieces of one section, adjacent line windows
    of one source file); count the `<doc>` blocks in the LLM span's input against the prompt
    token count.
- Fix one thing. The point of the diff is attribution: a run that changes two behaviours
  cannot say which one paid off.
- Intervals on 10 cases are wide. If the diff reports "no detectable difference" on
  `mean_llm_calls` as well as on quality, do not trust the point estimates; rerun both
  experiments with `-n 40` (the whole set is `-n 0` or no limit) before concluding either way.
- Compare like with like: same model, same `-n`, same chat and judge settings. The diff
  prints the settings that differ between the two records and warns when the dataset hash
  changed; a clean before/after shows neither.
- Keep the quality side honest. `recall@5`, `citations ok`, `faithful` and `coverage` should
  all read "no detectable difference", and the "Checks that flipped" and "Status changes"
  tables should be empty or explainable case by case. A cheaper engine that now refuses a
  question it used to answer has not improved.
- `slop ask -e <engine> "<question>"` with `SLOP_TRACING=phoenix` traces one question at a time
  while you iterate; the Usage panel in `slop serve` links each answer to its trace.

## Eval command

```sh
make phoenix-up
SLOP_TRACING=phoenix slop eval run -e <engine> -n 10 -x before-fix --note "lab 08 baseline"
# open http://localhost:6006, read the traces, change the engine, then:
SLOP_TRACING=phoenix slop eval run -e <engine> -n 10 -x after-fix --note "<what you changed>"
slop eval list
slop eval diff <run-a> <run-b>
```

`slop eval list` prints the run directory names (`<timestamp>-<engine>-golden`) next to their
experiment names; `<run-a>` is the `before-fix` run and `<run-b>` the `after-fix` run. Success
is a diff whose `mean_llm_calls` or `mean_latency_s` row reads "B better by ..." with both ends
of the bracket on the same side of zero, every quality row reading "no detectable difference",
and the `after-fix` traces in Phoenix no longer showing the repeated span you targeted. Run
the unit tests for the engine you changed; the scripted fakes count calls and will tell you
if the change did something other than what you intended.

## Stretch goal

Put a budget on tokens per answer, derived from the traces. Use Phoenix (or the
`input_tokens`/`output_tokens` fields on each eval row) to get the distribution of total tokens
per `engine.answer` across the golden set, pick a budget from it (the 90th percentile is a
reasonable first cut), and enforce it in one engine: a setting, a check where the engine
accumulates usage (`RunState.usage.add_tokens()` in `common.py`), or the framework's own
limit (`pydantic_ai.py` already caps requests and tool calls with `UsageLimits`). An answer
that hits the budget should say so on the `engine.answer` span and in the eval row's status
or flagged list, not fail silently. Then diff a budgeted run against an unbudgeted one and
report which cases hit the budget and what it cost in `coverage`.
