# Lab 08: use traces to find and fix a real inefficiency

## Goal

Pick one engine, trace a handful of golden questions into Phoenix, find one measurable
inefficiency in how that engine spends retrieval calls, model calls or prompt tokens, fix it,
and prove the gain with two named experiment runs and `./slop eval diff`: a lower `mean_llm_calls`
or `mean_latency_s` whose paired interval excludes zero, with every quality metric reading
"no detectable difference".

## Before you start

- [Tracing with OpenTelemetry](../field-guide/tracing.md): "Where this repo uses it" for the
  app spans and their attributes, then "How to read a trace" (where the time goes, repeats,
  tokens) and "Debugging a bad answer". In "Common mistakes", read "Counting a nested LLM call
  twice" and "Trusting the engine's counters over the trace" before you believe any `llm_calls`
  number.
- [Engine walkthroughs](../field-guide/walkthroughs/README.md): the table of the same question
  through all five engines (model calls, tool calls, tokens, time) says where each engine
  spends its budget; then the walkthrough of the engine you pick, span by span.
- [LLM evals](../field-guide/evals.md), "Confidence intervals and experiment discipline", and
  the README's [Experiments and intervals](../../README.md#experiments-and-intervals): what a
  paired diff can and cannot show on 10 cases.
- [Reading the source](../field-guide/reading-the-source/opentelemetry.md): the span lifecycle,
  processors and exporters, and how each OpenInference instrumentor wraps its framework; then
  the reading guide of the engine's framework.
- Failure modes: [12, latency outliers](../field-guide/failure-modes.md#12-latency-outliers)
  is the row this lab works on (the slowest 10% of cases take 18% to 34% of a run's time);
  [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called) is where the agentic
  engines' second search comes from.
- [Design rationale](../design-rationale.md#tracing): why one provider carries every
  framework's spans, and [named experiments](../design-rationale.md#named-experiments): why a
  run without `-x` cannot be diffed with confidence.

## Background

Tracing is wired in (`src/slop_academy/tracing.py`, the
[tracing field guide](../field-guide/tracing.md)): `SLOP_TRACING=phoenix` sends every engine's
spans to a local Phoenix, each framework through its OpenInference instrumentor, and the app
adds `engine.answer`, `retrieval`, `guard.input`, `guard.context` and `guard.output` spans with
the attributes that matter for this lab: `chunk_ids`, `k`, `queries` and `hits` on every
retrieval, `kept` and `dropped` on every context guard, `llm_calls`, `tool_calls`, `retries`
and `steps` on the engine span. Every case row in an eval's `report.json` carries its
`trace_id`, so a slow or expensive case in the report leads straight to its trace.

The eval harness measures cost as well as quality: `mean_latency_s`, `mean_llm_calls`,
`mean_tool_calls` and `mean_retries` carry 95% bootstrap intervals like every other metric,
and `./slop eval diff` runs a paired bootstrap on the per-case differences between two runs, so
a change in cost can be shown to be real with the same rigour as a change in recall. Each run
named with `-x` gets an experiment record (git commit, dirty flag, effective settings, dataset
hash) that the diff checks before pairing. See "Confidence intervals and experiment
discipline" on the [evals page](../field-guide/evals.md).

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

## Extension points that exist

- The span helpers in `src/slop_academy/tracing.py`: `span(name, **attributes)` and
  `set_attributes(span, **attributes)`. The `engine.answer` span is added by the `_traced`
  wrapper in `src/slop_academy/engines/base.py` around every engine's `answer()`, so a new
  attribute (a token budget hit, a skipped guard) goes there or on the `RunState`, not in
  each engine.
- `RunState` in `src/slop_academy/engines/common.py`: `step()` appends to the `trace` that
  becomes `steps` on the span and the "Path changes" table in a diff; `record_tool_call()`
  fills `tool_log`; `set_retrieved()` runs the context guard on everything it is given.
  `Usage.add_tokens()` and `Usage.note_prompt()` in `src/slop_academy/schemas.py` keep
  `input_tokens`, `output_tokens` and `peak_input_tokens` (the largest single prompt).
- Eval rows (`_summary_row()` in `src/slop_academy/evals/runner.py`): `latency_s`,
  `llm_calls`, `tool_calls`, `retries`, `input_tokens`, `output_tokens`,
  `peak_input_tokens`, `retrieved_ids`, `trace` and `trace_id`, all of them in `report.json`
  and most in the `report.md` case table (`calls`, `latency s`). `./slop eval diff` pairs the
  cost metrics as lower-is-better and lists the cases whose `trace` changed.
- Call budgets already in place: `Settings.output_retries` (the citation and schema retries
  in every engine), `UsageLimits(request_limit=12, tool_calls_limit=6)` in
  `src/slop_academy/engines/pydantic_ai.py`, the same two caps as `ModelCallLimitMiddleware`
  and `ToolCallLimitMiddleware` in `lc_agent.py`, the rewrite cap in `langgraph_rag.py`
  (`rewrites` in `GraphState`), and `RunConfig(max_llm_calls=12)` on the ADK runner
  (`adk/engine.py`).
- `scripts/capture_trace.py` prints the span tree for one question without a collector, for
  a quick look between Phoenix sessions.
- `./slop eval history -p lab08-` charts every run you name after this lab against the
  committed baseline for the engine and dataset.

## Hints

- Find the candidates in the data, not by reading code first. Open the `lab08-before` run's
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
- `./slop ask -e <engine> "<question>"` with `SLOP_TRACING=phoenix` traces one question at a time
  while you iterate; the Usage panel in `./slop serve` links each answer to its trace.

## Eval command

```sh
make phoenix-up
SLOP_TRACING=phoenix ./slop eval run -e <engine> -n 10 -x lab08-before --note "lab 08 baseline"
# open http://localhost:6006, read the traces, change the engine, then:
SLOP_TRACING=phoenix ./slop eval run -e <engine> -n 10 -x lab08-after --note "<what you changed>"
./slop eval list
./slop eval diff <run-a> <run-b>
./slop eval history -p lab08-
```

`./slop eval list` prints the run directory names (`<timestamp>-<engine>-golden`) next to their
experiment names; `<run-a>` is the `lab08-before` run and `<run-b>` the `lab08-after` run.
Success is a diff whose `mean_llm_calls` or `mean_latency_s` row reads "B better by ..." with
both ends of the bracket on the same side of zero, every quality row reading "no detectable
difference", and the `lab08-after` traces in Phoenix no longer showing the repeated span you
targeted. Run the unit tests for the engine you changed; the scripted fakes count calls and
will tell you if the change did something other than what you intended.

Pick the dataset for the inefficiency. The golden set is where the baseline lives; for a
rewrite loop or a second search, `-d golden-hard` runs the multi-hop and cross-framework
questions that trigger them most, and `--case 'hm-*'` restricts a run to the multi-hop cases
once you know which pattern you are chasing. A `--check` against the baseline needs its own
entry for any `-n`, `-d` or `--case` subset; the paired diff between your two named runs does
not.

## Stretch goal

Put a budget on tokens per answer, derived from the traces. Use Phoenix (or the
`input_tokens`/`output_tokens` fields on each eval row) to get the distribution of total tokens
per `engine.answer` across the golden set, pick a budget from it (the 90th percentile is a
reasonable first cut), and enforce it in one engine: a setting, a check where the engine
accumulates usage (`Usage.add_tokens()` in `schemas.py`, called from each engine's
`answer()`), or the framework's own limit (`pydantic_ai.py` already caps requests and tool
calls with `UsageLimits`). An answer that hits the budget should say so on the `engine.answer`
span and in the eval row's status or flagged list, not fail silently. Then diff a budgeted run
against an unbudgeted one and report which cases hit the budget and what it cost in `coverage`.

## Checkpoint questions

1. Why does `./slop eval diff` pair cases instead of comparing two means, and what would two
   overlapping intervals on 10 cases have hidden about a change that cuts one call from every
   case?
2. Given one trace with two `retrieval` spans, how do you tell a second search that added
   information from one that re-fetched the same chunks, and which attribute on the following
   LLM span shows what the repeat cost?
3. Which number on the `engine.answer` span can be wrong, which spans are the ground truth for
   it, and why can ADK traces show more LLM spans than model calls?
