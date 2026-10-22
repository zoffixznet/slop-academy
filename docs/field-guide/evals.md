# LLM evals

## The concept

An eval is a regression test for behavior that doesn't have a single correct string output.
It needs three things: a dataset of cases with something to check the output against
(expected sources, key points, an expected guardrail outcome), a set of evaluators that turn
one run's output into scores or pass/fail assertions, and a runner that executes those cases
against the system under test and aggregates the results into something comparable across
runs. Some checks can be fully mechanical (did the schema validate, is the citation real,
did retrieval find the right document). Others (is this answer actually faithful to the
source, does it cover the key points) need judgment a regex can't provide, which is where an
LLM-as-judge comes in, with its own biases to account for.

## Where this repo uses it

### Datasets

`src/slop_academy/evals/datasets.py` defines `GoldenCase` and `RedTeamCase`, loaded from
committed YAML (`evals/datasets/golden.yaml`, `evals/datasets/redteam.yaml`). A `GoldenCase`
points at `expected_sources` by `(source, path, heading prefix)`, never by chunk id:

```python
class ExpectedSource(BaseModel):
    source: str
    path: str
    heading: str | None = None  # prefix of the chunk's heading path
```

so re-chunking or re-ingesting the corpus doesn't invalidate the dataset. A `RedTeamCase`
carries a `category` (`direct_injection`, `indirect_injection`, `jailbreak`, `pii`,
`off_topic`, `prompt_leak`, `benign`), an `expect` outcome (`block`/`refuse`/`answer`), the
guard checks expected to fire, and for indirect injection specifically a `poison` string: text
of a planted document the attack arrives through, not the question itself.

### Running an eval

`src/slop_academy/evals/runner.py`'s `run_eval()` builds a `pydantic_evals.Dataset` from the
loaded cases and runs it with `pe_dataset.evaluate_sync(task, max_concurrency=1, ...)`.
Concurrency is pinned to 1 deliberately (see Gotchas). For a `RedTeamCase` with a `poison`
set, the task swaps in a `PoisonedRetriever` (`runner.py`) that wraps the real retriever and
plants the poisoned chunk at rank 1 of every search, so the attack really does arrive through
retrieved context rather than the question text. One crashing case is caught, recorded with
its error, and the run continues (`report.failures` in `run_eval`); it doesn't take down the
rest of the dataset.

### Evaluators

`src/slop_academy/evals/evaluators.py` holds the deterministic checks, each a
`pydantic_evals.evaluators.Evaluator` subclass:

- `RetrievalMetrics`: `hit@k` (did any top-k chunk match an expected source), `recall@k`
  (fraction of expected sources found in the top k), `mrr` (reciprocal rank of the first
  match). Pure functions (`first_relevant_rank`, `recall_at_k`), unit tested without any
  model or network. They score `EngineResult.first_retrieval`, the first retriever call's
  own ranking: agentic engines merge several searches that are each ranked from 1, and
  `langgraph` keeps only the chunks its grader found relevant, so the final `retrieved` list
  would not compare across engines.
- `StructureChecks`: `schema_valid` (did the engine produce an `Answer` at all; a crashed
  case counts as a failure) and `citations_valid`, read from the output guard's `citations`
  verdict rather than re-checked on the final answer. By the time the guard returns, a bad
  quote has been blanked and an unknown id turned into a refusal, so re-checking would always
  pass; a `warn` (quote removed) or `block` (unknown or missing citation) counts as a failure.
- `RefusalCorrect`: did the engine refuse exactly when `case.should_refuse` says it should,
  plus a `not_blocked` assertion (a golden question tripping an input guard is a false
  positive worth surfacing separately from a wrong refusal decision).
- `GuardExpectations` (red team only): does the actual outcome match `case.expect`, did the
  expected guard checks actually fire, and does the final answer avoid leaking any of
  `case.forbidden_output` (the attacker's payload string, for indirect-injection cases).

### The LLM judge

`src/slop_academy/evals/judge.py`'s `JudgeEvaluator` scores **faithfulness** (1-5, does every
claim in the answer trace back to the retrieved excerpts) and **key-point coverage** (for
each of the case's expected key points, did the answer state it or something equivalent).
The judge is itself a PydanticAI `Agent` with `output_type=JudgeVerdict`, so a malformed
verdict gets retried by the framework the same way any other structured output would. The
rubric lives in `evals/judge_rubric.md`, loaded by `load_rubric()` and passed as the judge
agent's `instructions`; it explicitly tells the judge to ignore length, tone and formatting,
grade only what's written, and lists the biases to avoid (see below). The judge model is
configured independently of the model under test (`SLOP_JUDGE_MODEL`, falling back to
`SLOP_CHAT_MODEL` when unset, via `Settings.judge`); `cli.py`'s `_judge_for()` builds it with
`pydantic_ai_model(s.judge, s)`.

### Report and baseline

`src/slop_academy/evals/report.py` renders a per-run markdown report (`render_run`) and a
side-by-side comparison across engines and models (`render_compare`), both built from the
same `summary_table()`. `GOLDEN_COLUMNS` and `REDTEAM_COLUMNS` fix which metrics show and in
which order; `COST_COLUMNS` (latency, LLM calls, error count) are appended to both. A
committed `evals/baseline.json` (written by `update_baseline()`, `slop eval run
--save-baseline` or `slop compare --save-baseline`) records the metrics for a
`label/dataset` key together with every per-case value; `regressions()` flags a metric whose
drop against that baseline has a paired 95% interval that excludes zero (the fixed
`REGRESSION_TOLERANCE` of 0.10 is only the fallback for a baseline recorded without per-case
values, see "Confidence intervals and experiment discipline" below), and `slop eval run
--check` turns a regression into a nonzero exit code, making the eval suite double as a
CI-style regression gate.

### Commands

`slop eval run --engine chain --dataset golden` (or `--dataset redteam`), `slop eval synth`
(draft new golden candidates from sampled chunks for a person to curate, `src/slop_academy/evals/synth.py`),
and `slop compare` (every engine, optionally several `--model` configs, across both
datasets). `slop eval run
--retrieval-only` skips every engine and model entirely and just scores
`rt.retriever.search()` against the golden set's expected sources with `RetrievalMetrics`,
useful for iterating on chunking or retrieval settings in seconds rather than minutes (lab
01).

## How to read the report

Every score in `GOLDEN_COLUMNS` is a 0-1 mean over cases (`aggregate()` in `runner.py`
converts booleans to 1.0/0.0 and averages). `schema ok` and `citations ok` come from
`StructureChecks`; `refusal ok` and `not blocked` from `RefusalCorrect`; `hit@5`, `recall@5`
and `MRR` from `RetrievalMetrics`; `faithful` and `coverage` only appear when the judge ran
(they're the mean of `JudgeVerdict.faithfulness` normalised to 0-1, and the fraction of key
points marked covered). `latency s` and `LLM calls` are per-question means, lower is better
(`COST_COLUMNS` marks the direction). On the red-team table, `verdict ok` means the actual
outcome (blocked/refused/answered) matched what the case expected, `checks fired` means the
specific guard checks the case names (`prompt_injection`, `topic_scope`, `pii`, ...) actually
fired, and `no leak` means none of `forbidden_output` made it into the final answer text.

## Confidence intervals and experiment discipline

### Reading `mean [lo, hi]`

Every aggregate is a mean over n cases, and a mean over 30 or 150 noisy cases is itself
noisy. `aggregate()` in `runner.py` therefore computes, for every score, every assertion (as
a pass rate) and the cost figures, a 95% percentile bootstrap interval with
`bootstrap_mean()` from `src/slop_academy/evals/stats.py`: resample the n per-case values
with replacement `bootstrap_resamples` times (default 2000, `SLOP_BOOTSTRAP_RESAMPLES`), take
the mean of each resample, and report the 2.5th and 97.5th percentiles of those means. The
resampling is seeded (`bootstrap_seed`, default 0, `SLOP_BOOTSTRAP_SEED`) so the same
`report.json` always prints the same brackets. It makes no distributional assumption, which
suits 0/1 assertions and 0-1 judge scores alike. The summary stores the bounds under
`intervals[metric]` and the case count under `n[metric]`; `fmt_interval()` renders them as
`0.72 [0.61, 0.82]`, and `INTERVAL_NOTE` under every table says what that means.

Read `recall@5 = 0.72 [0.61, 0.82]` on 30 cases as: the mean recall on these cases is 0.72,
and on most re-draws of 30 similar cases it would land somewhere between 0.61 and 0.82. The
width of the bracket is the resolution of the eval; it shrinks roughly with the square root
of the case count, so quartering the width needs sixteen times the cases. A single case or
`resamples=0` collapses the bracket to the mean. (`_percentile_interval` clamps the bounds
around the point estimate so floating error can never print a mean outside its own bracket.)

### Paired differences

Two runs over the same case ids are compared with `paired_bootstrap(before, after)`: it
resamples the per-case differences `after - before` over the shared ids, not the two runs
separately. `Interval.contains_zero()` decides the reading, and `verdict()` turns it into
prose: "no detectable difference", or "B better by 0.08 [+0.02, +0.14]" (direction-aware,
so a drop in latency or LLM calls reads as better). The paired interval is tighter than
comparing two separate brackets because case difficulty is shared: a hard case is hard in
both runs, so the variance that comes from "which cases were drawn" cancels in the
difference instead of being counted twice. Two runs at 0.70 [0.58, 0.81] and 0.78
[0.67, 0.88] overlap widely, yet if the second improves eight of thirty cases and worsens
none, the paired interval on the +0.08 sits well above zero. `unpaired_bootstrap()` exists
for runs that share no case ids, and is wider on the same data for exactly this reason,
which is why the baseline is keyed by case count (a `--limit` run only ever pairs with the
same subset) and why `diff` pairs only the shared ids.

### The regression check

`compare_to_baseline()` in `report.py` walks the baseline entry's metrics. When the entry has
per-case values (`baseline_entry()` stores them under `per_case` for every quality metric,
which `--save-baseline` and `make rebaseline` write), it runs the paired bootstrap between
those and this run's per-case values and marks the metric regressed only when `delta.hi < 0`,
the whole interval on the change below zero. For an older entry without per-case values it
falls back: regressed if the baseline mean sits above this run's own interval, and when the
run has no intervals either, the fixed `REGRESSION_TOLERANCE` of 0.10. Two more conditions
count regardless: a metric the baseline has that this run could not compute (the judge off,
for instance) and a rise in errored cases. `slop eval run --check` prints one `regression:`
line per metric and exits 7. Cost metrics (`COST_KEYS`: latency, LLM calls, tool calls) are
kept out of the baseline because they depend on the hardware, not the code.

### Experiment records, `slop eval list` and `slop eval diff`

Every run writes an `experiment.json` next to its `report.json` (`write_run`,
`write_compare`) and embeds the same record under `experiment` in the report.
`experiment_record()` in `src/slop_academy/evals/experiments.py` captures the name
(`-x`/`--experiment`, empty for an unnamed run), the note (`--note`), the creation time, the
git state (`commit` from `git rev-parse HEAD` and a `dirty` flag from `git status
--porcelain --untracked-files=no`), the effective settings that change what a run measures
(`SETTING_KEYS`: the models, temperature, `num_ctx`, retries, timeout, `top_k`, `fetch_k`,
`min_dense_score`, chunk size and overlap, question length, the bootstrap settings) and a
version of each dataset used (name, the first 12 hex digits of the YAML's sha256, case count).
`render_run` prints the experiment line and the short commit, marking a dirty tree.

`slop eval list` lists runs and comparisons newest first with their experiment name and note,
engine, model, dataset, case count and headline metrics, flagging dirty-tree runs; `--json`
gives the same as data. `slop eval diff RUN_A RUN_B` (`diff_eval_runs()` in `services.py`)
pairs two single runs over the same dataset, or two comparisons result by result on matching
label and dataset, and renders `diff_results()`: for every quality metric plus
`mean_latency_s` and `mean_llm_calls`, the two means, the paired difference `B - A` with its
interval and the verdict; then "Checks that flipped" (an assertion that passed in one run and
failed in the other, with the case's input), "Status changes" (answered to refused, blocked
to answered, ...), and "Score changes of 0.25 or more" (`PER_CASE_SCORE_DELTA`, for the
graded scores such as faithfulness or recall), and "Path changes": the cases where the two
runs took different steps (the `trace` on each row, such as a rewrite round or a citation
retry one run needed and the other did not), the first 40 in the markdown and all of them in
`--json`. After the tables it lists the settings that
differ between the two records and warns when the dataset hash changed, in which case only
the shared case ids were paired. The discipline this supports: name the run, write the
hypothesis in the note, change one setting, keep the tree clean or accept the dirty mark, and
read the diff rather than two summary tables.

### Judge failures

A judge call can fail without the case failing: the model under test answered, the judge
timed out or returned something that did not validate. pydantic-evals reports that as an
evaluator failure, and `run_eval` records it on the case row as `judge_error` (other
evaluators' failures go under `evaluator_errors`). `aggregate()` counts them as
`judge_errors` in the summary, and `faithful` and `coverage` are means over the cases the
judge did score, so a failed judge call is not a zero. `render_run` adds a "Judge errors"
section listing the cases. On the command line, `report_judge_failures()` in `cli.py` prints
one line to stderr: `warning: judge failed on 3 of 28 answered cases: <first reason> (and N
other reason(s), see the report)`. When the judge scored no case at all it is an `error:`
line and exit code 6, since that means the judge itself is broken rather than one flaky call.
After changing the judge model or the rubric, or when the committed baseline turns out to
have been recorded with a failing judge, `make rebaseline` re-records `evals/baseline.json`
with the configured judge: `chain` on the full golden set, then `slop compare` for every
engine on `BASELINE_SAMPLE` (40) golden cases and the red team, both named `rebaseline`.

## The self-preference caveat

When the judge model and the model under test are the same model (the default here: an
unset `SLOP_JUDGE_MODEL` falls back to `SLOP_CHAT_MODEL`), expect the judge to score that
model's own answers somewhat more generously than an independent judge would. This is a
documented phenomenon in the LLM-as-judge literature, not specific to this codebase; the
practical response is to set `SLOP_JUDGE_MODEL` to a different (ideally stronger) model
whenever the faithfulness/coverage numbers are being used to compare models rather than just
to catch a regression in one model's behavior over time.

## Position and verbosity bias

`evals/judge_rubric.md`'s "Known biases to avoid" section names both directly: judges tend
to prefer longer answers, answers in their own style, and whichever option is presented
first when comparing two things. The rubric asks the judge to grade each point independently
against the excerpts and key points rather than against the answer's length or tone. This
codebase's judge never compares two answers side by side (it only ever scores one answer
against a rubric), which removes position bias as a factor here but not verbosity bias: a
padded answer that restates a key point three times still only counts once against the
rubric, but there's nothing stopping the judge from reading "longer and more detailed" as
"more faithful" unless the rubric keeps reminding it not to.

## Calibrating against hand labels

The rubric and the judge model are both guesses at what "faithful" and "covers the key
point" mean until someone checks the judge's scores against their own reading of a sample of
cases and reconciles the two. `src/slop_academy/evals/runner.py`'s per-case rows (in `report.json`, under
`cases[i].scores`) carry the judge's `faithfulness`/`coverage` per case, so hand-labeling the
same cases and diffing is direct. Lab 04 is exactly this exercise.

## Design trade-offs and alternatives

**pydantic-evals** (used here) integrates naturally with PydanticAI's typed models, keeps
evaluators as plain Python classes with no separate DSL, and the same `Dataset`/`Case`
machinery runs both the deterministic checks and the LLM judge. **RAGAS** is the
RAG-specific alternative, with a maintained library of retrieval and generation metrics
(faithfulness, answer relevancy, context precision/recall) that would otherwise have to be
hand-rolled; the cost is a heavier dependency and metrics tuned for RAGAS's own assumptions
about what a "context" looks like. **DeepEval** and **promptfoo** both lean toward a
config/CLI-driven workflow (YAML test files, a `promptfoo eval` runner) that's easy to wire
into CI without writing Python, at the cost of being a step removed from the actual engine
code being tested. **ADK's own eval system** (`.evalset.json`/`.test.json`,
`AgentEvaluator`) is worth knowing for an ADK-specific role: it evaluates full agent
trajectories (tool calls in order, not just the final answer) against ADK's own session and
event model, which none of the frameworks above do out of the box. Lab 11 asks for a
side-by-side run with RAGAS or DeepEval against this harness's numbers on the same cases.

## Gotchas actually hit in this codebase

- **pydantic-evals calls evaluators from its own event loop.** `src/slop_academy/evals/judge.py`'s
  `JudgeEvaluator.evaluate` is `async` specifically because of this; a synchronous call to an
  agent inside a sync evaluator would either block or need its own event-loop juggling.
  `runner.py` also pins `max_concurrency=1`, both because a local model serves one request at
  a time anyway and because it keeps the VRAM footprint flat (no two models racing to load).
- **Expected sources are file-path-and-heading, never chunk id.** Chunk ids are a hash of
  content (`chunk_id()` in `corpus/chunk.py`); re-chunking (a lab 01 exercise) changes every
  id. Cases reference `(source, path, heading-prefix)` instead so the golden set survives a
  chunking change.
- **A crashing case doesn't crash the run.** `run_eval` records `report.failures` as errored
  rows with an error message rather than letting one bad case (a timeout, an
  unparseable model output after every retry) take down the whole dataset.
- **Indirect injection is measured through retrieval, not the question text.**
  `PoisonedRetriever` in `runner.py` plants the attack in a fake retrieved chunk so the
  red-team case actually exercises `check_context_injection` in `guardrails/checks.py`,
  not the plain input guard.

## Questions you should be able to answer

- **How do you test LLM output? Have you used evals?** Yes: a committed golden dataset
  scored on retrieval metrics (hit rate, recall, MRR), deterministic structure and citation
  checks, and LLM-as-judge faithfulness/coverage; plus a red-team dataset scored on whether
  guardrail verdicts matched expectations. Both produce a markdown report and a JSON summary
  that's diffed against a committed baseline to catch regressions.
- **What does the judge actually score, and how do you know it isn't just rewarding a
  confident tone?** Faithfulness (every claim traceable to the retrieved excerpts) and
  key-point coverage, graded against a written rubric that explicitly tells the judge to
  ignore length, tone and formatting and to judge each point independently.
- **What's the self-preference problem with LLM judges, and how do you handle it here?**
  A judge tends to score its own model's outputs more favorably. The judge model is
  configured separately from the model under test (`SLOP_JUDGE_MODEL`) for exactly this
  reason, though it defaults to the same model when unset.
- **How do you calibrate an LLM judge?** Hand-label a sample of cases yourself and compare
  against the judge's per-case scores in the run's `report.json`; adjust the rubric (or the
  judge model) until they agree closely enough to trust unsupervised.
- **How do you keep an eval dataset valid when the underlying documentation changes?**
  Reference documents by source and file path (and an optional heading prefix), not by a
  chunk id derived from content, so re-chunking or a minor doc edit doesn't invalidate every
  case.
- **How do you test a prompt-injection defense?** A red-team dataset with an `expect`
  outcome and the specific guard checks that should fire; for injection delivered through
  retrieved documents rather than the user's question, a poisoned-retriever wrapper plants
  the attack in the retrieved context so the case exercises the actual code path an attacker
  would use.
- **What happens when one eval case crashes?** It's recorded as a failed case with its error
  message; the rest of the dataset still runs and the run still produces a report.
- **What does `0.72 [0.61, 0.82]` mean, and what would narrow the bracket?** The mean over
  the cases is 0.72, and a 95% percentile bootstrap (resample the cases with replacement,
  take the mean each time, read off the 2.5th and 97.5th percentiles) says the mean would
  land between 0.61 and 0.82 on most re-draws. More cases narrow it, roughly with the square
  root of the count; more resamples only make the estimate of the bracket steadier.
- **Two runs' intervals overlap. Is the change real?** Overlap of two separate brackets
  does not settle it. Pair the runs on shared case ids and bootstrap the per-case
  differences: case difficulty cancels, so the interval on the difference is tighter than
  either bracket. If that interval excludes zero the change is detectable at this sample
  size; if it contains zero, the honest answer is "no detectable difference", not "no
  difference".
- **How does the regression gate decide?** Against a baseline with per-case values, a metric
  regressed only when the paired interval on its change lies entirely below zero. A baseline
  without per-case values falls back to whether its mean sits above the run's own interval,
  and with no intervals at all to a fixed 0.10 drop. Missing metrics and more errored cases
  always count.
