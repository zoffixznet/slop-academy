# Lab 64: error analysis, from failing answers to a failure taxonomy and the evals it implies

## Goal

Find out how this application fails before deciding what to measure. Take 100 rows of one
eval run, picked at random, and read every one: the question, the answer, its quotes, what
was retrieved and, where the row is not enough, the trace. Write a pass or fail judgement and
a note in your own words for each row. Then group the notes into five to eight failure
categories you define, assign every failing row to them, and count them with intervals.

Let the counts decide the rest of the lab:

- **Fix the largest category** you can act on, and show the change with a paired
  `./slop eval diff` on the metric that category drives: once on the rows you read, and once
  on a held-out sample that shares none of them.
- **Write one evaluator** that detects a category the existing checks miss, deterministic or
  a narrow judge question. Measure it against your labels as precision and recall.

Then measure the labels themselves. Relabel 30 rows blind a day later and compute your
test-retest agreement as Cohen's kappa. Have the local model apply your written categories
to rows you labelled, and compute its kappa against you, per category. Only at the very end,
compare your taxonomy with the project's own catalogue of failure modes. Say what each one
has that the other lacks, and how many of your categories the existing evaluators already
detect.

## Time and requirements

- About 6 hours hands-on. Reading and noting 100 rows is about two and a half hours of it,
  grouping and relabelling about an hour. The rest goes to the fix, the evaluator, the model
  labeller and the statistics.
- Unattended GPU time is about an hour. That covers four sampled runs of 100 golden cases
  with the judge on (10 to 15 minutes each with `chain`) and the model labeller's pass over a
  few hundred rows.
- GPU: the budgeted chat model, which answers, judges and labels, one call at a time, and
  the embedder for retrieval during the runs. Reading, annotating and computing the
  statistics need no model.
- Dependencies: nothing new. Cohen's kappa is a few lines over numpy, which is already
  installed. scikit-learn is not a dependency of the project, and you do not need it.

## Before you start

- [Error analysis](../field-guide/error-analysis.md): "The concept" and "Where this repo
  uses it". The first covers the method: open and axial coding, counting, the three ways a
  category ends, and agreement. The second covers the sample and sheet commands, and what
  each existing check can and cannot see.
- [LLM evals](../field-guide/evals.md): "Evaluators", "Calibrating against hand labels" and
  "Paired differences".
- [Judge statistics](../field-guide/judge-statistics.md): "The concept", for agreement
  corrected for chance and for intervals on small sets.
- [Tracing with OpenTelemetry](../field-guide/tracing.md): "Trace ids on results and eval
  rows" and "Debugging a bad answer", for the trace behind a row you cannot judge from the
  row alone.
- Walkthrough: [chain](../field-guide/walkthroughs/chain.md), "The prompt the model saw" and
  "Guard verdicts", so you know where each field of a row comes from.
- [Cookbook](../cookbook.md): "11. Add an evaluator", for the shape of the evaluator you write.
- Design rationale: [named experiments](../design-rationale.md#named-experiments).
- Related labs: [04](04-calibrate-the-judge.md) labels the judge's scores against your own
  reading, the same skill pointed at the judge. [19](19-judge-statistics.md) asks for the
  kappa you write here. [45](45-data-flywheel.md) turns user feedback into eval cases, and
  [08](08-opentelemetry-tracing.md) reads traces for one inefficiency.
- Left off this list on purpose: [failure modes seen in the evals](../field-guide/failure-modes.md)
  is one finished answer to this lab. You read its table at Level 1, and that is fine. Do not
  open it again until the last step, or your categories will be its headings.

## Background

Most labs hand you a metric and ask you to move it. This one asks where the metrics come
from. A score like coverage or `citations_valid` was chosen because someone
read outputs and saw that failure often enough to want it counted. The checks this
repository has catch the failures its authors saw. They cannot catch a failure nobody named.
Error analysis is the way to name them. Read a random sample and write down what went wrong,
in words, before deciding on any category. Group the notes, count them, and only then decide
what to fix and what to measure. Teams that skip this step build evaluators for failures they
imagined and miss the ones that dominate. That is why the method sits at the start of the
eval workflow, and why interviewers ask how you would decide which evals to write.

The method has a step a script cannot do for you. The open coding (one note per row, in your
own words) is the part that finds what no check looks for. A model can apply your categories
later, but a model that writes the notes reports what looks odd to a model.

These pieces already exist:

- **A reproducible random sample.** `./slop eval run --sample 100 --sample-seed 1` runs 100
  golden cases picked by `sample_cases()` in `src/slop_academy/evals/runner.py`, not the
  first 100, which on golden are mostly LangChain and LangGraph questions. The pick depends
  only on the seed and the case ids, so a later run with the same options pairs with it case
  by case. `--sample-offset 100` with the same seed gives the next 100 in the seed's order, a
  held-out sample with none of the first one's cases. The report records the size, seed and
  offset under `sample`.
- **The rows.** `report.json` holds one row per case, built by `_summary_row()` in
  `src/slop_academy/evals/runner.py`. A row carries the question, status, answer, quotes with
  where they came from, retrieved sources and ids, guard verdicts, tool log, retries, token
  counts, scores, assertions, the evaluators' reasons and the `trace_id`. The answer log
  (`read_answers()` in `src/slop_academy/answer_log.py`) holds what `./slop ask` and the web
  Study screen answered. With `SLOP_TRACING=phoenix`, `phoenix_trace_url()` in
  `src/slop_academy/tracing.py` turns a trace id into a Phoenix link.
- **The sheet.** `./slop eval sheet RUN` writes those rows as YAML under
  `data/annotations/`, built by `build_sheet()` in `src/slop_academy/evals/annotations.py`
  from `run_rows()` (and `answer_rows()` for `--answers N` logged answers). Each `SheetRow`
  adds what the dataset case expected and leaves three fields for you: `judgement`, `note`
  and `labels`. `--blind` leaves out the run's failed checks, scores and reasons, and
  `--sample 30 --sample-seed 2` keeps a random 30. `write_sheet()` refuses to replace a sheet
  you have written in. `read_sheet()` loads one back as an `AnnotationSheet`, and refuses a
  label that is not declared under `categories`, a label on a row not judged `fail`, and a
  repeated id.
- **The checks a category may already fail.** `StructureChecks`, `RefusalCorrect` and
  `RetrievalMetrics` are in `src/slop_academy/evals/evaluators.py`, and `JudgeEvaluator` is
  in `src/slop_academy/evals/judge.py`.
- **The statistics.** `bootstrap_mean()` and `paired_bootstrap()` are in
  `src/slop_academy/evals/stats.py`.
- **A model for the labeller.** `langchain_chat_model()` in `src/slop_academy/llm.py` points
  at the budgeted tag, as `synthesize()` in `src/slop_academy/evals/synth.py` uses it.

What does not exist is everything that turns notes into findings. Nothing counts categories
or puts intervals on the counts. There is no kappa, no labeller and no taxonomy. Those are
the lab.

## Where to work

- **The run.** Start Phoenix (`make phoenix-up`) and run with `SLOP_TRACING=phoenix`, so
  every row has a trace to open. Use the engine you read end to end at Level 1 (`chain`)
  unless you have a reason to pick another, and keep the judge on: its reasons are part of
  what you compare your notes with afterwards.
- **The sheet.** `./slop eval sheet RUN --blind`, with `--answers 20` if you have used
  `./slop ask` or the Study screen enough for the log to hold real questions. Work in the file
  it writes. Commit nothing from `data/`.
- **Your analysis.** Write a script of your own in `scripts/` (say `error_analysis.py`). It
  loads the sheet with `read_sheet()` and the run's `report.json`, and prints your tables:
  counts per category with intervals, which existing assertions each category's rows fail,
  and the agreement figures. Put `cohen_kappa()` next to the bootstrap helpers in
  `src/slop_academy/evals/stats.py`, with tests for perfect agreement, chance-level agreement
  and the case where both raters always say no.
- **The fix.** It goes wherever the top category points: the answer prompt (`SYSTEM_PROMPT`
  in `src/slop_academy/engines/common.py`), the retriever, a guard, the refusal rule.
- **The evaluator.** A pydantic-evals `Evaluator` in `src/slop_academy/evals/evaluators.py`,
  appended to the list `_run_eval()` builds in `src/slop_academy/evals/runner.py`, so every
  later run reports it. Test it on hand-built `EngineResult`s, one that has the failure and
  one that does not.
- **The labeller.** A module of your own in `src/slop_academy/evals/` (say `labeller.py`).
  It takes a sheet and your categories, asks the chat model for each row's labels with
  structured output, and writes them to a copy of the sheet, so `read_sheet()` checks them.
  Test it with `FakeStructuredChat` from `tests/fakes.py`.

## Hints

- **Read before you categorise.** Judge and note at least 40 rows before you write down a
  single category name. If a category occurs to you early, write it in the note and keep
  reading.
- **Read blind first.** Note each row on the `--blind` sheet. Afterwards, write a second
  sheet without `--blind` (with `-o`, so the first one stays as it is), or open
  `report.json`, and compare your judgements with the assertions. Rows you failed that
  every check passed are what this lab is for. Rows the checks failed that you passed are
  false alarms; count them too.
- **Note the first step that went wrong.** A refusal after retrieval missed the right page is
  a retrieval failure. `retrieved` against the expected `sources`, and `./slop search` on the
  question, tell you where the right chunk ranked.
- **Read all 100 rows, passes included.** Keep a running count of rows since the last new
  category. If new categories are still appearing at row 100, say so in the write-up, and
  read on with `--sample-offset 100` if you have the time.
- **Write definitions someone else could apply.** Each category gets one line, plus a
  boundary case that says which side it falls on. If two categories would get the same fix,
  merge them. If one category would need two different fixes, split it. When you change a
  definition, relabel the rows you labelled before the change.
- **Report rates with intervals.** Count with a 0 or 1 per row through `bootstrap_mean()`:
  each category's share of all 100 rows, and of the failing rows. A row with two labels
  counts in both, so say how the shares add up. Two categories whose intervals overlap
  widely are not ranked by their point estimates.
- **The retest has to be blind to your first pass.** Make the retest sheet with
  `--sample 30 --sample-seed 2 --blind -o`, a day or more later, and do not open the first
  sheet while you fill it in. Compute kappa on the judgement and on each category as a yes
  or no per row. Put an interval on each by resampling the rows. A category below about 0.6
  against yourself needs a sharper definition before any model is asked to apply it.
- **Watch the kappa edge cases.** When both labellings say "no" to a category on every row,
  chance agreement is 1 and kappa is undefined; report the raw agreement instead. On rare
  categories, show the disagreement counts next to the kappa.
- **Keep the labeller's inputs and outputs apart.** Give the model what you saw: the
  question, answer, quotes and retrieved sources, plus each category's definition and one
  example. Never give it your notes. Keep 30 of your labelled rows for writing and tuning the
  prompt, and measure it on the other 70. A 4B model is often more reliable with one yes or
  no question per category than with one call that picks from all of them. That costs one
  call per row and category, so count the calls.
- **Measure the fix twice.** The run after the fix on the same sample (`--sample 100
  --sample-seed 1`) shows the gain on the rows that shaped it. The held-out pair
  (`--sample-offset 100`, before and after) shows whether it generalises. Report both, and
  name the metric each category drives before you run anything.
- **Validate the evaluator against labels it has not seen.** To check it on stored rows
  without re-running the engine, either build the `EngineResult` it needs from each row
  (the answer, the quotes and the `retrieved_ids` are there, and `VectorStore.get_chunks()`
  returns the chunk texts), or write the check as a function of the row first and wrap it in
  the `Evaluator` afterwards. Rows you did not look at while writing it are the held-out
  run's: label those for this one category, a yes or no each. Precision and recall over 10
  positives are wide; give the counts.
- **The last step is the comparison.** Map each of your categories to a mode on the failure
  modes page, or to none. Then list the modes that never showed up in your 100 rows, and say
  why: the sample, the engine, or a fix made since the page's runs.

## Eval command

```sh
make phoenix-up
SLOP_TRACING=phoenix ./slop eval run --sample 100 --sample-seed 1 -x lab64-baseline --note "the 100 rows to read"
./slop eval sheet RUN --blind
./slop eval sheet RUN --sample 30 --sample-seed 2 --blind -o retest.yaml
SLOP_TRACING=phoenix ./slop eval run --sample 100 --sample-seed 1 --sample-offset 100 -x lab64-holdout-before
./slop eval run --sample 100 --sample-seed 1 -x lab64-fix --note "the fix for the top category"
./slop eval run --sample 100 --sample-seed 1 --sample-offset 100 -x lab64-holdout-fix
./slop eval diff RUN_BASELINE RUN_FIX
./slop eval diff RUN_HOLDOUT_BEFORE RUN_HOLDOUT_FIX
./slop eval history -p lab64-
```

`RUN` is the run name `./slop eval run` prints (`run: ...`), the same name `./slop eval list`
shows.

Report these:

- **The taxonomy.** Each category's name and definition, its count and share of the 100
  rows with an interval, its share of the failing rows, and the row ids of one clear example.
  Add the number of rows read since the last new category.
- **What the checks already catch.** For each category, the share of its rows that fail at
  least one existing assertion, and which assertion that is. Also count the rows you failed
  that every assertion passed, and the rows the checks failed that you passed.
- **Agreement.** Your test-retest kappa on the judgement and per category, each with an
  interval. The model labeller's kappa against your labels per category, on the 70 rows it
  was not tuned on, with its calls and time.
- **The fix.** The two paired diffs (the rows you read, and the held-out sample) on the
  metric the category drives, with `not_blocked`, `refusal_correct` and `citations_valid` as
  guards against a regression elsewhere.
- **The evaluator.** Its precision and recall against your labels, with the counts. Also say
  whether it moved in the `lab64-fix` run the way your labels say it should.
- **The comparison.** How many of your categories match a mode on the failure modes page,
  how many are new, and which modes you never saw.

## Stretch goal

Run the validated labeller over a whole golden run (all 258 cases) and report each
category's share across the full set with intervals, next to your hand counts on 100. Where
they differ by more than the intervals allow, find out whether the sample or the labeller is
wrong. As a second stretch, apply the same taxonomy to a second engine (`lc-agent` or
`pydantic-ai`, same sample and seed). Find the categories that only one engine shows, and
check whether any of your categories never needed a name on `chain` because the engine
cannot fail that way.

## Checkpoint questions

1. Your notes fail 9 rows that every existing assertion passed. What do those rows say about
   the evaluators, and how do you tell an engine failure the judge missed from a row where
   you and the judge disagree about what the question asks?
2. One category has a raw test-retest agreement of 0.92 and a kappa of 0.35. What does that
   combination mean, what do you change before the labeller sees that category, and how do
   you check the change worked?
3. The fix removes most of the top category on the 100 rows you read, but the held-out diff
   on its metric contains zero. Give two explanations and the measurement that tells them
   apart.

---

Solution notes: [solutions/64-error-analysis.md](solutions/64-error-analysis.md). Open them only after attempting the lab.
