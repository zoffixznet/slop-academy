# Lab 19: judge statistics: sample sizes, pairwise scoring and agreement with hand labels

## Goal

Find out how much the judge's numbers can be trusted, as numbers: how wide the intervals on
`coverage` and `faithful` are at 10, 40 and 150 cases, whether a pairwise (A versus B)
judge agrees with the absolute one, how often it changes its mind when the two answers swap
places, and how well it agrees with your hand labels from lab 04 and with a second judge
model, as a kappa.

## Before you start

- [Judge statistics](../field-guide/judge-statistics.md): "The concept" (interval widths by
  case count, paired versus separate brackets, absolute versus pairwise scoring, agreement and
  test-retest), "Where this repo uses it" (`bootstrap_mean`, `paired_bootstrap`, the judge and
  re-judging a stored run) and the last question, on how many cases a +0.05 shift needs.
- [LLM evals](../field-guide/evals.md): "The LLM judge", all of "Confidence intervals and
  experiment discipline" (reading `mean [lo, hi]`, paired differences, the regression check,
  experiment records), "The self-preference caveat", "Position and verbosity bias",
  "Calibrating against hand labels", "Judge failures" and "Common mistakes".
- The README's [Experiments and intervals](../../README.md#experiments-and-intervals) (what
  `./slop eval diff` prints and how to read a verdict) and
  [Choosing a judge](../../README.md#choosing-a-judge) (the second judge).
- [Engine walkthroughs](../field-guide/walkthroughs/README.md): the five-engine table and
  the paragraph after it. Those are single runs; this lab is about why that is not enough.
- [Reading the pydantic-evals source](../field-guide/reading-the-source/pydantic-evals.md):
  how an evaluator's output becomes a report row, and where a judge failure lands.
- [Exercise 05](../exercises/05-judge-rubric.md): scores went up and nothing changed. Do it
  first if you have not; it is the judge moving on its own, which is this lab's noise floor.
  The [evals as a CI gate](../exercises/design/02-evals-as-a-ci-gate.md) design exercise
  turns the sample-size question into a false-positive budget.
- Failure mode: [7, judge optimism](../field-guide/failure-modes.md#7-judge-optimism): what
  the judge credited that the answer never said, counted.
- [Design rationale](../design-rationale.md#pydantic-evals-with-intervals-and-paired-diffs):
  why every number carries a bootstrap interval and why diffs are paired.
- Related: [lab 04](04-calibrate-the-judge.md) (the hand labels this lab reuses),
  [lab 22](22-judge-bias-audit.md) (the biases, each as a controlled experiment),
  [lab 30](30-judge-robustness.md) (answers written to fool the judge) and
  [lab 29](29-screener-grader-consistency.md) (the same questions for the screener's grader).

## Background

The judge is `JudgeEvaluator` in `src/slop_academy/evals/judge.py`: a PydanticAI agent with
`output_type=JudgeVerdict` (faithfulness 1-5, one covered/missed entry per key point),
instructed by `evals/judge_rubric.md`, built by `build_judge_agent()` on the judge model
(`src/slop_academy/cli.py` builds it with `pydantic_ai_model(s.judge, s)` and hands it to
the runner) and prompted by `judge_prompt()` with the question, the excerpts the engine
saw and the answer. Every case row in `report.json` carries its
`scores` and the judge's `reasons`; `aggregate()` in `src/slop_academy/evals/runner.py`
turns the per-case values into means with 95% bootstrap intervals from `bootstrap_mean()`
in `src/slop_academy/evals/stats.py`, which also has `paired_bootstrap()`,
`unpaired_bootstrap()`, `Interval` and `verdict()`. `diff_results()` in `report.py` lists
score moves of `PER_CASE_SCORE_DELTA` (0.25) or more. The judge never compares two answers
today, so position bias cannot show in its scores; verbosity bias can (the rubric names
both). The golden set has 258 cases; `-n` takes the first N, so a 10-case run is a subset
of a 40-case run and pairs with it. Read "Confidence intervals and experiment discipline",
"Position and verbosity bias" and "Calibrating against hand labels" on the
[evals page](../field-guide/evals.md), and lab 04 for the hand-label format.

## Where to work

- `src/slop_academy/evals/judge.py`: `JudgeVerdict`, `judge_prompt()`,
  `build_judge_agent()`; a second verdict type and prompt for the pairwise judge.
- `src/slop_academy/evals/stats.py`: the bootstrap helpers; a kappa belongs next to them
  (they already compute with numpy; scikit-learn is not installed).
- `src/slop_academy/evals/runner.py` (`write_run()`) and `experiments.py`: a re-judging
  script that reads an existing `report.json`, re-scores it, and writes a new run directory
  with its own experiment record, so a diff isolates the judge from the engine.
- `src/slop_academy/config.py`: `judge_model` (`SLOP_JUDGE_MODEL`), `bootstrap_resamples`,
  `bootstrap_seed`.
- `tests/test_stats.py`: `test_interval_narrows_with_more_cases` and the paired-versus-
  unpaired test are the reference for what the numbers should do.

## Hints

- One 150-case run gives all three widths: `summary.intervals` for n=150, and
  `bootstrap_mean()` over the first 10 and the first 40 per-case values from the same
  `report.json` for the rest. Run `-n 10` and `-n 40` for real as well and compare: the
  gap between the subsampled and the re-run brackets is run-to-run noise, the engine's and
  the judge's together.
- Tabulate width against n and check it against the square-root rule the evals page
  states; then write down the smallest `coverage` difference a 40-case diff could call
  "better", which is the number every other lab's verdict depends on.
- Pairwise: build pairs from two runs' `report.json` (the same case id, two engines or two
  models), ask a `PairVerdict(winner, reason)` judge, and run every pair twice with A and B
  swapped. The inconsistency rate is the position bias; a win rate's interval is a
  `bootstrap_mean()` over 1 / 0.5 / 0 outcomes, which you can set beside the paired
  interval on absolute `coverage` for the same two runs.
- Agreement: Cohen's kappa over per-key-point covered/missed decisions (judge versus hand
  labels, judge versus judge), plus plain agreement, and test-retest: the same judge twice
  on the same report before comparing it with anything else. Resample case ids to put an
  interval on the kappa, the way `paired_bootstrap()` resamples differences.
- A second judge is one environment variable (`SLOP_JUDGE_MODEL=google:gemini-2.5-flash`,
  README "Choosing a judge"). Re-judge the same report rather than re-running the engine,
  or the comparison mixes engine noise into judge disagreement.

## Eval command

```sh
./slop eval run -e chain -n 150 -x lab19-judge-n150 --note "absolute judge, local 4B, 150 cases"
./slop eval run -e chain -n 40 -x lab19-judge-n40 --note "same, 40 cases"
./slop eval run -e chain -n 10 -x lab19-judge-n10 --note "same, 10 cases"
# re-judge the 40-case report with a second judge (your script writes a new run directory):
SLOP_JUDGE_MODEL=google:gemini-2.5-flash <your re-judge script> <lab19-judge-n40 run> -x lab19-judge-n40-gemini
./slop eval list
./slop eval diff <lab19-judge-n40 run> <lab19-judge-n40-gemini run>
./slop eval history -p lab19-
```

Give the re-judged run its own experiment record (`experiment_record()` with the name and a
note saying which judge), so `./slop eval list` shows the judge next to the run and the diff
reports `judge_model` under "Settings that differ", which here is the one setting that
should differ.

Success is a table of interval widths at n=10, 40 and 150 for `coverage` and
`faithfulness` that shrinks roughly with the square root of n; a judge-versus-judge diff
whose `coverage` and `faithfulness` rows you can read either way, with the "Score changes
of 0.25 or more" table as the list of cases to hand-check; a kappa for judge-versus-hand
and judge-versus-judge with its interval (and the test-retest kappa above both); and a
position-bias inconsistency rate from the swapped pairs. The diff must show no change in
`recall@5`, `citations_valid` or `mean_llm_calls`, since only the judge changed; anything
else means the re-judge script altered the rows.

## Stretch goal

Make the judge an ensemble: three verdicts per case (two models, or one model at two
temperatures and a swapped key-point order), majority vote per key point, and compare its
kappa against your labels with the single judge's. Then use `unpaired_bootstrap()` on the
same two runs with the case ids shuffled to show, on real data, how much pairing buys.

## Checkpoint questions

1. How does the paired interval differ from two unpaired intervals on the same runs, which
   test in `tests/test_stats.py` demonstrates it, and when does pairing buy nothing?
2. What is the smallest `coverage` difference a 40-case paired diff can call "better", where
   does that number come from, and what does it mean for the verdicts in every other lab?
3. Why re-judge a stored report rather than re-run the engine when comparing judges, and
   which diff rows must be unchanged to prove the script did only that?

---

Solution notes: [solutions/19-judge-statistics.md](solutions/19-judge-statistics.md). Open them only after attempting the lab.
