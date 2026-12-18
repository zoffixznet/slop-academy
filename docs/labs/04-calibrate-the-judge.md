# Lab 04: calibrate the LLM judge against your own hand labels

## Goal

Hand-grade a sample of golden-set answers yourself, compare your labels against the LLM
judge's `faithfulness`/`coverage` scores for the same cases, and adjust the rubric (or the
judge model) until they agree closely enough to trust unsupervised.

## Background

`JudgeEvaluator` in `src/slop_academy/evals/judge.py` scores every answered golden case with
a PydanticAI agent (`build_judge_agent()`, `output_type=JudgeVerdict`, two retries)
instructed by `evals/judge_rubric.md`: `faithfulness` from 1 to 5, reported as `(score - 1)
/ 4` next to its `faithfulness_reason`, and, per key point, whether the answer covers it
(`coverage` is the fraction covered, and `reasons.coverage` keeps the per-point marks). The
judge sees the question, the retrieved excerpts, the answer and the key points
(`judge_prompt()`), never a reference answer, and never two answers side by side. The judge
model defaults to the model under test: `Settings.judge` falls back to `chat_model` when
`SLOP_JUDGE_MODEL` is unset, which is exactly the self-preference scenario the evals page
warns about. Measured once against fifteen hand-labelled answers (failure mode 7), the
default judge credited 7 of 49 key points the answer never stated and missed 5 it did, and
the synthetic golden cases get a perfect faithfulness score far more often than the
hand-written ones.

## Before you start

- [LLM evals](../field-guide/evals.md): "How to read the report", "The self-preference
  caveat", "Position and verbosity bias", "Calibrating against hand labels", and "Confidence
  intervals and experiment discipline" for the intervals your agreement numbers need.
- [Choosing a judge](../../README.md#choosing-a-judge) in the README: how to point the judge
  at a different model, and what happens to `--check` when you do.
- Reading guide: [pydantic-evals](../field-guide/reading-the-source/pydantic-evals.md), for
  how an `Evaluator` records `EvaluationReason`s and how this judge differs from the
  library's `LLMJudge`.
- The [chain walkthrough](../field-guide/walkthroughs/chain.md): what an answer and its
  citations look like before the judge sees them.
- Failure mode [7, judge optimism](../field-guide/failure-modes.md#7-judge-optimism), with
  the real cases the judge got wrong and the filter that does not exist for it.
- Design rationale: [pydantic-evals with intervals and paired
  diffs](../design-rationale.md#pydantic-evals-with-intervals-and-paired-diffs), on what the
  intervals bound and what they do not (judge bias).

## Where to work

These hooks, settings and modules exist today; nothing below is solved.

- `evals/judge_rubric.md`: the instructions the judge agent runs under. This is the first
  thing to edit if the judge and your hand labels disagree in a consistent direction.
- `src/slop_academy/evals/judge.py`: `JudgeEvaluator.instructions()` and `.prompt()` are the
  two subclass hooks that change what the judge reads (a hardened rubric, the answer fenced
  off as untrusted data, a different grading order) without touching the scoring;
  `build_judge_agent(model, instructions=...)` builds the agent with instructions other than
  the rubric file; `JudgeVerdict` and `KeyPointCheck` are the schema the judge must fill in.
  `run_eval(judge_evaluator=...)` in `src/slop_academy/evals/runner.py` runs a whole eval with
  your instance.
- `src/slop_academy/config.py`: `judge_model` (`SLOP_JUDGE_MODEL`), to point the judge at a
  different model than the one under test. It is in `SETTING_KEYS`, so a diff between runs
  with different judges says so, and `--check` skips faithfulness and coverage when the judge
  differs from the baseline's.
- `src/slop_academy/evals/stats.py`: `bootstrap_mean()` and `paired_bootstrap()` give your
  agreement numbers the same intervals the reports use; `verdict()` and `fmt_interval()`
  print them the same way.
- `report.json` under a run's directory (`data/runs/<run>/`): each entry in `cases` has the
  `question`, the `answer`, `scores.faithfulness` and `scores.coverage`,
  `reasons.faithfulness` and `reasons.coverage`, and, on runs recorded now, `retrieved_ids`;
  `VectorStore.get_chunks()` (`src/slop_academy/store/qdrant.py`) returns exactly those
  chunks, so you can read what the judge saw (`tests/test_lab_hooks.py` shows the round trip).
  Everything you need to grade a case yourself, without re-running anything.

## Hints

- Grade a sample (ten to fifteen cases is enough to see a pattern; forty before trusting a
  bias estimate under 0.1) on the rubric's own scale: faithfulness 1 to 5, and coverage as
  which key points the answer states. Grade with the key points and the answer only, before
  reading `reasons.coverage`; the judge's marks anchor you. Normalise your faithfulness the
  way the report does, or the bias comes out one scale step off.
- Sample where the judge is weakest: the hand-written cases (the first 36 of `golden`) and
  `golden-hard`, rather than the synthetic single-chunk cases the judge finds easy.
- Report three numbers, each with an interval: the paired mean difference, judge minus hand
  (the bias); the mean absolute error; and per-key-point agreement (points marked covered
  that the answer does not state, and the reverse). Disagreement has shapes: a fluent answer
  credited for points it never states is one, a point marked missed because the answer used
  different words than the key point is another, and the two need different fixes.
- If the judge consistently over-scores, try `SLOP_JUDGE_MODEL` pointed at a different model
  than `SLOP_CHAT_MODEL` before assuming the rubric is the problem: self-preference alone
  produces exactly this pattern. The judge sees the retrieved excerpts, so a faithfulness
  disagreement can also be the excerpt's fault (faithful to a chunk that did not answer the
  question); open the chunks before blaming the judge.
- The rubric names verbosity and position bias under "Known biases to avoid". If your hand
  labels disagree specifically on long, padded answers, that is the bias to chase first;
  position bias is not in play here, since this judge never compares two answers (lab 22 does).
- Re-running `./slop eval run` after a rubric change regenerates the answers, so the new run
  compares two sets of answers as well as two rubrics. To test a rubric change on its own,
  re-judge the stored report: `report.json` keeps everything the judge needs, and a script
  that re-scores it with `build_judge_agent()` and writes a new run directory (labs 19 and 22
  use the same script) turns rubric iteration into a paired `./slop eval diff`.

## Eval command

```sh
./slop eval run -e chain -n 40 -x lab04-judge-local --note "judge = the chat model"
# hand-label fifteen of its answered cases from data/runs/<run>/report.json, then compute
# the bias and the mean absolute error with intervals (src/slop_academy/evals/stats.py)
SLOP_JUDGE_MODEL=google:gemini-2.5-flash ./slop eval run -e chain -n 40 -x lab04-judge-gemini --note "independent judge"
./slop eval diff <lab04-judge-local run> <lab04-judge-gemini run>
./slop eval run -e chain -d golden-hard -x lab04-hard-local
./slop eval history -p lab04-
```

Success is a table of the judge's scores next to yours for every graded case, the bias and
error with their intervals, the per-key-point agreement, and one sentence on which judge you
would trust and for what. Note what the diff between the two judged runs is and is not: its
"Settings that differ" names `judge_model`, but the answers were regenerated too, so the
`faithfulness` and `coverage` rows mix judge and model variance; the agreement against your
labels is the number that isolates the judge. Re-run against the same labels after each rubric
or judge-model change to see whether agreement improved.

## Stretch goal

Write a small script that computes agreement (mean absolute difference, a correlation
coefficient, or Cohen's kappa on coverage) between your hand labels and the judge's scores
across a batch of runs, so calibration becomes a number you can track with `./slop eval history`
instead of an impression. Give it the re-judge mode from the hints, so a rubric change is
scored on the same answers.

## Checkpoint questions

1. Why is an eval run after a rubric change not a clean test of the rubric, and what would
   make it one?
2. The judge's coverage is +0.05 above your labels with an interval of [-0.07, +0.17] on
   fifteen cases. What can you conclude, and how many labels would you want before acting on
   it?
3. Which of the report's metrics never pass through the judge, and why should you read them
   first?

---

Solution notes: [solutions/04-calibrate-the-judge.md](solutions/04-calibrate-the-judge.md). Open them only after attempting the lab.
