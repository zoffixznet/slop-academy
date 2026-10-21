# Lab 04: calibrate the LLM judge against your own hand labels

## Goal

Hand-grade a sample of golden-set answers yourself, compare your labels against the LLM
judge's `faithfulness`/`coverage` scores for the same cases, and adjust the rubric (or the
judge model) until they agree closely enough to trust unsupervised.

## Background

`src/slop_academy/evals/judge.py`'s `JudgeEvaluator` scores every answered golden case with a
PydanticAI agent (`output_type=JudgeVerdict`) instructed by `evals/judge_rubric.md`:
faithfulness (1-5, normalised to 0-1 in the report) and, per key point, whether the answer
covers it. The judge model defaults to the same model under test
(`Settings.judge` falls back to `chat_model` when `SLOP_JUDGE_MODEL` is unset), which is
exactly the self-preference scenario the evals field guide page warns about.

## Where to work

- `evals/judge_rubric.md`: the instructions the judge agent runs under. This is the first
  thing to edit if the judge and your hand labels disagree in a consistent direction.
- `src/slop_academy/evals/judge.py`: `judge_prompt()` (what the judge actually sees per
  case) and `JudgeVerdict` (the schema it must fill in), if the rubric alone isn't enough.
- `src/slop_academy/config.py`: `judge_model` (`SLOP_JUDGE_MODEL`), to point the judge at a
  different model than the one under test.

## Hints

- Run an eval, then read `report.json` under the run's output directory
  (`data/runs/<timestamp>-.../report.json`): each entry in `cases` has `scores.faithfulness`
  and `scores.coverage` alongside the `answer` text and the question, everything you need to
  grade the same case yourself without re-running anything.
- Grade a sample (ten to fifteen cases is enough to see a pattern) using the exact same
  1-5 faithfulness scale and per-key-point coverage the rubric asks the judge to use, so your
  labels and the judge's scores are directly comparable.
- If the judge consistently over-scores, try `SLOP_JUDGE_MODEL` pointed at a different model
  than `SLOP_CHAT_MODEL` before assuming the rubric is the problem: self-preference alone can
  produce exactly this pattern.
- The rubric already names verbosity and position bias as failure modes to watch for
  (`evals/judge_rubric.md`'s "Known biases to avoid"); if your hand labels disagree
  specifically on long, padded answers, that's the bias to chase first.

## Eval command

```sh
slop eval run -e chain -n 15
```

then compare `report.json`'s per-case `scores.faithfulness`/`scores.coverage` against your
own labels for the same cases; re-run after each rubric or judge-model change to see whether
agreement improved.

## Stretch goal

Write a small script that computes agreement (for example mean absolute difference, or a
correlation coefficient) between your hand labels and the judge's scores across a batch of
runs, so calibration becomes a number you can track instead of an impression.

---

Solution notes: [solutions/04-calibrate-the-judge.md](solutions/04-calibrate-the-judge.md). Open them only after attempting the lab.
