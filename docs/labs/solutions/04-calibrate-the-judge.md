# Lab 04 solution notes: calibrating the judge against hand labels

Open this only after attempting [the lab](../04-calibrate-the-judge.md).

## Approach

Hand labels need the judge's inputs, not a re-run: `report.json` under a run directory keeps,
per case, the question, the answer, the judge's `faithfulness` and `coverage` scores and, under
`reasons.coverage`, the judge's covered-or-missed mark for every key point. So the procedure is
to take an existing run, sample answered cases, grade each one yourself on the rubric's own
scale (faithfulness 1 to 5, coverage as the fraction of key points the answer actually states),
and compare.

The run graded here is the committed baseline's `chain` pass over the full golden set (258
cases, judge the same 4B model as the engine): `20261021-161835-chain-golden`, then recorded as
`chain/golden/258` in `evals/baseline.json`. Fifteen answered cases were drawn with a fixed
seed and graded without looking at the judge's marks first, then compared point by point.

```yaml
# hand-labels.yaml: the rubric's scale, and the key points the answer states, by number
lc-39:  {faithfulness: 4, covered: [1, 4], points: 4}
pai-34: {faithfulness: 5, covered: [2], points: 3}
lc-18:  {faithfulness: 4, covered: [1, 2], points: 3}
# ...
```

A 40-line script reads the labels and the report, normalises faithfulness to 0-1 the way the
report does (`(score - 1) / 4`), and uses `paired_bootstrap` and `bootstrap_mean` from
`src/slop_academy/evals/stats.py` for the bias and the mean absolute error with intervals.

## Measurement

| case | judge faithfulness | hand | judge coverage | hand |
|---|---|---|---|---|
| lc-39 | 0.50 | 0.75 | 0.50 | 0.50 |
| lg-23 | 1.00 | 1.00 | 0.50 | 0.50 |
| adk-04 | 1.00 | 1.00 | 0.67 | 0.67 |
| adk-50 | 0.50 | 0.75 | 0.67 | 0.67 |
| pai-13 | 1.00 | 1.00 | 1.00 | 1.00 |
| pai-34 | 1.00 | 1.00 | 1.00 | 0.33 |
| lc-18 | 0.75 | 0.75 | 0.33 | 0.67 |
| adk-01 | 0.50 | 0.50 | 0.33 | 0.33 |
| pai-03 | 0.75 | 0.75 | 0.33 | 0.33 |
| lc-06 | 0.50 | 0.50 | 0.00 | 0.33 |
| pai-14 | 1.00 | 1.00 | 1.00 | 0.75 |
| pai-52 | 1.00 | 1.00 | 1.00 | 1.00 |
| fg-42 | 1.00 | 0.75 | 1.00 | 0.75 |
| lg-20 | 1.00 | 1.00 | 1.00 | 1.00 |
| fg-12 | 1.00 | 0.50 | 1.00 | 0.75 |

| metric | judge mean | hand mean | judge minus hand (paired) | mean absolute error | exact agreement |
|---|---|---|---|---|---|
| faithfulness | 0.83 | 0.82 | +0.02 [-0.07, +0.10] | 0.08 [0.02, 0.17] | 11 of 15 |
| coverage | 0.69 | 0.64 | +0.05 [-0.07, +0.17] | 0.14 [0.06, 0.25] | 9 of 15 |

Per key point (49 points): 76% agreement; the judge called 7 points covered that the answer
does not state, and missed 5 that it does.

Reading it:

- Faithfulness is in good shape. The bias interval straddles zero and the error is under one
  rubric step. Where the judge was harsher than me (lc-39, adk-50) the answers carried
  `(Source: doc ...)` debris or a detail the excerpt only implies; where it was kinder (fg-42,
  fg-12) it let a wrong ordering claim pass ("after reranking, it fuses rankings", which is
  backwards). Those are the cases to show a stronger judge.
- Coverage leans generous, in a specific way: a fluent, on-topic answer gets points it never
  states (pai-34: the adapters that add the capability automatically; pai-14: the list of
  phases, a key point the dataset's second pass has since replaced; fg-42 and fg-12: the
  last key point in each), and an answer that uses different
  words than the key point loses points it does state (lc-18 names `astream_events` with
  `asyncio.gather` and `stream.interleave` and was marked missed on both; lc-06 names the
  `@tool` decorator and was marked missed). Same-model self-preference predicts the first
  half of that; the second half is the judge matching wording rather than meaning.
- Fifteen cases are not enough to pin the coverage bias: the interval runs from -0.07 to
  +0.17. The point estimate (+0.05) is the size of difference people argue about between
  engines, which is why lab 19 starts from this table and asks how many hand labels a
  verdict needs.

## The rubric change this points at

Two sentences in `evals/judge_rubric.md`, under "Key point coverage":

> A point is covered only if the answer states the fact itself, not a related fact or the
> general topic. Judge the meaning, not the wording: an answer that names the same API or
> setting under its real name covers the point even when the key point words it differently.

Re-judging the same 15 answers is the right test of that change, and it needs a tool the
repo does not have: `./slop eval run` always regenerates the answers, so a re-run compares two
sets of answers as well as two rubrics. A re-judge script that re-scores an existing report
with the current rubric and judge, writing a new run that `./slop eval diff` can pair with the
old one, is the first thing to build before iterating on the rubric. Labs 19 and 22 ask for
the same script; lab 19's reference solution builds it as a `./slop eval judge <run>` command,
on the `solutions/lab-19` branch.

## Gotchas

- Grade with the key points and the answer only, before reading `reasons.coverage`; the
  judge's marks anchor you.
- Normalise faithfulness the same way the report does, or the bias comes out one scale step
  off.
- The judge sees the retrieved excerpts and you do not, unless you open the run's chunks; a
  faithfulness disagreement can be the excerpt's fault (the field-guide chunk for pai-03
  describes this repository's own `Deps` dataclass, so the answer was faithful to a chunk
  that did not answer the question). Runs recorded now keep the chunk ids per case
  (`retrieved_ids` in `report.json`), and `VectorStore.get_chunks()` returns exactly those
  chunks; the run graded here predates that and only has the `source:path` locators.

## What to try next

- The re-judge script above (labs 19 and 22 ask for it), then the rubric change, then the same
  15 cases.
- The same labels against a different judge (`SLOP_JUDGE_MODEL=google:gemini-2.5-flash` or a
  bigger local model) to separate self-preference from rubric wording.
- Grow to 40 labels before trusting any bias estimate under 0.1.

## Changelog

- 2026-10-22: named the run the labels were graded against, and pointed the excerpt gotcha at
  `retrieved_ids` and `VectorStore.get_chunks()`, which newer runs carry.
- 2026-10-22: the next step points at the re-judge script labs 19 and 22 ask for rather than a
  `./slop eval judge` command, which only lab 19's reference solution adds.
- 2026-10-22: `pai-14`'s key points were rewritten in the datasets' second pass
  (`docs/evals/dataset-changelog.md`), so the phase list the judge was credited for is no
  longer a key point; the labels and the run stand as recorded.
- 2026-10-23: the baselines were re-recorded, so the baseline entry named here now holds a newer
  run; the comparison still stands against the run it names.
