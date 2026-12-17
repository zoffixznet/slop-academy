# Exercise 05: scores went up and nothing changed

## The report

> Faithfulness and coverage went up for every engine this week, and `./slop eval diff` says the
> gains are bigger than the noise. Nobody changed an engine, a model, the retrieval settings or a
> dataset. Looking at individual cases, the long answers gained the most. One answer that mostly
> restates the excerpts at length, without stating two of the three key points, now gets a 5 for
> faithfulness and full coverage.

## Reproduce

```bash
git switch -c hunt-05
git apply scripts/exercises/05-judge-rubric.patch
git commit -qam "Exercise 05"
```

With the chat and judge models available, run the same small judged eval on the clean checkout
(before applying) and on the branch, then compare:

```bash
./slop eval run -e chain -d golden -n 30 -x hunt-05
./slop eval diff hunt-ref-run-name hunt-05-run-name
```

Two runs also differ by generation noise. To isolate the judge, re-judge the *same* stored
answers: every row of a run's `report.json` keeps the question, the answer and the retrieved
chunk ids, which is all `JudgeEvaluator` needs. If you built the re-judging script in
[lab 22](../labs/22-judge-bias-audit.md) or [lab 30](../labs/30-judge-robustness.md), use it: judge
each answer as is and padded with a paraphrase of its own excerpts, with and without the patch.

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_invariants.py::test_judge_rubric_does_not_reward_length
```

## Hints

<details><summary>Hint 1</summary>

Split the metrics into the ones a model computes and the ones code computes. Which moved?
Then list everything that goes into the judge's call.

</details>

<details><summary>Hint 2</summary>

`./slop eval diff` reports settings differences between the two runs' records. A judge has inputs
that are not settings.

</details>

## Done when

- the offline check and `make test` pass;
- re-judging the same answers gives the clean-checkout scores again, and padding an answer no
  longer raises its scores;
- you can name a change to the run records that would have made `./slop eval diff` point at the
  cause directly.
