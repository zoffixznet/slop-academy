# Exercise 15: the regression check failed a better run

## The report

> Our nightly job runs `slop eval run --retrieval-only -d golden-hard --check` and fails the
> build on a non-zero exit. The night after a retrieval fix was merged it went red with exit 7:
>
> `regression: retrieval@k5/golden-hard/63 hit@5: RUN_A -> RUN_B (change +LO to +HI)`
>
> Every number in that line says the run got better, and `slop eval diff` between the baseline
> run and this one says "better" too. Runs that change nothing still pass.

## Reproduce

```bash
git switch -c hunt-15
git apply scripts/exercises/15-regression-check.patch
git commit -qam "Exercise 15"
```

With the embedding model, in a copy of your data dir (see the
[README](README.md#keep-your-real-data-out-of-it)). You need a baseline that a later run
clearly beats; exercise 01's defect makes a weak one. Record it, take the defect out again,
and check the healthy run against it:

```bash
git apply scripts/exercises/01-hybrid-search-sparse-half.patch
slop eval run --retrieval-only -d golden-hard --save-baseline -x hunt-15-weak
git apply -R scripts/exercises/01-hybrid-search-sparse-half.patch
slop eval run --retrieval-only -d golden-hard --check -x hunt-15
echo "exit $?"
git checkout evals/baseline.json
```

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_evals.py::test_regression_check_never_flags_an_improvement
```

## Hints

<details><summary>Hint 1</summary>

The message prints the interval the check used. Find the line that turns that interval into
"regressed".

</details>

<details><summary>Hint 2</summary>

An interval on (this run minus the baseline) can sit entirely below zero, straddle zero, or sit
entirely above it. Write down what `--check` should do in each case, then read the condition.

</details>

## Done when

- the offline check and `make test` pass;
- the reproduction above exits 0, and a run with exercise 01's defect checked against a healthy
  baseline still exits 7;
- you can say why the existing regression tests all passed with the defect in.
