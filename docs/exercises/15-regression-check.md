# Exercise 15: the regression check failed a better run

## The report

> Our nightly job runs `./slop eval run --retrieval-only -d golden-hard --check` and fails the
> build on a non-zero exit. The night after a retrieval fix was merged it went red with exit 7:
>
> `regression: retrieval@k5/golden-hard/63 hit@5: 0.71 -> 0.80 (change +0.03 to +0.14)`
>
> Every number in that line says the run got better, and `./slop eval diff` between the baseline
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
./slop eval run --retrieval-only -d golden-hard --save-baseline -x hunt-15-weak
git apply -R scripts/exercises/01-hybrid-search-sparse-half.patch
./slop eval run --retrieval-only -d golden-hard --check -x hunt-15
echo "exit $?"
git checkout evals/baseline.json
```

Offline, against a throwaway baseline file, with one clearly better and one clearly worse run:

```bash
uv run python -c 'import json, tempfile
from pathlib import Path
from slop_academy.evals.report import regressions, update_baseline
def result(hit):  # 40 retrieval cases, all scoring `hit`
    rows = [{"id": f"c{i:02d}", "status": "answered", "scores": {"hit@5": hit}} for i in range(40)]
    return {"label": "chain", "dataset": "golden", "kind": "golden", "top_k": 5,
            "chat_model": "m", "created": "t", "summary": {"cases": 40, "hit@5": hit},
            "cases": rows}
path = Path(tempfile.mkdtemp()) / "baseline.json"
baseline = json.loads(update_baseline([result(0.5)], path).read_text())
print("better run:", regressions(result(0.9), baseline))
print("worse run: ", regressions(result(0.1), baseline))'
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
- the snippet flags only the worse run, the live check above exits 0, and a run with exercise
  01's defect checked against a healthy baseline still exits 7;
- you can say why the existing regression tests all passed with the defect in.
