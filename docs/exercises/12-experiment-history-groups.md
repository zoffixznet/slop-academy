# Exercise 12: two models, one zig-zag line

## The report

> For lab 12 I ran `chain` three times with three model configs (`--model`, experiments
> `lab12-4b-default`, `lab12-4b-ctx4096` and `lab12-8b-offload`). The Experiments screen shows
> one `chain` chart for `golden` with a single line that jumps up and down from run to run, and
> `./slop eval history -p lab12-` prints one `chain` table with all three runs in it. The
> reference line on that chart is the default model's baseline. `./slop eval list` shows the three
> labels (`chain@...`) correctly. I expected one line per model config.

## Reproduce

```bash
git switch -c hunt-12
git apply scripts/exercises/12-experiment-history-groups.patch
git commit -qam "Exercise 12"
```

Live, with the chat model and the tags from lab 12 (small and unjudged, so it stays cheap):

```bash
./slop eval run -e chain -n 5 --no-judge -x lab12-default
./slop eval run -e chain -n 5 --no-judge --model ollama:<another-chat-tag> -x lab12-other
./slop eval history -p lab12-
```

Offline, from results shaped like the `report.json` files a run writes:

```bash
uv run python -c 'from slop_academy.evals.history import build_history
def run(label, day, coverage):
    return {"engine": "chain", "label": label, "dataset": "golden", "kind": "golden",
            "created": f"2026-01-0{day}", "top_k": 5, "summary": {"cases": 5, "coverage": coverage}}
runs = [(f"r{day}", "run", [run(label, day, cov)], {"name": f"lab12-{day}"})
        for day, label, cov in [(1, "chain", 0.5), (2, "chain@big", 0.8), (3, "chain", 0.52)]]
for g in build_history(runs):
    print(g.engine, [p.metrics["coverage"]["mean"] for p in g.points])'
```

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_experiments.py::test_model_configs_of_one_engine_are_separate_groups
```

## Hints

<details><summary>Hint 1</summary>

`./slop eval list` and the history read the same report files, and only one of them gets the
model configs apart. Compare which fields of a result each one uses.

</details>

<details><summary>Hint 2</summary>

Open a `report.json` from a run made with `--model` and look at `engine` and `label`.

</details>

## Done when

- the offline check and `make test` pass;
- the snippet prints two groups, `chain` with two points and `chain@big` with one;
- you can say why none of the older history tests noticed, and what would make the mistake
  harder to write.
