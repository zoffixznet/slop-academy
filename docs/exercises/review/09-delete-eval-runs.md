# Review 09: Delete eval runs from the Experiments screen

Diff: `scripts/exercises/review/09-delete-eval-runs.diff`
(`src/slop_academy/services.py`, `src/slop_academy/cli.py`, `src/slop_academy/web/app.py`,
`src/slop_academy/web/templates/experiments.html`, `tests/test_experiments.py`).

## The pull request

> **Delete eval runs from the Experiments screen**
>
> A lab produces a lot of throwaway runs: a typo in a setting, a run stopped after three
> cases, a smoke run named like a real one. They stay in `./slop eval list`, on the Experiments
> charts and under the lab on the Curriculum screen forever, and the only way to get rid of
> them is to find the directory under the data dir and delete it by hand.
>
> This adds `./slop eval rm RUN...` and a Delete button on each row of the history tables. Both
> go through one service function that removes the run's directory. The committed baseline is
> not touched: it keeps its own copy of the numbers.
>
> If the delete fails, the error says so instead of showing a traceback. Tests for the button
> and the command.

## Check it out

```bash
git switch -c review-09
git apply --index scripts/exercises/review/09-delete-eval-runs.diff
git commit -qm "Review 09"
uv run pytest -q tests/test_experiments.py tests/test_eval_cli.py
```

The tests pass. Read the description, then the diff, then the code around it.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. Every other function in `services.py` that takes a run name goes through one helper first. Which one, and what does it check?
2. What does `settings.runs_dir / name` resolve to for a name the user typed wrong in a particular way? Try it on a copy of your data dir.
3. Which `OSError`s can `shutil.rmtree` raise? Which one will users actually hit most often, and what does the message tell them to do?
4. One history table is one engine on one dataset. What is a row in it, and what is the run directory behind that row for a comparison?
5. The description says "nothing else changes". What else reads the runs directory?

</details>

Your findings:

| # | File and line | Blocking, should-fix or nit | What goes wrong, and for whom | Suggested fix |
| --- | --- | --- | --- | --- |
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |

Then the verdict (approve, or request changes) and the summary comment you would post on the
pull request, in a short paragraph the author can act on.

The [solution note](solutions/09-delete-eval-runs.md) lists the planted problems. Open it after
you have written your review.
