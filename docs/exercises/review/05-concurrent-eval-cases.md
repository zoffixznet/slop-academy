# Review 05: Run eval cases concurrently

Diff: `scripts/exercises/review/05-concurrent-eval-cases.diff` (`src/slop_academy/config.py`,
`src/slop_academy/evals/runner.py`, `src/slop_academy/cli.py`, `tests/conftest.py`, a new test
file, `test_eval_concurrency.py`).

## The pull request

> **Run eval cases concurrently**
>
> A full golden-hard run takes long enough that I mostly don't run it. pydantic-evals already
> runs cases concurrently; we were pinning `max_concurrency=1`. This adds
> `SLOP_EVAL_CONCURRENCY` (default 4) and `./slop eval run --jobs N`.
>
> Rows still come back in dataset order (`run_eval` sorts them), and there is a test that a
> concurrent run gives the same rows as a sequential one. The test fixtures pin the setting to
> 1, since the fake chat models hand out their scripted replies in order.
>
> A full golden-hard `chain` run with `-j 4` went from about 40 minutes to about 15.

## Check it out

```bash
git switch -c review-05
git apply --index scripts/exercises/review/05-concurrent-eval-cases.diff
git commit -qm "Review 05"
uv run pytest -q tests/test_eval_concurrency.py tests/test_evals.py tests/test_lab_hooks_31_34.py
```

The tests pass. Read the description, then the diff, then the code around it.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. The diff deletes two lines of the runner's docstring. What did they say, and is the reason they gave still true?
2. What does a local Ollama server do with four requests for the same model at once? There are two possible answers, depending on its settings; work out the cost of each, in time and in VRAM.
3. Given those two answers, what does the 40-to-15-minute measurement tell you about the server it was taken on?
4. Which other commands call `run_eval`? What does the rest of the project (the web app's job queue, for one) say about running model work side by side?
5. How is `latency_s` measured, and what happens to `mean_latency_s` and `./slop eval diff` against older runs?
6. Read `SETTING_KEYS` in `src/slop_academy/evals/experiments.py`. Would an experiment record show this setting?
7. `CaseHook` is an extension point. What does a hook author now have to handle that they did not before?
8. Delete the line the diff adds to `tests/conftest.py` and run the suite. What fails, and what were those tests protecting?
9. How many rows does the new test actually compare?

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

The [solution note](solutions/05-concurrent-eval-cases.md) lists the planted problems. Open it
after you have written your review.