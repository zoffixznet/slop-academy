# Review 07: Add your own questions to the screener bank

Diff: `scripts/exercises/review/07-own-question-files.diff`
(`src/slop_academy/screener/bank.py`, `src/slop_academy/config.py`, `tests/test_question_bank.py`).

## The pull request

> **Add your own questions to the screener bank**
>
> The shipped bank is good, but after a few weeks you know its questions. This lets
> `SLOP_QUESTION_BANK` point at a directory: every `*.yaml` file in it is loaded and its
> questions are added to the shipped ones, so you can write questions for the parts you keep
> getting wrong, and swap question files with a study partner. Pointing it at a single file
> still works as before.
>
> Two smaller changes came with it:
>
> - Question files can use YAML anchors and `<<:` merge keys to share a source between
>   several questions. `safe_load` refused them, so the loader uses the full loader now.
> - `cached_bank` stat-ed the bank file before every question to see whether it changed. With
>   a directory there is no single file to stat, and walking the directory for every question
>   is wasted work, so a directory bank is now cached per path.
>
> Tests for a directory with two files, for anchors, and for a directory with a broken file.

## Check it out

```bash
git switch -c review-07
git apply --index scripts/exercises/review/07-own-question-files.diff
git commit -qm "Review 07"
uv run pytest -q tests/test_question_bank.py tests/test_screener_graph.py
```

The tests pass. Read the description, then the diff, then the code around it.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. What does `yaml.Loader` construct that `yaml.safe_load` does not? Who writes the files it now reads?
2. Run the anchors test against the old loader. What does it prove?
3. Who calls `cached_bank`, and who calls `load_bank`? Which processes live long enough for the difference to matter?
4. A user adds a file with questions on a topic the shipped bank lacks, while `slop serve` is running, and starts a bank session on that topic. Walk through `session_options` and `pick_from_bank`.
5. Put one question with a typo in its topic into a directory and start a session. What does the user read, and what would they try first?
6. Which of the description's claims did you check, and how?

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

The [solution note](solutions/07-own-question-files.md) lists the planted problems. Open it
after you have written your review.
