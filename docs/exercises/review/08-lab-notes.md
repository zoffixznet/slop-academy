# Review 08: Keep a note with each lab's status

Diff: `scripts/exercises/review/08-lab-notes.diff`
(`src/slop_academy/curriculum.py`, `src/slop_academy/cli.py`, `src/slop_academy/web/app.py`,
two templates, `tests/test_curriculum.py`).

## The pull request

> **Keep a note with each lab's status**
>
> When I come back to a lab after a week I have forgotten where I stopped. This adds a short
> note of your own to each lab, next to its status: `--note` on `./slop curriculum`, a `note`
> field on the status API, and the note shown under the lab on the Curriculum screen. Notes
> survive status changes, including going back to not started.
>
> The `lab_status` table gets a `my_note` column. Progress databases from before this change
> are upgraded automatically the first time they are opened.
>
> While I was in there: the status switch sits at the top of a lab page, so once you have
> read to the end you scroll all the way back up to mark it done. Lab pages now end with a
> "Mark lab NN done" link.
>
> Tests for the note round trip, the old-database upgrade, the link and the API.

## Check it out

```bash
git switch -c review-08
git apply --index scripts/exercises/review/08-lab-notes.diff
git commit -qm "Review 08"
uv run pytest -q tests/test_curriculum.py tests/test_web_security.py
```

The tests pass. Read the description, then the diff, then the code around it.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. What does "upgraded automatically" do to a database that already has statuses in it? What does the upgrade test put in the old table before opening it?
2. Read the module docstring added at the top of `curriculum.py`, then follow `set_status` with `not-started`.
3. Read `src/slop_academy/web/security.py`. Which requests does `OriginCheck` look at, and why does it skip the others?
4. What can a page on another site make your browser do with a link to `http://127.0.0.1:8420/...`? What else follows links without a click?
5. Which existing tests would have to change for this pull request to be wrong in a way the suite notices?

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

The [solution note](solutions/08-lab-notes.md) lists the planted problems. Open it after you
have written your review.
