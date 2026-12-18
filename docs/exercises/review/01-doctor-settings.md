# Review 01: Show the effective settings in `slop doctor`

Diff: `scripts/exercises/review/01-doctor-settings.diff` (`src/slop_academy/cli.py`,
`src/slop_academy/doctor.py`, a new test file, `test_doctor.py`).

## The pull request

> **Show the effective settings in `./slop doctor`**
>
> When someone opens an issue we usually spend two or three rounds finding out what their
> configuration actually is, because a value can come from the environment, `.env` or
> `slop.toml`. This puts the merged result in front of them:
>
> - `./slop doctor --json` gains a `settings` object with every setting after merging.
> - `./slop doctor --settings` prints the same thing as a second table.
> - Every command logs the effective settings once, at debug level, so a log excerpt says which
>   configuration produced it.
>
> Once this is in, the issue template can just say "paste the output of `./slop doctor --json`".
> Tests cover the new helper and the JSON output.

## Check it out

```bash
git switch -c review-01
git apply --index scripts/exercises/review/01-doctor-settings.diff
git commit -qm "Review 01"
uv run pytest -q tests/test_doctor.py
```

The tests pass. Read the description, then the diff, then the code around it.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. Where does each value in the new listing come from? Read the whole `Settings` class in `src/slop_academy/config.py`, not only the fields the diff mentions.
2. The description proposes an issue-template change. What exactly would people then paste into a public issue?
3. Where does the new log line go, at which level is that handler set, and who ends up reading that file?
4. What do the new tests pin down? If you fixed what you found, would they still pass?
5. Is there anything this changes for every command, not only for `doctor`?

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

The [solution note](solutions/01-doctor-settings.md) lists the planted problems. Open it after
you have written your review.