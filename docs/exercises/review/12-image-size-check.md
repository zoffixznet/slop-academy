# Review 12: Post the image size on pull requests

Diff: `scripts/exercises/review/12-image-size-check.diff`
(a new `.github/workflows/image-size.yml`, `docs/deploying.md`).

## The pull request

> **Post the image size on pull requests**
>
> The image went from about 1.4 GB to over 2 GB in one dependency bump and nobody noticed
> until a pull took ten minutes. This adds a workflow that builds the image of every pull
> request touching the `Dockerfile`, `.dockerignore`, `pyproject.toml` or `uv.lock`, and
> comments the size on the pull request, so a heavy dependency is a decision made in review.
>
> It uses `pull_request_target` rather than `pull_request`: with `pull_request`, the token of
> a pull request from a fork is read-only and the comment step fails, and forks are where
> most dependency bumps come from. Permissions are kept to `contents: read` and
> `pull-requests: write`.
>
> `docs/deploying.md` describes the new workflow next to the existing CI.

## Check it out

```bash
git switch -c review-12
git apply --index scripts/exercises/review/12-image-size-check.diff
git commit -qm "Review 12"
uv run pytest -q tests/test_containers.py tests/test_docs_pages.py
```

The tests pass. Read the description, then the diff, then the files around it:
`.github/workflows/ci.yml`, the `Dockerfile` and `.dockerignore`, and the CI section of
`docs/deploying.md`. GitHub's documentation of the `pull_request_target` event is worth having
open.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. Under `pull_request_target`, whose workflow file runs, whose code is checked out by this workflow, and with what token and secrets available?
2. Which files does the `paths` filter list, and who controls their contents in a pull request from a fork? What does `docker build` execute?
3. What does `actions/checkout` leave behind in `.git/config` unless told otherwise?
4. Read `tests/test_containers.py`. Which workflow files does it check, and for what? Would it notice anything about this one?
5. Read the new paragraph in `docs/deploying.md` line by line against the workflow. Which steps would you expect to see that are not there?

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

The [solution note](solutions/12-image-size-check.md) lists the planted problems. Open it
after you have written your review.
