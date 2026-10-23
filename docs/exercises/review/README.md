# Code-review exercises

Six pull requests against this repository, each written the way a contributor would send it:
a description of what it does and why, a diff that applies cleanly, tests that pass. Each one
also carries two or three problems serious enough that a careful reviewer would not approve it
as it stands. Your job is to find them and write the review comments you would leave.

The bug hunts in [the parent directory](../README.md) start from a symptom and work back to a
cause. These start from the change itself, before anything has gone wrong, which is where most
defects are cheapest to stop. The skills overlap but are not the same: here nothing fails, the
suite is green, and the description sounds reasonable.

| # | Pull request | Area |
| --- | --- | --- |
| 01 | [Show the effective settings in `slop doctor`](01-doctor-settings.md) | CLI, logging |
| 02 | [Cache embeddings across requests](02-query-embedding-cache.md) | Retrieval, embeddings |
| 03 | [Stop blocking questions that quote an attack](03-quoted-attack-strings.md) | Guardrails |
| 04 | [One-line errors for cloud provider failures](04-provider-error-messages.md) | Error handling |
| 05 | [Run eval cases concurrently](05-concurrent-eval-cases.md) | Evals, VRAM budget |
| 06 | [Make the web app reachable from other devices by default](06-serve-on-the-lan.md) | Web app security |

They are independent; 01 is the gentlest and 06 needs the most context. Each exercise has a
separate solution note in [solutions/](solutions/) listing every planted problem with the
lines involved and the reasoning. Read it after you have written your review.

## How to do one

1. Read the description first and write down what it claims: what changes, why, what was
   measured, what is "still" protected. Claims in a PR description are things to verify, not
   context to accept.
2. Check the diff out on a throwaway branch so you can read it with your usual tools, run the
   tests, and try things:

   ```bash
   git switch -c review-01
   git apply --index scripts/exercises/review/01-doctor-settings.diff
   git commit -qm "Review 01"
   uv run pytest -q            # green: that is part of the exercise
   ```

   Unlike the bug hunts, reading the diff is the point, so `git show` and `git diff HEAD~1`
   are fair game.
3. Read the code around the change, not just the changed lines. Most of the planted problems
   are only visible from something the diff does not touch: a caller, a docstring, a test
   fixture, a setting defined elsewhere.
4. Fill in the reviewer worksheet at the end of each exercise. For every finding, give the file
   and line, say what goes wrong and for whom (a concrete input or situation, not "this could
   be a problem"), and suggest a fix. Mark each one as blocking, should-fix, or a nit.
5. Compare with the solution note. Count a planted problem as found when your comment names the
   same failure, even if you suggested a different fix. Findings of your own that the note does
   not list are worth checking against the code: some will be real.

When you are done, drop the branch:

```bash
git switch -
git branch -D review-01
```

## What to look for

The problems are the kinds that get through real reviews because each one is easy to miss when
the change looks tidy:

- a behaviour change the description does not mention, or mentions as cosmetic;
- a test that is missing, or a test that passes for the wrong reason, or an existing test
  edited until it agrees with the new code;
- a security slip: a secret written somewhere it should not be, a protection quietly turned
  off, a default that exposes more than before;
- a performance or resource regression, including VRAM, which on a shared GPU is a correctness
  problem rather than a speed one;
- an error mapped to the wrong message, so the user is told to fix the wrong thing.

Every exercise has at least one problem that the existing suite cannot catch. When you find one,
the follow-up question is always the same: which test would have caught it, and why does the
suite not have it?

## Keeping the diffs honest

`scripts/exercises/review/review.toml` lists each diff, the tests its author would point to as
CI, and the number of planted problems. `tests/test_review_exercises.py` applies every diff in a
temporary git worktree, checks that it applies cleanly and is not already part of the code,
runs those tests with the diff applied (they must pass: a review exercise whose CI is red gives
the game away), and checks that reverting leaves the tree clean. It also checks that every
solution note covers the stated number of problems, that every "diff line" reference exists in
its diff, and that each problem points at least one of them at a changed line. When a change
to the code makes a diff stop applying, regenerate it: apply the old one by hand where it still
fits, redo the rest, and save `git diff` over the `.diff` file, then recheck the line references
in the solution note.
