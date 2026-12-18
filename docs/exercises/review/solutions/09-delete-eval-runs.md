# Review 09 solution: Delete eval runs from the Experiments screen

Diff: [`scripts/exercises/review/09-delete-eval-runs.diff`](../../../../scripts/exercises/review/09-delete-eval-runs.diff).
Line numbers are lines of that file ("diff line 51").

Deleting throwaway runs is worth having, and one service function behind both the command and
the button is the right shape. The function is the problem: it trusts the name, it reports
every failure as a permissions problem, and the button deletes more than its row.

## Planted problems

### 1. The run name is not checked, so `..` deletes the whole data dir

Kind: security.

`delete_eval_run` calls `shutil.rmtree(settings.runs_dir / name)` with the name as given (diff
line 51). Every other function in `services.py` that takes a run name goes through
`_run_dir`, which resolves the path and refuses anything that is not a direct child of
`runs_dir` (the docstring of `load_eval_run` says so). The new function skips it. So
`./slop eval rm ..` points `rmtree` at the data dir itself: it deletes the vector index, the
progress database (screener history and lab statuses), the logs and every run, and then fails
on the final directory and reports... see problem 2. `./slop eval rm .` deletes every run. The
web route (diff lines 70-73) passes the name from the URL to the same function.

A slip is enough; no attacker is needed. A shell variable that expanded to nothing
(`./slop eval rm "$RUN"` with `RUN` unset) passes an empty name, and `runs_dir / ""` is the runs
directory itself: every run is gone, and that one even succeeds without an error.

Fix: resolve the name with `_run_dir(settings, name)` before deleting, which also gives the
right error for a name that does not exist. Add a test that `..`, `.`, `""` and a name with a
slash are refused and that nothing outside the run directory is touched.

### 2. A run that does not exist is reported as a permissions problem

Kind: wrong error mapping.

Every `OSError` from `rmtree` becomes "could not delete eval run X: the runs directory is not
writable", with the hint to check the permissions of the runs directory (diff lines 52-56). The
common failure is not permissions: it is `FileNotFoundError` for a mistyped or already deleted
name. The user is sent to `chmod` a directory that is fine. Combined with problem 1, `./slop eval
rm ..` destroys the data dir and then tells the user the directory is not writable.

On the web, this `EvalError` goes through the app's `SlopError` handler, which answers 503
(service unavailable) for anything that is not a missing session, so a stale Delete button
(the run was removed from the CLI in another window) shows a server error.

Fix: map "not found" to "no eval run named X" (which `_run_dir` already raises, with the hint
to run `./slop eval list`), keep a permissions message for `PermissionError` only, and show the
original error text for anything else. A test for deleting a missing run would have caught it.

### 3. Delete on one engine's row deletes the whole comparison

Kind: silent behaviour change.

The history groups points by engine and dataset; a comparison contributes one point to each
engine's table (`build_history` in `src/slop_academy/evals/history.py`, one `Point` per result, with an `index`
into the comparison). The new button posts `p.run` (diff line 97), the directory name, and the
service removes the directory. Deleting the `chain` row of a five-engine comparison removes
the `langgraph`, `lc-agent`, `pydantic-ai` and `adk` points too, from their own tables, which
the user was not looking at. The row even says "(comparison)" next to the name, but the
button's label and the description say it deletes "the run" of that row.

The test (diff lines 109-119) deletes a single run only; the `web` fixture has a comparison
(`20260103-000000-compare`) that no test deletes.

Fix: for a comparison row, say what will be deleted ("Delete comparison (5 engines)") and ask
for confirmation, or offer deletion only from the run's own page, where the whole comparison
is visible. Test the comparison case.

## Fine as it is

- The command and the button share one function, so a fix lands in both.
- The form posts, so the delete goes through the Origin check like every other state change.
- The baseline is indeed separate: `evals/baseline.json` holds its own copy of each entry.

## A review comment that would do the job

> Requesting changes. (1) `delete_eval_run` passes the name straight to `rmtree`;
> `./slop eval rm ..` deletes the whole data dir (index, progress, runs). Please go through `_run_dir`
> like the other run functions, and add tests for `..`, `.` and empty names. (2) Every
> `OSError` is reported as "not writable", including the common case of a name that does not
> exist; `_run_dir` already has the right message. (3) The Delete button on a comparison row
> removes the comparison for every engine, not just that row; label it as such and confirm,
> and test it with the comparison the fixture already has.
