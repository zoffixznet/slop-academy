# Solution 10: the bank cache was keyed on the file size

## Diagnosis path

1. **Split the two processes.** The CLI rereads the bank on every command and is always right;
   the web app is wrong only after an edit and right after a restart. So the bank is cached in
   memory and the cache is not noticing some edits.
2. **Find the cache.** `grep -rn cached_bank src` leads from `pick_from_bank` in
   `src/slop_academy/screener/graph.py` to `src/slop_academy/screener/bank.py:cached_bank`, an
   `lru_cache` over `_cached(path, size)`, with the size taken from `stat()`.
3. **Line the key up with the two edits.** Changing `basic` to `advanced` adds three bytes, so
   the key changes and the bank is parsed again. Fixing a typo by swapping two letters keeps
   every byte count the same, so the key matches the old entry and the old parse comes back,
   for as long as the process lives. The snippet in the exercise shows it in one process: same
   size, old prompt.

With history, `git log -p -S st_size -- src/slop_academy/screener/bank.py` finds the change and
its reasoning in one step.

## Root cause

A cache key is a claim about what can change the value. The size is a weak proxy for the
content: any same-length edit (a typo fix, a swapped digit in `source: 2`, `True` to `None`)
keeps it. The comment justified the switch by saving a re-parse after a `touch` or a checkout,
which costs milliseconds on a file this size; the price was serving stale questions
indefinitely.

## Fix

Key on what changes when the content changes. For a small file the most robust option is the
content itself:

```python
@lru_cache(maxsize=4)
def _cached(path: str, digest: str) -> QuestionBank:
    return load_bank(path)


def cached_bank(path: Path | str | None = None) -> QuestionBank:
    p = bank_path(path)
    try:
        data = p.read_bytes()
    except FileNotFoundError as exc:
        raise QuestionBankError(f"question bank not found: {p}") from exc
    return _cached(str(p), hashlib.sha256(data).hexdigest())
```

Restoring the `st_mtime` key also fixes the report. It has its own edge: on filesystems with
coarse timestamps two saves within the same tick look identical. `(st_mtime_ns, st_size)` is
the usual compromise when reading the file on every call is too expensive; here it is not.

## Why the suite missed it

Before `test_an_edited_bank_is_reread_by_a_long_running_process`, nothing tested the cache:
the loader tests call `load_bank` directly, and the session tests load a fresh bank each time.
The new test makes the hard case explicit: a same-size edit, with modification times set by
hand so the result does not depend on how fast the test runs.

## Takeaways

- Write the invalidation test with the edit that is hardest to notice, not the easiest.
- A cache that is only wrong in long-running processes passes every CLI check; test it in one
  process, across an edit.
