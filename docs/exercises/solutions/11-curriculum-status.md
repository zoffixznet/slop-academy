# Solution 11: `INSERT OR IGNORE` dropped every status change

## Diagnosis path

1. **Watch the row.** After `--set attempted` the `lab_status` table has `4|attempted|<time>`.
   After `--set done` it has exactly the same row, time included. The write ran without an
   error and changed nothing.
2. **Find the write.** `./slop curriculum` calls `set_status()` in `src/slop_academy/curriculum.py`.
   `not-started` deletes the row; every other status runs one statement:
   `INSERT OR IGNORE INTO lab_status (lab, status, updated_at) VALUES (?, ?, ?)`.
3. **Read the conflict clause.** `lab` is the primary key. `OR IGNORE` tells SQLite to skip the
   insert when it would violate a constraint, so the first status for a lab is stored and every
   later one is silently discarded. That matches the report exactly: a fresh lab works, and
   going through `not-started` works because it deletes the row first.

With history, `git log -p -S "OR IGNORE" -- src/slop_academy/curriculum.py`.

## Root cause

The change wanted "setting the status a lab already has is a no-op" and chose a statement that
means "the first write wins". `OR IGNORE`, like `except: pass`, turns a failure into silence:
no exception, no row count anyone checks, and the CLI prints whatever it reads back.

## Fix

An upsert that updates on conflict, and only when the status actually changes, which keeps the
intent of the change without its defect:

```python
conn.execute(
    "INSERT INTO lab_status (lab, status, updated_at) VALUES (?, ?, ?) "
    "ON CONFLICT(lab) DO UPDATE SET status = excluded.status, "
    "updated_at = excluded.updated_at "
    "WHERE lab_status.status <> excluded.status",
    (lab, status, time.time()),
)
```

Without the `WHERE`, a repeated `--set done` refreshes `updated_at`, which is also defensible
(it records when you last confirmed it). Pick one and write the test for it.

## Why the suite missed it

`test_status_round_trip_and_next_lab` checks idempotency by setting `done` twice, the one case
`OR IGNORE` handles correctly, and its only other change goes through `not-started`, which
deletes the row. No test moved a lab between two stored statuses until
`test_a_status_moves_forward_and_back`.

## Takeaways

- A status column is a small state machine: test the transitions, not just the round trip.
- Treat `OR IGNORE` and `OR REPLACE` as decisions about lost writes, and make the caller check
  what was stored when it matters.
