# Solution 09: difficulty levels compared as strings

## Diagnosis path

1. **Find where the level comes from.** `./slop progress` calls `topic_stats()`, which takes the
   level from `topic_levels()` in `src/slop_academy/screener/progress.py`. That reads every
   answer as `(topic, difficulty, score)` in insertion order and hands each topic's history to
   `next_level()`. The database has the right rows (`sqlite3 progress.sqlite "SELECT topic,
   difficulty, score FROM answers ORDER BY id"`), so the bug is in the fold.
2. **Call the pure function directly.** `next_level([("intermediate", 3), ("intermediate", 4),
   ("intermediate", 3), ("advanced", 1), ("advanced", 0)])` returns `basic`, and
   `next_level([("advanced", 5), ("advanced", 5)], start="basic")` returns `basic`. Both are the
   report, reproduced without a database.
3. **Print the comparison.** The loop now compares `asked` and `current`, and both are strings:
   `"advanced" <= "intermediate"` is `True` because `a` sorts before `i`. In string order the
   levels go `advanced < basic < intermediate`, so:

   | Topic level | Answer at | Should count toward | Counts toward with strings |
   | --- | --- | --- | --- |
   | intermediate | advanced, weak | nothing | demotion |
   | basic | advanced, strong | promotion | nothing |
   | advanced | intermediate, weak | demotion | nothing |
   | any | its own level | both | both (equal strings compare right) |

With history, `git log -L '/def next_level/,+20:src/slop_academy/screener/progress.py'` shows
the edit that replaced the index lookups.

## Root cause

An ordinal value (basic < intermediate < advanced) was compared as text. Python compares
strings without complaint, so the code runs, every type checker accepts it, and it gives the
right answer whenever the two values are equal. That is the only case auto mode produces,
because auto mode asks each topic at its own level. The defect only shows once someone uses
`--difficulty` to answer above or below their level.

## Fix

Compare positions, not names:

```python
asked = LEVELS.index(difficulty) if difficulty in LEVELS else LEVELS.index(DEFAULT_LEVEL)
if score >= PROMOTE_SCORE and asked >= level:
    up, down = up + 1, 0
elif score <= DEMOTE_SCORE and asked <= level:
    up, down = 0, down + 1
```

Better still, give the levels an ordered type so the wrong comparison cannot be written: an
`IntEnum` (`class Level(IntEnum): BASIC = 0; INTERMEDIATE = 1; ADVANCED = 2`) converted at the
database and prompt boundaries, or a `RANK = {name: i for i, name in enumerate(LEVELS)}`
lookup used everywhere a level is compared.

## Why the suite missed it (partly)

`test_answers_below_the_level_do_not_promote_and_old_answers_count_as_intermediate` caught it
through its weak-advanced-at-intermediate case. Every other screener test (sessions, the
auto-difficulty test, the bank's difficulty choice) answers at the topic's own level, where the
string comparison happens to agree. A table test over every (topic level, answer level, score)
combination, checked against the rule written out in plain integers, would cover all of it in
a dozen lines.

## Takeaways

- Strings that stand for an order are a bug waiting for the first comparison. Convert to a
  rank at the edge.
- Code paths exercised only with equal inputs hide ordering bugs; test across the diagonal.
