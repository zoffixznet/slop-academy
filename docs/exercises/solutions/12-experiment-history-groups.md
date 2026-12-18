# Solution 12: history grouped by engine instead of label

## Diagnosis path

1. **Compare a correct view with the wrong one.** `./slop eval list` prints the labels
   `chain@...` per run, so the runs are recorded correctly. The history merges them, so the
   problem is in how it groups, not in what was stored.
2. **Read a report.** A run made with `--model` stores `"engine": "chain"` and
   `"label": "chain@<model>"`: the engine is the code that answered, the label is the
   configuration (engine plus model override, or `retrieval@kN` for retrieval-only runs). Every
   other consumer keys on the label: `baseline_key()`, the `--engine` filter of
   `./slop eval history` ("the run's label"), the compare tables.
3. **Find the key.** `build_history()` in `src/slop_academy/evals/history.py` groups by
   `(dataset, engine or label, k)`. The three lab 12 runs share all three, so they become one
   group, one line, and `pick_baseline()` looks up the entry for `chain`, which is the default
   model's.

With history, `git log -p -- src/slop_academy/evals/history.py`.

## Root cause

The grouping key used the wrong one of two similar fields. The `Group` dataclass names its
field `engine`, and it holds a label; reading `r.get("engine")` to fill a field called `engine`
looks right in review. Whenever no model override is used the two values are identical, so the
defect only shows in the labs that compare model configs, lab 12 first among them.

## Fix

Key on the label, as everything else does:

```python
key = (r.get("dataset") or "?", r.get("label") or "?", k)
```

Then remove the trap: rename `Group.engine` to `label`, so the next reader sees what the field
holds.

## Why the suite missed it

Every fixture in `tests/test_experiments.py` built results with `result(label)`, which sets
`engine` and `label` to the same string, so no test could tell the two keys apart.
`test_model_configs_of_one_engine_are_separate_groups` builds the case the fixtures never
produced: one engine, two labels.

## Takeaways

- When two fields usually hold the same value, give the fixtures at least one case where they
  differ.
- Name fields after what they hold; a misleading name invites the wrong lookup.
