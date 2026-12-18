# Solution 15: "the interval excludes zero" without a direction

## Diagnosis path

1. **Read the message as data.** `(change +0.03 to +0.14)` is the paired-bootstrap interval on
   this run minus the baseline. Both ends are positive, so the run is better with 95%
   confidence, and the check called it a regression anyway.
2. **Find the decision.** `./slop eval run --check` calls `regressions()`, which keeps the rows
   `compare_to_baseline()` in `src/slop_academy/evals/report.py` marks as regressed. For metrics
   with per-case values in the baseline the row uses `paired_bootstrap()` from
   `src/slop_academy/evals/stats.py` and sets `regressed = not delta.contains_zero()`.
3. **Run the three cases.** Interval below zero: regressed (right). Interval around zero: not
   regressed (right). Interval above zero: regressed (wrong). The same row's `verdict`, from
   `verdict()`, says "this run better by ...", so the report contradicts itself.
4. **Compare the fallback.** Without per-case values the row uses the run's own interval with
   `old > hi`, which is one-sided. Only the paired branch lost its direction.

With history, `git log -p -S contains_zero -- src/slop_academy/evals/report.py`.

## Root cause

The rule is "fail only when the drop's interval excludes zero", and the code implemented
"fail when the interval excludes zero". A two-sided significance test answers "is there a
difference?"; a regression gate asks the one-sided question "is it worse?". Whenever the change
is an improvement big enough to be detectable, the two disagree, and nothing else about the run
looks wrong.

## Fix

```python
row["regressed"] = delta.hi < 0
```

To keep the two from drifting apart again, derive `verdict` and `regressed` from one place, for
example a small function returning `("worse" | "no detectable difference" | "better", interval)`
that both the report and the gate read.

## Why the suite missed it

`test_regression_check_uses_the_paired_interval` feeds a consistent drop (flagged, correctly),
and its unchanged metric has the interval `[0, 0]`, which contains zero.
`test_regression_check_forgives_a_drop_the_sample_cannot_support` feeds a drop the sample
cannot support. No test fed an improvement until
`test_regression_check_never_flags_an_improvement`.

## Takeaways

- A gate is a one-sided decision. Test it with a clear improvement, a clear regression and
  noise, not just the failure it was written for.
- When a report's prose and its pass/fail disagree, the bug is in whichever was computed
  separately.
