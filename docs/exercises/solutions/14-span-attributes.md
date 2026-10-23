# Solution 14: the attribute filter dropped every falsy value

## Diagnosis path

1. **Characterise what is missing.** Printing the spans of a scripted `chain` run shows
   `blocked`, `retries`, `tool_calls` and `cache_hit` missing exactly when they are `False` or
   `0`, an empty `flagged` list gone too, and every truthy value present. The set of missing
   attributes is "everything falsy", which points at one filter, not at the call sites.
2. **Follow one attribute.** `blocked` is set in `src/slop_academy/guardrails/policy.py` through
   `tracing.set_attributes(span, blocked=...)`; the engine span's values go through the same
   helper in `_traced()` in `src/slop_academy/engines/base.py`. Both pass through `_clean()` in
   `src/slop_academy/tracing.py` before reaching OpenTelemetry.
3. **Read the filter.** `_clean()` skips a value with `if not v:`, and its docstring says
   empty values (None, "", []) are left out because there is nothing to show. `not v` is also
   true for `False` and `0`.

With history, `git log -L '/def _clean/,+25:src/slop_academy/tracing.py'`.

## Root cause

A truthiness test was used where a `None` test was meant. `_clean()` has to drop `None`, because
OpenTelemetry rejects `None` attribute values; widening that to "anything falsy" removed the
zeros and falses, which in telemetry are the common, informative case. Absence then reads as
"not recorded", filters on `== false` match nothing, and aggregates over the spans that do have
the attribute only see the non-zero ones: the mean of `retries` over spans that carry it is at
least 1 by construction.

## Fix

```python
for k, v in attrs.items():
    if v is None:
        continue
```

Keep empty lists too: OpenTelemetry accepts an empty sequence, and `flagged: []` says "nothing
was flagged" where a missing key says nothing.

## Why the suite missed it (partly)

`test_every_engine_emits_app_and_framework_spans` caught it through
`guard.attributes["blocked"] is False`. Its other assertions check truthy values (`status`,
`llm_calls`, `citations == 1`), and `test_blocked_input_is_visible_on_the_spans` only asserts
`blocked is True`. A unit test of `_clean()` itself with `0`, `False`, `""`, `[]` and `None`
would pin the rule down in one line each.

## Takeaways

- `if not v` and `if v is None` are different questions; in data and telemetry code, ask the
  second.
- Record zeros. Dashboards, filters and averages need them, and a missing value cannot be told
  apart from a broken instrument.
