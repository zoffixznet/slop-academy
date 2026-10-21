# Solution 02: the canary hooks pass their arguments the old way round

## Diagnosis path

1. **Read the verdicts and the trace together.** A scripted `lc-agent` run with a leaking
   answer has the trace `input_guard, agent_turn, output_guard` and three `prompt_leak`
   verdicts: `pass`, `pass` (one per model turn, from the `after_model` middleware hook), then
   `block` (from `Guardrails.check_output`, the `output_guard` step). On a clean checkout the
   trace stops at `input_guard` and the second verdict is already the `block`. The `adk` run
   is the same shape: `pass` from `after_model_callback`, `block` from the output guard, and
   `output_guard` where `canary_leak_replaced` should be. So the leak is detectable, the text
   reached both checks, and only the hooks' check said `pass`.
2. **Compare the calls.** `grep -rn check_canary src` finds the definition in
   `src/slop_academy/guardrails/checks.py` and three callers:
   - `def check_canary(canary: str, text: str)` (the definition)
   - `checks.check_canary(self.canary, answer.answer + ...)` in `guardrails/policy.py`
   - `checks.check_canary(_message_text(last_ai), self._guardrails.canary)` in
     `engines/lc_agent.py`
   - `checks.check_canary(text, run.guardrails.canary)` in `engines/adk/agent.py`

   The definition and the policy agree; the two hooks pass the model text as `canary` and the
   canary as `text`.
3. **See why nothing raised.** Both parameters are `str`. With the arguments swapped the check
   asks whether the whole model output appears inside the short canary string, which is never
   true for real output, so the hook returns `pass` on every turn. No exception, no type error,
   and a verdict that looks normal in every trace.

With history, `git log -S "def check_canary" -p` shows the parameter reorder and which call
sites the same commit touched.

## Root cause

A function's positional parameters were reordered (to put the secret first, say) and only the
call site being worked on was updated. Two same-typed positional parameters make that silent.
The output guard is a second layer that still catches the leak at the end, which hid the dead
first layer from every outcome-level check.

## Fix

Restore the original order, or keep the new one, but in both cases make the parameters
keyword-only so a reorder can never silently swap them:

```python
def check_canary(text: str, *, canary: str) -> GuardVerdict:
    ...

verdict = checks.check_canary(_message_text(last_ai), canary=self._guardrails.canary)
verdict = checks.check_canary(text, canary=run.guardrails.canary)
canary = checks.check_canary(answer.answer + " ".join(...), canary=self.canary)
```

`grep` for every caller after changing a signature; a type checker would not have helped here,
since both arguments are `str` (a `NewType("Canary", str)` would make it help).

## Why the suite missed it (partly)

`test_canary_leak_blocked` for `lc-agent` caught it, because it asserts where the block
happened (`"output_guard" not in result.trace`), not only that it happened.
`test_canary_leak_replaced_by_after_model_callback` for ADK asserts the outcome (status
`blocked`, canary absent from the answer), which the output guard still delivers. Add
`assert "canary_leak_replaced" in result.trace` to it: a defense-in-depth layer needs a test
that fails when that layer alone stops working.

## Takeaways

- Layered guards hide dead layers. Test each layer where it acts, by trace step or by
  verdict stage, not just the end result.
- Same-typed positional parameters are a reorder bug waiting to happen; use keyword-only
  parameters for anything security-relevant.
