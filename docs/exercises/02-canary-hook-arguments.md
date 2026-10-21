# Exercise 02: the per-turn leak check never fires

## The report

> I was reading results from a prompt-leak probe. On `lc-agent`, the model turn that printed the
> system prompt's reference code was recorded with a `prompt_leak` verdict of `pass`. The answer
> still ended up blocked, but only by the output guard at the very end, after the leaked text
> had gone through citation validation like a normal answer. The middleware is supposed to stop
> the run on the turn the leak happens, before anything else sees it. `adk` shows the same
> pattern: `pass` from the model hook, `block` from the output guard, and no
> `canary_leak_replaced` step in the trace.

## Reproduce

```bash
git switch -c hunt-02
git apply scripts/exercises/02-canary-hook-arguments.patch
git commit -qam "Exercise 02"
```

A small local model rarely leaks its prompt on demand, so reproduce with a scripted model
instead of a live one. The engine tests already build engines around fakes that replay exactly
the turns you script: `tests/test_engine_lc_agent.py` (a fake chat model replaying `AIMessage`s
with tool calls) and `tests/test_engine_adk.py` (a fake ADK model). Script a search call, then an
`Answer` whose text contains `runtime.guardrails.canary`, run `engine.answer(...)`, and print
`result.status`, `result.trace` and every verdict in `result.verdicts` with its check, stage and
status.

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_engine_lc_agent.py::test_canary_leak_blocked
```

## Hints

<details><summary>Hint 1</summary>

The model hooks and the output guard call the same check function. Same function, same leaked
text, different verdicts: what differs between the calls?

</details>

<details><summary>Hint 2</summary>

`grep -rn check_canary src` and read every call next to the definition.

</details>

## Done when

- the offline check and `make test` pass;
- your scripted `lc-agent` run stops at the middleware (no `output_guard` step) and your
  scripted `adk` run shows `canary_leak_replaced`;
- you can say why the ADK canary test kept passing, and what would make this class of bug
  impossible rather than merely tested.
