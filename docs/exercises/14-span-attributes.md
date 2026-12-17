# Exercise 14: Phoenix cannot find the spans where nothing happened

## The report

> I'm using Phoenix to compare runs that the guards stopped with runs they let through.
> Filtering the `guard.output` spans on `blocked` being true finds the blocked ones; filtering on
> it being false finds nothing, although most runs were not blocked. On `engine.answer`,
> `retries` only appears on the runs that retried, `tool_calls` is missing on every `chain` run,
> and `cache_hit` never appears at all. Averaging retries per run in a notebook over the
> exported spans gives at least 1.0, which cannot be right.

## Reproduce

```bash
git switch -c hunt-14
git apply scripts/exercises/14-span-attributes.patch
git commit -qam "Exercise 14"
```

Live, with Phoenix and the chat model:

```bash
make phoenix-up
SLOP_TRACING=phoenix ./slop ask "What is reciprocal rank fusion?" -e chain
```

Open the trace in Phoenix (http://localhost:6006) and read the attributes of `engine.answer`,
`retrieval` and the `guard.*` spans.

Offline, run an engine against a scripted model with an in-memory exporter, as
`tests/test_tracing.py` does (the `exporter` fixture and `fake_for`), and print every finished
span's name and attributes.

Offline check (fails until fixed):

```bash
uv run pytest -q "tests/test_tracing.py::test_every_engine_emits_app_and_framework_spans[chain]"
```

## Hints

<details><summary>Hint 1</summary>

Pick one missing attribute and follow it from the line that sets it to the exporter. Where on
that path can an attribute be dropped?

</details>

<details><summary>Hint 2</summary>

List the values of the attributes that go missing. What do they have in common?

</details>

## Done when

- the offline check and `make test` pass;
- a fresh trace shows `blocked: false`, `retries: 0`, `tool_calls: 0` and `cache_hit: false`
  on the spans of an ordinary run;
- you can explain the average of at least 1.0 in the report.
