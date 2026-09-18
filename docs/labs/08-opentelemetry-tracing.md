# Lab 08: add OpenTelemetry tracing

## Goal

Instrument one or more engines so a single question's full path (guard checks, retrieval,
each LLM/tool call, citation validation) shows up as a trace in an OpenTelemetry-compatible
backend (Phoenix, Langfuse, or Logfire).

## Background

Every engine already tracks the shape of a run in two places: `src/slop_academy/logs.py`'s
`log_event()` writes structured key=value log records (LLM calls, retrievals, guard
verdicts) to the log file under the data dir, and `src/slop_academy/engines/common.py`'s
`RunState` accumulates a `trace: list[str]` of step names (`run.step("retrieve")`,
`run.step("generate")`, and so on) plus `Usage` (LLM calls, tool calls, retries, tokens,
latency) that ends up on every `EngineResult`. Neither of those is a distributed trace: there
are no spans, no parent/child relationships, and nothing a tracing backend can visualize as a
waterfall. This lab turns that same information into real spans.

## Where to work

- `src/slop_academy/engines/common.py`: `RunState.step()` is the natural point to also open
  or close a span, since every engine already calls it at every phase boundary
  (`input_guard`, `retrieve`, `generate`, `output_guard`, and the framework-specific steps
  each engine adds).
- `src/slop_academy/logs.py`: `get_logger()`/`log_event()`, the existing structured-logging
  pattern; a tracer wrapper following the same shape (a small helper the engines call into,
  not OpenTelemetry API calls scattered through five files) keeps the instrumentation
  consistent.
- `src/slop_academy/config.py`: add a setting to turn tracing on/off and point it at an
  exporter endpoint, following the pattern of `guard_classifier`/`guard_model`.
- `src/slop_academy/cli.py`: wherever a `Runtime` gets built (`ask`, `study`, `eval run`,
  `compare`) is where a tracer would need to be initialized once per process.

## Hints

- Don't make tracing mandatory: unit tests build a `Runtime` with fakes and no network, and
  must keep working with tracing off by default (a setting akin to `guard_classifier`'s
  opt-in pattern).
- `RunState.usage` and `RunState.verdicts` already carry everything worth attaching as span
  attributes (LLM call count, retries, latency, which guard checks fired and with what
  status); there's no need to recompute any of it, just export what's already tracked.
- Citation validity (`citation_problems()` from `citations.py`) and guard verdicts
  (`GuardVerdict`) are the two most interesting things to see per span when debugging a bad
  answer; make sure both land as span attributes or events, not just the final status.
- Keep the retrieval span's attributes limited to chunk ids and scores, not full chunk text,
  to avoid flooding a trace viewer (and a tracing backend's storage) with the entire
  retrieved context on every call.

## Eval command

There's no existing eval that scores tracing. Measure success by running one `slop ask`
through each engine with tracing enabled and inspecting the resulting trace in your chosen
backend's UI: confirm every guard verdict and the citation check appear as span attributes
or events, and that the trace's span durations roughly match the `latency_s` already reported
in `EngineResult.usage`.

## Stretch goal

Wire tracing into `slop eval run`/`slop compare` too, so a whole eval run produces one trace
per case, and use it to find which cases are slow because of retrieval versus generation
versus guardrail overhead.
