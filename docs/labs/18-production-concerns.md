# Lab 18: production concerns: async, rate limits, retries, timeouts and cost

## Goal

Make one engine survive a flaky model server and say what every answer cost: an async
engine path, a rate limiter around model calls, transport retries with backoff that keep
`translate_errors`' one-line failures, the per-call timeouts that already exist, and a cost
per run computed from token counts and a price table, surfaced in the eval report. Measure
it under induced failures: `errored` and `mean_latency_s` before and after, with their
intervals.

## Before you start

- [The serving layer](../field-guide/serving-layer.md): "The job lock and the VRAM budget"
  (why one worker, which an async engine does not change, and the job timeout stacked on the
  per-call one), "Failures", "In production" and "How to debug it" (which timeout a job that
  ended `timeout` or `failed` actually hit).
- [Tracing with OpenTelemetry](../field-guide/tracing.md): "How to read a trace" (where time
  goes inside a call, so a retry's wait is visible as a gap) and "In production" (sampling
  once there are real users).
- [Framework comparison](../field-guide/framework-comparison.md), "Retries" and "When the
  model misbehaves": which retry budgets already exist per framework, and
  [PydanticAI](../field-guide/pydantic-ai.md), "In production".
- [Engine walkthroughs](../field-guide/walkthroughs/README.md): the table of where the time
  went (retrieval about 100 ms everywhere, model calls everything), the baseline to compare
  a retrying run against.
- Reading the source: [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md)
  (`UsageLimits`, the retry layers), [LiteLLM](../field-guide/reading-the-source/litellm.md)
  (its own retry and timeout handling, which a wrapper must not double),
  [Ollama](../field-guide/reading-the-source/ollama.md) (the HTTP API, keep-alive, what a
  timeout looks like from the client) and [FastAPI](../field-guide/reading-the-source/fastapi.md)
  for the async path.
- [Review exercise 05](../exercises/review/05-concurrent-eval-cases.md) (why the eval runs
  one case at a time on a local GPU) and
  [review exercise 04](../exercises/review/04-provider-error-messages.md) (the one-line
  errors your retries have to preserve); the
  [cost-bounded serving](../exercises/design/06-serving-on-a-fixed-gpu.md) and
  [RAG service for a team](../exercises/design/01-rag-service-for-a-team.md) design exercises
  put the same questions at scale.
- Failure modes: [13, transient model-server errors](../field-guide/failure-modes.md#13-transient-model-server-errors)
  (this lab's fault injection, recorded) and
  [12, latency outliers](../field-guide/failure-modes.md#12-latency-outliers) (what a timeout
  and a backoff do to the tail).
- [Design rationale](../design-rationale.md#the-job-queue-in-the-web-app): the queue,
  timeouts and cancellation, and
  [Validated outputs with bounded retries](../design-rationale.md#validated-outputs-with-bounded-retries):
  the retries that exist are validation retries, not transport retries.
- [Inference serving](../field-guide/inference-serving.md): "How to debug it" and "In
  production".
- Related: [lab 17](17-provider-swap.md) is where 429s are the failure,
  [lab 32](32-cost-model.md) builds the full cost model this lab's price table anticipates,
  and [lab 08](08-opentelemetry-tracing.md) finds an inefficiency in a trace.

## Background

`Engine.answer()` is synchronous and every caller treats it that way: `./slop ask`, the eval
runner (`run_eval()` calls it from a pydantic-evals task) and the web app, which runs each
job on the single worker thread in `src/slop_academy/web/jobs.py` so two browser tabs never
load a second copy of the model. The ADK engine already bridges to an async runtime inside
that contract (`asyncio.run(self._drive(question))` in
`src/slop_academy/engines/adk/engine.py`); `pydantic_ai.py` uses `run_sync`; the LangChain
and LangGraph engines call `invoke`.

Timeouts exist per call: `settings.llm_timeout_s` (120 s) reaches every framework in
`src/slop_academy/llm.py` (`client_kwargs={"timeout": ...}` on `ChatOllama`,
`OpenAIChatModelSettings(timeout=...)`, `LiteLlm(timeout=...)`,
`init_chat_model(timeout=...)`), `embed_timeout_s` covers the encoder, and
`web_job_timeout_s` (900 s) is the job queue's outer bound (`JobManager._time_out`).
`translate_errors()` and `classify_error()` in `src/slop_academy/llm.py` map timeouts,
refused connections and missing models to `LLMTimeout`, `OllamaUnavailable` and
`ModelNotPulled` (`src/slop_academy/errors.py`), which the CLI prints as one line with an
exit code and the eval runner records as an errored case. Nothing retries at the transport level on the Ollama paths (`pydantic_ai_model()`
in `llm.py` switches off the OpenAI SDK's default of two retries; cloud provider SDKs keep
their own defaults): `output_retries` is a validation retry, and the only limits are the agent
loop budgets (PydanticAI's `UsageLimits`, the `lc-agent` engine's call-limit middleware and
ADK's `max_llm_calls`). There is no rate limiter and no
cost: `Usage` in `src/slop_academy/schemas.py` carries tokens, `aggregate()` sums
`total_tokens`, and `COST_COLUMNS` in `src/slop_academy/evals/report.py` stops at latency,
LLM calls and errors (`COST_KEYS` keeps cost figures out of the baseline because they depend
on the hardware).

PydanticAI's own view of this is in the corpus: `data/corpus/pydantic-ai/docs/retries.md`
(the layers, retry multiplication, transport retries, what is never retried) and
`timeouts.md`. `tests/test_resilience.py` shows how a transport failure is induced without
a server (`SlowModel` raising `httpx.ReadTimeout`) and what the user must see. Read the
[serving layer](../field-guide/serving-layer.md) page for the job queue's reasons and the
[tracing page](../field-guide/tracing.md) for where time goes inside a call.

## Where to work

- `src/slop_academy/llm.py`: the three factories are the one place every model object is
  built, so a retrying transport or a rate limiter wrapped here covers every engine.
- Per-framework hooks if you prefer them: `wrap_model_call` in `lc_agent.py`'s middleware,
  `before_model_callback` in `adk/agent.py`, the capability hooks `pydantic_ai.py`'s
  docstring names, `.with_retry()` on the LCEL runnables in `chain.py`.
- `src/slop_academy/engines/base.py` and the engines: an async `aanswer()` next to
  `answer()`, if you take the async part.
- `src/slop_academy/schemas.py` (`Usage`), `src/slop_academy/engines/common.py`
  (`RunState._result()`, where latency is finalised), `src/slop_academy/evals/runner.py`
  (`_summary_row()`, `aggregate()`), `src/slop_academy/evals/report.py` (`COST_COLUMNS`,
  `COST_KEYS`), `src/slop_academy/web/templates/macros.html` (the `usage` macro).
- `src/slop_academy/config.py` and `src/slop_academy/evals/experiments.py`: new settings
  (requests per minute, retry count, a price table) belong in `SETTING_KEYS` so the diff
  reports them.

## Hints

- Induce failures outside the model server: a small local proxy on another port that
  forwards to Ollama but answers 503 or drops one request in four, pointed at by
  `SLOP_OLLAMA_BASE_URL`. The same proxy with a delay past `llm_timeout_s` exercises the
  timeout path. Both arms of the experiment run through the proxy.
- Retry only what is transient (connection errors, 429, 5xx, timeouts) and never a
  validation failure or another 4xx; bound attempts and total wait so a dead server still
  ends in `OllamaUnavailable` in seconds, not minutes. Count attempts on `Usage` so the
  report can show them.
- A rate limiter on a local server is a concurrency guard; its real test is the cloud run
  from lab 17, where 429s are the failure. Keep the token bucket per `provider:model`.
- `asyncio.run()` raises inside a running event loop; an async path for the ADK engine
  means the runner is awaited, not wrapped. The web app can await directly, but the
  single-worker queue stays: it exists for the VRAM budget, not for lack of async.
- Cost is a function of tokens and a price table keyed by `provider:model` (zero or an
  electricity estimate for Ollama). Tokens are `None` on paths that do not report them;
  make cost `None` there too and render it as `-`, not as free.
- `--check` fails on a rise in `errored`, so the after-run is also a regression gate.

## Eval command

```sh
# a proxy on 127.0.0.1:11435 forwarding to Ollama with a 25% failure rate
export SLOP_OLLAMA_BASE_URL=http://127.0.0.1:11435
./slop eval run -e chain -n 20 -x lab18-flaky-before --note "no transport retries, 25% failures"
# add retries with backoff (and the cost field), then:
./slop eval run -e chain -n 20 -x lab18-flaky-after --note "3 retries, exponential backoff, cost column"
./slop eval list
./slop eval diff <lab18-flaky-before run> <lab18-flaky-after run>
./slop eval history -p lab18-
```

Success is a diff whose `errored` drops to 0 in B, whose "Status changes" table shows the
errored cases of A now `answered`, whose quality rows read "no detectable difference" over
the cases both runs answered, and whose `mean_latency_s` row reads either "no detectable
difference" or a "B worse by ..." you can account for from the backoff waits (the interval
on that row is the number to quote, not the mean). The `lab18-flaky-after` report should
carry the new cost column with a non-null value on every row the engine reported tokens
for, and the new settings (retry count, requests per minute) in "Settings that differ".
Twenty cases are enough to show `errored` moving; a latency cost you intend to quote needs
`-n 40` and a run with the proxy removed as the third arm. Then run the unit tests:
`tests/test_resilience.py` must still see one-line errors and the right exit codes with the
proxy gone.

## Stretch goal

Add a fallback: when the primary model fails after its retries, answer with a second
`provider:model` (PydanticAI's `FallbackModel`, or your own in `llm.py`), record which model
answered on the result, and diff a fallback run against the retry-only run under the same
proxy. Then put a per-run cost budget on `./slop eval run` that stops the run and reports the
spend when it is exceeded.

## Checkpoint questions

1. Which errors are safe to retry and which never are, and where do the three existing
   budgets (validation retries, the agent-loop limits, the OpenAI SDK's transport retries
   switched off in `pydantic_ai_model()`) sit relative to the retry you add?
2. Why does an async engine path leave the single-worker job queue in place, and what
   breaks when `asyncio.run()` meets a running event loop?
3. Why is cost kept out of the baseline, why must it render as `-` rather than zero when a
   path reports no tokens, and which diff row proves the retries fixed the induced failures
   rather than hiding them?

---

Solution notes: [solutions/18-production-concerns.md](solutions/18-production-concerns.md). Open them only after attempting the lab.
