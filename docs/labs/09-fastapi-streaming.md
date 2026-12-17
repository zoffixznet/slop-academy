# Lab 09: token streaming, a token budget and an OpenAI-compatible endpoint

## Goal

Extend the web server (`./slop serve`) three ways: stream one engine's answer token by token
into the Study screen, enforce a per-session token budget with rate limiting, and expose an
OpenAI-compatible `/v1/chat/completions` endpoint so any OpenAI client can talk to an engine.

## Before you start

- [Streaming](../field-guide/streaming.md): "Where this repo uses it" (the `Engine.stream()`
  contract, the job queue's event channel and the `api_events` endpoint, what the output guard
  needs the whole answer for), "Trade-offs and alternatives" on SSE versus WebSockets and on a
  streaming endpoint versus a job, and "In production" on the OpenAI-compatible shape, proxies
  and disconnects.
- [The serving layer](../field-guide/serving-layer.md): "Progress over server-sent events"
  (the event types, ids, `Last-Event-ID`, the keep-alive), "The job lock and the VRAM budget"
  (why one worker is the whole concurrency policy), "Keeping other web pages out" (a new POST
  endpoint has to pass the Origin and Host checks; non-browser clients pass with neither
  header), and in "Common mistakes" the entries on an SSE stream that assumes the client is
  still there and on concurrency added next to the queue.
- [Structured output validation](../field-guide/structured-output.md): why a schema-valid
  object is not enough and which checks run on the complete answer. Streaming has to live
  with all of them.
- [The chain walkthrough](../field-guide/walkthroughs/chain.md): one retrieval, one
  schema-constrained generation, the citation check and the guards, which is exactly the
  sequence you will split into text that arrives early and checks that need the whole answer.
- [Reading the source](../field-guide/reading-the-source/fastapi.md): the Starlette middleware
  stack and its order, streaming responses and disconnects; then the
  [Ollama HTTP API](../field-guide/reading-the-source/ollama.md) guide for the `/v1`
  OpenAI-compatible layer (what it accepts, what it drops) and the
  [LangChain](../field-guide/reading-the-source/langchain.md) guide for how a runnable
  streams.
- Failure modes: [12, latency outliers](../field-guide/failure-modes.md#12-latency-outliers)
  (streaming changes the time to first token, not the total; know which one you are
  improving) and [6, malformed structured output](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries)
  (what a page shows when an answer it has been rendering is rejected at the end).
- [Design rationale](../design-rationale.md#the-job-queue-in-the-web-app) for the queue, and
  [the shared Engine interface](../design-rationale.md#the-shared-engine-interface) for why
  `answer()` is all-or-nothing and `stream()` exists next to it.
- Related labs: [16](16-streaming.md) streams tokens and events from every framework and adds
  a first-token time to the eval rows; [18](18-production-concerns.md) covers rate limits and
  timeouts in depth. This lab is the web-layer end of both.

## Background

The web app already streams *progress* over server-sent events: every job collects the
structured log events of the engine it runs (steps, retrieval, guard verdicts) and the page
renders them as they arrive. What it does not stream is the answer itself. `Engine.answer()`
is all-or-nothing on purpose: it returns a validated `EngineResult` (schema, citations and
guardrails checked) or a structured failure. A streamed answer has to reconcile two things:
text that arrives early, and checks that can only run on the complete answer.

Read [the serving layer](../field-guide/serving-layer.md) page first.

## Where to work

- `src/slop_academy/web/app.py`: the job endpoints (`/api/ask`, `/api/jobs/{id}/events`) and
  the SSE generator. New endpoints go next to them.
- `src/slop_academy/web/jobs.py`: `Job.emit()` is how anything running inside a job sends an
  event to the page; the single-worker queue is where a budget or rate limit can sit.
- `src/slop_academy/engines/chain.py`: the simplest engine to stream from. Its generation step
  is a LangChain runnable over `ChatOllama`, which supports `.stream()`.
- `src/slop_academy/web/static/app.js`: `describe()` and `follow()` handle incoming events.
- `src/slop_academy/schemas.py`: `Usage.output_tokens` is the existing per-answer token count.

## Extension points that exist

- `Engine.stream(question)` in `src/slop_academy/engines/base.py`: an iterator of
  `(event, payload)` pairs ending with `("result", EngineResult)`. The default yields only
  the result; an engine that overrides it yields `("token", str)` and `("step", str)` as they
  happen, and consumers treat anything but `"result"` as progress.
  `tests/test_extension_points.py` pins both behaviours. This is the seam between the engine
  and the web layer: stream through it, not past it.
- `src/slop_academy/web/jobs.py`: `JobManager.submit(kind, label, fn)` runs `fn(job)` on the
  one worker; `Job.emit(type_, **data)` appends an event with a sequence number;
  `PROGRESS_EVENTS` is the set of structured log event names the `_Capture` handler copies
  into the job, so a token event is a new type, not a log record. `JobManager.position()`
  and the `timeout_s` are where a budget refusal and a rate limit can read the queue state.
- `src/slop_academy/web/app.py`: `/api/ask` validates the engine, wraps
  `services.answer_question()` (`src/slop_academy/services.py`) in a job behind the VRAM
  `preflight()`, and returns 202 with the job; `api_events()` is the SSE generator, with the
  `hello` event and `Last-Event-ID` resume, built on FastAPI's `EventSourceResponse` (which
  adds the keep-alive and the stream headers). An OpenAI-compatible
  endpoint is the same job in a different envelope.
- `src/slop_academy/web/security.py`: `OriginCheck`, `same_origin()`, `allowed_hosts()` and
  `safe_next()`. A browser page calling the new endpoint needs an `Origin` that matches the
  `Host`; `tests/test_web_security.py` shows what passes and what gets a 403.
- `src/slop_academy/llm.py`: `langchain_chat_model()` builds the `ChatOllama` the `chain`
  engine uses (`reasoning=False`, so no thinking tokens arrive in the stream);
  `ChainEngine.structured_method` in `src/slop_academy/engines/chain.py` is the output mode
  the structured runnable uses; the citation/schema retry loop is in `ChainEngine.answer()`
  (bounded by `output_retries`, feeding `retry_feedback`), and `revise()` is the
  post-citation-check hook (a no-op by default) a streaming path must still run before the
  output guard.
- The checks a complete answer must pass: `citation_problems()` in
  `src/slop_academy/citations.py` and `Guardrails.check_output()` in
  `src/slop_academy/guardrails/policy.py`, which every engine runs through
  `RunState.finish()` in `src/slop_academy/engines/common.py`.
- Settings in `src/slop_academy/config.py`: `web_host`, `web_port`, `web_allowed_hosts`,
  `web_job_timeout_s` (the per-job timeout) and `llm_timeout_s` (the per-call one). A token
  budget and a rate limit are new settings of the same kind.
- Tests to mirror: `tests/test_web.py` (the `client` fixture with a fake engine;
  `test_ask_streams_progress_and_renders_citations`, `test_jobs_run_one_at_a_time_and_can_be_cancelled`)
  and `tests/test_web_jobs.py` (`test_sse_resumes_after_last_event_id`,
  `test_sse_sends_keep_alives_while_nothing_happens`).

## Hints

- Structured output and streaming pull in opposite directions: a JSON object is not useful
  until it is complete. One approach streams the prose from a plain generation call and then
  runs a second, cheap structuring step (the pattern the agent engines already use when a
  small model answers in prose). Another streams the raw JSON and extracts the `answer` field
  as it grows. Try one and write down what it costs in LLM calls.
- Stream to the page, but only mark the answer as trustworthy after the same
  `citation_problems()` and `Guardrails.check_output()` checks every engine runs. Decide what
  the page shows when a streamed answer is later rejected.
- A token budget belongs outside the engine: count output tokens per browser session (a
  cookie is enough locally), refuse new jobs past the budget with a clear message, and add a
  simple rate limit (jobs per minute) at submit time.
- For the OpenAI-compatible endpoint, the request's last user message is the question and the
  model name can select the engine. Citations have no standard slot; put them somewhere a
  client can still find them. With `"stream": true`, the response is SSE with `data:` chunks
  and a final `data: [DONE]`.
- Everything that calls a model must still go through the job queue, or two clients can load
  a second copy of the model and blow the VRAM budget.
- A client that disconnects mid-stream must not leave the worker generating for nobody:
  Starlette already cancels the SSE generator when the client leaves; the job needs the
  same courtesy through `Job.check_cancelled()`.

## How to measure it

- Add API tests in the style of `tests/test_web.py`, with a fake engine whose `stream()`
  yields tokens before its result, and one whose complete answer fails the output guard, so
  the page's rejection path is tested without a model.
- Point the official `openai` Python client at `http://127.0.0.1:8420/v1` and check that
  `client.chat.completions.create(..., stream=True)` yields chunks, and that a second client
  started during the first one's answer waits in the queue rather than loading the model
  again (`./slop vram` while both run; the System screen shows the queue).
- Time to first token has no eval column (lab 16 adds one). Measure it by hand: the same
  question ten times through the streaming endpoint, median and spread of the first-chunk
  time against the full-answer latency the Study screen reports, model already loaded.
  Report both numbers; streaming changes one of them.
- The non-streaming path must not change. Pair a run from before your change with one after:

```sh
./slop eval run -e chain -n 40 -x lab09-before --note "chain before streaming"
# make the change, then:
./slop eval run -e chain -n 40 -x lab09-after --note "chain with streaming and the budget"
./slop eval list
./slop eval diff <run-a> <run-b>
./slop eval history -p lab09-
```

  Success is every row reading "no detectable difference" and an empty "Path changes" table:
  the eval harness calls `answer()`, and a streaming implementation that changed what
  `answer()` does (a second structuring call, a different prompt) shows up as extra
  `mean_llm_calls` or a changed `trace`. If the diff reads anything else, the streaming path
  leaked into the answering path.

## Stretch goal

Stream the `langgraph` engine: send node transitions and tokens from the `generate` node on
the same SSE connection, and show a rewrite loop happening live.

## Checkpoint questions

1. Why can a streamed answer not be marked trustworthy until it is complete, which two checks
   decide that, and what does your page do with text it has already shown when they fail?
2. Why must the OpenAI-compatible endpoint go through the job queue, what happens to the VRAM
   budget if it does not, and what does the second of two concurrent clients see?
3. What does a request from a browser page need to carry to pass `OriginCheck` and the host
   check, why do requests from `curl` or the `openai` client pass with no `Origin` at all, and
   what would a login change about that?

---

Solution notes: [solutions/09-fastapi-streaming.md](solutions/09-fastapi-streaming.md). Open them only after attempting the lab.
