# Lab 09: token streaming, a token budget and an OpenAI-compatible endpoint

## Goal

Extend the web server (`slop serve`) three ways: stream one engine's answer token by token
into the Study screen, enforce a per-session token budget with rate limiting, and expose an
OpenAI-compatible `/v1/chat/completions` endpoint so any OpenAI client can talk to an engine.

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

## How to measure it

- Add API tests in the style of `tests/test_web.py`, with a fake engine that yields tokens.
- Point the official `openai` Python client at `http://127.0.0.1:8420/v1` and check that
  `client.chat.completions.create(..., stream=True)` yields chunks.
- Compare latency to first token against the full-answer latency the Study screen reports.
- Run `slop eval run -e chain -n 10` before and after to make sure the non-streaming path did
  not change.

## Stretch goal

Stream the `langgraph` engine: send node transitions and tokens from the `generate` node on
the same SSE connection, and show a rewrite loop happening live.
