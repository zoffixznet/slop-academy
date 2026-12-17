# Lab 16: streaming tokens and events from every framework

## Goal

Override `Engine.stream()` in each engine with that framework's native streaming API so
tokens and phase changes arrive while the answer is being written, show them in the web
Study screen through the job queue's existing SSE channel, and measure time-to-first-token
against total latency with a named experiment whose quality rows all read "no detectable
difference".

## Before you start

- [Streaming](../field-guide/streaming.md): the whole page; in particular "Where this repo
  uses it" (the hook, the event channel, where prose exists to stream per engine, the read
  timeout on a streamed call), "Common mistakes" (partials counted as calls, `run_stream`
  ending at the first final result, TTFT measured on a cold model, a draft the output guard
  rejects) and "How to debug it" for proving with a paired diff that wiring `stream()` changed
  nothing else.
- [The serving layer](../field-guide/serving-layer.md): "Progress over server-sent events"
  (the channel the tokens will travel on), "The job lock and the VRAM budget" (why one
  worker thread, which streaming does not change), "Common mistakes" and "How to debug it".
- [Framework comparison](../field-guide/framework-comparison.md), "Streaming": the four
  native APIs side by side and what each yields.
- [Structured output validation](../field-guide/structured-output.md), "The concept": why a
  JSON `Answer` is not an answer until it closes, which is the whole difficulty here.
- [Engine walkthroughs](../field-guide/walkthroughs/README.md): the five-engine table of
  where the time went. Time-to-first-token can hide a long retrieval or a grading call, but
  not a second structuring call; [pydantic-ai](../field-guide/walkthroughs/pydantic-ai.md)
  and [lc-agent](../field-guide/walkthroughs/lc-agent.md) show the prose-then-structure path
  you will be streaming the first half of.
- Reading the source: [FastAPI](../field-guide/reading-the-source/fastapi.md) (how an SSE
  response is written and what cancellation does to it), then the
  [LangGraph](../field-guide/reading-the-source/langgraph.md),
  [LangChain](../field-guide/reading-the-source/langchain.md),
  [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md) and
  [Google ADK](../field-guide/reading-the-source/google-adk.md) guides for where each
  framework's stream is produced.
- Failure mode: [12, latency outliers](../field-guide/failure-modes.md#12-latency-outliers):
  streaming changes what the user sees of an outlier, not the outlier.
- [Design rationale](../design-rationale.md#the-job-queue-in-the-web-app): the job queue,
  progress events and timeouts the stream has to fit inside, and
  [Labs left unsolved](../design-rationale.md#labs-left-unsolved) for why `Engine.stream()`
  exists but yields only the result.
- Related: [lab 09](09-fastapi-streaming.md) streams the `chain` engine and adds an
  OpenAI-compatible endpoint; [lab 18](18-production-concerns.md) takes the engines async,
  which changes how a stream is consumed.

## Background

`Engine.stream()` in `src/slop_academy/engines/base.py` is the hook: it yields `(event,
payload)` pairs and ends with `("result", EngineResult)`; the default yields only the
result, and `tests/test_extension_points.py` pins the contract (`("token", str)`,
`("step", str)`, result last). `answer()` stays all-or-nothing because citations and the
output guard only make sense on the complete answer; the stream is a view of the run, not a
replacement for its result.

The web app already streams progress. `src/slop_academy/web/jobs.py` runs one job at a
time on one worker thread; `_Capture` copies structured log events whose name is in
`PROGRESS_EVENTS` (`engine.step`, `retrieval`, `guard`, the screener events) into the job's
event list, and `Job.emit(type_, **data)` adds any event directly. `api_events` in
`src/slop_academy/web/app.py` turns that list into server-sent events; `follow()` in
`src/slop_academy/web/static/app.js` subscribes to a fixed list of event types,
`describe()` turns each into a line, and `progressView()` renders the lines until the
`status` event swaps in the final HTML. `api_ask` calls `services.answer_question()`, which
calls `.answer()`, so nothing today consumes `stream()`. Lab 09 streams the `chain` engine
and adds an OpenAI-compatible endpoint; this lab is the other four engines and the
measurement.

The native APIs are in the corpus. LangChain: `stream` / `astream_events`, and
`create_agent` with `stream_mode="messages"` for tokens
(`data/corpus/langchain/src/oss/langchain/streaming.mdx`, "LLM tokens"). LangGraph: stream
modes `values`, `updates`, `messages` and `custom` (`get_stream_writer` for your own
events) in `data/corpus/langchain/src/oss/langgraph/streaming.mdx`. PydanticAI:
`run_stream`, `run_stream_events` and `iter` (`data/corpus/pydantic-ai/docs/agent.md`,
"Streaming Events and Final Output"; `output.md`, "Streamed Results"), with the warning
that `run_stream` treats the first matching output as final and does not run dangling tool
calls. ADK: `Runner.run_async(..., run_config=RunConfig(streaming_mode=StreamingMode.SSE))`
yields partial events (`data/corpus/adk/docs/runtime/runconfig.md`, "Text response
options"); `after_model_callback` in `src/slop_academy/engines/adk/agent.py` routes
`partial` responses to `_guard_partial()`, which accumulates the streamed text and blanks a
chunk that completes a leaked canary, and only the aggregated final response is counted and
validated. The
[serving layer](../field-guide/serving-layer.md) page explains the SSE and job-queue design.

## Where to work

- `src/slop_academy/engines/langgraph_rag.py`, `pydantic_ai.py`, `lc_agent.py`,
  `adk/engine.py` (and `chain.py` if lab 09 is not done): a `stream()` per engine.
- `src/slop_academy/web/app.py`: `api_ask`'s `run(job)`; `src/slop_academy/services.py`:
  `answer_question()`; `src/slop_academy/web/jobs.py`: `PROGRESS_EVENTS` or `Job.emit`.
- `src/slop_academy/web/static/app.js`: `follow()`'s `types`, `describe()`,
  `progressView()`.
- `src/slop_academy/schemas.py`: `Usage`, for a first-token timestamp.
- `src/slop_academy/evals/runner.py`: `run_eval()`'s `task()` and `_summary_row()`;
  `src/slop_academy/evals/report.py`: `COST_COLUMNS`, `COST_KEYS`.
- `tests/test_web.py`: `FakeEngine` and `sse_events()`; `tests/e2e/test_web_e2e.py` for the
  browser.

## Hints

- Structured output does not stream usefully: a JSON `Answer` is not an answer until it
  closes. Stream the prose where prose exists (the agent engines' draft before
  `_structure()` / `_structure_prose()`, the langgraph `generate` node's raw text), or
  stream the growing `answer` field out of partial JSON. Either way the final
  `("result", ...)` must be the same `EngineResult` that `answer()` returns.
- One code path, two views: the least risky shape is `answer()` draining `stream()` and
  returning its last payload. Then the eval harness (which calls `answer()`) measures the
  streaming path, and the "nothing changed" diff is real.
- Time-to-first-token is a field, not a feeling: add it to `Usage`, set it in `stream()`
  when the first token leaves, copy it into the eval row in `_summary_row()`, give it a
  column in `COST_COLUMNS` and keep it out of the baseline with `COST_KEYS`.
- The job queue truncates event strings over 160 characters (`_short()`); tokens are short,
  whole drafts are not. Emit tokens, not snapshots.
- `follow()` only listens to the event types it names; a new `token` event is invisible to
  the page until it is in that list and `describe()` or a dedicated element handles it.
- ADK's streaming mode changes the number of events, not the number of model calls, but it
  does change what `after_model_callback` sees per call. Keep `llm_calls` counting whole
  responses, not partials.

## Eval command

```sh
./slop eval run -e pydantic-ai -n 20 -x lab16-pai-stream-off --note "answer() before streaming"
# wire stream(), make answer() drain it, then:
./slop eval run -e pydantic-ai -n 20 -x lab16-pai-stream-on --note "run_stream_events draft, same result"
./slop eval list
./slop eval diff <lab16-pai-stream-off run> <lab16-pai-stream-on run>
./slop eval history -p lab16-
```

Repeat per engine, with the engine in the experiment name so `./slop eval history -p lab16-`
keeps them apart. Success is every quality row and `mean_llm_calls` reading "no detectable
difference", `mean_latency_s` reading "no detectable difference" (a "B worse by ..." with
the bracket clear of zero means the streaming path added a call or a wait), and the new
first-token column sitting well under `latency s` on every row of the `stream-on` report,
with a mean and interval you can quote from `summary.intervals` once the column is a
summary metric. In the browser, `./slop serve`, ask a question, and watch tokens land in the
progress view before the final answer replaces it; `tests/test_web.py` should gain a test
in which `FakeEngine.stream()` yields tokens and `sse_events()` sees them before `status`.

## Stretch goal

Stream the `langgraph` engine's node transitions and grading verdicts with the `updates`
and `custom` modes on the same connection as the tokens, so a rewrite loop is visible
live, and add cancellation: `Job.check_cancelled()` between tokens, so a cancelled job
stops the model instead of finishing in the background.

## Checkpoint questions

1. Why should `answer()` drain `stream()` rather than the two being separate code paths,
   and which rows of the diff would catch the two paths drifting apart?
2. Where does a new `token` event have to be declared on the server side and on the client
   side before the Study screen shows it, and why does the job queue's `_short()` decide
   what you emit?
3. Why is time-to-first-token a `Usage` field kept out of the baseline through `COST_KEYS`,
   and what does ADK's streaming mode change about what `after_model_callback` sees per call?

---

Solution notes: [solutions/16-streaming.md](solutions/16-streaming.md). Open them only after attempting the lab.
