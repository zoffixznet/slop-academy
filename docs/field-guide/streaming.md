# Streaming: tokens and events while the answer is being written

## The concept

A model produces its answer one token at a time, and every serving stack can hand those
tokens over as they appear instead of after the last one. Streaming changes what the user
waits for, not how long the work takes: the first token arrives after the queue wait, the
model load (if the model was unloaded) and the prompt evaluation, and the rest trickle in at
the generation rate. Total latency is the same with or without it. What streaming buys is
the perception of progress, the chance to cancel early, and, for a UI, something to render
during the seconds a local model needs.

Three kinds of thing stream, and they are worth keeping apart:

- **Tokens**: the text of the answer as the model writes it. Only useful for prose; a JSON
  object is not an answer until it closes.
- **Events**: phase changes and intermediate results (retrieval done, a tool called, a guard
  verdict, a retry). A tool-calling agent spends most of its time between tokens, so for the
  agent engines here, events are the more informative stream.
- **Transport**: how either reaches a client. Ollama's native `/api/chat` streams newline-
  delimited JSON chunks by default, the last one carrying `done: true` and the token counts
  and timings; its OpenAI-compatible `/v1/chat/completions` streams server-sent events with
  `delta.content` and a final `data: [DONE]` line (and, when the client asks for it with
  `stream_options`, a last chunk carrying usage). Between a server and a browser the usual
  choice is SSE (one way, plain HTTP, reconnects on its own) or WebSockets (two way).

The measure that matters is **time to first token** (TTFT), next to total latency. For a
local model the arithmetic is simple: prompt evaluation runs at a much higher rate than
generation (the [VRAM budget page](vram-budget.md) has one example table with both rates),
so a few thousand prompt tokens cost a fraction of a second before the first token and a
150-token answer takes about a second after it. If the model was unloaded (`keep_alive`
expired) the load time lands in TTFT too, and that is seconds, not milliseconds. Queue wait
comes before all of it.

## Where this repo uses it

Nothing in the base code streams tokens. What exists is the hook, the event channel, and
the pieces a token stream has to live with.

- **The hook.** `Engine.stream()` in `src/slop_academy/engines/base.py:Engine.stream` yields
  `(event, payload)` pairs and ends with `("result", EngineResult)`. The default yields only
  the result, so every engine streams in the loosest sense. An override may yield
  `("token", str)` and `("step", str)`; `tests/test_extension_points.py:test_default_stream_yields_only_the_final_result`
  and `tests/test_extension_points.py:test_an_engine_can_override_stream_with_tokens` pin the
  contract. `answer()` stays all-or-nothing because the citation check and the output guard
  only make sense on a complete answer; the stream is a view of the run, not a replacement
  for its result (the [design rationale](../design-rationale.md#the-shared-engine-interface)
  explains the choice).
- **The event channel.** The web app already streams progress. Every job runs on the single
  worker in `src/slop_academy/web/jobs.py:JobManager`; while it runs, `_Capture`
  (`src/slop_academy/web/jobs.py:_Capture`) copies the structured log records whose event
  name is in `src/slop_academy/web/jobs.py:PROGRESS_EVENTS` (`engine.step`, `retrieval`,
  `guard`, the screener events) into the job's event list, and
  `src/slop_academy/web/jobs.py:Job.emit` adds any event directly. The engines log those
  records through `src/slop_academy/logs.py:log_event` and do not know a browser is
  watching. `GET /api/jobs/{id}/events` (`src/slop_academy/web/app.py:create_app.api_events`)
  turns the list into server-sent events with sequence ids and replays from `Last-Event-ID`.
  It is a generator of `ServerSentEvent` items declared with
  `response_class=EventSourceResponse`, so FastAPI adds the `: ping` keep-alive comment after
  15 seconds of silence and the `Cache-Control: no-cache` and `X-Accel-Buffering: no` headers
  that stop a proxy buffering it; Starlette cancels the generator when the client leaves, and
  its `finally` calls `job.wake()` so the waiting thread does not sit out the timeout.
  `follow()` in `src/slop_academy/web/static/app.js`
  subscribes to a fixed list of event types and swaps the progress view for the final HTML
  on `status`. The [serving layer page](serving-layer.md) covers the queue and the event
  types in detail.
- **What the stream has to live with.** Every engine ends in
  `src/slop_academy/engines/common.py:RunState.finish`, which runs
  `src/slop_academy/guardrails/policy.py:Guardrails.check_output` on the whole `Answer`: the
  canary for prompt leakage (`src/slop_academy/guardrails/checks.py:check_canary`), the
  verbatim-quote check that drops bad citations
  (`src/slop_academy/guardrails/checks.py:check_citations`), the support check against the
  best dense score (`src/slop_academy/guardrails/checks.py:check_support`), and PII
  redaction of the answer text (`src/slop_academy/guardrails/checks.py:check_pii`). A block
  replaces the answer with a refusal. Before that, a validation failure costs a retry
  (`output_retries`, 2 by default): the first attempt's text can be a draft that is thrown
  away. Streamed text is therefore shown before anything has checked it.
- **Where prose exists to stream.** The `chain` engine asks for the `Answer` schema directly
  (`src/slop_academy/engines/chain.py:ChainEngine`), so its output is JSON from the first
  byte. The agent engines write prose first and structure it afterwards:
  `src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine._structure` and
  `src/slop_academy/engines/lc_agent.py:LCAgentEngine._structure_prose`. The LangGraph
  engine generates in `src/slop_academy/engines/langgraph_rag.py:LangGraphEngine._generate_node`.
  The ADK engine's `after_model_callback` (`src/slop_academy/engines/adk/agent.py`) routes
  `partial` responses to `_guard_partial()`, which accumulates the streamed text and blanks a
  chunk that completes a leaked canary; only the aggregated final response is counted and
  validated. That is the hook that matters once ADK's streaming mode turns one response into
  many partial events.
- **Timeouts.** `SLOP_LLM_TIMEOUT_S` (120 s) is handed to each client library as its HTTP
  timeout (`src/slop_academy/llm.py:langchain_chat_model`,
  `src/slop_academy/llm.py:pydantic_ai_model`). On a streamed call an HTTP read timeout
  bounds the gap between two chunks, not the whole call, so a streamed generation can run
  longer than the setting; `SLOP_WEB_JOB_TIMEOUT_S` (900 s) still bounds the job.
- **Counting.** `src/slop_academy/schemas.py:Usage` counts calls, tokens and latency per
  run; eval rows copy the fields in `src/slop_academy/evals/runner.py:_summary_row`, and
  `src/slop_academy/evals/report.py:COST_COLUMNS` decides which appear in comparison tables,
  with `src/slop_academy/evals/report.py:COST_KEYS` keeping hardware-dependent numbers out
  of the baseline. There is no first-token field yet.

### What labs 09 and 16 add

[Lab 09](../labs/09-fastapi-streaming.md) streams the `chain` engine's answer into the Study
screen, puts a per-session token budget and a rate limit in front of the queue, and exposes an
OpenAI-compatible `/v1/chat/completions` endpoint, streamed in the SSE shape OpenAI clients
expect. [Lab 16](../labs/16-streaming.md) overrides `stream()` in the other four engines with
each framework's native API (LangChain `stream` and `astream_events`, LangGraph's `messages`
and `custom` stream modes, PydanticAI's `run_stream_events` and `iter`, ADK's
`RunConfig(streaming_mode=StreamingMode.SSE)`), makes `answer()` drain `stream()` so the eval
harness measures the streaming path, and adds a time-to-first-token field to `Usage`, the eval
rows and the cost columns. The [framework comparison](framework-comparison.md) has one row on
what each framework offers for streaming.

## Trade-offs and alternatives

- **Stream tokens, events, or both.** For the `chain` engine tokens are the only thing there
  is. For the agent engines a run is a handful of model calls separated by tool calls and a
  structuring step; the events (`engine.step`, `retrieval`, `guard`) tell the user more than a
  draft that will be restructured anyway. Streaming the draft and then replacing it with the
  structured answer is honest only if the page makes the replacement visible.
- **Stream the structured answer or the prose.** A schema-constrained JSON `Answer` streams
  as braces and field names; the `answer` field can be extracted from partial JSON with an
  incremental parser, at the cost of a parser and the certainty that the object will close.
  Prose first and structure after (what the agent engines do) streams naturally but adds a
  model call.
- **One code path or two.** The least risky shape is `answer()` draining `stream()` and
  returning its last payload: then the evals measure the streaming path, and a "no detectable
  difference" diff between before and after means something. Two separate paths drift: one
  gets a fix, the other does not, and the harness never notices.
- **SSE or WebSockets.** SSE is one way, runs over plain HTTP, resumes with `Last-Event-ID`
  and is what the app uses. WebSockets are the choice when the client also sends (a chat that
  interrupts generation, voice). Plain chunked HTTP is what the OpenAI-compatible shape
  uses underneath; it is SSE without the resume.
- **Guard first or show first.** Holding the stream until the output guard has run gives up
  the only benefit of streaming. Showing everything and retracting on a block leaks whatever
  the guard would have caught. The middle is an incremental guard: scan the accumulated text
  for the canary and PII patterns as chunks arrive, hold back a tail (a pattern can span
  chunks), and stop the stream the moment a check fires; leave the citation and support
  checks to the end, because they need the whole answer.
- **A streaming endpoint or a job.** Lab 09's endpoint answers one HTTP request with a
  stream, which is what OpenAI clients expect; the app's own pages use a job plus an event
  stream, which survives a reload and can be cancelled. Both can exist; the job is the
  general one.

## Common mistakes

The first three are in this repository's code or history; the rest are the traps the lab
hints were written against.

- **An SSE stream that assumes the client is still there.** Starlette cancels the generator
  when the client goes away, and its `finally` wakes the waiting thread so it does not sit in
  `events_after` until the timeout; the generator ends itself after the final event. A
  hand-written stream that polls the job without either would run for the job's lifetime
  after the tab closed, one thread per dead client, and a token stream has many more waits
  than a progress feed.
- **Shutdown that only set the cancel flag.** The worker went on running queued model calls
  after the server had been asked to stop (`src/slop_academy/web/jobs.py:JobManager.shutdown`
  now finishes waiting jobs as cancelled;
  `tests/test_web_jobs.py:test_shutdown_cancels_waiting_and_running_jobs`). A token stream
  makes the same slip costlier, because generation is the long part.
- **Transport retries on a hung call.** The OpenAI SDK retries timeouts and connection
  errors twice by default, which would turn one hung call into three times the timeout;
  `src/slop_academy/llm.py:pydantic_ai_model` sets `max_retries = 0`. A streamed call that
  stalls after the first chunk is the case to think about: a retry restarts the stream from
  nothing, and the client has already shown half an answer.
- **Emitting snapshots instead of tokens.** The job queue cuts event strings over 160
  characters (`src/slop_academy/web/jobs.py:_short`). A "here is the whole draft so far"
  event is truncated; individual tokens are not.
- **A new event type the page cannot see.** `follow()` subscribes to a fixed list of event
  types; a `token` event is invisible until it is in that list and rendered.
- **Counting partials as calls.** ADK's streaming mode yields many partial events per model
  response. `llm_calls` must count whole responses, or the cost columns inflate while nothing
  changed.
- **`run_stream` ending at the first final result.** PydanticAI's `run_stream` stops at
  the first thing that counts as a final result and returns; with the engine's
  `output_type=[ToolOutput(Answer), str]` that is the `Answer` tool call or the start of
  plain text, and an output tool emitted alongside a `search` call ends the run with the
  search skipped. `run_stream_events` and `iter` run the whole graph, which is why lab 16
  points at them.
- **Measuring TTFT on a cold model.** With the default `SLOP_OLLAMA_KEEP_ALIVE` of five
  minutes, the first question after a pause pays the model load; a first-token number taken
  from that run is a load time, not a prefill time. Warm up, or record the load separately.
- **Streaming a draft the output guard rejects.** On a citation failure the engine retries
  and the second attempt's text replaces the first; on a canary or PII block the answer
  becomes a refusal. A page that rendered the first attempt and never replaces it has shown
  the user text that the result does not contain. The `status` event carries the final HTML
  for exactly this reason.
- **A proxy that buffers.** The response says `X-Accel-Buffering: no`, which one proxy family
  honours; others need their own setting, and a buffered stream looks like a hung one.

## How to debug it

- **The raw stream.** `curl -N http://127.0.0.1:8420/api/jobs/{id}/events` shows every event
  with its id and type as it happens; add `-H 'Last-Event-ID: 5'` to see the resume path.
  `tests/test_web_jobs.py:test_sse_resumes_after_last_event_id` and
  `tests/test_web_jobs.py:test_sse_sends_keep_alives_while_nothing_happens` are the same
  checks as tests.
- **Where the time went.** Ollama's final chunk reports `load_duration`,
  `prompt_eval_duration` and `eval_duration`; LangChain surfaces them in the message's
  `response_metadata`. Load plus prompt evaluation is the TTFT you should expect; generation
  divided by `eval_count` is the token rate. With `SLOP_TRACING` on, each model call is one
  span whose duration is the whole call, start to last token (the [tracing page](tracing.md)
  shows how to read it), and `scripts/capture_trace.py` prints the span tree for one question
  without a collector.
- **Whether the stream path changed the result.** Run the same cases with a named experiment
  before and after wiring `stream()` (`./slop eval run -e pydantic-ai -n 20 -x stream-on
  --note "answer drains stream"`) and read `./slop eval diff RUN_A RUN_B`: every quality row and
  `mean_llm_calls` should read "no detectable difference". A "B worse" on `mean_latency_s`
  means the streaming path added a call or a wait.
- **Whether the page sees tokens.** `tests/test_web.py:FakeEngine` is a scripted engine and
  `tests/test_web.py:sse_events` reads a job's stream in a test
  (`tests/test_web.py:test_ask_streams_progress_and_renders_citations`); a `FakeEngine.stream()`
  that yields tokens should see them before `status`. `make e2e` runs the same screens in a
  headless browser.
- **The log file.** `<data dir>/logs/slop.log` has every `engine.step`, `retrieval` and
  `guard` record with its timestamp; the gap between the last `engine.step` and the
  `output_guard` step is the generation that a token stream would have covered.
- **A stalled stream.** No chunk for `SLOP_LLM_TIMEOUT_S` raises a read timeout inside the
  client; the job fails with "the model did not answer within ..." and the page shows it.
  No event for 15 seconds on the SSE side only produces FastAPI's `: ping` comment, which is
  normal.

## In production

- **TTFT is the user-facing SLO.** Report p50 and p95 of time to first token and of tokens
  per second next to total latency; a regression in prefill (a longer system prompt, more
  retrieved text) shows in TTFT before it shows in totals.
- **Usage arrives last.** In every streaming shape the token counts come with the final
  chunk, and the OpenAI-compatible one sends them only when asked. Cost accounting and the
  [cost page](cost-and-routing.md)'s budget guard have to wait for the end of the stream, or
  count from the chunks and reconcile.
- **Disconnects should cancel.** Ollama stops generating when the HTTP connection closes;
  behind a job queue the generation continues after the tab is gone unless something cancels
  the job, and here a cancel is honoured between steps (`Job.check_cancelled`), so the model
  call already running still finishes. With a hosted model every token generated for nobody is
  billed. Decide who cancels what: the SSE generator ending (as now), the job, or the model
  call.
- **Proxies and timeouts.** A reverse proxy needs streaming responses passed through
  unbuffered, an idle timeout longer than the longest generation gap, and no response
  compression on `text/event-stream`. Load balancers that pin a connection to a backend make
  `Last-Event-ID` useless unless the event log is shared (the [serving layer
  page](serving-layer.md) covers the durable event log).
- **Guard the stream, not only the result.** An incremental output guard (canary, PII,
  a blocklist) with a held-back tail, and a `retract` event the client honours when a
  late check fails. Moderation APIs run on chunks in production for the same reason.
- **The OpenAI-compatible shape is a contract.** Clients expect `data:` lines with
  `choices[0].delta`, a `finish_reason` on the last choice, `data: [DONE]`, and usage only
  if `stream_options` asked. Tool calls stream as argument fragments that the client
  reassembles; structured output streams as partial JSON. Lab 09's endpoint has to get these
  right for any client to work.
- **Backpressure.** A client slower than the model (a mobile connection, a logging proxy)
  must not stall the model server's slot; buffer per client, drop or coalesce tokens for
  display, and keep the authoritative text server-side.

## Questions you should be able to answer

- **Does streaming make an answer faster?** No. It moves the wait: the first token appears
  after the queue, the model load and prompt evaluation; the rest arrive at the generation
  rate. Total latency is unchanged, and a page that shows tokens early can still take as long.
- **What is in time to first token for a local model?** Queue wait, model load if the model
  was unloaded (`keep_alive` expired), and prompt evaluation, which runs at a far higher token
  rate than generation; then the first generated token.
- **Why does `answer()` stay all-or-nothing when `stream()` exists?** The citation check, the
  support check and the output guard need the complete answer. The stream is a view of the
  run; the result is still what those checks produced, and the evals grade the result.
- **How does the web app stream progress without the engines knowing about HTTP?** The
  engines log structured records; a logging handler attached for the job's duration copies
  the records named in `PROGRESS_EVENTS` into the job's event list, and an SSE endpoint
  replays that list with sequence ids.
- **What goes wrong if you stream the `chain` engine's output as is?** It is JSON from the
  first byte; the user sees braces and field names. Either stream the `answer` field out of
  partial JSON or stream prose and structure afterwards.
- **What can an output guard check incrementally and what must wait?** The canary and PII
  patterns can run on the accumulated text with a held-back tail; the citation check and the
  support check need the whole answer and its citations, so they run at the end.
- **Why is `max_retries` zero on the PydanticAI path?** The OpenAI SDK retries timeouts and
  connection errors twice by default, so one hung call would take three timeouts. No other
  Ollama path retries at the transport level, and a retried stream would restart text the
  client has already shown.
- **What does a read timeout mean for a streamed call?** It bounds the gap between two
  chunks, not the call. A streaming generation can run longer than `SLOP_LLM_TIMEOUT_S` as
  long as chunks keep coming; the job timeout is the bound on the whole.
- **How would you prove that wiring `stream()` changed nothing else?** Make `answer()` drain
  `stream()`, run the same cases under a named experiment before and after, and read the
  paired diff: every quality metric and `mean_llm_calls` "no detectable difference".
- **Why emit tokens rather than the draft so far?** The job queue cuts event strings at 160
  characters, and a snapshot per token is quadratic in bytes. Tokens are short and additive.
- **Where do token counts come from on a stream?** From the final chunk: Ollama's `done`
  chunk carries `prompt_eval_count` and `eval_count`, and the OpenAI-compatible stream sends a
  usage chunk only when `stream_options` asks for it. Accounting waits for the end.
- **What happens to generation when a user closes the tab?** The SSE generator ends; the job
  keeps running and its result is kept. Ollama itself stops only when the HTTP connection to
  it closes, which the job owns. Cancelling the job stops the steps after the current one; to
  stop the tokens of the call in flight, the cancel has to reach that call and close its
  connection.
- **When would you choose WebSockets over SSE?** When the client also talks mid-stream: an
  interrupt, a follow-up while the model writes, audio. For a one-way progress feed SSE is
  simpler and reconnects on its own.
