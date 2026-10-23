# The serving layer: a web app over the same engines

`slop serve` runs a small FastAPI app (`src/slop_academy/web/`) with the screens listed in
`NAV` in `src/slop_academy/web/app.py`: Study, Compare, Screener, Progress, Curriculum, Evals
and System. It adds no new AI logic. The CLI and the web app are both thin layers over
`src/slop_academy/services.py` and the modules behind it, so an answer, a comparison or a
screener grade is computed by the same code whichever front end asked.

## Shape of the app

- **Server-rendered pages.** Jinja2 templates render every screen on the server. A little
  vanilla JavaScript (`static/app.js`) submits questions and swaps in the rendered result;
  HTMX handles the small polling fragments (the busy indicator in the rail, every 3 seconds
  from `/partials/status`; the live VRAM panel on the System screen, every 5 seconds from
  `/partials/vram`). There is no Node build step and no client-side framework: the result
  views are HTML the server already knows how to render. The docs and labs are served the
  same way (`/docs/{path}` and `/README.md`, rendered by `src/slop_academy/web/docs.py`), so
  the Curriculum screen can open a lab without leaving the app. There is no OpenAPI UI
  (`docs_url=None`): the JSON endpoints exist for the page's own JavaScript and for scripts.
- **Jobs, not requests.** Anything that calls a model (`/api/ask`, `/api/compare`, a screener
  step) is submitted as a job and returns `202` with a job id at once. The page then follows the
  job's event stream. A slow local model therefore never ties up an HTTP request, a reload does
  not lose the work, and a job can be cancelled. Every job runs the VRAM preflight before its
  model work and reports a budget warning as an event rather than a failure.
- **Read-only screens read state directly.** Progress, Evals and System read the progress
  database, the report files under the data dir, and Ollama's `/api/ps`. The Screener reads a
  session from its LangGraph checkpoint (`src/slop_academy/screener/session.py:session_view`)
  without running a graph step or loading a model, which is why reloading mid-session is safe.
- **One lifespan.** `src/slop_academy/web/app.py:create_app` sets up logging and, when
  `SLOP_TRACING` is on, tracing before the first job can run an engine; on shutdown it
  cancels the queue and flushes the trace exporter. Settings and the job manager hang off
  `app.state`, so tests build an app around their own.

## Progress over server-sent events

`GET /api/jobs/{id}/events` is an SSE stream (`text/event-stream`). The first message is a
`hello` carrying the job's summary (status, queue position, elapsed time) so a page that
opens the stream late knows where it stands. After that each event has an id (the job's
sequence number), a type and a JSON payload:

| Event | Meaning |
|---|---|
| `queued` | Waiting behind another job; includes the position and the label of the job holding the model |
| `running` | The worker picked the job up |
| `warning` | The VRAM preflight found the plan over budget; the job runs anyway |
| `progress` | A structured log event from the engine: `engine.step` (node or step name), `retrieval` (hits, time), `guard` (check, status), `screener.*` |
| `engine` | Compare only: the engine about to run |
| `column` | Compare only: one engine finished; carries its rendered column |
| `token` | A piece of the answer's text, as the engine writes it (engines that override `Engine.stream()`) |
| `cancelling` | Cancel was requested while the job was running; it stops at its next check |
| `status` | Final: `done`, `failed`, `cancelled` or `timeout`, with the rendered result or the error and the command that fixes it |

The progress events are not a second instrumentation layer. The engines already log every
step, retrieval and guard verdict as structured records (`log_event()` in
`src/slop_academy/logs.py`); while a job runs, a logging handler (`_Capture` in
`src/slop_academy/web/jobs.py`) copies the records whose event name is in `PROGRESS_EVENTS`
into the job's event list, with long strings cut at 160 characters and lists at ten items.
The engines do not know a browser is watching. Because events carry ids, a client that
reconnects with `Last-Event-ID` gets only what it missed; while nothing happens the stream
sends a comment line every five seconds as a keep-alive, and the response carries
`Cache-Control: no-cache` and `X-Accel-Buffering: no` so a reverse proxy does not buffer it.
The browser side (`follow()` in `static/app.js`) closes the stream on the final `status`
event and, if the connection dies for good, falls back to one `GET /api/jobs/{id}`.

SSE rather than WebSockets: the traffic is one-way (server to page), SSE runs over plain HTTP,
and `EventSource` reconnects on its own.

## Streaming the answer itself

Progress events say what the engine is doing; `token` events carry the answer while it is
being written. `services.stream_answer()` iterates `Engine.stream()` and the job emits each
`("token", text)` as an event. The `chain` engine streams its schema-constrained generation
and reads the `answer` field out of the growing JSON (`json_string_prefix()` in
`src/slop_academy/text.py`); the other engines inherit the default `stream()`, which yields
only the final result, so their answers still arrive whole.

The streamed text is a draft. `answer()` is all-or-nothing for a reason: the citation checks
and the output guard need the complete answer, and a validation retry starts the generation
over. The Study screen therefore shows the text under a "draft" label, clears it when the
engine logs `generate_retry`, and swaps the whole sheet for the server-rendered result when
the `status` event arrives.

A draft is still guarded. The output checks that work on a prefix of the answer (the
system-prompt canary and the configured denylist, `Guardrails.check_partial()`) run on the
accumulated text after every chunk, and the client is kept `Guardrails.holdback` characters
behind the model: one less than the longest phrase those checks look for, so when a phrase
completes in the buffer not one character of it has gone out. A hit closes the model stream,
which stops the generation at the server, and the run ends as the same refusal the output
guard would have produced. The checks that need the whole answer (citations, grounding, PII
redaction) still run only on the complete text.

The OpenAI-compatible endpoint (`POST /v1/chat/completions`) answers `stream: true` with
`chat.completion.chunk` deltas, but forwards the draft tokens only when
`SLOP_WEB_API_STREAMING` is on. An API client shows no draft label and a stream cannot take
text back once the checks reject it, so by default the checked answer travels whole in one
delta at the end. When drafts are on, the closing chunk carries the validated answer in a
`slop` field and says whether the streamed text was superseded.

## Per-session limits

The queue protects the GPU, not the worker's time. `SessionLedger` in
`src/slop_academy/web/budget.py` keeps, per session, the submit times of the last minute and
the output tokens charged by every job that has ended, and refuses a submission (HTTP 429 with
the reason) past `SLOP_WEB_RATE_LIMIT` jobs per minute or `SLOP_WEB_TOKEN_BUDGET` tokens. A
session is the browser's cookie or the API key an OpenAI client sends, so one budget covers
both front doors and every kind of job.

The charge comes from a meter, not from the result. `metering.meter()` opens a scope around
the job's function; every `RunState` created inside hands over its `Usage`, and the screener,
which keeps no `Usage`, reports each structured call through `metering.record()`. The job's
end hook settles the session from the meter whether the function returned, raised part way
or was cancelled, so a run that failed after three model calls still pays for three. Between
admission and settlement the job holds `SLOP_WEB_TOKEN_RESERVE` tokens per engine run
against the budget (a comparison holds one per engine), so a burst of submissions counts
before any of them finishes, and a job cancelled while queued gives its hold back at once.

## The job lock and the VRAM budget

`src/slop_academy/web/jobs.py:JobManager` runs jobs on a single worker thread. That is
the whole concurrency policy, and it is deliberate. The default models are sized to fit the VRAM
budget together once. If two browser tabs could each start a generation, the model server
would either queue them anyway or, with a different model configuration per request, load a
second model and push VRAM over the budget (or spill layers to the CPU). One worker makes the
budget a property of the architecture instead of something every endpoint must remember.

Other jobs wait in the queue and see their position; the rail shows which job holds the
model. Each job has a timeout (`SLOP_WEB_JOB_TIMEOUT_S`, 900 seconds by default) on top of
the per-call LLM timeout (`SLOP_LLM_TIMEOUT_S`), enforced by a timer that marks the job
`timeout` and sets its cancel flag; the model call in flight still runs to its own timeout,
and its result is discarded. There is a cancel path: a queued job is dropped; a comparison
stops before its next engine (the `should_stop` callback that `compare_question()` calls
between engines reads the job's cancel flag); a single answer already in flight is discarded
when it returns. On shutdown, every waiting job is finished as
cancelled before the worker can pick it up, and the running one is flagged. The manager
keeps the last 50 finished jobs for the status endpoint and forgets older ones.

The embedded Qdrant store takes a file lock, so each job opens the index when it starts and
closes it when it ends (`with build_runtime(settings)` inside each service function). While
the server is idle, the CLI can use the same data dir. The System screen's doctor check
knows this too: while a job holds the store it reports "in use by the running job" instead of
a lock error.

## Why Compare runs sequentially

Compare sends one question through several engines. Running them in parallel would not make it
faster on one local GPU: every engine uses the same chat model, so the model server would
serialize the generations anyway, and a parallel design invites loading more than one model.
The engines run one after another inside one job (`src/slop_academy/services.py:compare_question`),
and each finished engine's column is sent to the page right away, so the page still fills in
progressively. With a hosted model and a rate limit rather than a VRAM limit, fanning out
would be the right call; the constraint decides the design.

## Failures

A predictable failure (Ollama not running, a model not pulled, the index not built, the
index locked by another process) is a `SlopError` with a one-line message and usually a hint.
The job ends as `failed` with that message and the command that fixes it
(`src/slop_academy/web/jobs.py:fix_command`: the command quoted in the error's hint, else one
chosen by error type, such as `ollama serve` or `make models`), and the page shows both.
Unexpected exceptions are logged with their traceback to the log file, and the page gets a
one-line message naming the exception type. The server keeps running either way, and the
same `SlopError` raised outside a job (a read-only screen with no index yet) is rendered by
the app's exception handler with the same message and fix, as JSON under `/api/` and as a
page elsewhere. A refusal or a blocked question is not a failure: the job ends `done` and the
page shows the refusal as a result with its guard verdicts.

## Keeping other web pages out

The app has no login, so its defences are about which browser pages may talk to it
(`src/slop_academy/web/security.py`). A page on any other site can make your browser send a
form or `fetch()` POST to `http://127.0.0.1:8420` (cross-site request forgery), so every
state-changing request (POST, PUT, DELETE) must carry an `Origin` header, or a `Referer` when
`Origin` is absent, that names the app's own host; anything else gets a 403, while requests with
neither header (curl, scripts) pass because no browser page sent them. A page can also point
its own domain at 127.0.0.1 (DNS rebinding) and then read responses as same-origin, so
Starlette's `TrustedHostMiddleware` refuses any `Host` header other than `localhost`,
`127.0.0.1`, the configured `SLOP_WEB_HOST` and the names in `SLOP_WEB_ALLOWED_HOSTS` with a
400. The two checks depend on each other: `OriginCheck` compares the `Origin` with the
request's own `Host`, which only means something because the host check has already vetted
it. Form return addresses (`next`) are checked with `safe_next()`: no scheme, no host, one
leading slash, no backslashes or control characters, so a link cannot bounce you to another
site.

## In production

What changes when the app serves more than one person on one machine:

- **The queue leaves the process.** `JobManager` is a thread and a dict: a restart loses the
  queue and every job's events, and a second uvicorn worker would have a queue of its own,
  so two workers could run two generations at once. A service needs a broker-backed queue
  (Redis, a database table, a task runner) with one consumer per model server, and the
  SSE endpoint reading from a durable event log keyed by job id so `Last-Event-ID` survives
  a reconnect to a different web process.
- **Authentication, then CSRF for real.** Behind a login the `Origin` check stays (browsers
  still send it), but cookies need `SameSite` and a token on forms, and the host allow-list
  gains the proxy's name (`SLOP_WEB_ALLOWED_HOSTS`). A reverse proxy also has to pass SSE
  through unbuffered and with a long idle timeout; the `X-Accel-Buffering` header is the hint
  for one proxy family, not all of them.
- **Per-user limits replace the single lock.** With a hosted model the VRAM argument for one
  worker disappears and the constraints become rate limits and cost: a token budget per user
  or session, a cap on queued jobs per user, and fair ordering rather than first come first
  served (lab 09 adds a budget and a rate limit in front of this queue; lab 32 the cost
  accounting behind it). Compare can then fan out, which is what `compare_question()`'s
  `on_result` callback already allows.
- **Streaming the answer, not only the progress.** `Engine.stream()` yields only the final
  result by default; lab 16 wires every framework's token stream into it and lab 09 exposes
  an OpenAI-compatible endpoint. Streamed text is shown before the output guard has run, so
  the page needs a way to retract or mark an answer the guard later rejects.
- **Health and shutdown.** Readiness is `slop doctor`'s checks (Ollama reachable, models
  present, index built), liveness is the process answering at all; the System screen and
  `/api/system` are the local versions. Graceful shutdown drains the running job and
  cancels the queue; a deployment that kills the process mid-generation loses that job's
  result but nothing else, because every durable state (progress, checkpoints, reports) is
  written by the services, not held by the job.
- **Observability.** Each answer already carries a trace id and each job a label; a request
  id on the HTTP layer, queue depth and wait time as metrics, and the job's duration split
  into queued and running are what a dashboard needs. The [tracing page](tracing.md) covers
  the trace side.
- **Containers.** The compose stack in `docs/deploying.md` runs the same app with
  `SLOP_WEB_HOST=0.0.0.0` inside the container and the port published on `127.0.0.1` only,
  reaches Ollama on the host, and keeps the no-authentication rule by never publishing a port
  beyond loopback; remote access goes through an SSH tunnel rather than a public bind.

## Common mistakes

Each of these happened here or is the subject of a review exercise built from a real slip.

- **A shutdown that only set the cancel flag.** The worker still picked up every waiting job
  and ran its model calls before noticing the flag, so stopping the server could cost minutes
  of GPU time. `shutdown()` now finishes waiting jobs as cancelled, the same way cancelling
  one does (`tests/test_web_jobs.py:test_shutdown_cancels_waiting_and_running_jobs`).
- **Binding to every interface by default.** Review exercise
  [06](../exercises/review/06-serve-on-the-lan.md) makes `0.0.0.0` the default and, with no
  names configured, lets the host check accept `*`. With no login, that opens the app to the
  whole network; worse, a wildcard host check disables the DNS-rebinding defence, and the
  `Origin` check falls with it because it compares against the same `Host` header. The test
  that pinned the protection was edited to pin its removal, which is the moment a reviewer
  should stop.
- **Settings dumped where secrets live.** Review exercise
  [01](../exercises/review/01-doctor-settings.md) prints every setting in `slop doctor --json`
  and logs them on every command; `Settings` holds a Qdrant API key, and the log file handler
  is at `DEBUG` unconditionally, so the key lands in the output people are asked to paste into
  bug reports. List safe fields, or mask by name, and test that a sentinel never appears.
- **Concurrency added next to the queue.** Review exercise
  [05](../exercises/review/05-concurrent-eval-cases.md) runs eval cases four at a time; an eval
  in a terminal next to `slop serve` then does exactly what the single worker exists to
  prevent, and the latency column stops meaning what it did.
- **Treating a blocked question as an error.** The guard's refusal is a result with verdicts,
  not an exception; rendering it as a failure would hide the one thing the user needs to see,
  which check fired (`tests/test_web.py:test_blocked_input_is_a_normal_result`).
- **Reporting a lock error while a job holds the store.** The System screen's doctor used to
  open the embedded store while an answer was running and report it locked; it now skips the
  store check and says which job holds it
  (`tests/test_web_jobs.py:test_doctor_does_not_open_the_store_while_a_job_holds_it`).
- **A traceback on the page.** An unexpected exception in a job or a handler is logged with
  its traceback and shown as one line with the exception type; the body of a 500 never
  carries the stack (`tests/test_web_jobs.py:test_unexpected_errors_are_500_without_a_traceback`).
- **An SSE stream that assumes the client is still there.** The stream checks
  `request.is_disconnected()` on every wait and ends itself after the final event, so a closed
  tab does not keep a generator alive for the job's lifetime.

## How to debug it

- **A job's state** is `GET /api/jobs/{id}`: `status`, `position`, `elapsed_s`, `error` and
  `fix`, plus the rendered `html` once done. `curl -N http://127.0.0.1:8420/api/jobs/{id}/events`
  shows the raw stream with ids and types; send `Last-Event-ID: <n>` to see the resume path.
- **What holds the model** is `/partials/status` ("Model busy: <label>", "N waiting") and
  `/api/status`; the rail polls the first every 3 seconds.
- **The log file** `<data dir>/logs/slop.log` carries every structured event at `DEBUG` and
  the traceback of any job that crashed ("job <id> (<kind>) crashed") or of any handler that
  did ("unhandled error on <path>"); the page itself only ever shows the exception type.
- **A 403 "cross-site request refused"** on a POST means the `Origin` or `Referer` did not
  match the `Host`: a proxy rewriting one of them, or a page served from a different host
  name than the one in the address bar. **A 400 "Invalid host header"** is the host check:
  add the name to `SLOP_WEB_ALLOWED_HOSTS`.
- **A job that ends `timeout`** gave up after `SLOP_WEB_JOB_TIMEOUT_S`; a job that ends
  `failed` with "the model did not answer within ..." hit the per-call `SLOP_LLM_TIMEOUT_S`.
  The first bounds a whole comparison or screener step, the second one model call.
- **"vector store locked"** from the CLI while the server is up means a job is running;
  wait for it or use a Qdrant server (`make qdrant-up`). From the System screen the same
  moment reads "in use by the running job".
- **Tests.** `tests/test_web.py` drives the pages and the API with a scripted engine over
  Starlette's `TestClient` (progress events, citations, cancel, timeout, resume from a
  checkpoint); `tests/test_web_jobs.py` covers the queue, SSE resume and keep-alives, and the
  error handlers; `tests/test_web_security.py` the host, origin and redirect checks;
  `tests/e2e/` the same screens in a headless browser against a real server (`make e2e`).

## Questions you should be able to answer

- **Why return 202 and a job id instead of the answer?** Generation on a local model takes
  seconds to minutes. A job decouples the work from the request: it survives reloads, can be
  queued behind other work, can be cancelled, and reports progress.
- **How does the page get live progress without the engines knowing about HTTP?** The engines
  emit structured log records; a handler attached for the job's duration forwards them as SSE
  events.
- **How do you stop two users from blowing the VRAM budget?** Put every model call behind one
  queue with a single worker, and show the queue instead of hiding it.
- **Why check `Origin` when the server only listens on localhost?** Binding to localhost
  stops other machines, not other web pages: your own browser is on localhost and will send
  whatever a hostile page asks it to.
- **When would you run Compare in parallel?** When the bottleneck is not one local GPU: a
  hosted API with enough rate limit, or several model servers.
- **What happens to queued and running jobs at shutdown?** Queued jobs are finished as
  cancelled before the worker can start them; the running job gets its cancel flag and its
  result is discarded when the model call returns. Before that fix the worker ran every
  waiting job's model calls after shutdown had been requested.
- **How does a reconnecting client avoid missing or repeating events?** Every event has a
  sequence id; the browser's `EventSource` resends the last one as `Last-Event-ID`, and the
  server replays only what came after it. The first message on any connection is the job's
  current summary, so a late client is never waiting for an event that already passed.
- **Why does the `Origin` check compare against the `Host` header, and what if the host
  check were off?** The app's own host is whatever the request was sent to, so `Origin` must
  equal `Host`; the host check is what guarantees `Host` is really this app's name. Under DNS
  rebinding both headers carry the attacker's name, so without the host check they match
  and every write passes.
- **Why open the vector store per job instead of once at startup?** The embedded store is
  exclusive to one process; holding it for the server's lifetime would lock the CLI out of
  the same data dir. Opening it per job costs a little latency and keeps the CLI usable
  whenever the server is idle.
- **What is the difference between the job timeout and the LLM timeout?** The LLM timeout
  bounds one model call and is enforced by the client library; the job timeout bounds the
  whole job (a comparison across engines, a screener grading) and is enforced by a timer in
  the queue, which marks the job and discards whatever the engine eventually returns.
- **What would a second uvicorn worker do to this design?** Give it a second, independent
  queue: two generations could run at once and the VRAM argument would be broken without any
  endpoint changing. The in-process queue is only correct for one process; more than one
  needs a shared queue and one consumer per model server.
- **How would you add login?** A reverse proxy or middleware that authenticates before the
  app sees the request, cookies with `SameSite` and a CSRF token on forms in addition to the
  `Origin` check, the proxy's host name in `SLOP_WEB_ALLOWED_HOSTS`, and per-user limits on
  the queue; the job and SSE design stays as it is.
