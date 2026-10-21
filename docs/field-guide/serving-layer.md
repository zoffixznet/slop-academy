# The serving layer: a web app over the same engines

`slop serve` runs a small FastAPI app (`src/slop_academy/web/`) with seven screens: Study,
Compare, Screener, Progress, Curriculum, Evals and System. It adds no new AI logic. The CLI and the web app
are both thin layers over `src/slop_academy/services.py` and the modules behind it, so an answer,
a comparison or a screener grade is computed by the same code whichever front end asked.

## Shape of the app

- **Server-rendered pages.** Jinja2 templates render every screen on the server. A little
  vanilla JavaScript (`static/app.js`) submits questions and swaps in the rendered result;
  HTMX handles the small polling fragments (the busy indicator, the live VRAM panel). There is
  no Node build step and no client-side framework: the result views are HTML the server
  already knows how to render.
- **Jobs, not requests.** Anything that calls a model (`/api/ask`, `/api/compare`, a screener
  step) is submitted as a job and returns `202` with a job id at once. The page then follows the
  job's event stream. A slow local model therefore never ties up an HTTP request, a reload does
  not lose the work, and a job can be cancelled.
- **Read-only screens read state directly.** Progress, Evals and System read the progress
  database, the report files under the data dir, and Ollama's `/api/ps`. The Screener reads a
  session from its LangGraph checkpoint (`session_view()` in
  `src/slop_academy/screener/session.py`) without running a graph step or loading a model,
  which is why reloading mid-session is safe.

## Progress over server-sent events

`GET /api/jobs/{id}/events` is an SSE stream (`text/event-stream`). Each event has an id (a
sequence number), a type and a JSON payload:

| Event | Meaning |
|---|---|
| `queued` | Waiting behind another job; includes the position |
| `running` | The worker picked the job up |
| `progress` | A structured log event from the engine: `engine.step` (node or step name), `retrieval` (hits, time), `guard` (check, status), `screener.*` |
| `column` | Compare only: one engine finished; carries its rendered column |
| `status` | Final: `done`, `failed`, `cancelled` or `timeout`, with the rendered result or the error and the command that fixes it |

The progress events are not a second instrumentation layer. The engines already log every
step, retrieval and guard verdict as structured records (`log_event()` in
`src/slop_academy/logs.py`); while a job runs, a logging handler copies those records into the
job's event list. The engines do not know a browser is watching. Because events carry ids, a
client that reconnects with `Last-Event-ID` gets only what it missed.

SSE rather than WebSockets: the traffic is one-way (server to page), SSE runs over plain HTTP,
and `EventSource` reconnects on its own.

## The job lock and the VRAM budget

`JobManager` in `src/slop_academy/web/jobs.py` runs jobs on a single worker thread. That is
the whole concurrency policy, and it is deliberate. The default models are sized to fit the VRAM
budget together once. If two browser tabs could each start a generation, the model server
would either queue them anyway or, with a different model configuration per request, load a
second model and push VRAM over the budget (or spill layers to the CPU). One worker makes the
budget a property of the architecture instead of something every endpoint must remember.

Other jobs wait in the queue and see their position; the rail shows which job holds the
model. Each job has a timeout (`SLOP_WEB_JOB_TIMEOUT_S`) on top of the per-call LLM timeout,
and a cancel path: a queued job is dropped; a comparison stops before its next engine; a
single answer already in flight is discarded when it returns.

The embedded Qdrant store takes a file lock, so each job opens the index when it starts and
closes it when it ends. While the server is idle, the CLI can use the same data dir.

## Why Compare runs sequentially

Compare sends one question through several engines. Running them in parallel would not make it
faster on one local GPU: every engine uses the same chat model, so the model server would
serialize the generations anyway, and a parallel design invites loading more than one model.
The engines run one after another inside one job (`compare_question()` in
`src/slop_academy/services.py`), and each finished engine's column is sent to the page right
away, so the page still fills in progressively. With a hosted model and a rate limit rather
than a VRAM limit, fanning out would be the right call; the constraint decides the design.

## Failures

A predictable failure (Ollama not running, a model not pulled, the index not built, the
index locked by another process) is a `SlopError` with a one-line message and usually a hint.
The job ends as `failed` with that message and the command that fixes it
(`fix_command()` in `src/slop_academy/web/jobs.py`), and the page shows both. Unexpected
exceptions are logged with their traceback to the log file, and the page gets a one-line
message. The server keeps running either way.

## Keeping other web pages out

The app has no login, so its defences are about which browser pages may talk to it
(`src/slop_academy/web/security.py`). A page on any other site can make your browser send a
form or `fetch()` POST to `http://127.0.0.1:8420` (cross-site request forgery), so every
state-changing request (POST, PUT, DELETE) must carry an `Origin` header, or a `Referer` when
`Origin` is absent, that names the app's own host; anything else gets a 403, while requests with
neither header (curl, scripts) pass because no browser page sent them. A page can also point
its own domain at 127.0.0.1 (DNS rebinding) and then read responses as same-origin, so
Starlette's `TrustedHostMiddleware` refuses any `Host` header other than `localhost`,
`127.0.0.1`, the configured `SLOP_WEB_HOST` and the names in `SLOP_WEB_ALLOWED_HOSTS`. Form
return addresses (`next`) are checked with `urlsplit`: no scheme, no host, one leading slash,
no backslashes or control characters, so a link cannot bounce you to another site.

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
