# Reading the source: FastAPI and Starlette as the web app uses them

Read against `fastapi==0.165.0`, `starlette==1.6.0`, `anyio==4.15.1`, `uvicorn==0.54.0` and
`httpx==0.28.1`. Paths are relative to site-packages
(`uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`).

FastAPI is a layer on Starlette: Starlette is the ASGI toolkit (application, router,
middleware, requests and responses, the test client), and FastAPI adds dependency injection,
validation, serialisation and OpenAPI on top by subclassing the application and the route.
Almost every surprising behaviour in a FastAPI app (which middleware sees an error, why a
handler cannot change a response that has started, when a stream notices the client left,
what the test client actually does) lives in Starlette, and Starlette is small enough to read
whole. FastAPI's `applications.py` and `routing.py` are long, but mostly docstrings and
overloads; read the few functions named below.

## The model to hold while reading

Everything is an ASGI callable `app(scope, receive, send)`. The application builds, on its
first call, a stack of such callables: `ServerErrorMiddleware` outermost, then the user's
middleware, then `ExceptionMiddleware`, then (FastAPI only) `AsyncExitStackMiddleware`, then
the router. `add_middleware` inserts at the front of the user list, so the middleware added
*last* runs *first*. The router matches routes in order and calls the matching route's ASGI
app, which for a FastAPI route parses the body, solves dependencies, calls the endpoint
(directly when it is `async def`, in a worker thread when it is plain `def`), serialises the
return value and sends the response. A response object is itself an ASGI app: calling it sends
`http.response.start` and one or more `http.response.body` messages, then runs its background
task. Once `http.response.start` is sent, nothing can turn the response into an error page.

## Reading order

1. `starlette/types.py`.
   `Scope`, `Receive`, `Send`, `ASGIApp`, `Lifespan`. A screenful, and the vocabulary for
   everything else.
2. `starlette/applications.py`, `Starlette.__init__`, `build_middleware_stack`, `__call__`,
   `add_middleware`.
   Exception handlers keyed by `500` or `Exception` are taken out and given to
   `ServerErrorMiddleware`; all others go to `ExceptionMiddleware`. The stack is built lazily
   and adding middleware after the first request raises.
3. `fastapi/applications.py`, `FastAPI.__init__` (the default handlers it registers with
   `setdefault`), `build_middleware_stack` (the same stack plus `AsyncExitStackMiddleware`,
   with a comment on why it sits inside the user middleware), `exception_handler`,
   `middleware`, and `fastapi/middleware/asyncexitstack.py`.
4. `starlette/middleware/errors.py`, `ServerErrorMiddleware.__call__`.
   Catches anything that escaped, renders the debug page or calls the 500 handler if the
   response has not started, and then *re-raises*, so the server logs it and a test client
   can raise it.
5. `starlette/middleware/exceptions.py`, `ExceptionMiddleware`, then
   `starlette/_exception_handler.py`, `wrap_app_handling_exceptions`.
   The handlers are put into the scope; the wrapper around each route looks up a status-code
   handler for an `HTTPException`, then the exception class's MRO, and raises
   `RuntimeError("Caught handled exception, but response already started.")` when the
   endpoint failed mid-response. `fastapi/exception_handlers.py` shows the default JSON
   bodies.
6. `starlette/middleware/trustedhost.py`, then `starlette/middleware/base.py`,
   `BaseHTTPMiddleware`.
   A pure ASGI middleware next to a `dispatch(request, call_next)` one. `BaseHTTPMiddleware`
   runs the inner app in a task group and pipes its body through a memory stream, which is
   why it is convenient but changes streaming, cancellation and `contextvars` behaviour.
   Compare both with `OriginCheck` in this repository.
7. `starlette/routing.py`, `Router.app`, `Router.lifespan`, `Route.matches`,
   `Mount.matches`, `compile_path`, `request_response`.
   Route order matters (`/evals/diff` must come before `/evals/{name}`); a path match with
   the wrong method is a `PARTIAL` match that turns into 405; `redirect_slashes` retries the
   other spelling. `Router.lifespan` runs the lifespan context around the
   `lifespan.startup`/`lifespan.shutdown` messages and reports failures back to the server.
8. `fastapi/routing.py`, `request_response` (FastAPI's own, with two `AsyncExitStack`s per
   request), `APIRoute.__init__`, `APIRoute.get_route_handler`, `get_request_handler`,
   `run_endpoint_function`, `serialize_response`.
   `get_request_handler` is the whole request: read and parse the body (JSON only for a JSON
   content type unless `strict_content_type` is off), `solve_dependencies`, then one of three
   branches: an SSE stream when the response class is `EventSourceResponse`, a JSON-lines
   stream for a generator endpoint, or the ordinary call-and-serialise path. A returned
   `Response` is passed through untouched apart from attaching background tasks.
9. `fastapi/dependencies/utils.py`, `get_dependant`, `solve_dependencies`,
   `request_params_to_args`.
   How parameters are classified from annotations (path, query, header, body, `Request`,
   `BackgroundTasks`), how `Annotated[list[str] | None, Query()]` becomes a repeated query
   parameter, and how dependencies with `yield` are entered on the request's exit stack.
10. `starlette/concurrency.py`, `run_in_threadpool` and `iterate_in_threadpool`, then
    `anyio/to_thread.py`, `run_sync`, and `current_default_thread_limiter` in
    `anyio/_backends/_asyncio.py`.
    Sync endpoints, sync dependencies, sync background tasks and sync iterators all run
    through AnyIO's worker threads, limited to 40 at a time by default. `asyncio.to_thread`,
    which this app calls directly, uses the event loop's default executor instead: a
    different pool with a different size.
11. `starlette/responses.py`, `StreamingResponse.__call__`, `stream_response`,
    `listen_for_disconnect`, then `starlette/requests.py`, `Request.is_disconnected`.
    For ASGI spec versions below 2.4 the response streams in one task and waits for
    `http.disconnect` in another, cancelling the stream when the client leaves; from 2.4 it
    relies on `send` raising `OSError`. Uvicorn's HTTP protocols report spec 2.3
    (`uvicorn/protocols/http/h11_impl.py`, `RequestResponseCycle.receive`).
    `is_disconnected` polls `receive` inside an already-cancelled scope so it never blocks.
12. `fastapi/sse.py`, `EventSourceResponse`, `ServerSentEvent`, `format_sse_event`,
    `_PING_INTERVAL`, and the SSE branch of `get_request_handler`.
    FastAPI's native server-sent events: yield items from a path operation declared with
    `response_class=EventSourceResponse`; a producer task feeds a one-item memory stream, a
    second task inserts a keep-alive comment after 15 seconds of silence, and the task group
    is torn down by the request's exit stack rather than by generator finalisation. The
    `Cache-Control: no-cache` and `X-Accel-Buffering: no` headers are set here too.
13. `starlette/background.py`, `BackgroundTask`, `BackgroundTasks`, and
    `fastapi/background.py`.
    Background tasks run after the last body chunk, in the same request task, sequentially;
    a sync one takes a worker thread. They are not a job queue: no persistence, no
    concurrency limit of their own, and the server waits for them before finishing the
    request.
14. `starlette/testclient.py`, `TestClient.__init__`, `__enter__`, `lifespan`,
    `wait_startup`, and `_TestClientTransport.handle_request`.
    The test client is an `httpx.Client` whose transport calls the app through an AnyIO
    blocking portal on another thread. `handle_request` builds the scope (no `asgi` key, so
    spec 2.0), runs the app to completion while writing the body into a `BytesIO`, and only
    then returns the response; `receive` reports `http.disconnect` once the response is
    complete. The lifespan runs only inside `with TestClient(app)`. The default `base_url`
    is `http://testserver`, which is the Host header every test request carries.

## How to read it

Put a breakpoint in `ServerErrorMiddleware.__call__` and run one test from
`tests/test_web.py`; walk down the stack with `up`/`down` and name each frame's middleware.
Then print `app.middleware_stack` after the first request, following `.app` attributes, and
compare it with the order the `add_middleware` calls in `create_app` suggest. Finally run
`./slop serve`, open a job's event stream with `curl -N`, press Ctrl-C after one event, and watch
the app log to see how long the server takes to stop the stream.

## Where this repo meets it

- `src/slop_academy/web/app.py`, `create_app`: the lifespan (logging and tracing set up on
  startup, the job worker and tracing shut down on exit), the two `add_middleware` calls and
  the comment on their order, the three exception handlers (`SlopError`, Starlette's
  `HTTPException`, `Exception`), `StaticFiles` mounted at `/static`, the `def` routes that
  run in the thread pool next to the `async def` ones that only touch memory, and
  `api_events`, an `EventSourceResponse` generator: the job from a dependency (`JobFromPath`),
  `Last-Event-ID` read with `Header()`, `asyncio.to_thread(job.events_after, ...)` between
  events, and `job.wake()` when the stream is cancelled.
- `src/slop_academy/web/security.py`: `OriginCheck`, a pure ASGI middleware that answers 403
  itself, and `allowed_hosts` for `TrustedHostMiddleware`.
- `src/slop_academy/web/jobs.py`: why model work goes to one worker thread with a
  `threading.Condition` per job instead of `BackgroundTasks`.
- `tests/test_web.py` (`sse_events`), `tests/test_web_security.py` (custom `base_url` hosts)
  and `tests/conftest.py` (`SLOP_WEB_ALLOWED_HOSTS=testserver`).
- `src/slop_academy/cli.py`, `serve`: `uvicorn.run(create_app(s), ...)` with
  `timeout_graceful_shutdown`; `make dev-server` runs uvicorn with `--factory --reload`.
- `tests/test_web_serving.py`: a real uvicorn server on a unix socket, for what `TestClient`
  cannot show (a client hanging up, the server stopping with a stream open).
- [Serving layer page](../serving-layer.md), [Lab 9](../../labs/09-fastapi-streaming.md) and
  [Lab 16](../../labs/16-streaming.md).

## Questions to answer after reading

1. Write out the full middleware stack `create_app` produces, outermost first. A request
   arrives with an unknown Host header, and another with a foreign Origin on a POST: which
   component answers each, and why do neither of them get the app's HTML error page?
2. An endpoint raises `KeyError`. Which handler renders the 500 page, in which middleware,
   and what happens after the page is sent? What does a test using the default
   `TestClient(app)` see, and what would `raise_server_exceptions=False` change?
3. A browser tab closes while `/api/jobs/{id}/events` is streaming under uvicorn. Trace how
   the stream learns about it and how long that can take. What happens to the thread blocked
   in `events_after`, and how many open event streams would it take to exhaust the pool that
   `asyncio.to_thread` uses on your machine?
4. Rewrite `api_events` as a plain `StreamingResponse` that formats the frames itself. List
   everything `EventSourceResponse` had been doing for you (headers, keep-alive, the
   producer task, teardown on disconnect), what the 15 second ping interval means for a
   proxy with a shorter idle timeout, and what `Last-Event-ID` resume needed from you in
   both versions.
5. Why does `sse_events` in `tests/test_web.py` only work for a job that finishes, and what
   would `client.stream(...)` do on an event stream that never ends? How does
   `test_sse_sends_keep_alives_while_nothing_happens` see the keep-alive without waiting 15
   seconds, and why does it patch `fastapi.routing` rather than `fastapi.sse`?
