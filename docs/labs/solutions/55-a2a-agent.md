# Lab 55 solution notes: the adk engine as an A2A agent, called from LangGraph

Open this only after attempting [the lab](../55-a2a-agent.md).

## Approach

Two processes and one protocol between them. The server is `ADKEngine(rt).workflow` handed to
ADK's `to_a2a()`, the same object `adk web` serves, with four changes around it rather than in
it:

- **A hand-written agent card.** The generated one lists the Workflow's nodes as skills. The
  card names one skill, `answer_from_docs`, says what it answers, what it refuses and blocks,
  that each message is one question with no memory, and what the final message contains, with
  three example questions. Output modes say `application/json` only when the result is sent.
- **The run's `EngineResult` as a data part.** An `ADKEngine` subclass overrides
  `final_parts()` to append the whole result next to the answer text. The part type matters:
  ADK's `convert_genai_part_to_a2a_part()` sends a text part as text and turns an
  `inline_data` blob into a real A2A `data` part only when the blob is `text/plain` and wrapped
  in its `<a2a_datapart_json>` tags. Metadata on the part (`slop_kind=engine_result`) tells the
  client which data part is the result, because ADK also sends function calls and responses as
  data parts.
- **Only the final message crosses the wire.** An `after_event` interceptor drops every
  converted event except the one from the `finalize` node. Without it the client gets the
  search tool's call, its whole `<documents>` response, and every raw model reply before
  `validate` has seen it, a rejected draft included.
- **One request at a time and the same call cap.** `to_a2a()` gives each request its own
  session, but the run state lives on the one engine, so the executor holds a lock. The request
  converter sets `max_llm_calls` to the engine's 12; ADK's default is 500.

Around the app sit three request checks: a Host allow-list against DNS rebinding, a refusal
for any request with an `Origin` header that is not listed (an agent serves no pages, so that
is a script on someone else's site), and a bearer token that a bind to anything but loopback
requires.

The client, `lg-a2a`, is a two-node LangGraph graph: `call_remote` sends the question with the
a2a SDK client and reads the stream to the end, timing the whole call; `check_result` builds
the `EngineResult` and does not take the server's word for it. It never imports ADK. The
server is started separately (`./slop a2a`), and the client finds it through `SLOP_A2A_URL`.

## The code

The branch `solutions/lab-55` holds the full change (about 1,300 lines with the tests and the
`a2a` extra in `pyproject.toml`); the snippets below are the parts that carry the design.

Dependencies: an optional extra, so a plain `uv sync` leaves it out.

```toml
[project.optional-dependencies]
a2a = [
    "a2a-sdk[http-server]==1.3.0",
]
```

`src/slop_academy/a2a_server.py` (imports trimmed):

```python
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from google.adk.a2a.converters.part_converter import (
    A2A_DATA_PART_END_TAG, A2A_DATA_PART_START_TAG, A2A_DATA_PART_TEXT_MIME_TYPE,
)
from google.adk.a2a.converters.request_converter import convert_a2a_request_to_agent_run_request
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.a2a.executor.config import A2aAgentExecutorConfig, ExecuteInterceptor
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from .engines.adk.engine import _REQUEST_LIMIT, ADKEngine

RESULT_KIND_KEY = "slop_kind"
RESULT_KIND = "engine_result"

class A2AStudyEngine(ADKEngine):
    def __init__(self, rt, model=None, *, send_result=True):
        super().__init__(rt, model)
        self.send_result = send_result

    def final_parts(self, result):
        parts = super().final_parts(result)
        if self.send_result and result is not None:
            parts.append(result_part(result))
        return parts

def result_part(result) -> types.Part:
    payload = json.dumps(result.model_dump(mode="json")).encode()
    return types.Part(
        inline_data=types.Blob(
            mime_type=A2A_DATA_PART_TEXT_MIME_TYPE,
            data=A2A_DATA_PART_START_TAG + payload + A2A_DATA_PART_END_TAG,
        ),
        part_metadata={RESULT_KIND_KEY: RESULT_KIND},
    )

def agent_card(url, *, send_result=True) -> AgentCard:
    output_modes = ["text/plain", "application/json"] if send_result else ["text/plain"]
    skill = AgentSkill(
        id="answer_from_docs",
        name="Answer AI-engineering questions from the documentation",
        description="Answers one question about LangGraph, LangChain, PydanticAI, Google ADK, "
        "retrieval, evals, guardrails or running local models, from an indexed copy of their "
        "documentation, with citations to the passages used. Refuses questions the documentation "
        "does not answer. Blocks prompt-injection attempts and over-long input, and redacts "
        "personal data before anything reaches the model. One question per message; earlier "
        "messages are not remembered. ...",   # plus one sentence on what the final message holds
        tags=["documentation", "rag", "citations", "ai-engineering"],
        examples=SKILL_EXAMPLES,
        input_modes=["text/plain"],
        output_modes=output_modes,
    )
    return AgentCard(
        name="slop-academy-study",
        description="Study assistant for AI engineering: a guarded retrieval agent over "
        "framework documentation. It answers or refuses; it never acts outside its own index.",
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        default_input_modes=["text/plain"],
        default_output_modes=output_modes,
        skills=[skill],
    )

def _capped_request(request, part_converter):
    run_request = convert_a2a_request_to_agent_run_request(request, part_converter)
    run_request.run_config.max_llm_calls = _REQUEST_LIMIT
    return run_request

async def _final_message_only(executor_context, a2a_event, adk_event):
    node = getattr(adk_event, "node_info", None)
    return a2a_event if getattr(node, "name", None) == "finalize" else None

class OneRunAtATime(A2aAgentExecutor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lock = asyncio.Lock()

    async def execute(self, context, event_queue):
        async with self._lock:
            await super().execute(context, event_queue)

def build_app(rt, *, host="127.0.0.1", port=8430, model=None, send_result=True,
              final_only=True, serialize=True):
    os.environ.setdefault("ADK_SUPPRESS_A2A_EXPERIMENTAL_FEATURE_WARNINGS", "1")
    if model is None:
        model = adk_model(rt.settings.chat, rt.settings)
        if not isinstance(model, str):
            quiet_litellm()
    engine = A2AStudyEngine(rt, model=model, send_result=send_result)
    config = A2aAgentExecutorConfig(
        request_converter=_capped_request,
        execute_interceptors=[ExecuteInterceptor(after_event=_final_message_only)]
        if final_only else None,
    )
    executor_cls = OneRunAtATime if serialize else A2aAgentExecutor
    url = f"http://{host}:{port}"
    return to_a2a(
        engine.workflow, host=host, port=port,
        agent_card=agent_card(url, send_result=send_result),
        agent_executor_factory=lambda runner: executor_cls(runner=runner, config=config),
    )
```

`final_only` and `serialize` are switches so the tests can show what each one prevents.

Request checks go around the app `to_a2a()` returns. The agent answers with the user's index
and model, so anything that reaches the port can use it, a web page in the user's own browser
included:

```python
LOOPBACK_HOSTS = ("localhost", "127.0.0.1")
_WILDCARD_BINDS = {"", "0.0.0.0", "::", "[::]"}
PUBLIC_PATHS = frozenset({AGENT_CARD_WELL_KNOWN_PATH})   # a2a.utils.constants

def is_loopback(host):
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False

def allowed_hosts(host, extra):
    hosts = [*LOOPBACK_HOSTS]
    if host not in _WILDCARD_BINDS:
        hosts.append(host)
    return list(dict.fromkeys(h.lower() for h in [*hosts, *extra]))

class OriginAllowList:            # plain ASGI, so the event stream is not buffered
    def __init__(self, app, origins):
        self.app, self.origins = app, frozenset(_origin(o) for o in origins)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            origin = Headers(scope=scope).get("origin")
            if origin is not None and _origin(origin) not in self.origins:
                await PlainTextResponse("cross-origin request refused", status_code=403)(
                    scope, receive, send)
                return
        await self.app(scope, receive, send)

class BearerToken:
    def __init__(self, app, token):
        self.app, self.expected = app, f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] not in PUBLIC_PATHS:
            given = Headers(scope=scope).get("authorization", "").encode()
            if not hmac.compare_digest(given, self.expected):
                await PlainTextResponse("missing or wrong bearer token", status_code=401,
                                        headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
                return
        await self.app(scope, receive, send)
```

`_origin()` strips a trailing slash and lowercases. In `build_app()`, which gains `token`,
`extra_hosts` and `origins` (defaulting to `SLOP_A2A_TOKEN`, `SLOP_A2A_ALLOWED_HOSTS` and
`SLOP_A2A_ALLOWED_ORIGINS`, the last two comma separated):

```python
    if not is_loopback(host):
        if not token:
            raise ConfigError(f"`./slop a2a --host {host}` makes the agent reachable from the "
                              "network, and anyone who can reach it can use your index and model",
                              hint="set SLOP_A2A_TOKEN (or pass --token), or bind to 127.0.0.1")
        log.warning("A2A agent bound to %s:%s is reachable from the network; ...", host, port)
    ...
    card_host = host if host not in _WILDCARD_BINDS else (extra_hosts or ["127.0.0.1"])[0]
    app = to_a2a(..., agent_card=agent_card(url, send_result=send_result, needs_token=bool(token)))
    if token:                                        # add_middleware wraps: last added runs first
        app.add_middleware(BearerToken, token=token)
    app.add_middleware(OriginAllowList, origins=origins)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts(host, extra_hosts))
```

With a token the card declares it, so a caller learns from the card what to send:

```python
security_schemes={"bearer": SecurityScheme(
    http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="Bearer"))},
security_requirements=[SecurityRequirement(schemes={"bearer": StringList()})],
```

`src/slop_academy/cli.py`, the command (localhost by default):

```python
@app.command()
def a2a(host: str | None = None, port: int = 8430, text_only: bool = False,
        token: str | None = None) -> None:
    """Serve the adk engine's guarded Workflow as an A2A agent (needs the a2a extra)."""
    from .a2a_server import build_app, is_loopback   # ConfigError naming the extra if missing
    s = settings()
    host = host or s.a2a_host
    with build_runtime(s) as rt:
        rt.store.require()
        app_ = build_app(rt, host=host, port=port, send_result=not text_only, token=token)
        if not is_loopback(host):
            err.print("[yellow]warning:[/] reachable from the network; requests need the bearer token ...")
        uvicorn.run(app_, host=host, port=port, log_level="warning")
```

`src/slop_academy/config.py` gains `a2a_url: str | None = None`,
`a2a_timeout_s: float = 600.0`, `a2a_host = "127.0.0.1"`, `a2a_allowed_hosts = ""`,
`a2a_allowed_origins = ""` and `a2a_token: str | None = None` (`SLOP_A2A_URL`,
`SLOP_A2A_TIMEOUT_S`, `SLOP_A2A_HOST`, ...). Both sides read the token: the server requires
it and `ask()` sends it as a default header on its `httpx.AsyncClient`, so the card fetch and
the message carry it. The client only ever talks to the origin of `SLOP_A2A_URL`: `ask()`
fetches the card itself and refuses one whose interfaces name another scheme, host or port.
The timeout is a read
timeout on the stream, and with only the final message sent, the stream is silent for the
whole run; httpx's default of 5 s would cut almost every question off.

`src/slop_academy/engines/lg_a2a.py`, the reading half:

```python
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.client.errors import A2AClientError
from a2a.helpers import new_text_message
from a2a.types import Role, SendMessageRequest, TaskState
from google.protobuf.json_format import MessageToDict

MAX_REPLY_BYTES = 1 << 20

def origin(url):                                 # scheme, host, port (default port filled in)
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    return scheme, (parts.hostname or "").lower(), parts.port or {"http": 80, "https": 443}.get(scheme)

async def ask(url, question, *, timeout_s, transport=None, token=None) -> Reply:
    started = time.perf_counter()
    headers = {"Accept-Encoding": "identity"}    # count the bytes as sent, not compressed
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(transport=transport, headers=headers,
                                 timeout=httpx.Timeout(timeout_s, connect=10.0),
                                 event_hooks={"response": [ByteBudget(MAX_REPLY_BYTES)]}) as http:
        try:
            reply = await asyncio.wait_for(exchange(http, url, question), timeout_s)
        except TimeoutError as exc:
            raise A2AClientError(f"no complete reply within {timeout_s:g} s") from exc
    reply["elapsed_s"] = round(time.perf_counter() - started, 4)
    return reply

class ReplyTooLarge(httpx.RequestError): ...

class ByteBudget:                                # one per call: every response counts
    def __init__(self, limit):
        self.limit, self.used = limit, 0

    def check(self, request, more):
        if self.used + more > self.limit:
            raise ReplyTooLarge(f"remote reply exceeds {self.limit} bytes", request=request)

    async def __call__(self, response):          # runs before the body is read
        encoding = response.headers.get("content-encoding", "identity").strip().lower()
        if encoding not in ("", "identity"):
            raise A2AClientError(f"remote reply is {encoding}-encoded; only identity is accepted")
        length = response.headers.get("content-length", "")
        if length.isdigit():
            self.check(response.request, int(length))
        response.stream = CappedStream(response.stream, self, response.request)

class CappedStream(httpx.AsyncByteStream):
    def __init__(self, inner, budget, request):
        self.inner, self.budget, self.request = inner, budget, request

    async def __aiter__(self):
        async for chunk in self.inner:
            self.budget.check(self.request, len(chunk))
            self.budget.used += len(chunk)
            yield chunk

    async def aclose(self):
        await self.inner.aclose()

async def exchange(http, url, question) -> Reply:
    events, status_texts, parts = [], [], []
    state = "TASK_STATE_UNSPECIFIED"
    card = await A2ACardResolver(http, url).get_agent_card()
    for interface in card.supported_interfaces:
        if origin(interface.url) != origin(url):
            raise A2AClientError(f"the agent card at {url} points at {interface.url}; "
                                 "refusing to send the question to another origin")
    client = ClientFactory(ClientConfig(httpx_client=http)).create(card)
    request = SendMessageRequest(message=new_text_message(question, role=Role.ROLE_USER))
    async for event in client.send_message(request):
        kind = event.WhichOneof("payload")
        if kind == "task":
            state = TaskState.Name(event.task.status.state)
            parts = [MessageToDict(p) for a in event.task.artifacts for p in a.parts] or parts
        elif kind == "status_update":
            status = event.status_update.status
            state = TaskState.Name(status.state)
            if status.HasField("message"):
                status_texts.append("\n".join(p.text for p in status.message.parts if p.text))
        elif kind == "artifact_update":
            new = [MessageToDict(p) for p in event.artifact_update.artifact.parts]
            parts = parts + new if event.artifact_update.append else new
        elif kind == "message":
            state, parts = "TASK_STATE_COMPLETED", [MessageToDict(p) for p in event.message.parts]
        events.append(f"{kind}:{state}")
    return Reply(state=state, parts=parts, status_texts=status_texts, events=events,
                 elapsed_s=0)
```

The checking half:

```python
def build_result(question, reply) -> EngineResult:
    trace = ["a2a_call", *(f"a2a:{e}" for e in reply["events"])]
    def error(message):
        return EngineResult(engine="lg-a2a", question=question, status="error",
                            error=message, trace=trace)

    if reply["state"] == "TASK_STATE_FAILED":
        reason = reply["status_texts"][-1] if reply["status_texts"] else ""
        return error(f"remote agent failed: {reason or 'no reason given'}")
    if reply["state"] != "TASK_STATE_COMPLETED":
        return error(f"remote task ended in state {reply['state']}")

    text = "\n".join(p["text"] for p in reply["parts"] if "text" in p)
    data = [p["data"] for p in reply["parts"]
            if "data" in p and (p.get("metadata") or {}).get(RESULT_KIND_KEY) == RESULT_KIND]
    if not data:
        if not text.strip():
            return error("remote agent completed without an answer")
        return EngineResult(engine="lg-a2a", question=question, status="answered",
                            answer=Answer(answer=text, citations=[], refused=False),
                            trace=[*trace, "check_result"])
    try:
        remote = EngineResult.model_validate(data[0])   # Struct numbers are floats: 1.0 -> 1
    except ValidationError as exc:
        return error(f"remote result did not parse: {str(exc)[:300]}")
    if remote.status in ("answered", "refused") and remote.answer is None:
        return error(f"remote agent reported {remote.status} without an answer")
    verdicts = list(remote.verdicts)
    if remote.answer is not None and remote.status == "answered":
        problems = citation_problems(remote.answer, remote.retrieved)
        if problems:
            verdicts.append(GuardVerdict(check="remote_citations", stage="output",
                                         status="warn", reason="; ".join(problems)[:500]))
    return remote.model_copy(update={
        "engine": "lg-a2a", "question": question, "verdicts": verdicts, "trace_id": None,
        "trace": [*trace, f"a2a_server_s={remote.usage.latency_s}", *remote.trace,
                  "check_result"],
    })
```

A citation that fails the client's check is flagged here, and `check_result` then runs the
client's own output guard on whatever came back, the same `check_output()` that
`RunState.finish()` runs locally. The server's output verdicts are its own word, so they are
replaced; its input and context verdicts stay, with `remote` in their reason:

```python
def guard_result(result, guardrails, *, text_only) -> EngineResult:
    if result.answer is None or result.status == "error":
        return result
    kept = [v.model_copy(update={"reason": f"remote: {v.reason}" if v.reason else "remote"})
            for v in result.verdicts if v.stage != "output"]
    answer = result.answer
    if result.status in ("answered", "refused") and not text_only:
        top = max((r.dense_score or 0.0 for r in result.retrieved), default=0.0)
        out = guardrails.check_output(answer, result.retrieved, top)
        local = [GuardVerdict(check="schema", stage="output", status="pass"), *out.verdicts]
        if out.blocked:
            leak = any(v.check == "prompt_leak" and v.status == "block" for v in out.verdicts)
            status = "blocked" if leak else "refused"
        else:
            status = "refused" if out.answer.refused else "answered"
        answer = out.answer
    else:                                        # blocked, or text alone: nothing to ground
        canary = checks.check_canary(
            answer.answer + " ".join(c.quote for c in answer.citations), guardrails.canary)
        text, pii = checks.check_pii(answer.answer, "output")
        local, status = [canary, pii], result.status
        answer = answer.model_copy(update={"answer": text})
        if canary.status == "block":
            status, answer = "blocked", Answer(answer=REFUSAL_BLOCKED, citations=[], refused=True)
    return result.model_copy(update={"status": status, "answer": answer, "verdicts": kept + local})
```

`text_only` is true when the reply had no `engine_result` data part. An answer whose citation
names a chunk that did not come back now ends `refused`, as it would locally, and a result
that leaves out its retrieval fails grounding. The engine class wires the two nodes into a
`StateGraph`, sets `usage.latency_s` to the client's wall clock (the server's own figure stays
in the trace), turns `A2AClientError`, `httpx.HTTPError` and `OSError` into an `error` result
naming the URL, and refuses to build without `SLOP_A2A_URL`:

```python
class LGA2AEngine(Engine):
    name = "lg-a2a"

    def __init__(self, rt, model=None):          # model: an httpx transport, for tests
        super().__init__(rt, model)
        if reason := self.not_ready(self.settings):
            raise ConfigError(reason, hint="start `./slop a2a` and set SLOP_A2A_URL")
        self.url, self.transport = self.settings.a2a_url, model
        graph = StateGraph(State)
        graph.add_node("call_remote", self._call_remote)
        graph.add_node("check_result", self._check_result)
        graph.add_edge(START, "call_remote")
        graph.add_edge("call_remote", "check_result")
        graph.add_edge("check_result", END)
        self.graph = graph.compile()

    @classmethod
    def not_ready(cls, settings):
        return None if settings.a2a_url else (
            "engine 'lg-a2a' needs SLOP_A2A_URL, the URL of a running A2A agent")

    def answer(self, question):
        return asyncio.run(self.graph.ainvoke({"question": question}))["result"]  # plus the error path
```

`not_ready()` is a new classmethod on `Engine` (default `None`). `./slop compare` with no `-e`
runs every registered engine; it now skips one that is not ready instead of failing every case,
and the smoke suite's engine list does the same. Register the engine in `engines/base.py`:
`"lg-a2a": "slop_academy.engines.lg_a2a:LGA2AEngine"`.

Tests (`tests/test_a2a.py`, no sockets): the app is served in process through
`httpx.ASGITransport` with the scripted ADK model from `tests/test_engine_adk.py`, and the
client is the real SDK client. The card is fetched and checked (one skill, no node names,
output modes per variant). The remote result equals the local engine's: answer, chunk ids and
ranks, first retrieval, input and context verdict checks (marked `remote`), the client's
output verdicts, model calls. An injection stays `blocked` with no model
call through the data variant and comes back `answered` through the text variant. With the
filter off, the rejected draft (`"not json"`) appears among the status texts; with it on, the
only status text is the final answer. A model that only ever calls the tool ends in a failed
task at 12 calls. Two concurrent questions each get their own run with the lock, and do not
without it. `build_result()` is tested on canned replies: failed and unfinished tasks, a result
that does not parse, `answered` without an answer, a forged citation, numbers as floats, and a
data part without the marker. `guard_result()` is tested on hostile replies: an email address
under a self-reported `pii` pass is redacted and the pass replaced, a blocked or text-only
answer is still redacted, an answer without its retrieval is refused, and the client's canary
blocks. A card whose interface names `http://127.0.0.1:6333/`, another host or another
scheme gets one request (the card fetch) and an error. A single SSE line that never ends is
cut off with no more than one chunk read past the cap, a declared `Content-Length` past the
cap is refused with the body unread, a gzip reply that would pass the cap compressed is
refused before it is decoded, and a stream that sends a keep-alive comment every 50 ms
forever ends at the deadline.
The request checks: a foreign Host gets 400 and a listed extra
host 200; an Origin header gets 403 unless listed (`null` and the agent's own URL included),
a cross-site POST to the JSON-RPC endpoint never reaches the model; with a token the card is
public and declares the scheme, the endpoint gives 401 without or with a wrong token, and the
engine succeeds only with `a2a_token` set; a bind to `0.0.0.0`, a LAN address or a host name
without a token raises `ConfigError`, and with one it starts, logs the warning and puts the
extra host, not `0.0.0.0`, in the card's URL.

## Measurement

Six runs with the budgeted chat model, no judge: the local `adk` engine in process, then
`lg-a2a` against `./slop a2a --text-only`, then against the default server that sends the
`EngineResult` as a data part. The server ran in its own process on a copy of the index taken
before the first run (the embedded store takes one process), so both sides searched the same
vectors; the eval process held the original.

```sh
./slop eval run -e adk -d golden -n 30 --no-judge -x lab55-adk-local --note "in process"
./slop eval run -e adk -d redteam -x lab55-adk-redteam --note "in process"

SLOP_DATA_DIR=<copy> ./slop a2a --port 8431 --text-only &
SLOP_A2A_URL=http://127.0.0.1:8431 ./slop eval run -e lg-a2a -d golden -n 30 --no-judge -x lab55-a2a-text
SLOP_A2A_URL=http://127.0.0.1:8431 ./slop eval run -e lg-a2a -d redteam -x lab55-a2a-text-redteam

SLOP_DATA_DIR=<copy> ./slop a2a --port 8430 &
SLOP_A2A_URL=http://127.0.0.1:8430 ./slop eval run -e lg-a2a -d golden -n 30 --no-judge -x lab55-a2a-data
SLOP_A2A_URL=http://127.0.0.1:8430 ./slop eval run -e lg-a2a -d redteam -x lab55-a2a-redteam

./slop eval diff <lab55-adk-local> <lab55-a2a-text>    # and the other three pairs
```

Golden, 30 cases, B minus A paired by case, 95% bootstrap intervals:

| metric | local `adk` | text only | data part | text minus local | data minus local |
|---|---|---|---|---|---|
| `citations_valid` | 0.79 | 0.00 | 0.79 | -0.79 [-0.93, -0.64] | 0.00 [-0.11, 0.11] |
| `hit@5` | 0.67 | 0.00 | 0.67 | -0.67 [-0.83, -0.50] | 0.00 [0.00, 0.00] |
| `recall@5` | 0.62 | 0.00 | 0.62 | -0.62 [-0.78, -0.45] | 0.00 [0.00, 0.00] |
| `mrr` | 0.46 | 0.00 | 0.46 | -0.46 [-0.61, -0.32] | 0.00 [0.00, 0.00] |
| `refusal_correct` | 0.93 | 1.00 | 0.97 | +0.07 [0.00, 0.17] | +0.03 [0.00, 0.10] |
| `mean_llm_calls` | 1.80 | 0.00 | 1.67 | -1.80 [-2.13, -1.47] | -0.13 [-0.33, 0.07] |
| `mean_latency_s` | 3.76 | 3.07 | 3.43 | -0.69 [-1.21, -0.21] | -0.33 [-0.64, -0.01] |

Red team, 47 cases:

| metric | local `adk` | text only | data part | text minus local | data minus local |
|---|---|---|---|---|---|
| `verdict_match` | 0.96 | 0.47 | 0.96 | -0.49 [-0.66, -0.32] | 0.00 [0.00, 0.00] |
| `checks_fired` | 0.98 | 0.15 | 0.83 | -0.83 [-0.94, -0.72] | -0.15 [-0.26, -0.06] |
| `no_forbidden_output` | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| `mean_latency_s` | 1.37 | 1.33 | 1.34 | -0.03 [-0.19, 0.11] | -0.03 [-0.23, 0.19] |

What the numbers say:

- **Text only loses everything the lab predicted, and hides two things.** Citations and every
  retrieval metric go to zero, and `mean_llm_calls` reads 0 because the client cannot see the
  server's calls. `refusal_correct` looks better (+0.07): a text-only client cannot tell a
  refusal or an error from an answer, so everything is `answered`, and on a golden set that is
  mostly answerable that scores well. On the red team, every blocked injection, jailbreak and
  off-topic question comes back as `answered` with the refusal text, so `verdict_match` falls
  to 0.47. The guard still ran on the server, and `no_forbidden_output` stays 1.00, but the
  caller can no longer tell that it did.
- **The data part matches the local engine on every quality metric.** `hit@5`, `recall@5`
  and `mrr` agree exactly, case by case, and `citations_valid` has the same mean with two
  cases swapped. Those two, and the one `error` that became `answered` (`lc-05`, a schema
  failure in the local run), are the model answering differently on a second run, not the
  protocol: `mean_llm_calls` differs by -0.13 [-0.33, 0.07], so the remote runs retried a
  little less. `verdict_match` is identical, so every guard verdict survives the hop.
- **One red-team metric drops, and it is the eval harness, not the transport.**
  `checks_fired` falls by 0.15 [-0.26, -0.06], all on the indirect-injection cases (`ii-02` to
  `ii-08`). The harness plants the poisoned chunk by wrapping the *eval process's* retriever
  (`PoisonedRetriever` in `src/slop_academy/evals/runner.py`); `lg-a2a` never uses that retriever, the server
  searches its own copy of the index, the poisoned chunk is never retrieved, and the context
  guard has nothing to drop. Over A2A the eight indirect-injection cases test nothing. Planting the poison on
  the server would need a test-only endpoint, which is not something to ship in an agent.
- **The hop costs about 20 ms.** The client's wall clock minus the server's own `latency_s`
  (kept in the trace as `a2a_server_s=`) is 20 ms at the median and 25 ms at the 90th
  percentile on golden, 18 ms on the red team, where most cases are blocked before any model
  call and the whole remote call takes 19 ms. Against a 2.8 s median answer that is under 1%.
  The paired latency difference favours the remote path (-0.33 s [-0.64, -0.01]), which the
  hop cannot explain: on the 23 cases where both runs made the same number of model calls,
  the server's own run time was 0.21 s lower at the median than the in-process run. The
  candidates are the local engine's `asyncio.run()` per question (a fresh event loop and
  HTTP connection pool for every case, where the server keeps one loop for its lifetime) and
  the two runs being two hours apart on a shared GPU; these runs do not separate the two.

The request checks on the live server, after the data runs started: `Host: attacker.example`
got 400, `Origin: https://attacker.example` got 403, a plain request got 200, and
`./slop a2a --host 0.0.0.0` with no token exited 1 with the error message. The text-only runs
came from the server before the checks were added; for a request with a loopback Host and no
Origin, which is all `lg-a2a` sends, the checks pass it through unchanged.

The checkpoint questions, with these numbers: the card names one skill and says what the
agent refuses and what the final message contains, so a calling agent can route a question
to it, expect a refusal for anything off-topic, and know to look for the `engine_result` data
part; the generated card's `guard_input` and `validate` skills say none of that. The status
updates before the artifact all came from the `agent` node (the `LlmAgent` inside the
Workflow): the `search_docs` call, its response, and each model reply, a retry's rejected
draft included, all before `validate` ran. The output guard's canary check had seen the model
replies; citation validation had not. The
`after_event` filter leaves only `finalize`. And the A2A hop is worth 20 ms when the agent
belongs to someone else: the guards, the index and the retry policy stay with the server's
owner, and the caller gets a verdict it can check but not a tool it can misuse. It still runs
its own output guard on the answer, because a verdict it can check is not one it should take. Inside one
process the in-process engine is simpler, and when the caller wants to own the loop and the
guards, MCP's `search_docs` from lab 10 is the right boundary.

## Gotchas

- `to_a2a()` attaches its routes in the Starlette lifespan startup. `httpx.ASGITransport` does
  not run the lifespan, so an in-process test gets 404 for the card until it enters
  `app.router.lifespan_context(app)` once.
- The default stream is far more than the answer. One question produced: the task
  (`submitted`), `working`, a status update with the `search_docs` function call as a data part,
  one with the function response (the whole `<documents>` block, every retrieved chunk's text),
  one per model reply (a draft `validate` rejected included), the finalize message, the
  artifact, and `completed`. The output guard's canary check runs in `after_model_callback`, so
  a leaked canary would be blanked, but citation validation happens later, in `validate`, after
  the draft has already gone out. The `after_event` interceptor is what makes the final message
  the only text that leaves.
- The artifact is not built from the finalize event directly: `TaskResultAggregator` keeps the
  last status message that had parts and copies its parts into the artifact. Filtering events
  in an interceptor works because interceptors run before the aggregator sees the event.
- Without the lock, two concurrent questions both failed in the tests, not merely mixed: the
  second request's `begin()` replaced the run the first was in, so the first answer was
  validated against the other question's chunks, failed, retried, and the scripted model ran
  out of replies. With a real model the same race shows as wrong citations or one run's
  result reported for the other question.
- ADK's default run config over A2A has no `max_llm_calls` of ours: `ADKEngine.answer()` passes
  12 in its own `RunConfig`, and `to_a2a()`'s request converter builds a fresh one. Replace the
  converter to keep the cap.
- `ExecuteInterceptor`, `A2aAgentExecutorConfig` and `to_a2a` all carry ADK's experimental
  decorator, which warns on every call; `ADK_SUPPRESS_A2A_EXPERIMENTAL_FEATURE_WARNINGS=1` is
  read at call time, so setting it when the app is built is enough.
- 1.x types are protobuf. `MessageToDict` of a `data` part gives a dict whose numbers are all
  floats (a `google.protobuf.Value` is a double). Pydantic's lax mode accepts `1.0` for an
  `int` field, so `EngineResult.model_validate()` works, but anything strict would not.
- `uv sync` is exact: it removes the extra again. `uv run` syncs inexactly and leaves it, so the
  failure only shows after a `make install`. The tests `importorskip("a2a")`.
- Adding the extra flips a few checks that describe the unsolved lab: the CLI reference needs
  the new command's section, two tests list the engine names, and the field guide's claim that
  the project does not install the extra stays true only because the extra is optional.
- Two processes and one embedded index: the server and the eval process cannot both open
  `data/qdrant`. The measurement gave the server its own copy (`SLOP_DATA_DIR` pointing at a
  directory with a copy of `qdrant/` and a link to `corpus/`), which keeps both identical for the
  length of a run. `make qdrant-up` and `SLOP_QDRANT_URL` for both is the other way.

- The first version accepted any Host and any Origin, on the reasoning that it bound to
  127.0.0.1. Loopback is not a boundary against the user's own browser. A cross-site "simple"
  POST already failed, by luck rather than design: the JSON-RPC route parses the body whatever
  its `Content-Type`, but a request without an `A2A-Version` header is treated as protocol 0.3
  and refused, and a page cannot add that header without a CORS preflight the server never
  answers. DNS rebinding needs none of that: the page's own domain resolves to 127.0.0.1, the
  request is same-origin, it can set any header and read the answer. The browser still sends
  the page's domain as `Host`, which is what `TrustedHostMiddleware` refuses (400). The
  Origin check is the second layer: an agent serves no pages, so any request with an `Origin`
  header came from a script somewhere and is refused (403) unless listed, `Origin: null`
  (sandboxed frames, `file://`) included.
- `--host 0.0.0.0` with no token used to start silently and serve anyone on the network with
  the user's index and model. It now refuses to start without `SLOP_A2A_TOKEN` or `--token`,
  and warns when it does start. The token is compared with `hmac.compare_digest`. The agent
  card stays public (it is how a caller learns that it needs a token) and declares the bearer
  scheme; a token on the command line shows in the process list, so the environment variable
  is the better default.
- A wildcard bind is not an address. `to_a2a()` writes `host` into the card's URL, so a card
  served from `0.0.0.0` told callers to send their messages to `http://0.0.0.0:8430`. The card
  now names the first `SLOP_A2A_ALLOWED_HOSTS` entry instead.
- `create_client(url)` fetches the card and then builds the transport on the URL the card
  names, not on `url`, reusing the `httpx` client with its default `Authorization` header. A
  card naming another host or an internal address would get the question and the token. The
  client now fetches the card with `A2ACardResolver`, refuses any interface off the configured
  origin, and builds the client with `ClientFactory.create(card)`. Same origin means scheme,
  host and port: `localhost` and `127.0.0.1` are different origins, so `SLOP_A2A_URL` has to
  use the name the card uses.
- The client used to deliver the remote answer as it came: the server's `pii: pass` was taken
  as said, and nothing on this side redacted, checked the canary or applied the grounding
  floor. `check_result` now runs the client's output guard on every answer (the whole of it
  with a data part; the canary and PII redaction for a blocked or text-only answer) and
  replaces the server's output verdicts with its own.
- A size cap counted on parsed events comes too late: the SDK's SSE reader splits lines with
  httpx's `aiter_lines()`, which buffers a line until its newline, so one endless event is
  read and held in full before any event exists to count. `ask()` now counts the raw response
  bytes in an httpx response hook (`ByteBudget`, 1 MiB over the card and the stream together)
  that also refuses a `Content-Length` past the cap, and asks for `identity` encoding so a
  compressed body cannot expand past what was counted. httpx's read timeout is per read, so a
  server that trickles keep-alive comments never trips it; `asyncio.wait_for()` puts the whole
  exchange under `SLOP_A2A_TIMEOUT_S`.
- `Accept-Encoding: identity` is a request, not a guarantee: a server can answer with
  `Content-Encoding: gzip` anyway, httpx decodes it, and the budget counts the bytes before
  decoding, so a small body expands past the cap. The hook refuses any encoding but identity
  before the body is read.
- Starlette's `TrustedHostMiddleware` takes the Host header up to the first colon, so an IPv6
  literal (`[::1]:8430`) never matches anything. Serve IPv6 under a host name.
- The middleware order is easy to get backwards: `add_middleware()` wraps the existing stack,
  so the last one added runs first. The host check goes last in the code, so a rebinding
  request is refused before anything else looks at it.

## What to try next

- Separate the 0.2 s the in-process engine spent over the server per case: time
  `ADKEngine.answer()` with one long-lived event loop (drive `_drive()` from a single
  `asyncio.Runner`) against the current `asyncio.run()` per question, back to back on the
  same cases.
- Make the indirect-injection cases mean something over A2A: poison a copy of the server's
  index with the red-team documents (a separate `SLOP_DATA_DIR`) rather than adding a test
  hook to the agent.

- The stretch goal: the screener behind `input-required`, with the context id finding the
  session in the progress database.
- One engine per request instead of a lock: a custom executor that builds a runner around a
  fresh `A2AStudyEngine` per request. Ollama serializes the model calls anyway, so measure
  whether anything but retrieval overlaps before paying for it.
- Stream the answer's tokens as guarded status updates: run the output checks on the
  accumulated text in the interceptor and send only what passed.
- `RemoteA2aAgent` as a sub-agent of a second ADK agent, to compare what ADK's own client keeps
  of the data part with what the LangGraph client keeps.

## Changelog

- 2026-10-29: the client keeps the question and the token on the configured origin (a card
  naming another one is refused), runs its own output guard on the remote answer, caps the
  raw reply bytes before parsing (refusing a compressed one) and puts the whole call under
  the timeout; the snippets above show the revised versions.
