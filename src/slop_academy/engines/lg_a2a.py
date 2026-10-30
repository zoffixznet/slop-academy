"""`lg-a2a` engine: a LangGraph graph that asks a remote A2A agent (`slop a2a`) each question.

The graph has two nodes. `call_remote` sends the question with the a2a SDK's client, reads
the stream until the task ends and times the whole call. `check_result` turns what came back
into an `EngineResult` without taking the server's word for it: the task must have
completed, the result data part (when there is one) must parse, an answered result must
carry an answer, and every citation is checked again against the chunks that came with it.
The client's own output guard then runs on the answer (PII redaction and the canary always,
citations and grounding too when the server sent its result data), and its verdicts
replace the server's output-stage ones.

The question and the token go only to the origin of SLOP_A2A_URL: an agent card that names
an interface anywhere else is refused before anything is sent there.

Nothing about the server's framework crosses the boundary: this engine sees A2A tasks,
status updates and artifacts only. When the server sends the answer text alone (`slop a2a
--text-only`), that text is all there is: no citations, no retrieved chunks, no guard
verdicts, and no way to tell a refusal or a blocked input from an answer.

The server's own `latency_s` covers its run; this engine's covers the whole call, hop
included. The server's figure is kept in the trace as `a2a_server_s=<seconds>`.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, TypedDict
from urllib.parse import urlsplit

import httpx
from google.protobuf.json_format import MessageToDict
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from ..citations import citation_problems
from ..errors import ConfigError
from ..guardrails import checks
from ..guardrails.policy import REFUSAL_BLOCKED, Guardrails
from ..schemas import Answer, EngineResult, GuardVerdict
from .base import Engine

try:
    from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
    from a2a.client.errors import A2AClientError
    from a2a.helpers import new_text_message
    from a2a.types import Role, SendMessageRequest, TaskState
except ModuleNotFoundError as exc:  # the a2a extra is optional
    raise ConfigError("engine 'lg-a2a' needs the a2a extra", hint="uv sync --extra a2a") from exc

CALL_REMOTE = "call_remote"
CHECK_RESULT = "check_result"

# Must match RESULT_KIND_KEY / RESULT_KIND in a2a_server.py; repeated so the client does not
# import the server (and ADK) to read a reply.
RESULT_KIND_KEY = "slop_kind"
RESULT_KIND = "engine_result"

# The most one call may read, counted in raw response bytes (the card included) before
# anything parses them. A real answer with its retrieved chunks is a few tens of KiB.
MAX_REPLY_BYTES = 1 << 20


class Reply(TypedDict):
    """What `call_remote` read off the stream, in protocol terms."""

    state: str  # the task's last state name, e.g. "TASK_STATE_COMPLETED"
    parts: list[dict]  # the final artifact's parts (or the reply message's), as dicts
    status_texts: list[str]  # text of every status message, in order (a failure's reason last)
    events: list[str]  # one line per stream event, for the trace and for debugging
    elapsed_s: float


class State(TypedDict, total=False):
    question: str
    reply: Reply
    result: EngineResult


async def ask(
    url: str,
    question: str,
    *,
    timeout_s: float,
    transport: Any = None,
    token: str | None = None,
) -> Reply:
    """Send one question to the A2A agent at `url` and read the stream to the end.

    `token` goes out as `Authorization: Bearer` on every request, the card fetch included.
    Every interface the fetched card names must be on `url`'s origin (scheme, host and port);
    otherwise the call stops before the question is sent. The call stops too once the
    responses pass MAX_REPLY_BYTES (counted on the raw bytes, so before any event or line is
    parsed) or the whole exchange passes `timeout_s`."""
    started = time.perf_counter()
    timeout = httpx.Timeout(timeout_s, connect=10.0)
    # identity: a compressed body would be counted before it expands (ByteBudget refuses one)
    headers = {"Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    budget = ByteBudget(MAX_REPLY_BYTES)
    async with httpx.AsyncClient(
        transport=transport, timeout=timeout, headers=headers, event_hooks={"response": [budget]}
    ) as http:
        try:
            reply = await asyncio.wait_for(exchange(http, url, question), timeout_s)
        except TimeoutError as exc:
            raise A2AClientError(f"no complete reply within {timeout_s:g} s") from exc
    reply["elapsed_s"] = round(time.perf_counter() - started, 4)
    return reply


class ReplyTooLarge(httpx.RequestError):
    """The responses to one call passed MAX_REPLY_BYTES."""


class ByteBudget:
    """An httpx response hook that counts every response body's raw bytes as they arrive and
    stops past `limit`, the bodies of all the responses on one client together. A declared
    Content-Length past the limit stops the response before its body is read, and so does any
    Content-Encoding but identity: a compressed body would expand past what was counted."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0

    def check(self, request: httpx.Request, more: int) -> None:
        if self.used + more > self.limit:
            raise ReplyTooLarge(f"remote reply exceeds {self.limit} bytes", request=request)

    async def __call__(self, response: httpx.Response) -> None:
        encoding = response.headers.get("content-encoding", "identity").strip().lower()
        if encoding not in ("", "identity"):
            raise A2AClientError(f"remote reply is {encoding}-encoded; only identity is accepted")
        length = response.headers.get("content-length", "")
        if length.isdigit():
            self.check(response.request, int(length))
        response.stream = CappedStream(response.stream, self, response.request)


class CappedStream(httpx.AsyncByteStream):
    """A response body that charges each chunk to a ByteBudget before passing it on."""

    def __init__(self, inner: Any, budget: ByteBudget, request: httpx.Request) -> None:
        self.inner, self.budget, self.request = inner, budget, request

    async def __aiter__(self):
        async for chunk in self.inner:
            self.budget.check(self.request, len(chunk))
            self.budget.used += len(chunk)
            yield chunk

    async def aclose(self) -> None:
        await self.inner.aclose()


async def exchange(http: httpx.AsyncClient, url: str, question: str) -> Reply:
    """Fetch the card, check it, send the question and read the stream to the end."""
    events: list[str] = []
    state = "TASK_STATE_UNSPECIFIED"
    status_texts: list[str] = []
    parts: list[dict] = []
    card = await A2ACardResolver(http, url).get_agent_card()
    for interface in card.supported_interfaces:
        if origin(interface.url) != origin(url):
            raise A2AClientError(
                f"the agent card at {url} points at {interface.url}; refusing to send the "
                "question to another origin"
            )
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
            artifact = event.artifact_update.artifact
            new = [MessageToDict(p) for p in artifact.parts]
            parts = parts + new if event.artifact_update.append else new
        elif kind == "message":  # an agent may answer with a message instead of a task
            state = "TASK_STATE_COMPLETED"
            parts = [MessageToDict(p) for p in event.message.parts]
        events.append(f"{kind}:{state}")
    return Reply(state=state, parts=parts, status_texts=status_texts, events=events, elapsed_s=0)


def origin(url: str) -> tuple[str, str, int | None]:
    """Scheme, host and port of `url`, with the scheme's default port filled in."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    port = parts.port or {"http": 80, "https": 443}.get(scheme)
    return scheme, (parts.hostname or "").lower(), port


def result_data(reply: Reply) -> list[dict]:
    """The reply's result data parts (an `EngineResult` each); none when it sent text alone."""
    return [
        p["data"]
        for p in reply["parts"]
        if "data" in p and (p.get("metadata") or {}).get(RESULT_KIND_KEY) == RESULT_KIND
    ]


def build_result(question: str, reply: Reply) -> EngineResult:
    """Turn a reply into an EngineResult, checking it rather than trusting it."""
    trace = ["a2a_call", *(f"a2a:{e}" for e in reply["events"])]

    def error(message: str) -> EngineResult:
        return EngineResult(
            engine=LGA2AEngine.name, question=question, status="error", error=message, trace=trace
        )

    if reply["state"] == "TASK_STATE_FAILED":
        reason = reply["status_texts"][-1] if reply["status_texts"] else ""
        return error(f"remote agent failed: {reason or 'no reason given'}")
    if reply["state"] != "TASK_STATE_COMPLETED":
        return error(f"remote task ended in state {reply['state']}")

    text = "\n".join(p["text"] for p in reply["parts"] if "text" in p)
    data = result_data(reply)
    if not data:
        if not text.strip():
            return error("remote agent completed without an answer")
        # Text alone: an answer, as far as anyone on this side can tell.
        return EngineResult(
            engine=LGA2AEngine.name,
            question=question,
            status="answered",
            answer=Answer(answer=text, citations=[], refused=False),
            trace=[*trace, CHECK_RESULT],
        )

    try:
        # protobuf Struct numbers are doubles (rank 1 arrives as 1.0); pydantic's lax mode
        # takes a whole float for an int field.
        remote = EngineResult.model_validate(data[0])
    except ValidationError as exc:
        return error(f"remote result did not parse: {str(exc)[:300]}")
    if remote.status in ("answered", "refused") and remote.answer is None:
        return error(f"remote agent reported {remote.status} without an answer")

    verdicts = list(remote.verdicts)
    if remote.answer is not None and remote.status == "answered":
        problems = citation_problems(remote.answer, remote.retrieved)
        if problems:
            verdicts.append(
                GuardVerdict(
                    check="remote_citations",
                    stage="output",
                    status="warn",
                    reason="; ".join(problems)[:500],
                )
            )
    return remote.model_copy(
        update={
            "engine": LGA2AEngine.name,
            "question": question,
            "verdicts": verdicts,
            "trace": [
                *trace,
                f"a2a_server_s={remote.usage.latency_s}",
                *remote.trace,
                CHECK_RESULT,
            ],
            "trace_id": None,
        }
    )


def guard_result(result: EngineResult, guardrails: Guardrails, *, text_only: bool) -> EngineResult:
    """Run this side's output guard on a remote answer, as `RunState.finish` does locally.

    An answered or refused result that came with its data part goes through the whole output
    guard (canary, citations and grounding against the chunks it sent, PII), so a result that
    leaves out its retrieval is refused here. A blocked result, or an answer that came as text
    alone, has nothing to ground against: it gets the canary check and PII redaction. The
    server's own output-stage verdicts are dropped for this side's; its input and context
    verdicts stay, marked as the remote agent's."""
    if result.answer is None or result.status == "error":
        return result
    kept = [
        v.model_copy(update={"reason": f"remote: {v.reason}" if v.reason else "remote"})
        for v in result.verdicts
        if v.stage != "output"
    ]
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
    else:
        canary = checks.check_canary(
            answer.answer + " ".join(c.quote for c in answer.citations), guardrails.canary
        )
        text, pii = checks.check_pii(answer.answer, "output")
        local = [canary, pii]
        status = result.status
        answer = answer.model_copy(update={"answer": text})
        if canary.status == "block":
            status = "blocked"
            answer = Answer(answer=REFUSAL_BLOCKED, citations=[], refused=True)
    return result.model_copy(update={"status": status, "answer": answer, "verdicts": kept + local})


class LGA2AEngine(Engine):
    name = "lg-a2a"
    description = "LangGraph client of a remote A2A agent (the adk engine behind `slop a2a`)"

    def __init__(self, rt, model: Any = None) -> None:
        """`model` is an httpx transport to reach the server through (tests pass an
        `httpx.ASGITransport` around the app); by default the network."""
        super().__init__(rt, model)
        reason = self.not_ready(self.settings)
        if reason:
            raise ConfigError(reason, hint="start `slop a2a` and set SLOP_A2A_URL")
        self.url: str = self.settings.a2a_url  # type: ignore[assignment]
        self.transport = model
        graph = StateGraph(State)
        graph.add_node(CALL_REMOTE, self._call_remote)
        graph.add_node(CHECK_RESULT, self._check_result)
        graph.add_edge(START, CALL_REMOTE)
        graph.add_edge(CALL_REMOTE, CHECK_RESULT)
        graph.add_edge(CHECK_RESULT, END)
        self.graph = graph.compile()

    @classmethod
    def not_ready(cls, settings) -> str | None:
        if not settings.a2a_url:
            return "engine 'lg-a2a' needs SLOP_A2A_URL, the URL of a running A2A agent"
        return None

    async def _call_remote(self, state: State) -> dict:
        reply = await ask(
            self.url,
            state["question"],
            timeout_s=self.settings.a2a_timeout_s,
            transport=self.transport,
            token=self.settings.a2a_token,
        )
        return {"reply": reply}

    def _check_result(self, state: State) -> dict:
        reply = state["reply"]
        result = build_result(state["question"], reply)
        result = guard_result(result, self.rt.guardrails, text_only=not result_data(reply))
        result.usage.latency_s = reply["elapsed_s"]
        return {"result": result}

    def answer(self, question: str) -> EngineResult:
        started = time.perf_counter()
        try:
            out = asyncio.run(self.graph.ainvoke({"question": question}))
        except (A2AClientError, httpx.HTTPError, OSError) as exc:
            result = EngineResult(
                engine=self.name,
                question=question,
                status="error",
                error=f"cannot reach the A2A agent at {self.url}: {exc}",
                trace=["a2a_call"],
            )
            result.usage.latency_s = round(time.perf_counter() - started, 4)
            return result
        return out["result"]
