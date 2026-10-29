"""`lg-a2a` engine: a LangGraph graph that asks a remote A2A agent (`slop a2a`) each question.

The graph has two nodes. `call_remote` sends the question with the a2a SDK's client, reads
the stream until the task ends and times the whole call. `check_result` turns what came back
into an `EngineResult` without taking the server's word for it: the task must have
completed, the result data part (when there is one) must parse, an answered result must
carry an answer, and every citation is checked again against the chunks that came with it.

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

import httpx
from google.protobuf.json_format import MessageToDict
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from ..citations import citation_problems
from ..errors import ConfigError
from ..schemas import Answer, EngineResult, GuardVerdict
from .base import Engine

try:
    from a2a.client import ClientConfig, create_client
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

    `token` goes out as `Authorization: Bearer` on every request, the card fetch included."""
    events: list[str] = []
    state = "TASK_STATE_UNSPECIFIED"
    status_texts: list[str] = []
    parts: list[dict] = []
    started = time.perf_counter()
    timeout = httpx.Timeout(timeout_s, connect=10.0)
    headers = {"Authorization": f"Bearer {token}"} if token else None
    async with httpx.AsyncClient(transport=transport, timeout=timeout, headers=headers) as http:
        client = await create_client(url, ClientConfig(httpx_client=http))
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
    return Reply(
        state=state,
        parts=parts,
        status_texts=status_texts,
        events=events,
        elapsed_s=round(time.perf_counter() - started, 4),
    )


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
    data = [
        p["data"]
        for p in reply["parts"]
        if "data" in p and (p.get("metadata") or {}).get(RESULT_KIND_KEY) == RESULT_KIND
    ]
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
