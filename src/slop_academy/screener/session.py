"""The session API the CLI drives: start, resume, list, feed an answer, read the result.

`ScreenerSession` owns one compiled graph (and its checkpointer connection) for as long as a
CLI invocation needs it. `run_interactive` and `run_scripted` are the two loops built on top of
it: one reads from a human through `input_fn`/`output_fn`, the other replays a list of answers
for `--answers-file` and for tests.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Literal

from ..errors import SessionNotFound, SlopError
from ..runtime import Runtime
from . import progress
from .graph import build_graph, session_config
from .progress import ProgressStore, SessionInfo, TopicStats


class ScreenerError(SlopError):
    """A screener session was asked to do something its current state does not allow."""

    exit_code = 8


@dataclass(frozen=True)
class GradeFeedback:
    topic: str
    style: str
    prompt: str
    score: int
    covered: list[str]
    missed: list[str]
    feedback: str
    model_answer: str
    citations: list[dict] = field(default_factory=list)
    follow_up: str | None = None


@dataclass(frozen=True)
class PendingPrompt:
    """The next thing to show the candidate: a fresh question, or a grader's follow-up."""

    kind: Literal["question", "follow_up"]
    topic: str
    style: str
    prompt: str
    question_index: int
    questions_target: int
    previous: GradeFeedback | None = None


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    questions: list[GradeFeedback]
    mean_score: float | None


def _grade_feedback(entry: dict) -> GradeFeedback:
    return GradeFeedback(
        topic=entry["topic"],
        style=entry["style"],
        prompt=entry["prompt"],
        score=entry["score"],
        covered=entry["covered"],
        missed=entry["missed"],
        feedback=entry["feedback"],
        model_answer=entry["model_answer"],
        citations=entry.get("citations") or [],
        follow_up=entry.get("follow_up"),
    )


class ScreenerSession:
    """One screener graph bound to a runtime; owns the checkpointer connection."""

    def __init__(self, rt: Runtime, model: Any = None) -> None:
        self.rt = rt
        self.graph, self._conn = build_graph(rt, model=model)
        self.progress = ProgressStore(rt.settings.progress_db)

    def close(self) -> None:
        self.progress.close()
        self._conn.close()

    def __enter__(self) -> ScreenerSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- session lifecycle ------------------------------------------------------------------

    def start(self, questions: int) -> str:
        """Register a new session and return its id. Does not advance the graph."""
        session_id = uuid.uuid4().hex
        self.progress.start_session(session_id, questions)
        return session_id

    def resume(self, session_id: str) -> SessionInfo:
        """Look up an existing session, or raise SessionNotFound."""
        info = self.progress.get_session(session_id)
        if info is None:
            raise SessionNotFound(f"no screener session {session_id!r}")
        return info

    def list_sessions(self) -> list[SessionInfo]:
        return self.progress.list_sessions()

    # -- driving the graph --------------------------------------------------------------------

    def pending(self, session_id: str) -> PendingPrompt | SessionSummary:
        """What to show right now: advances a brand-new session to its first interrupt, and
        otherwise just reports the current state without running anything (so peeking at an
        already-paused session never repeats work or costs an LLM call)."""
        config = session_config(session_id)
        state = self.graph.get_state(config)
        if not state.values:
            info = self.resume(session_id)
            result = self.graph.invoke(
                {
                    "session_id": session_id,
                    "questions_target": info.questions_target,
                    "questions_asked": 0,
                    "history": [],
                },
                config,
            )
            return self._from_result(result)
        if state.interrupts:
            return self._prompt_from_payload(state.interrupts[0].value)
        if state.next:
            # The last run stopped inside a node (Ctrl-C or an error during a model call),
            # not at an interrupt: continue from the last checkpoint, re-running that node.
            return self._from_result(self.graph.invoke(None, config))
        return self._from_values(state.values)

    def answer(self, session_id: str, text: str) -> PendingPrompt | SessionSummary:
        """Feed the candidate's answer for whatever is currently pending and advance."""
        from langgraph.types import Command

        config = session_config(session_id)
        state = self.graph.get_state(config)
        if not state.interrupts:
            raise ScreenerError(f"session {session_id!r} has no pending question to answer")
        result = self.graph.invoke(Command(resume=text), config)
        return self._from_result(result)

    def _from_result(self, result: dict) -> PendingPrompt | SessionSummary:
        interrupts = result.get("__interrupt__")
        if interrupts:
            return self._prompt_from_payload(interrupts[0].value)
        return self._from_values(result)

    @staticmethod
    def _from_values(values: dict) -> SessionSummary:
        summary = values["summary"]
        return SessionSummary(
            session_id=summary["session_id"],
            questions=[_grade_feedback(e) for e in summary["questions"]],
            mean_score=summary["mean_score"],
        )

    @staticmethod
    def _prompt_from_payload(payload: dict) -> PendingPrompt:
        previous = payload.get("previous")
        return PendingPrompt(
            kind=payload["kind"],
            topic=payload["topic"],
            style=payload["style"],
            prompt=payload["prompt"],
            question_index=payload["question_index"],
            questions_target=payload["questions_target"],
            previous=_grade_feedback(previous) if previous else None,
        )


# -- CLI-facing convenience functions ---------------------------------------------------------
# These avoid building a full ScreenerSession (which loads a chat model) for read-only queries.


class _NoModel:
    """Stands in for the chat model when a graph is only built to read its checkpoint."""


@dataclass(frozen=True)
class SessionView:
    """Everything a screen needs to show a session, read from its checkpoint."""

    info: SessionInfo
    history: list[GradeFeedback]
    pending: PendingPrompt | None
    summary: SessionSummary | None

    @property
    def started(self) -> bool:
        return bool(self.history or self.pending or self.summary)


def session_view(settings: Any, session_id: str) -> SessionView:
    """Read a session from its checkpoint alone: no model, no vector store, no graph step."""
    from ..guardrails.policy import Guardrails

    store = ProgressStore(settings.progress_db)
    try:
        info = store.get_session(session_id)
    finally:
        store.close()
    if info is None:
        raise SessionNotFound(f"no screener session {session_id!r}")
    stub = SimpleNamespace(
        settings=settings, guardrails=Guardrails.from_settings(settings), retriever=None
    )
    graph, conn = build_graph(stub, model=_NoModel())  # type: ignore[arg-type]
    try:
        state = graph.get_state(session_config(session_id))
    finally:
        conn.close()
    values = state.values or {}
    history = [_grade_feedback(e) for e in values.get("history", [])]
    pending = summary = None
    if state.next and state.interrupts:
        pending = ScreenerSession._prompt_from_payload(state.interrupts[0].value)
    elif values.get("summary"):
        summary = ScreenerSession._from_values(values)
    return SessionView(info=info, history=history, pending=pending, summary=summary)


def peek(settings: Any, session_id: str) -> PendingPrompt | SessionSummary | None:
    """What a session is waiting for; None when it has not produced a question yet."""
    view = session_view(settings, session_id)
    return view.pending or view.summary


def list_sessions(rt: Runtime) -> list[SessionInfo]:
    store = ProgressStore(rt.settings.progress_db)
    try:
        return store.list_sessions()
    finally:
        store.close()


def topic_progress(rt: Runtime) -> dict[str, TopicStats]:
    """Per-topic attempts, mean score and last score, for `slop progress`."""
    return progress.topic_stats(rt.settings.progress_db)


# -- interactive and scripted drivers ----------------------------------------------------------


@dataclass(frozen=True)
class InteractiveOutcome:
    session_id: str
    summary: SessionSummary | None
    paused: bool


def run_interactive(
    rt: Runtime,
    session_id: str | None,
    questions: int,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
    model: Any = None,
) -> InteractiveOutcome:
    """Drive one session from the terminal.

    A KeyboardInterrupt while waiting for the candidate's answer, or during a graph step, is
    caught here. The checkpoint on disk is either the pending prompt or the last completed
    step, and `pending()` picks up from either, so nothing more needs saving. This returns
    with `paused=True` instead of raising, so the caller can print a resume hint.
    """
    with ScreenerSession(rt, model=model) as session:
        if session_id:
            session.resume(session_id)
            sid = session_id
        else:
            sid = session.start(questions)
        try:
            pending = session.pending(sid)
            while isinstance(pending, PendingPrompt):
                output_fn(_render_prompt(pending))
                text = input_fn("your answer> ")
                pending = session.answer(sid, text)
        except KeyboardInterrupt:
            return InteractiveOutcome(session_id=sid, summary=None, paused=True)
        output_fn(_render_summary(pending))
        return InteractiveOutcome(session_id=sid, summary=pending, paused=False)


def run_scripted(
    rt: Runtime,
    answers: list[str],
    questions: int,
    session_id: str | None = None,
    model: Any = None,
) -> SessionSummary:
    """Drive a whole session without a human: feed `answers` in order to whatever is pending
    (a question, then a follow-up if the grader asks one). Used by `--answers-file` and tests.
    """
    with ScreenerSession(rt, model=model) as session:
        if session_id:
            session.resume(session_id)
            sid = session_id
        else:
            sid = session.start(questions)
        pending = session.pending(sid)
        remaining = iter(answers)
        while isinstance(pending, PendingPrompt):
            try:
                text = next(remaining)
            except StopIteration as exc:
                raise ScreenerError(
                    "ran out of scripted answers before the session finished"
                ) from exc
            pending = session.answer(sid, text)
        return pending


def _render_prompt(p: PendingPrompt) -> str:
    lines = []
    if p.previous is not None:
        lines.append(f"score: {p.previous.score}/5 - {p.previous.feedback}")
        lines.append("")
    label = (
        "follow-up"
        if p.kind == "follow_up"
        else f"question {p.question_index}/{p.questions_target}"
    )
    lines.append(f"[{p.topic} / {p.style}] {label}")
    lines.append(p.prompt)
    return "\n".join(lines)


def _render_summary(s: SessionSummary) -> str:
    lines = [f"session complete: {len(s.questions)} question(s)"]
    if s.mean_score is not None:
        lines.append(f"mean score: {s.mean_score:.1f}/5")
    for q in s.questions:
        lines.append(f"- [{q.topic}/{q.style}] {q.score}/5: {q.prompt}")
    return "\n".join(lines)
