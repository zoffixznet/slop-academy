"""Drive a screener session with a responder instead of a person.

A responder is anything with `respond(prompt, turns) -> str`: it gets the pending prompt (a
fresh question or the grader's follow-up, with the previous grade attached once there is one)
and the turns so far, and returns the candidate's reply. `ScriptedResponder` replays fixed
replies in order, the way `slop screener --answers-file` does. A model playing a candidate
is a responder too.

`run_driven()` feeds a responder's replies into a session until it completes and keeps every
turn, so a test or a regression check can read what was asked, what was answered and the
grade each answer got (`DrivenSession.grades`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..runtime import Runtime
from .progress import SessionOptions
from .session import GradeFeedback, PendingPrompt, ScreenerError, ScreenerSession, SessionSummary


@dataclass(frozen=True)
class Turn:
    """One prompt shown to the responder and the reply it gave."""

    prompt: PendingPrompt
    reply: str


class Responder(Protocol):
    """Answers screener prompts in place of a person."""

    def respond(self, prompt: PendingPrompt, turns: Sequence[Turn]) -> str: ...


class ScriptedResponder:
    """Replays `replies` in order, one per prompt, follow-ups included. When they run out it
    answers `default` if one is given, and otherwise raises ScreenerError."""

    def __init__(self, replies: Iterable[str], default: str | None = None) -> None:
        self._replies = iter(list(replies))
        self.default = default

    def respond(self, prompt: PendingPrompt, turns: Sequence[Turn]) -> str:
        try:
            return next(self._replies)
        except StopIteration:
            if self.default is not None:
                return self.default
            raise ScreenerError("ran out of scripted answers before the session finished") from None


@dataclass(frozen=True)
class DrivenSession:
    session_id: str
    summary: SessionSummary
    turns: list[Turn] = field(default_factory=list)

    @property
    def grades(self) -> list[GradeFeedback]:
        """The graded questions, oldest first (a follow-up reply is folded into its
        question's grade, not graded on its own)."""
        return self.summary.questions


def run_driven(
    rt: Runtime,
    responder: Responder,
    questions: int,
    session_id: str | None = None,
    model: Any = None,
    options: SessionOptions | None = None,
) -> DrivenSession:
    """Run one session to the end with `responder` answering every prompt. `model` is the
    screener's own chat model (the question writer and grader), not the responder's.
    Resuming with `session_id` continues a saved session; turns before the resume are not
    in the result."""
    turns: list[Turn] = []
    with ScreenerSession(rt, model=model) as session:
        if session_id:
            session.resume(session_id)
            sid = session_id
        else:
            sid = session.start(questions, options)
        pending = session.pending(sid)
        while isinstance(pending, PendingPrompt):
            reply = responder.respond(pending, tuple(turns))
            turns.append(Turn(prompt=pending, reply=reply))
            pending = session.answer(sid, reply)
    return DrivenSession(session_id=sid, summary=pending, turns=turns)
