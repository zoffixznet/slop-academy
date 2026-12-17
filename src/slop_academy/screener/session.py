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
from pathlib import Path
from typing import Any, Literal

from langgraph.types import Command, GraphOutput

from .. import tracing
from ..errors import SessionNotFound, SlopError
from ..runtime import Runtime
from ..schemas import Grade, Question, RetrievedChunk
from ..text import chunk_ids_in, first_sentences, scrub_chunk_ids, split_notes, tidy_fences
from . import progress
from .bank import QuestionBankError, load_bank
from .graph import build_graph, screener_context, session_config
from .progress import ProgressStore, SessionInfo, SessionOptions, TopicStats
from .styles import LEVELS, STYLE_NAMES
from .topics import (
    FIRST_SESSION_DIFFICULTY,
    FIRST_SESSION_STYLES,
    FOUNDATIONAL_TOPICS,
    TOPIC_NAMES,
    get_topic,
)


class ScreenerError(SlopError):
    """A screener session was asked for something it cannot do: an answer when no question
    is pending, or an unknown topic, style or difficulty."""

    exit_code = 8


@dataclass(frozen=True)
class GradeSource:
    """A chunk the grade relies on: what a citation chip opens."""

    n: int
    chunk_id: str
    quote: str = ""
    source: str = ""
    path: str = ""
    heading: str = ""
    url: str | None = None
    text: str = ""


@dataclass(frozen=True)
class GradePoint:
    """A rubric point, the number of the source that grounds it (None if unknown), and for a
    covered point the words of the candidate's answer that cover it."""

    text: str
    source: int | None = None
    evidence: str = ""


@dataclass(frozen=True)
class GradeFeedback:
    topic: str
    style: str
    prompt: str
    score: int
    summary: str
    covered: list[GradePoint]
    missed: list[GradePoint]
    notes: str  # the grader's longer reasoning
    model_answer: str
    sources: list[GradeSource] = field(default_factory=list)
    answer_sources: list[int] = field(default_factory=list)  # sources behind the model answer
    follow_up: str | None = None
    follow_up_answer: str | None = None
    difficulty: str | None = None  # None for questions asked before difficulty levels existed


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
    difficulty: str | None = None


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    questions: list[GradeFeedback]
    mean_score: float | None


def _grade_feedback(entry: dict) -> GradeFeedback:
    """Read a graded entry from the checkpoint. Entries written before grades were structured
    (rubric points as prose with inline chunk ids, the follow-up reply folded into the notes)
    are converted on the way out, so old sessions render like new ones."""
    if "sources" in entry:
        sources = [GradeSource(**s) for s in entry["sources"]]
        answer_sources = list(entry.get("answer_sources") or [])
    else:
        sources = [
            GradeSource(
                n=i,
                chunk_id=c["chunk_id"],
                quote=c.get("quote", ""),
                source=c.get("source", ""),
                path=c.get("path", ""),
                heading=c.get("heading", ""),
                url=c.get("url"),
            )
            for i, c in enumerate(entry.get("citations") or [], start=1)
        ]
        answer_sources = [s.n for s in sources]
    by_chunk = {s.chunk_id: s.n for s in sources}
    known = set(by_chunk)

    def point(p: dict | str) -> GradePoint:
        if isinstance(p, dict):
            return GradePoint(
                text=scrub_chunk_ids(p["point"], known),
                source=p.get("source"),
                evidence=p.get("evidence") or "",
            )
        ids = [i for i in chunk_ids_in(p) if i in by_chunk]
        return GradePoint(text=scrub_chunk_ids(p, known), source=by_chunk[ids[0]] if ids else None)

    notes, folded_reply = split_notes(entry.get("feedback", ""), entry.get("follow_up"), known)
    return GradeFeedback(
        topic=entry["topic"],
        style=entry["style"],
        prompt=entry["prompt"],
        score=entry["score"],
        summary=scrub_chunk_ids(entry.get("summary") or "", known) or first_sentences(notes),
        covered=[point(p) for p in entry.get("covered") or []],
        missed=[point(p) for p in entry.get("missed") or []],
        notes=notes,
        model_answer=tidy_fences(scrub_chunk_ids(entry.get("model_answer", ""), known)),
        sources=sources,
        answer_sources=answer_sources,
        follow_up=entry.get("follow_up"),
        follow_up_answer=entry.get("follow_up_answer") or folded_reply,
        difficulty=entry.get("difficulty"),
    )


def session_options(
    topics: list[str] | None = None,
    styles: list[str] | None = None,
    difficulty: str | None = None,
    questions: str | None = None,
    bank: Path | str | None = None,
) -> SessionOptions:
    """Validated session restrictions, from CLI or API input. Raises ScreenerError for an
    unknown name or a combination no question can satisfy. `questions` is "generate" (the
    default) or "bank"; a bank session also checks that the question bank at `bank` (the
    shipped one when None) loads and has a question for these restrictions."""
    topics = list(dict.fromkeys(topics or []))
    styles = list(dict.fromkeys(styles or []))
    bad = [t for t in topics if t not in TOPIC_NAMES]
    if bad:
        raise ScreenerError(f"unknown topic {', '.join(bad)}; choose from {', '.join(TOPIC_NAMES)}")
    bad = [s for s in styles if s not in STYLE_NAMES]
    if bad:
        raise ScreenerError(
            f"unknown question style {', '.join(bad)}; choose from {', '.join(STYLE_NAMES)}"
        )
    difficulty = difficulty or "auto"
    if difficulty != "auto" and difficulty not in LEVELS:
        raise ScreenerError(
            f"unknown difficulty {difficulty!r}; choose from auto, {', '.join(LEVELS)}"
        )
    pool_topics = topics or list(TOPIC_NAMES)
    pool_styles = styles or list(STYLE_NAMES)
    if not any(get_topic(t).supports(s) for t in pool_topics for s in pool_styles):
        raise ScreenerError(
            f"no question fits: {', '.join(pool_topics)} cannot be asked as "
            f"{', '.join(pool_styles)} (the repository has no code of its own for "
            "these topics)"
        )
    questions = questions or "generate"
    if questions not in ("generate", "bank"):
        raise ScreenerError(f"unknown question source {questions!r}; choose from generate, bank")
    try:
        bank_questions = (
            load_bank(bank).matching(pool_topics, pool_styles) if questions == "bank" else None
        )
    except QuestionBankError as exc:
        err = ScreenerError(str(exc))
        err.exit_code = exc.exit_code  # a bank that cannot be loaded is a configuration error
        raise err from exc
    if bank_questions == []:
        raise ScreenerError(
            f"the question bank has no {', '.join(pool_styles)} question on "
            f"{', '.join(pool_topics)}"
        )
    return SessionOptions(
        topics=tuple(topics), styles=tuple(styles), difficulty=difficulty, questions=questions
    )


def first_session_options(
    options: SessionOptions, progress_db: Path, bank: Path | str | None = None
) -> SessionOptions:
    """The options for a new session, with a newcomer's defaults when the learner has no
    graded answer yet: a first session asks basic technical questions (how the technology
    works) on the foundational topics, the ones Level 1 covers. Each restriction the learner
    chose (topics, styles, a difficulty other than auto) is kept; the defaults fill only what
    was left open. A learner with any graded answer gets `options` unchanged, and so does a
    combination the defaults cannot satisfy (a bank with no such question, say)."""
    if progress.total_answers(progress_db) > 0:
        return options
    styles = list(options.styles) or list(FIRST_SESSION_STYLES)
    topics = list(options.topics) or [
        t for t in FOUNDATIONAL_TOPICS if any(get_topic(t).supports(s) for s in styles)
    ]
    difficulty = (
        options.difficulty if options.difficulty not in ("", "auto") else FIRST_SESSION_DIFFICULTY
    )
    try:
        return session_options(topics, styles, difficulty, options.questions, bank)
    except ScreenerError:
        return options


class ScreenerSession:
    """One screener graph and the run context it is driven with; owns the checkpointer
    connection."""

    def __init__(self, rt: Runtime, model: Any = None, store: Any = None) -> None:
        self.rt = rt
        self.context = screener_context(rt, model)
        self.graph, self._conn = build_graph(rt.settings, store=store)
        self.progress = ProgressStore(rt.settings.progress_db)

    def close(self) -> None:
        self.progress.close()
        self._conn.close()

    def __enter__(self) -> ScreenerSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- session lifecycle ------------------------------------------------------------------

    def start(self, questions: int, options: SessionOptions | None = None) -> str:
        """Register a new session and return its id. Does not advance the graph."""
        session_id = uuid.uuid4().hex
        self.progress.start_session(session_id, questions, options)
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

    def _run(self, graph_input: Any, session_id: str) -> GraphOutput:
        """One graph run for a session: the input is the initial state, `None` (continue from
        the last checkpoint) or a `Command(resume=...)`.

        durability="sync" writes each step's checkpoint before the next step starts, so a
        process that dies mid-step loses at most that step, never the one before it (a step
        such as `record` has already written to the progress database). version="v2" returns
        a `GraphOutput` with the state and any interrupts as separate fields."""
        return self.graph.invoke(
            graph_input,
            session_config(session_id),
            context=self.context,
            durability="sync",
            version="v2",
        )

    def pending(self, session_id: str) -> PendingPrompt | SessionSummary:
        """What to show right now: advances a brand-new session to its first interrupt, and
        otherwise just reports the current state without running anything (so peeking at an
        already-paused session never repeats work or costs an LLM call)."""
        config = session_config(session_id)
        state = self.graph.get_state(config)
        if not state.values:
            info = self.resume(session_id)
            with tracing.span("screener.step", session_id=session_id, step="start"):
                result = self._run(
                    {
                        "session_id": session_id,
                        "questions_target": info.questions_target,
                        "questions_asked": 0,
                        "history": [],
                        "options": info.options.to_dict(),
                    },
                    session_id,
                )
            return self._from_result(result)
        if state.interrupts:
            return self._prompt_from_payload(state.interrupts[0].value)
        if state.next:
            # The last run stopped inside a node (Ctrl-C or an error during a model call),
            # not at an interrupt: continue from the last checkpoint, re-running that node.
            with tracing.span("screener.step", session_id=session_id, step="continue"):
                result = self._run(None, session_id)
            return self._from_result(result)
        return self._from_values(state.values)

    def answer(self, session_id: str, text: str) -> PendingPrompt | SessionSummary:
        """Feed the candidate's answer for whatever is currently pending and advance."""
        state = self.graph.get_state(session_config(session_id))
        if not state.interrupts:
            raise ScreenerError(f"session {session_id!r} has no pending question to answer")
        with tracing.span("screener.step", session_id=session_id, step="answer", chars=len(text)):
            result = self._run(Command(resume=text), session_id)
        return self._from_result(result)

    def _from_result(self, result: GraphOutput) -> PendingPrompt | SessionSummary:
        if result.interrupts:
            return self._prompt_from_payload(result.interrupts[0].value)
        return self._from_values(result.value)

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
            difficulty=payload.get("difficulty"),
        )


# -- CLI-facing convenience functions ---------------------------------------------------------
# These avoid building a full ScreenerSession (which loads a chat model) for read-only queries:
# reading a checkpoint needs the compiled graph, never its run context.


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
    store = ProgressStore(settings.progress_db)
    try:
        info = store.get_session(session_id)
    finally:
        store.close()
    if info is None:
        raise SessionNotFound(f"no screener session {session_id!r}")
    graph, conn = build_graph(settings)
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


@dataclass(frozen=True)
class GradedTurn:
    """One graded answer from a session's checkpoint history: everything `grade_answer()`
    needs to grade the same answer again, and the grade it got the first time."""

    index: int  # 1-based question number in the session
    topic: str
    style: str
    difficulty: str | None
    question: Question
    retrieved: list[RetrievedChunk]
    answer: str  # as typed (or scripted); grade_answer() redacts PII again
    grade: Grade


def graded_turns(settings: Any, session_id: str) -> list[GradedTurn]:
    """Every graded answer in a session, oldest first, read from the checkpoint history.

    The session state only keeps the latest question's documents; the history keeps the
    state after every step, so the question, documents, answer and grade of each turn can be
    recovered as they were when it was graded."""
    graph, conn = build_graph(settings)
    try:
        snapshots = list(graph.get_state_history(session_config(session_id)))
    finally:
        conn.close()
    if not snapshots:
        raise SessionNotFound(f"no screener session {session_id!r}")
    turns: dict[int, GradedTurn] = {}
    for snap in reversed(snapshots):  # oldest first; keep each turn's first graded state
        # Right after the grade step the graph goes to record or to the follow-up question;
        # in any other state "grade" may still hold the previous turn's verdict.
        values = snap.values or {}
        if snap.next not in (("record",), ("follow_up_ask",)) or not values.get("grade"):
            continue
        index = values.get("questions_asked", 0) + 1
        if index in turns:
            continue
        grade = {k: v for k, v in values["grade"].items() if k in Grade.model_fields}
        turns[index] = GradedTurn(
            index=index,
            topic=values["topic"],
            style=values["style"],
            difficulty=values.get("difficulty"),
            question=Question.model_validate(values["question"]),
            retrieved=[RetrievedChunk.model_validate(r) for r in values.get("retrieved", [])],
            answer=values["raw_answer"],
            grade=Grade.model_validate(grade),
        )
    return [turns[i] for i in sorted(turns)]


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
    options: SessionOptions | None = None,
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
            sid = session.start(questions, options)
        try:
            pending = session.pending(sid)
            while isinstance(pending, PendingPrompt):
                output_fn(render_prompt(pending))
                text = input_fn("your answer> ")
                pending = session.answer(sid, text)
        except KeyboardInterrupt:
            return InteractiveOutcome(session_id=sid, summary=None, paused=True)
        output_fn(render_summary(pending))
        return InteractiveOutcome(session_id=sid, summary=pending, paused=False)


def run_scripted(
    rt: Runtime,
    answers: list[str],
    questions: int,
    session_id: str | None = None,
    model: Any = None,
    options: SessionOptions | None = None,
) -> SessionSummary:
    """Drive a whole session without a human: feed `answers` in order to whatever is pending
    (a question, then a follow-up if the grader asks one). Used by `--answers-file` and tests.
    """
    with ScreenerSession(rt, model=model) as session:
        if session_id:
            session.resume(session_id)
            sid = session_id
        else:
            sid = session.start(questions, options)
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


def render_grade(g: GradeFeedback, show_follow_up: bool = True) -> str:
    """A grade as plain text, in the same order as the web feedback card: score and verdict,
    covered and missed points with [n] source markers, the follow-up, the sources, and the
    grader's notes last."""

    def ref(n: int | None) -> str:
        return f" [{n}]" if n else ""

    lines = [f"score: {g.score}/5  {g.summary}".rstrip(), ""]
    lines.append("covered:")
    for p in g.covered:
        lines.append(f"  + {p.text}{ref(p.source)}")
        if p.evidence:
            lines.append(f'      you said: "{p.evidence}"')
    if not g.covered:
        lines.append("  (nothing yet)")
    lines.append("missed:")
    lines += [f"  - {p.text}{ref(p.source)}" for p in g.missed] or ["  (nothing)"]
    if show_follow_up and g.follow_up:
        lines += ["", f"follow-up: {g.follow_up}"]
        if g.follow_up_answer:
            lines.append(f"your reply: {g.follow_up_answer}")
    if g.model_answer:
        refs = "".join(ref(n) for n in g.answer_sources)
        lines += ["", f"model answer: {g.model_answer}{refs}"]
    if g.sources:
        lines += ["", "sources:"]
        for s in g.sources:
            where = f"{s.source}:{s.path}" if s.source else s.chunk_id
            heading = f" > {s.heading}" if s.heading else ""
            lines.append(f"  [{s.n}] {where}{heading}")
            if s.quote:
                lines.append(f'      "{s.quote}"')
    if g.notes:
        lines += ["", f"grader notes: {g.notes}"]
    return "\n".join(lines)


def _tags(topic: str, style: str, difficulty: str | None, sep: str = " / ") -> str:
    return sep.join(x for x in (topic, style, difficulty) if x)


def render_prompt(p: PendingPrompt) -> str:
    lines = []
    # A grade is shown once: before its follow-up question if it has one, otherwise before
    # the next question.
    if p.previous is not None and (p.kind == "follow_up" or not p.previous.follow_up):
        lines.append(render_grade(p.previous, show_follow_up=False))
        lines.append("")
    label = (
        "follow-up"
        if p.kind == "follow_up"
        else f"question {p.question_index}/{p.questions_target}"
    )
    lines.append(f"[{_tags(p.topic, p.style, p.difficulty)}] {label}")
    lines.append(p.prompt)
    return "\n".join(lines)


def render_summary(s: SessionSummary) -> str:
    lines = []
    if s.questions and not s.questions[-1].follow_up:
        # The last grade has not been shown yet (a grade with a follow-up was shown before it).
        lines += [render_grade(s.questions[-1]), ""]
    lines.append(f"session complete: {len(s.questions)} question(s)")
    if s.mean_score is not None:
        lines.append(f"mean score: {s.mean_score:.1f}/5")
    for q in s.questions:
        tags = _tags(q.topic, q.style, q.difficulty, sep="/")
        lines.append(f"- [{tags}] {q.score}/5: {q.prompt.splitlines()[0] if q.prompt else ''}")
    return "\n".join(lines)
