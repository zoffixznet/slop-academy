"""Scenario and property tests for the screener graph, driven through the session API.

- Checkpoint resume: for generated session shapes (question count, scores, which questions
  get a follow-up) a crash is injected at the entry or exit of one node on one of its
  visits. A new session object (a restart) then continues from the checkpoint, and the
  finished session must match an uninterrupted run of the same session id: the same
  questions, grades, summary and progress rows.
- Selection: for generated restrictions, every question's topic and style is one the session
  allows, a style never repeats back to back while another is allowed, and the difficulty is
  the fixed one or the topic's level from the answers recorded before it.
- Bank mode: a session drawing from a generated question bank never asks the same question
  twice while the bank has unasked questions for its restrictions.

The fake model's output depends only on what it is shown, never on how often it was called,
so a node that re-runs after a crash gets the same reply it got the first time.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import re
import sqlite3
import uuid
from collections import defaultdict
from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import StateGraph
from pydantic import Field

from slop_academy.schemas import Question
from slop_academy.screener import graph as screener_graph
from slop_academy.screener.progress import SessionOptions, next_level
from slop_academy.screener.session import PendingPrompt, ScreenerSession, SessionSummary
from slop_academy.screener.styles import LEVELS, STYLE_NAMES
from slop_academy.screener.topics import TOPIC_NAMES, get_topic

SETTINGS = settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

NODES = (
    "pick_topic",
    "retrieve",
    "generate_question",
    "ask",
    "grade",
    "follow_up_ask",
    "fold_follow_up",
    "record",
    "summarize",
)
_DOC_ID = re.compile(r'<doc id="([^"]+)"')
_ANSWER = re.compile(r"score=(\d) follow=(\d)")


class SimulatedCrash(Exception):
    """Stands in for the process dying inside a node."""


class CrashPlan:
    """Raise once, at `phase` ("entry" or "exit") of the `visit`-th run of `node`."""

    def __init__(self, node: str | None = None, phase: str = "entry", visit: int = 1) -> None:
        self.node, self.phase, self.visit = node, phase, visit
        self.seen: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.fired = False

    def hit(self, node: str, phase: str) -> None:
        self.seen[node, phase] += 1
        if (
            not self.fired
            and (node, phase) == (self.node, self.phase)
            and self.seen[node, phase] == self.visit
        ):
            self.fired = True
            raise SimulatedCrash(f"{phase} of {node}")


def crashing_state_graph(plan: CrashPlan) -> type[StateGraph]:
    class CrashingStateGraph(StateGraph):
        def add_node(self, node, action=None, **kwargs):
            # functools.wraps keeps the node's signature visible, so LangGraph still injects
            # the `runtime` (run context) the screener's nodes declare.
            @functools.wraps(action)
            def wrapped(*args, **kw):
                plan.hit(node, "entry")
                out = action(*args, **kw)
                plan.hit(node, "exit")
                return out

            return super().add_node(node, wrapped, **kwargs)

    return CrashingStateGraph


class ShapeChat(FakeMessagesListChatModel):
    """Writes a question grounded in the first document it is shown, and grades the answer
    `score=N follow=F` with score N and, when F is 1, a follow-up question."""

    responses: list = Field(default_factory=lambda: [AIMessage(content="unused")])
    calls: int = 0

    def with_structured_output(self, schema, *, method=None, include_raw=False, **kwargs):
        def respond(messages):
            self.calls += 1
            text = "\n".join(str(m.content) for m in messages)
            ids = _DOC_ID.findall(text)
            chunk_id = ids[0] if ids else "missing"
            if schema is Question:
                topic = re.search(r"The topic is (\S+) and", text)
                payload = {
                    "topic": "placeholder",
                    "style": "technical",
                    "prompt": f"Explain {topic.group(1) if topic else 'it'} from {chunk_id}.",
                    "rubric": [
                        {"point": "names the mechanism", "chunk_id": chunk_id},
                        {"point": "gives a trade-off", "chunk_id": chunk_id},
                    ],
                }
            else:
                m = _ANSWER.search(text)
                score, follow = (int(m.group(1)), m.group(2) == "1") if m else (3, False)
                # Any credit at all covers point 1, and a 4 or 5 both points, each quoting the
                # words of the answer that hold the score: the score is held to the share of
                # points covered, so an answer with no covered point scores 0 whatever the
                # grader says, and one of two points allows at most a 3.
                covered = [1, 2][: (score >= 1) + (score >= 4)]
                payload = {
                    "evidence": [{"point": n, "quote": m.group(0)} for n in covered] if m else [],
                    "score": score,
                    "summary": f"Scored {score}.",
                    "covered": covered,
                    "missed": [n for n in (1, 2) if n not in covered],
                    "feedback": f"Scored {score} out of 5.",
                    "model_answer": "A concise answer.",
                    "citations": [],
                    "follow_up": "And why does that matter?" if follow else None,
                }
            msg = AIMessage(content=json.dumps(payload))
            return {"raw": msg, "parsed": schema.model_validate(payload), "parsing_error": None}

        return RunnableLambda(respond)


def isolated(runtime, tmp_path: Path):
    """The fixture runtime (same index) with its own empty data dir."""
    data = tmp_path / f"data-{uuid.uuid4().hex}"
    return dataclasses.replace(
        runtime, settings=runtime.settings.model_copy(update={"data_dir": data})
    )


def drive(rt, sid: str, target: int, opts: SessionOptions, shape, plan: CrashPlan, monkeypatch):
    """Run one session to the end, restarting from the checkpoint after a crash. Returns the
    prompts shown (in order), the summary and the number of restarts."""
    monkeypatch.setattr(screener_graph, "StateGraph", crashing_state_graph(plan))
    session = ScreenerSession(rt, model=ShapeChat())
    session.progress.start_session(sid, target, opts)
    shown: list[tuple] = []
    restarts = 0

    def answer_for(p: PendingPrompt) -> str:
        score, follow = shape[p.question_index - 1]
        if p.kind == "follow_up":
            return f"a follow-up reply to question {p.question_index}"
        return f"my answer score={score} follow={int(follow)}"

    pending = None
    try:
        while not isinstance(pending, SessionSummary):
            try:
                if pending is None:
                    pending = session.pending(sid)
                    continue
                shown.append((pending.kind, pending.question_index, pending.prompt))
                pending = session.answer(sid, answer_for(pending))
            except SimulatedCrash:
                restarts += 1
                assert restarts <= 1, "a crash fires once"
                session.close()
                session = ScreenerSession(rt, model=ShapeChat())
                pending = None
    finally:
        session.close()
    deduped = [k for k, _ in itertools.groupby(shown)]
    return deduped, pending, restarts


def progress_rows(rt) -> list[tuple]:
    conn = sqlite3.connect(rt.settings.progress_db)
    try:
        return conn.execute(
            "SELECT session_id, topic, style, question, score, difficulty FROM answers ORDER BY id"
        ).fetchall()
    finally:
        conn.close()


def session_row(rt, sid: str) -> tuple:
    conn = sqlite3.connect(rt.settings.progress_db)
    try:
        return conn.execute(
            "SELECT questions_target, questions_asked, status FROM sessions WHERE session_id = ?",
            (sid,),
        ).fetchone()
    finally:
        conn.close()


def summary_view(s: SessionSummary) -> list[tuple]:
    return [
        (q.topic, q.style, q.difficulty, q.prompt, q.score, q.follow_up, q.follow_up_answer)
        for q in s.questions
    ]


# Session ids seed the topic and style draws, so they are generated too: a failure replays.
session_ids = st.integers(0, 10**6).map(lambda n: f"session-{n:06d}")
shapes = st.lists(st.tuples(st.integers(0, 5), st.booleans()), min_size=1, max_size=3)


# -- checkpoint resume -------------------------------------------------------------------------


CRASH = settings(SETTINGS, max_examples=3)
FOLLOW_UPS = [(4, True), (1, True)]


@pytest.mark.parametrize("phase", ["entry", "exit"])
@pytest.mark.parametrize("node", NODES)
@CRASH
@given(shape=shapes, visit=st.integers(1, 2), sid=session_ids)
@example(shape=FOLLOW_UPS, visit=1, sid="session-a")
@example(shape=FOLLOW_UPS, visit=2, sid="session-b")
def test_a_crash_at_any_node_resumes_to_the_same_session(
    runtime, tmp_path, monkeypatch, node, phase, shape, visit, sid
):
    opts = SessionOptions()
    ref_rt, crash_rt = isolated(runtime, tmp_path), isolated(runtime, tmp_path)
    ref_plan = CrashPlan()
    with monkeypatch.context() as m:
        ref_shown, ref, _ = drive(ref_rt, sid, len(shape), opts, shape, ref_plan, m)
    plan = CrashPlan(node, phase, visit)
    with monkeypatch.context() as m:
        shown, got, restarts = drive(crash_rt, sid, len(shape), opts, shape, plan, m)

    # The crash fires whenever the uninterrupted run reaches that point.
    assert plan.fired == (ref_plan.seen[node, phase] >= visit)
    assert restarts == int(plan.fired)
    assert isinstance(got, SessionSummary) and got.session_id == sid
    assert summary_view(got) == summary_view(ref)
    assert got.mean_score == ref.mean_score
    assert shown == ref_shown
    assert progress_rows(crash_rt) == progress_rows(ref_rt)
    assert (
        session_row(crash_rt, sid) == session_row(ref_rt, sid) == (len(shape), len(shape), "done")
    )


def test_every_node_is_reached_by_some_shape(runtime, tmp_path, monkeypatch):
    """Guards the property above against a renamed node silently never crashing."""
    plan = CrashPlan()
    with monkeypatch.context() as m:
        drive(isolated(runtime, tmp_path), "s", 1, SessionOptions(), [(4, True)], plan, m)
    assert {node for node, _ in plan.seen} == set(NODES)


# -- topic, style and difficulty selection -------------------------------------------------------


restrictions = st.builds(
    SessionOptions,
    topics=st.lists(st.sampled_from(TOPIC_NAMES), max_size=3, unique=True).map(tuple),
    styles=st.lists(st.sampled_from(STYLE_NAMES), max_size=3, unique=True).map(tuple),
    difficulty=st.sampled_from(("auto", *LEVELS)),
)


@SETTINGS
@given(
    opts=restrictions,
    shape=st.lists(st.tuples(st.integers(0, 5), st.just(False)), min_size=2, max_size=5),
    no_code=st.booleans(),
    sid=session_ids,
)
def test_questions_follow_the_session_restrictions_and_the_topic_level(
    runtime, tmp_path, monkeypatch, opts, shape, no_code, sid
):
    topics = opts.topics or TOPIC_NAMES
    styles = opts.styles or STYLE_NAMES
    if not any(get_topic(t).supports(s) for t in topics for s in styles):
        return  # session_options refuses this combination before a session starts
    if no_code:
        # An index without the repository's own code: code-reading questions fall back.
        monkeypatch.setattr(screener_graph, "_is_code", lambda r: False)
    rt = isolated(runtime, tmp_path)
    with monkeypatch.context() as m:
        _, summary, _ = drive(rt, sid, len(shape), opts, shape, CrashPlan(), m)

    history: dict[str, list] = defaultdict(list)
    previous = None
    for q, (score, _) in zip(summary.questions, shape, strict=True):
        assert q.topic in topics
        allowed = set(styles) & {s for s in STYLE_NAMES if get_topic(q.topic).supports(s)}
        # A code-reading pick with no code to ground it is asked from the documentation:
        # as technical, or as another allowed style when the last question was technical.
        fallback = "code-reading" in allowed and q.style == "technical"
        assert q.style in allowed or fallback, f"{q.style} asked in a session limited to {styles}"
        if no_code:
            assert q.style != "code-reading"
        if q.style == previous:
            no_other = not allowed - {previous}
            no_other_doc_style = previous == "technical" and not allowed - {
                "code-reading",
                previous,
            }
            assert no_other or no_other_doc_style, f"{q.style} twice in a row"
        if opts.difficulty == "auto":
            assert q.difficulty == next_level(history[q.topic])
        else:
            assert q.difficulty == opts.difficulty
        history[q.topic].append((q.difficulty, score))
        previous = q.style


# -- bank mode ------------------------------------------------------------------------------


BANK_TOPICS = ("rag", "evals")
BANK_STYLES = ("recruiter", "technical", "debugging", "design")

bank_entries = st.lists(
    st.tuples(st.sampled_from(BANK_TOPICS), st.sampled_from(BANK_STYLES), st.sampled_from(LEVELS)),
    min_size=1,
    max_size=10,
)


def write_bank(tmp_path: Path, entries) -> Path:
    questions = [
        {
            "id": f"q-{n}",
            "topic": topic,
            "style": style,
            "difficulty": level,
            "prompt": f"Bank question number {n} about {topic} as {style}?",
            "sources": [{"source": "guide", "path": "rag-evals-guardrails.md"}],
            "rubric": [{"point": f"point {p} of question {n}", "source": 1} for p in range(3)],
            "model_answer": f"The written model answer for question {n}.",
        }
        for n, (topic, style, level) in enumerate(entries)
    ]
    path = tmp_path / f"bank-{uuid.uuid4().hex}.yaml"
    path.write_text(yaml.safe_dump({"questions": questions}), encoding="utf-8")
    return path


@SETTINGS
@given(
    entries=bank_entries,
    topics=st.lists(st.sampled_from(BANK_TOPICS), max_size=2, unique=True),
    styles=st.lists(st.sampled_from(BANK_STYLES), max_size=3, unique=True),
    difficulty=st.sampled_from(("auto", *LEVELS)),
    length=st.integers(1, 6),
    seed_answers=st.lists(st.integers(0, 5), min_size=6, max_size=6),
    sid=session_ids,
)
def test_a_bank_session_never_repeats_a_question_while_others_are_left(
    runtime, tmp_path, monkeypatch, entries, topics, styles, difficulty, length, seed_answers, sid
):
    eligible = [
        e for e in entries if (not topics or e[0] in topics) and (not styles or e[1] in styles)
    ]
    if not eligible:
        return  # session_options refuses a bank session with nothing to ask
    rt = isolated(runtime, tmp_path)
    rt.settings.question_bank = write_bank(tmp_path, entries)
    opts = SessionOptions(tuple(topics), tuple(styles), difficulty, "bank")
    target = min(length, len(eligible))
    shape = [(s, False) for s in seed_answers[:target]]
    with monkeypatch.context() as m:
        _, summary, _ = drive(rt, sid, target, opts, shape, CrashPlan(), m)
    prompts = [q.prompt for q in summary.questions]
    assert len(prompts) == target
    assert len(set(prompts)) == len(prompts), f"repeated a bank question: {prompts}"
    by_prompt = {
        f"Bank question number {n} about {t} as {s}?": (t, s) for n, (t, s, _) in enumerate(entries)
    }
    for q in summary.questions:
        assert (q.topic, q.style) == by_prompt[q.prompt]
        assert q.model_answer.startswith("The written model answer")


@pytest.mark.parametrize("sid", [f"bank-{n}" for n in range(8)])
def test_a_topic_whose_only_question_was_asked_is_not_picked_again(
    runtime, tmp_path, monkeypatch, sid
):
    """One design question and two technical ones on a single topic: styles alternate, so a
    picker that chose the style before looking at what was already asked would come back to
    the design question on the third turn whenever the session opened with it."""
    entries = [
        ("evals", "design", "basic"),
        ("evals", "technical", "basic"),
        ("evals", "technical", "advanced"),
    ]
    rt = isolated(runtime, tmp_path)
    rt.settings.question_bank = write_bank(tmp_path, entries)
    opts = SessionOptions(("evals",), ("design", "technical"), "auto", "bank")
    with monkeypatch.context() as m:
        _, summary, _ = drive(rt, sid, 3, opts, [(1, False)] * 3, CrashPlan(), m)
    prompts = [q.prompt for q in summary.questions]
    assert len(set(prompts)) == 3, prompts


@pytest.mark.parametrize("phase", ["entry", "exit"])
def test_a_bank_session_resumes_after_a_crash_in_pick_topic(runtime, tmp_path, monkeypatch, phase):
    entries = [
        ("rag", "technical", "basic"),
        ("rag", "design", "advanced"),
        ("evals", "debugging", "basic"),
    ]
    shape = [(4, False), (2, True), (5, False)]
    opts = SessionOptions(questions="bank")
    results = []
    for plan in (CrashPlan(), CrashPlan("pick_topic", phase, 2)):
        rt = isolated(runtime, tmp_path)
        rt.settings.question_bank = write_bank(tmp_path, entries)
        with monkeypatch.context() as m:
            results.append(drive(rt, "bank-session", 3, opts, shape, plan, m))
    (ref_shown, ref, _), (shown, got, restarts) = results
    assert restarts == 1
    assert shown == ref_shown and summary_view(got) == summary_view(ref)
