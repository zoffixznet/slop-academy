"""Unit tests for the mock screener: topic weighting, the graph session, and Ctrl-C resume.

Fakes only, no network or Ollama (the conftest network guard would fail any real call).
`DocGroundedChat` answers structured-output calls by grounding in whatever chunk id shows up
in the prompt it is given, so a script does not need to predict which topic the weighted
picker lands on for a given session id.
"""

from __future__ import annotations

import json
import random
import re

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from slop_academy.schemas import Question
from slop_academy.screener.progress import (
    ProgressStore,
    TopicStats,
    topic_stats,
    topic_weight,
    weighted_topic_choice,
)
from slop_academy.screener.session import (
    PendingPrompt,
    ScreenerError,
    ScreenerSession,
    SessionSummary,
    run_interactive,
    run_scripted,
)
from slop_academy.screener.topics import TOPIC_NAMES, TOPICS, get_topic

_DOC_ID = re.compile(r'<doc id="([^"]+)"')
_ANSWER = re.compile(r"<candidate_answer>\n(.*)\n</candidate_answer>", re.DOTALL)

# Answers that attempt the question, for tests that need the grader to see one (a reply such
# as "an answer" is scored 0 without the grader).
ANSWER = "Hybrid search fuses dense and sparse rankings."
ANSWERS = [
    ANSWER,
    "A checkpointer saves graph state per thread.",
    "Structured output validates replies against a schema.",
    "Guardrails redact PII and block prompt injection.",
    "Tracing records spans with timings per step.",
]


_RUBRIC_LINE = re.compile(r"^(\d+)\. ", re.MULTILINE)


def rubric_numbers(messages) -> list[int]:
    """The numbers of the rubric points listed in a grading prompt."""
    text = getattr(messages[0], "content", "") if messages else ""
    rubric = text.split("Rubric, what a strong answer covers (numbered):", 1)[-1].split("\n\n")[0]
    return [int(n) for n in _RUBRIC_LINE.findall(rubric)] or [1]


def answer_in(messages) -> str:
    """The candidate's answer in a grading prompt, or "" when there is none."""
    for m in messages:
        found = _ANSWER.search(getattr(m, "content", "") or "")
        if found:
            return found.group(1)
    return ""


def with_evidence(payload: dict, answer: str) -> dict:
    """A grade payload with a quote from the answer for every covered point that has none,
    the way a grader that follows the prompt fills evidence in."""
    quoted = {e["point"] for e in payload.get("evidence") or []}
    extra = [
        {"point": n, "quote": answer}
        for n in payload.get("covered") or []
        if isinstance(n, int) and n not in quoted and answer
    ]
    return {**payload, "evidence": [*(payload.get("evidence") or []), *extra]}


class DocGroundedChat(FakeMessagesListChatModel):
    """A structured-output fake that grounds Question/Grade output in whatever chunk id
    appears first in the prompt it is given, so a test never has to predict which topic the
    weighted picker lands on. Records every message list it is invoked with.
    """

    responses: list = Field(default_factory=list)
    score: int = 4
    bad_rubric_first: bool = False
    bad_rubric_always: bool = False
    interrupt_grade: bool = False
    # Scripted grade payloads, used in order before falling back to the default grade.
    # "{id}" in any string is replaced with the chunk id the prompt grounds in.
    grades: list = Field(default_factory=list)
    rubric_points: list = Field(default_factory=lambda: ["a key point"])
    # Scripted grades get a quote from the answer for each covered point they do not quote.
    quote_answer: bool = True
    calls: int = 0
    seen: list = Field(default_factory=list)

    def with_structured_output(self, schema, *, method=None, include_raw=False, **kwargs):
        def respond(messages):
            if schema is not Question and self.interrupt_grade:
                self.interrupt_grade = False
                raise KeyboardInterrupt  # Ctrl-C while the grader waits on the model
            self.calls += 1
            self.seen.append(messages)
            text = "\n".join(getattr(m, "content", "") for m in messages)
            ids = _DOC_ID.findall(text)
            chunk_id = ids[0] if ids else "missing"
            if schema is Question:
                bad = (self.bad_rubric_first and self.calls == 1) or self.bad_rubric_always
                payload = {
                    "topic": "placeholder",
                    "style": "technical",
                    "prompt": "Tell me about this topic.",
                    "rubric": [
                        {"point": point, "chunk_id": "nope" if bad else chunk_id}
                        for point in self.rubric_points
                    ],
                }
            elif self.grades:
                payload = json.loads(json.dumps(self.grades.pop(0)).replace("{id}", chunk_id))
                if self.quote_answer:
                    payload = with_evidence(payload, answer_in(messages))
            else:
                payload = with_evidence(
                    {
                        "score": self.score,
                        "summary": "Solid, specific answer.",
                        "covered": rubric_numbers(messages),
                        "missed": [],
                        "feedback": "solid, specific answer",
                        "model_answer": "a concise correct answer",
                        "citations": [],
                        "follow_up": None,
                    },
                    answer_in(messages),
                )
            msg = AIMessage(
                content=json.dumps(payload),
                usage_metadata={"input_tokens": 10, "output_tokens": 10, "total_tokens": 20},
            )
            parsed = schema.model_validate_json(msg.content)
            out = {"raw": msg, "parsed": parsed, "parsing_error": None}
            return out if include_raw else parsed

        return RunnableLambda(respond)

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


# -- topics ------------------------------------------------------------------------------------


def test_topic_bank_covers_the_required_technologies():
    assert TOPIC_NAMES == (
        "langchain",
        "langgraph",
        "pydantic-ai",
        "adk",
        "rag",
        "evals",
        "structured-output",
        "guardrails",
        "tracing",
        "vram",
        "mcp",
        "multi-agent",
        "agent-memory",
        "streaming",
        "production",
        "judge-statistics",
    )
    assert all(t.hint for t in TOPICS)


def test_get_topic_unknown_name_raises():
    try:
        get_topic("cobol")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for an unknown topic")


# -- weighted topic choice -----------------------------------------------------------------


def test_topic_weight_is_never_zero_even_for_a_perfect_score():
    perfect = TopicStats(topic="langchain", attempts=20, mean_score=5.0, last_score=5)
    assert topic_weight(perfect) > 0


def test_weighted_choice_prefers_unseen_and_weak_topics():
    stats = {
        "langchain": TopicStats("langchain", attempts=10, mean_score=5.0, last_score=5),
        "langgraph": TopicStats("langgraph", attempts=10, mean_score=0.5, last_score=0),
    }
    # every other topic in TOPIC_NAMES is unseen (absent from stats)
    rng = random.Random("weighting-test")
    counts = dict.fromkeys(TOPIC_NAMES, 0)
    for _ in range(3000):
        counts[weighted_topic_choice(stats, rng)] += 1
    assert counts["langchain"] < counts["langgraph"], "a weak topic should come up more"
    assert counts["langchain"] < counts["rag"], "an unseen topic should come up more"
    assert all(c > 0 for c in counts.values()), "every topic must keep a nonzero chance"


def test_weighted_choice_is_deterministic_for_a_seeded_rng():
    stats: dict[str, TopicStats] = {}
    first = weighted_topic_choice(stats, random.Random(42))
    second = weighted_topic_choice(stats, random.Random(42))
    assert first == second


# -- scripted sessions -----------------------------------------------------------------------


def test_scripted_session_completes_and_records_progress(runtime):
    model = DocGroundedChat()
    summary = run_scripted(
        runtime,
        answers=[
            "Hybrid search fuses dense and sparse rankings.",
            "A checkpointer saves graph state per thread.",
        ],
        questions=2,
        model=model,
    )
    assert isinstance(summary, SessionSummary)
    assert len(summary.questions) == 2
    assert summary.mean_score == 4.0
    assert model.calls == 4  # 2 question generations + 2 grades, no retries

    stats = topic_stats(runtime.settings.progress_db)
    assert sum(s.attempts for s in stats.values()) == 2


def test_invalid_rubric_chunk_id_triggers_a_retry(runtime):
    model = DocGroundedChat(bad_rubric_first=True, score=3)
    summary = run_scripted(
        runtime,
        answers=["Structured output validates replies against a schema."],
        questions=1,
        model=model,
    )
    assert isinstance(summary, SessionSummary)
    assert summary.questions[0].score == 3
    # the first Question call is rejected for an ungrounded chunk id and retried, then one
    # grade call follows: three model calls total instead of two
    assert model.calls == 3


def test_pii_in_answer_is_redacted_before_grading(runtime):
    model = DocGroundedChat()
    summary = run_scripted(
        runtime,
        answers=["reach me at jane.doe@example.com if you have questions"],
        questions=1,
        model=model,
    )
    assert isinstance(summary, SessionSummary)
    grade_messages = model.seen[1]  # generate_question is call 0, grade is call 1
    combined = "\n".join(getattr(m, "content", "") for m in grade_messages)
    assert "jane.doe@example.com" not in combined
    assert "[EMAIL]" in combined


def test_scripted_session_runs_out_of_answers_raises(runtime):
    from slop_academy.screener.session import ScreenerError

    model = DocGroundedChat()
    try:
        run_scripted(
            runtime,
            answers=["Guardrails redact PII and block prompt injection."],
            questions=2,
            model=model,
        )
    except ScreenerError:
        pass
    else:
        raise AssertionError("expected ScreenerError when answers run out early")


# -- interrupt / resume ----------------------------------------------------------------------


def test_interrupt_then_resume_in_a_fresh_graph_object_continues_the_session(runtime):
    model1 = DocGroundedChat()
    session1 = ScreenerSession(runtime, model=model1)
    sid = session1.start(2)
    pending = session1.pending(sid)
    assert isinstance(pending, PendingPrompt)
    assert pending.kind == "question" and pending.question_index == 1
    assert model1.calls == 1  # only the first question has been generated so far
    session1.close()  # simulates the process exiting mid-interrupt (Ctrl-C)

    model2 = DocGroundedChat()
    # a fresh graph object: a new SqliteSaver over a new connection to the same db file
    session2 = ScreenerSession(runtime, model=model2)
    try:
        peeked = session2.pending(sid)
        assert isinstance(peeked, PendingPrompt)
        assert peeked.prompt == pending.prompt
        assert model2.calls == 0, "peeking at a paused session must not touch the model"

        after_q1 = session2.answer(sid, "Hybrid search fuses dense and sparse rankings.")
        assert isinstance(after_q1, PendingPrompt)
        assert after_q1.question_index == 2
        assert after_q1.previous is not None
        assert after_q1.previous.score == 4

        summary = session2.answer(sid, "A checkpointer saves graph state per thread.")
        assert isinstance(summary, SessionSummary)
        assert len(summary.questions) == 2
    finally:
        session2.close()

    assert model1.calls == 1  # question one's grading happened on the resumed graph, not here
    assert model2.calls == 3  # grade(q1) + generate_question(q2) + grade(q2)

    store = ProgressStore(runtime.settings.progress_db)
    try:
        info = store.get_session(sid)
        assert info is not None
        assert info.done and info.questions_asked == 2
    finally:
        store.close()


def test_ctrl_c_during_grading_pauses_and_a_fresh_session_resumes(runtime):
    model1 = DocGroundedChat(interrupt_grade=True)
    shown: list[str] = []
    outcome = run_interactive(
        runtime,
        None,
        1,
        input_fn=lambda _: "Structured output validates replies against a schema.",
        output_fn=shown.append,
        model=model1,
    )
    assert outcome.paused and outcome.summary is None

    model2 = DocGroundedChat()
    session2 = ScreenerSession(runtime, model=model2)
    try:
        with pytest.raises(ScreenerError):
            session2.answer(outcome.session_id, "text for a step that is not waiting")
        resumed = session2.pending(outcome.session_id)
        assert isinstance(resumed, SessionSummary)
        assert len(resumed.questions) == 1
        assert model2.calls == 1  # only the cut-off grade step re-ran
    finally:
        session2.close()


def test_a_rubric_never_grounded_after_retries_is_a_structured_failure(runtime):
    from slop_academy.screener.graph import ScreenerGenerationError

    model = DocGroundedChat(bad_rubric_always=True)
    session = ScreenerSession(runtime, model=model)
    try:
        sid = session.start(1)
        with pytest.raises(ScreenerGenerationError):
            session.pending(sid)
    finally:
        session.close()


# -- readable grades -------------------------------------------------------------------------


def _chunk_text(runtime, chunk_id):
    return next(c.text for c in runtime.store.all_chunks() if c.id == chunk_id)


def test_grade_points_resolve_to_rubric_text_and_sources(runtime):
    """Rubric points come back by number and turn into bullets with a source number; ids in
    the prose are scrubbed, a follow-up pasted into the notes is dropped, and a grade that
    names a point in both lists is sent back once."""
    confused = {
        "score": 3,
        "summary": "Good start (chunk_id: {id}). Needs testing detail. More words here.",
        "covered": [1, 2],
        "missed": [2, 9],
        "feedback": "Covers the agent setup (chunk_id: {id}).\n\nFollow-up question: How?",
        "model_answer": "Use TestModel.```",
        "citations": [],
        "follow_up": "How did you test it?",
    }
    fixed = {**confused, "covered": [1], "missed": []}  # point 2 left out: counts as missed
    model = DocGroundedChat(
        grades=[confused, fixed], rubric_points=["names the Agent class", "tests with TestModel"]
    )
    summary = run_scripted(
        runtime,
        answers=["I built an agent.", "With TestModel."],
        questions=1,
        model=model,
    )
    g = summary.questions[0]
    assert model.calls == 3  # question, rejected grade, fixed grade
    retry = model.seen[-1][-1].content
    assert "in both covered and missed" in retry and "[9] do not exist" in retry
    assert [p.text for p in g.covered] == ["names the Agent class"]
    assert [p.text for p in g.missed] == ["tests with TestModel"]
    assert g.covered[0].source == 1 and g.missed[0].source == 1
    assert g.sources[0].text == _chunk_text(runtime, g.sources[0].chunk_id)
    assert g.summary == "Good start. Needs testing detail."
    assert g.notes == "Covers the agent setup."
    assert g.follow_up == "How did you test it?" and g.follow_up_answer == "With TestModel."
    assert g.model_answer == "Use TestModel."


def test_old_style_grade_entries_render_like_new_ones():
    from slop_academy.screener.session import _grade_feedback, render_grade

    entry = {
        "topic": "pydantic-ai",
        "style": "recruiter",
        "prompt": "Tell me about an agent you built.",
        "score": 3,
        "covered": ["Agent bundles a model and tools (chunk_id: d6472adcd995)"],
        "missed": ["Tests with TestModel (chunk_id: b60a4f35ff10)."],
        "feedback": "Concrete but thin on testing — see (chunk_id: b60a4f35ff10). "
        "It covers two points.\n\nFollow-up: How did you test it?\nCandidate: With TestModel.",
        "model_answer": "Use TestModel.",
        "citations": [
            {
                "chunk_id": "b60a4f35ff10",
                "quote": "TestModel",
                "source": "pydantic-ai",
                "path": "testing.md",
                "heading": "Testing",
                "url": None,
            }
        ],
        "follow_up": "How did you test it?",
    }
    g = _grade_feedback(entry)
    assert g.covered[0].text == "Agent bundles a model and tools" and g.covered[0].source is None
    assert g.missed[0].text == "Tests with TestModel." and g.missed[0].source == 1
    assert g.notes == "Concrete but thin on testing — see. It covers two points."
    assert g.summary == "Concrete but thin on testing — see. It covers two points."
    assert g.follow_up_answer == "With TestModel."
    text = render_grade(g)
    assert "chunk_id" not in text and "d6472adcd995" not in text
    assert "score: 3/5" in text and "  - Tests with TestModel. [1]" in text
    assert "follow-up: How did you test it?" in text and "[1] pydantic-ai:testing.md" in text
