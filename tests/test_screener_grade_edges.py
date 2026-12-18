"""Grader and bank edges the session tests do not reach: a grader that keeps citing chunks it
was not given or misquoting the ones it was, a bank edited under a running session so that
nothing matches the session any more, and a trend chart for a group with no runs."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from langchain_core.messages import AIMessage

from slop_academy.evals.history import Group, Point
from slop_academy.schemas import (
    Chunk,
    Citation,
    Evidence,
    Grade,
    Question,
    RetrievedChunk,
    RubricPoint,
)
from slop_academy.screener.bank import QuestionBankError
from slop_academy.screener.graph import grade_answer
from slop_academy.screener.progress import SessionOptions
from slop_academy.screener.session import run_scripted
from slop_academy.web.charts import metric_chart, point_label
from test_screener import DocGroundedChat

CHUNK = Chunk(
    id="c1",
    source="guide",
    path="rag.md",
    heading="RAG > Hybrid search",
    text="Hybrid search runs a dense and a sparse query and fuses the two rankings with RRF.",
)
RETRIEVED = [RetrievedChunk(chunk=CHUNK, score=0.5, rank=1)]
QUESTION = Question(
    topic="rag",
    style="technical",
    prompt="How does hybrid search work?",
    rubric=[
        RubricPoint(point="dense and sparse queries", chunk_id="c1"),
        RubricPoint(point="fused with RRF", chunk_id="c1"),
    ],
)


class StubbornGrader:
    """Returns the same schema-valid grade on every attempt, whatever the retry feedback."""

    def __init__(self, grade: Grade) -> None:
        self.grade = grade
        self.prompts: list[list] = []

    def with_structured_output(self, schema, **_kwargs):
        assert schema is Grade
        return self

    def invoke(self, messages):
        self.prompts.append(list(messages))
        return {"raw": AIMessage(content=self.grade.model_dump_json()), "parsed": self.grade}


def test_citations_still_ungrounded_after_the_retries_are_dropped_and_counted():
    good = Citation(chunk_id="c1", quote="fuses the two rankings with RRF")
    unknown = Citation(chunk_id="c9", quote="anything at all")
    misquote = Citation(chunk_id="c1", quote="averages the raw similarity scores")
    chat = StubbornGrader(
        Grade(
            score=3,
            summary="Mostly there.",
            covered=[1, 7],
            missed=[1],
            feedback="Names the two queries, not the fusion.",
            model_answer="Run both queries and fuse the rankings.",
            citations=[good, unknown, misquote],
        )
    )

    out = grade_answer(
        chat,
        QUESTION,
        RETRIEVED,
        "dense and sparse",
        topic="rag",
        style="technical",
        max_retries=1,
    )

    assert out.llm_calls == 2  # the first attempt plus one retry, then the last grade is kept
    retry = chat.prompts[1][-1].content
    assert "'c9' is not one of the retrieved documents" in retry
    assert "does not appear in that chunk" in retry
    assert "rubric point numbers [7] do not exist" in retry
    assert "rubric points [1] are in both covered and missed" in retry
    # Only the grounded citation survives, and the drop is reported.
    assert out.dropped_citations == 2
    assert out.grade.citations == [good]
    # Rubric numbers are tidied: the out-of-range one goes, the contested one counts as missed.
    assert out.grade.covered == [] and out.grade.missed == [1, 2]


def test_a_grade_with_nothing_to_drop_keeps_its_citations_on_the_first_call():
    good = Citation(chunk_id="c1", quote="runs a dense and a sparse query")
    answer = "It runs a dense and a sparse query, then merges them with RRF."
    chat = StubbornGrader(
        Grade(
            evidence=[
                Evidence(point=1, quote="a dense and a sparse query"),
                Evidence(point=2, quote="merges them with RRF"),
            ],
            score=5,
            summary="Complete.",
            covered=[1, 2],
            missed=[],
            feedback="Both points.",
            model_answer="Dense plus sparse, fused with RRF.",
            citations=[good],
        )
    )
    out = grade_answer(chat, QUESTION, RETRIEVED, answer, topic="rag", style="technical")
    assert (out.llm_calls, out.dropped_citations) == (1, 0)
    assert out.grade.citations == [good] and out.grade.covered == [1, 2]


def _echo_grade(model_answer: str) -> Grade:
    return Grade(
        score=0,
        summary="Nothing useful.",
        covered=[],
        missed=[1, 2],
        feedback="No mechanism named.",
        model_answer=model_answer,
        citations=[],
    )


class EchoThenAnswer(StubbornGrader):
    """Copies the candidate's reply into model_answer once, then writes a real one."""

    def invoke(self, messages):
        if self.prompts:
            self.grade = _echo_grade("Dense and sparse queries, fused with RRF.")
        return super().invoke(messages)


def test_a_model_answer_that_copies_the_reply_is_sent_back():
    chat = EchoThenAnswer(_echo_grade("It averages the raw scores."))
    out = grade_answer(
        chat, QUESTION, RETRIEVED, "it averages the raw scores", topic="rag", style="technical"
    )
    assert out.llm_calls == 2
    assert "model_answer repeats the candidate's answer" in chat.prompts[1][-1].content
    assert out.grade.model_answer == "Dense and sparse queries, fused with RRF."


def test_a_model_answer_still_copying_the_reply_after_the_retries_is_not_shown():
    chat = StubbornGrader(_echo_grade("I am not sure, I think it retries the call."))
    out = grade_answer(
        chat,
        QUESTION,
        RETRIEVED,
        "I am not sure... I think it retries the call",
        topic="rag",
        style="technical",
        max_retries=1,
    )
    assert out.llm_calls == 2
    assert out.grade.model_answer == ""
    # A model answer that merely shares words with the reply is left alone.
    chat = StubbornGrader(_echo_grade("Hybrid search runs dense and sparse queries."))
    out = grade_answer(
        chat, QUESTION, RETRIEVED, "dense and sparse", topic="rag", style="technical"
    )
    assert out.llm_calls == 1 and out.grade.model_answer.startswith("Hybrid search")


def test_a_copied_reply_that_covers_every_point_stands_as_the_model_answer():
    """Grading a strong answer (a test-retest of the grader feeds it its own model answer)
    costs no retries, and the model answer it echoes is kept."""
    strong = "Hybrid search runs dense and sparse queries and fuses them with RRF."
    quotes = [
        Evidence(point=1, quote="runs dense and sparse queries"),
        Evidence(point=2, quote="fuses them with RRF"),
    ]
    grade = _echo_grade(strong).model_copy(
        update={"score": 5, "covered": [1, 2], "missed": [], "evidence": quotes}
    )
    chat = StubbornGrader(grade)
    out = grade_answer(chat, QUESTION, RETRIEVED, strong, topic="rag", style="technical")
    assert out.llm_calls == 1 and out.grade.model_answer == strong
    # One point missed: the copy is not a strong answer, so it is sent back and then dropped.
    chat = StubbornGrader(
        grade.model_copy(update={"score": 3, "covered": [1], "missed": [2], "evidence": quotes[:1]})
    )
    out = grade_answer(chat, QUESTION, RETRIEVED, strong, topic="rag", style="technical")
    assert out.llm_calls == 3 and out.grade.model_answer == ""


def _bank(path: Path, topic: str, style: str) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "questions": [
                    {
                        "id": f"{topic}-{style}-01",
                        "topic": topic,
                        "style": style,
                        "difficulty": "basic",
                        "prompt": "A paused graph never resumes after a restart. Why?",
                        "sources": [
                            {
                                "source": "langgraph",
                                "path": "graphs.md",
                                "heading": "LangGraph graph API > Persistence",
                            }
                        ],
                        "rubric": [
                            {"point": "no checkpointer", "source": 1},
                            {"point": "a new thread_id", "source": 1},
                            {"point": "state is keyed by thread", "source": 1},
                        ],
                        "model_answer": "Without a checkpointer and the same thread nothing resumes.",
                    }
                ]
            }
        )
    )
    return path


def test_a_bank_with_nothing_left_for_the_session_fails_with_a_clear_error(runtime, tmp_path):
    # Options are checked against the bank when a session starts; a bank edited afterwards
    # (it is re-read when it changes) can leave nothing that fits the session.
    runtime.settings.question_bank = _bank(tmp_path / "bank.yaml", "langgraph", "debugging")
    options = SessionOptions(topics=("rag",), styles=("technical",), questions="bank")
    with pytest.raises(QuestionBankError, match="no question in the bank matches"):
        run_scripted(
            runtime,
            ["Hybrid search fuses dense and sparse rankings."],
            1,
            model=DocGroundedChat(),
            options=options,
        )


def _point(**over) -> Point:
    base = dict(
        run="r1",
        index=0,
        kind="run",
        created="2026-10-01T10:00:00",
        experiment="lab21-a",
        note="",
        model=None,
        commit=None,
        dirty=None,
        cases=12,
    )
    return Point(**{**base, **over})


def test_a_group_without_runs_draws_an_empty_chart_without_axis_dates():
    chart = metric_chart(
        Group(dataset="golden", engine="chain", kind="golden", metrics=["hit"], points=[]), "hit"
    )
    assert chart.empty and chart.dots == [] and (chart.shown, chart.total) == (0, 0)
    assert not chart.x_first and not chart.x_last


def test_a_point_label_says_when_there_is_no_value_and_when_there_is_no_interval():
    p = _point()
    assert "no value: lab21-a, 2026-10-01, 12 cases" in point_label(p, "hit", None)
    bare = point_label(p, "hit", {"mean": 0.5, "lo": None, "hi": None})
    assert "0.50: lab21-a" in bare and "[" not in bare
    assert "0.50 [0.40, 0.60]" in point_label(p, "hit", {"mean": 0.5, "lo": 0.4, "hi": 0.6})
