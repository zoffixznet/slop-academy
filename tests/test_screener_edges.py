"""Screener edges: grades rendered with parts missing, prompts after follow-ups, summaries,
level and style validation, the question bank's lookups and answer counts, sessions stored
by older versions, and feedback for grades checkpointed before rubric points were numbered."""

from __future__ import annotations

import os
import sqlite3
import time

import pytest

from slop_academy.screener import bank, progress
from slop_academy.screener.graph import _feedback_entry
from slop_academy.screener.session import (
    GradeFeedback,
    GradePoint,
    GradeSource,
    PendingPrompt,
    SessionSummary,
    render_grade,
    render_prompt,
    render_summary,
)
from slop_academy.screener.styles import check_level, get_style


def grade(**over) -> GradeFeedback:
    base = dict(
        topic="rag",
        style="recruiter",
        prompt="What is hybrid search?\nSecond line.",
        score=3,
        summary="Partly there.",
        covered=[],
        missed=[],
        notes="",
        model_answer="",
    )
    return GradeFeedback(**{**base, **over})


# --- rendering ------------------------------------------------------------------------------


def test_a_bare_grade_renders_placeholders_and_nothing_optional():
    text = render_grade(grade(follow_up="Why RRF?"))
    assert "covered:\n  (nothing yet)\nmissed:\n  (nothing)" in text
    assert "follow-up: Why RRF?" in text and "your reply" not in text
    for absent in ("model answer:", "sources:", "grader notes:"):
        assert absent not in text


def test_a_full_grade_renders_every_part_in_order():
    g = grade(
        covered=[GradePoint("Dense plus sparse", 1)],
        missed=[GradePoint("Fusion by rank", None)],
        notes="Thin on fusion.",
        model_answer="Combine BM25 and vectors with RRF.",
        answer_sources=[1, 2],
        sources=[
            GradeSource(1, "aaa111", quote="hybrid", source="qdrant", path="h.md", heading="H"),
            GradeSource(2, "bbb222"),
        ],
        follow_up="Why RRF?",
        follow_up_answer="Scores are not comparable.",
    )
    text = render_grade(g)
    assert "  + Dense plus sparse [1]" in text and "  - Fusion by rank\n" in text
    assert "your reply: Scores are not comparable." in text
    assert "model answer: Combine BM25 and vectors with RRF. [1] [2]" in text
    assert '  [1] qdrant:h.md > H\n      "hybrid"' in text
    assert "  [2] bbb222" in text  # no source name: the chunk id stands in
    assert text.index("model answer") < text.index("sources:") < text.index("grader notes")
    assert "follow-up" not in render_grade(g, show_follow_up=False)


def test_prompts_show_the_previous_grade_once():
    with_follow_up = grade(follow_up="Why RRF?")
    follow_up = PendingPrompt("follow_up", "rag", "recruiter", "Why RRF?", 1, 2, with_follow_up)
    text = render_prompt(follow_up)
    assert text.startswith("score: 3/5") and "[rag / recruiter] follow-up" in text
    # The next question after a follow-up does not repeat the grade already shown.
    nxt = PendingPrompt("question", "rag", "design", "Design X.", 2, 2, with_follow_up, "basic")
    assert render_prompt(nxt) == "[rag / design / basic] question 2/2\nDesign X."
    plain = PendingPrompt("question", "rag", "design", "Design X.", 2, 2, grade())
    assert render_prompt(plain).startswith("score: 3/5")


def test_summary_without_scores_and_with_a_follow_up_last():
    last = grade(follow_up="Why?", prompt="")
    text = render_summary(SessionSummary("s1", [last], None))
    assert not text.startswith("score:")  # shown before its follow-up already
    assert "mean score" not in text and "- [rag/recruiter] 3/5: " in text
    empty = render_summary(SessionSummary("s2", [], None))
    assert empty == "session complete: 0 question(s)"


def test_levels_and_styles_are_validated():
    assert check_level("advanced") == "advanced"
    with pytest.raises(KeyError, match="unknown difficulty 'expert'"):
        check_level("expert")
    with pytest.raises(KeyError, match="unknown question style 'essay'"):
        get_style("essay")


# --- the question bank ----------------------------------------------------------------------


def test_bank_lookup_by_id(tmp_path):
    shipped = bank.load_bank()
    first = shipped.questions[0]
    assert shipped.get(first.id) is first
    with pytest.raises(KeyError):
        shipped.get("no-such-question")


def test_cached_bank_rereads_a_changed_file_and_reports_a_missing_one(tmp_path):
    src = bank.bank_path(None).read_text(encoding="utf-8")
    p = tmp_path / "bank.yaml"
    p.write_text(src, encoding="utf-8")
    first = bank.cached_bank(p)
    assert bank.cached_bank(p) is first  # unchanged file: the cached copy
    p.write_text(src, encoding="utf-8")
    later = time.time() + 5
    os.utime(p, (later, later))
    assert bank.cached_bank(p) is not first
    p.unlink()
    with pytest.raises(bank.QuestionBankError, match="question bank not found"):
        bank.cached_bank(p)


def test_answer_counts_survive_a_missing_or_foreign_database(tmp_path):
    assert bank.asked_counts(tmp_path / "none.db") == {}
    foreign = tmp_path / "foreign.db"
    sqlite3.connect(foreign).close()  # exists, but has no answers table yet
    assert bank.asked_counts(foreign) == {}
    db = tmp_path / "progress.db"
    asked = (("What is RRF?", 3), ("What is RRF?", 4), ("What is HyDE?", 2))
    for i, (q, score) in enumerate(asked, 1):
        progress.record_answer(db, "s1", "rag", "recruiter", q, score, i, len(asked))
    assert bank.asked_counts(db) == {"What is RRF?": 2, "What is HyDE?": 1}


# --- sessions stored by older versions --------------------------------------------------------


def test_sessions_with_missing_or_unreadable_options_use_the_defaults(tmp_path):
    db = tmp_path / "progress.db"
    store = progress.ProgressStore(db)
    try:
        store.start_session("new", 3, progress.SessionOptions(topics=("rag",)))
        store.start_session("old", 2)
        store.start_session("bad", 1)
        store.conn.execute("UPDATE sessions SET options = NULL WHERE session_id = 'old'")
        store.conn.execute("UPDATE sessions SET options = '{not json' WHERE session_id = 'bad'")
        store.conn.commit()
        assert store.get_session("new").options.topics == ("rag",)
        default = progress.SessionOptions()
        assert store.get_session("old").options == default
        assert store.get_session("bad").options == default
        assert {s.session_id for s in store.list_sessions()} == {"new", "old", "bad"}
        assert store.get_session("missing") is None
    finally:
        store.close()


def test_stats_carry_the_most_recent_score(tmp_path):
    db = tmp_path / "progress.db"
    for i, score in enumerate((1, 5, 2), 1):
        progress.record_answer(db, "s1", "rag", "design", "q", score, i, 3)
    stats = progress.ProgressStore(db).topic_stats()["rag"]
    assert stats.attempts == 3 and stats.last_score == 2
    assert progress.style_stats(db)["design"].last_score == 2


# --- feedback for grades checkpointed before rubric points were numbered ---------------------


def test_feedback_reads_numbered_and_prose_rubric_points():
    cid, other = "abcdef123456", "fedcba654321"
    state = {
        "topic": "rag",
        "style": "recruiter",
        "difficulty": None,
        "question": {
            "prompt": "Why fuse rankings?",
            "rubric": [{"point": "Scores are not comparable", "chunk_id": cid}],
        },
        "retrieved": [
            {"chunk": {"id": cid, "source": "qdrant", "path": "h.md", "heading": "H", "text": "t"}}
        ],
        "grade": {
            "score": 4,
            "summary": "",
            "covered": [1, f"Ranks fused (chunk_id: {cid})", 7],
            "missed": ["Mentions k without an id", f"Unknown source (chunk_id: {other})"],
            "citations": [{"chunk_id": cid, "quote": "fuse"}, {"chunk_id": other}],
            "feedback": "Solid answer. More on k next time.",
            "model_answer": "Fuse by rank.",
        },
    }
    entry = _feedback_entry(state)
    # Point 7 is out of range and is dropped; prose points keep their text without the id.
    assert entry["covered"] == [
        {"point": "Scores are not comparable", "source": 1},
        {"point": "Ranks fused", "source": 1},
    ]
    assert entry["missed"][0] == {"point": "Mentions k without an id", "source": None}
    assert entry["missed"][1]["source"] is None  # an id outside the retrieved chunks
    assert entry["answer_sources"] == [1]
    assert [s["chunk_id"] for s in entry["sources"]] == [cid]
    assert entry["sources"][0]["quote"] == "fuse"
    assert entry["summary"] == "Solid answer. More on k next time."
