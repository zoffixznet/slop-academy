"""Question styles, difficulty levels, session restrictions, and compatibility with progress
databases and checkpoints written before any of them existed. Fakes only."""

from __future__ import annotations

import itertools
import random
import re
import sqlite3
import typing

import pytest
from qdrant_client import QdrantClient

from slop_academy.runtime import build_runtime
from slop_academy.schemas import Question
from slop_academy.screener import progress
from slop_academy.screener.graph import build_graph, screener_context, session_config
from slop_academy.screener.progress import (
    ProgressStore,
    SessionOptions,
    TopicStats,
    next_level,
    record_answer,
    topic_stats,
    weighted_style_choice,
)
from slop_academy.screener.session import (
    PendingPrompt,
    ScreenerError,
    ScreenerSession,
    _grade_feedback,
    render_prompt,
    render_summary,
    run_scripted,
    session_options,
)
from slop_academy.screener.styles import LEVELS, STYLE_NAMES, STYLES, get_style
from slop_academy.screener.topics import TOPICS, get_topic
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents
from test_screener import DocGroundedChat

_DOC_PATH = re.compile(r'<doc id="[^"]+" source="[^"]+" section="[^"]*"( path="([^"]+)")?>')


def _system(messages) -> str:
    return messages[0].content


# -- the style bank --------------------------------------------------------------------------


def test_every_style_has_its_own_question_rubric_and_grading_text():
    assert STYLE_NAMES == ("recruiter", "technical", "debugging", "design", "code-reading")
    for style in STYLES:
        assert style.ask and style.rubric and style.grade
    assert len({s.ask for s in STYLES}) == len(STYLES)
    assert len({s.grade for s in STYLES}) == len(STYLES)
    # The Question schema the model fills in accepts exactly these styles.
    allowed = typing.get_args(Question.model_fields["style"].annotation)
    assert allowed == STYLE_NAMES
    with pytest.raises(KeyError):
        get_style("haiku")


def test_new_topics_exist_and_code_reading_needs_code():
    for name in ("tracing", "vram", "mcp", "multi-agent", "agent-memory", "streaming"):
        assert get_topic(name).hint
    assert get_topic("mcp").supports("design")
    assert not get_topic("mcp").supports("code-reading")
    assert get_topic("tracing").supports("code-reading")
    assert all(t.supports(s) for t in TOPICS for s in STYLE_NAMES if s != "code-reading")


# -- difficulty levels -----------------------------------------------------------------------


def test_two_strong_answers_promote_and_two_weak_ones_demote():
    assert next_level([]) == "intermediate"
    assert next_level([("intermediate", 5)]) == "intermediate"
    assert next_level([("intermediate", 4), ("intermediate", 5)]) == "advanced"
    assert next_level([("intermediate", 1), ("intermediate", 0)]) == "basic"
    # a middling score breaks a streak
    assert next_level([("intermediate", 5), ("intermediate", 3), ("intermediate", 5)]) == (
        "intermediate"
    )
    # capped at both ends
    assert next_level([("advanced", 5)] * 6) == "advanced"
    assert next_level([("basic", 0)] * 6) == "basic"


def test_answers_below_the_level_do_not_promote_and_old_answers_count_as_intermediate():
    # strong answers to basic questions say nothing about intermediate ones
    assert next_level([("basic", 5), ("basic", 5)]) == "intermediate"
    # weak answers to advanced questions do not push an intermediate topic down
    assert next_level([("advanced", 0), ("advanced", 0)]) == "intermediate"
    # answers recorded before difficulty existed (None) count as intermediate
    assert next_level([(None, 5), (None, 4)]) == "advanced"
    assert next_level([(None, 4), ("advanced", 5), ("advanced", 5)]) == "advanced"


def test_topic_stats_report_each_topics_level(tmp_path):
    db = tmp_path / "progress.db"
    for score in (5, 4):
        record_answer(db, "s", "rag", "technical", "q", score, 1, 9, difficulty="intermediate")
    record_answer(db, "s", "evals", "technical", "q", 2, 1, 9, difficulty="intermediate")
    stats = topic_stats(db)
    assert stats["rag"].level == "advanced"
    assert stats["evals"].level == "intermediate"


# -- style weighting -------------------------------------------------------------------------


def test_style_choice_never_repeats_the_previous_style_and_prefers_weak_ones():
    rng = random.Random(7)
    picks = [weighted_style_choice({}, rng, previous="design") for _ in range(200)]
    assert "design" not in picks and set(picks) == set(STYLE_NAMES) - {"design"}
    # with only one style allowed it is picked even if it was the previous one
    assert weighted_style_choice({}, rng, ["design"], previous="design") == "design"
    stats = {
        "recruiter": TopicStats("recruiter", 10, 5.0, 5),
        "debugging": TopicStats("debugging", 10, 0.5, 0),
    }
    counts = dict.fromkeys(STYLE_NAMES, 0)
    for _ in range(2000):
        counts[weighted_style_choice(stats, rng)] += 1
    assert counts["debugging"] > counts["recruiter"]


# -- session restrictions ---------------------------------------------------------------------


def test_session_options_are_validated():
    opts = session_options(["rag", "rag"], ["design"], "advanced")
    assert opts == SessionOptions(topics=("rag",), styles=("design",), difficulty="advanced")
    assert session_options() == SessionOptions()
    for bad in (
        lambda: session_options(["cobol"]),
        lambda: session_options(styles=["haiku"]),
        lambda: session_options(difficulty="nightmare"),
        # MCP has no code in the repository, so it cannot be a code-reading question
        lambda: session_options(["mcp"], ["code-reading"]),
    ):
        with pytest.raises(ScreenerError):
            bad()


def test_a_debugging_session_at_a_fixed_difficulty_uses_its_rubric_and_records_the_level(
    runtime,
):
    model = DocGroundedChat(score=4)
    opts = session_options(["langgraph"], ["debugging"], "advanced")
    summary = run_scripted(
        runtime,
        ["Hybrid search fuses dense and sparse rankings."],
        questions=1,
        model=model,
        options=opts,
    )
    g = summary.questions[0]
    assert (g.topic, g.style, g.difficulty) == ("langgraph", "debugging", "advanced")
    ask, grade = _system(model.seen[0]), _system(model.seen[1])
    assert get_style("debugging").ask in ask and "Difficulty: advanced" in ask
    assert get_style("debugging").rubric in ask
    assert get_style("debugging").grade in grade and "This is an advanced question" in grade
    assert get_style("technical").grade not in grade
    assert "[langgraph/debugging/advanced] 4/5" in render_summary(summary)

    conn = sqlite3.connect(runtime.settings.progress_db)
    try:
        rows = conn.execute("SELECT topic, style, difficulty FROM answers").fetchall()
    finally:
        conn.close()
    assert rows == [("langgraph", "debugging", "advanced")]


def test_auto_difficulty_follows_the_topics_level(runtime):
    db = runtime.settings.progress_db
    for _ in range(2):
        record_answer(db, "old", "rag", "technical", "q", 5, 1, 9, difficulty="intermediate")
    model = DocGroundedChat()
    session = ScreenerSession(runtime, model=model)
    try:
        sid = session.start(1, session_options(["rag"], ["design"]))
        pending = session.pending(sid)
    finally:
        session.close()
    assert isinstance(pending, PendingPrompt)
    assert (pending.topic, pending.style, pending.difficulty) == ("rag", "design", "advanced")
    assert "[rag / design / advanced] question 1/1" in render_prompt(pending)
    assert "Difficulty: advanced" in _system(model.seen[0])


def test_a_session_mixes_styles_without_repeating_one_back_to_back(runtime):
    model = DocGroundedChat()
    summary = run_scripted(
        runtime,
        [
            "A checkpointer saves graph state per thread.",
            "Structured output validates replies against a schema.",
            "Guardrails redact PII and block prompt injection.",
            "Tracing records spans with timings per step.",
        ],
        questions=4,
        model=model,
    )
    styles = [q.style for q in summary.questions]
    assert all(a != b for a, b in itertools.pairwise(styles))
    assert all(q.difficulty in LEVELS for q in summary.questions)


def test_a_code_reading_fallback_after_a_technical_question_picks_another_style(
    runtime, monkeypatch
):
    # The fixture corpus has no code for the tracing topic, so a code-reading pick falls back
    # to a documentation style. Straight after a technical question that must not be technical.
    picks = iter(["technical", "code-reading"])
    real = progress.weighted_style_choice

    def scripted(stats, rng, styles, previous=None):
        return next(picks, None) or real(stats, rng, styles, previous=previous)

    monkeypatch.setattr(progress, "weighted_style_choice", scripted)
    opts = session_options(["tracing"], ["technical", "code-reading", "design"])
    summary = run_scripted(
        runtime,
        [
            "Hybrid search fuses dense and sparse rankings.",
            "A checkpointer saves graph state per thread.",
        ],
        questions=2,
        model=DocGroundedChat(),
        options=opts,
    )
    assert [q.style for q in summary.questions] == ["technical", "design"]


# -- code-reading ------------------------------------------------------------------------------


def test_code_reading_questions_are_grounded_in_repository_code(runtime):
    model = DocGroundedChat()
    opts = session_options(["rag"], ["code-reading"])
    summary = run_scripted(
        runtime, ["it fuses two rankings"], questions=1, model=model, options=opts
    )
    g = summary.questions[0]
    assert g.style == "code-reading"
    ask = _system(model.seen[0])
    docs = _DOC_PATH.findall(ask)
    assert docs and all(".py:L" in path for _, path in docs)
    assert get_style("code-reading").ask in ask
    assert get_style("code-reading").grade in _system(model.seen[1])
    # the question names where the code lives, so the candidate can open it
    assert re.search(r"Code: \S+\.py:L\d+", g.prompt)
    assert g.sources and all(".py" in s.path for s in g.sources)


def test_code_reading_falls_back_to_technical_when_no_code_is_indexed(settings, fixture_docs):
    docs = [d for d in fixture_docs if not d.path.endswith(".py")]
    rt = build_runtime(
        settings, client=QdrantClient(":memory:"), dense=HashEmbedder(), sparse=HashingBM25()
    )
    try:
        ingest_documents(docs, rt.store, rt.dense, rt.sparse)
        model = DocGroundedChat()
        opts = session_options(["rag"], ["code-reading"])
        summary = run_scripted(
            rt,
            ["Structured output validates replies against a schema."],
            questions=1,
            model=model,
            options=opts,
        )
    finally:
        rt.close()
    assert summary.questions[0].style == "technical"
    assert get_style("technical").ask in _system(model.seen[0])


# -- compatibility with data written before styles and difficulty -------------------------------


_OLD_SCHEMA = """
CREATE TABLE answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    style TEXT NOT NULL,
    question TEXT NOT NULL,
    score INTEGER NOT NULL CHECK (score BETWEEN 0 AND 5),
    created_at REAL NOT NULL
);
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    questions_target INTEGER NOT NULL,
    questions_asked INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


def _old_progress_db(path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(_OLD_SCHEMA)
    conn.executemany(
        "INSERT INTO answers (session_id, topic, style, question, score, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [("old", "rag", "recruiter", "q1", 5, 1.0), ("old", "rag", "technical", "q2", 4, 2.0)],
    )
    conn.execute(
        "INSERT INTO sessions VALUES ('legacy', 2, 0, 'active', 1.0, 1.0)",
    )
    conn.commit()
    conn.close()


def test_an_old_progress_database_is_migrated_and_keeps_its_history(runtime):
    db = runtime.settings.progress_db
    _old_progress_db(db)
    stats = topic_stats(db)
    assert stats["rag"].attempts == 2 and stats["rag"].mean_score == 4.5
    assert stats["rag"].level == "advanced"  # two strong answers, counted as intermediate
    assert progress.style_stats(db)["recruiter"].attempts == 1

    store = ProgressStore(db)
    try:
        info = store.get_session("legacy")
    finally:
        store.close()
    assert info is not None and info.options == SessionOptions()

    # The legacy session (no stored options) runs with every topic and style allowed.
    model = DocGroundedChat()
    summary = run_scripted(
        runtime,
        [
            "Guardrails redact PII and block prompt injection.",
            "Tracing records spans with timings per step.",
        ],
        questions=2,
        session_id="legacy",
        model=model,
    )
    assert len(summary.questions) == 2
    assert topic_stats(db)["rag"].attempts >= 2


def test_a_checkpoint_from_before_styles_existed_still_runs(runtime):
    """An old session's state has no options or difficulty: the graph fills in defaults."""
    store = ProgressStore(runtime.settings.progress_db)
    try:
        store.start_session("pre-styles", 1)
    finally:
        store.close()
    graph, conn = build_graph(runtime.settings)
    try:
        config = session_config("pre-styles")
        result = graph.invoke(
            {
                "session_id": "pre-styles",
                "questions_target": 1,
                "questions_asked": 0,
                "history": [],
            },
            config,
            context=screener_context(runtime, DocGroundedChat()),
            version="v2",
        )
        assert result.interrupts[0].value["difficulty"] in LEVELS
    finally:
        conn.close()


def test_entries_and_prompts_without_a_difficulty_still_render():
    entry = {
        "topic": "rag",
        "style": "technical",
        "prompt": "What is RRF?",
        "score": 4,
        "summary": "Good.",
        "covered": [],
        "missed": [],
        "feedback": "",
        "model_answer": "",
        "sources": [],
    }
    g = _grade_feedback(entry)
    assert g.difficulty is None
    prompt = ScreenerSession._prompt_from_payload(
        {
            "kind": "question",
            "topic": "rag",
            "style": "recruiter",
            "prompt": "Tell me about RRF.",
            "question_index": 1,
            "questions_target": 2,
        }
    )
    assert prompt.difficulty is None
    assert "[rag / recruiter] question 1/2" in render_prompt(prompt)


def test_progress_overview_includes_levels_and_styles(settings):
    from slop_academy.services import progress_overview

    record_answer(settings.progress_db, "s", "rag", "design", "q", 3, 1, 1, difficulty="basic")
    o = progress_overview(settings)
    assert o["levels"]["rag"] == "intermediate" and o["levels"]["mcp"] == "intermediate"
    assert o["styles"]["design"]["attempts"] == 1 and o["styles"]["debugging"] is None
    assert "level" not in o["styles"]["design"]
    assert o["topics"]["rag"]["level"] == "intermediate"


def test_cli_progress_shows_levels_and_styles_and_screener_rejects_bad_options():
    from typer.testing import CliRunner

    from slop_academy.cli import app
    from slop_academy.config import Settings

    db = Settings().progress_db
    for _ in range(2):
        record_answer(db, "s", "vram", "design", "q", 5, 1, 2, difficulty="intermediate")
    result = CliRunner().invoke(app, ["progress"])
    assert result.exit_code == 0, result.output
    assert "level" in result.output and "question style" in result.output
    vram_row = next(line for line in result.output.splitlines() if " vram " in line)
    assert "advanced" in vram_row

    bad = CliRunner().invoke(app, ["screener", "--style", "haiku"])
    assert isinstance(bad.exception, ScreenerError)
    assert "unknown question style" in str(bad.exception)
