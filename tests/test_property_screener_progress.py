"""Property tests for the screener's pure parts: topic, style and difficulty selection under
the progress weighting, grade point validation, and the progress store's round trips.

Each property is checked against a brute-force definition written out here (aggregates,
partitions, the weighting formula) rather than against the implementation's own helpers.
"""

from __future__ import annotations

import json
import random
import sqlite3
import uuid
from collections import defaultdict
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from slop_academy.schemas import Grade, Question
from slop_academy.screener import progress
from slop_academy.screener.graph import (
    ScreenerGenerationError,
    _invalid_rubric_numbers,
    _tidy_grade,
    grade_answer,
)
from slop_academy.screener.progress import (
    DEMOTE_SCORE,
    PROMOTE_SCORE,
    ProgressStore,
    SessionOptions,
    TopicStats,
    next_level,
    record_answer,
    style_stats,
    topic_levels,
    topic_stats,
    topic_weight,
    weighted_style_choice,
    weighted_topic_choice,
)
from slop_academy.screener.styles import DEFAULT_LEVEL, LEVELS, STYLE_NAMES
from slop_academy.screener.topics import TOPIC_NAMES

SETTINGS = settings(
    max_examples=200, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
SLOW = settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

scores = st.integers(0, 5)
levels = st.sampled_from(LEVELS)
maybe_level = st.one_of(st.none(), levels)
seeds = st.integers(0, 2**32 - 1)
stat = st.builds(
    TopicStats,
    topic=st.just("x"),
    attempts=st.integers(0, 30),
    mean_score=st.one_of(st.none(), st.floats(0, 5)),
    last_score=st.one_of(st.none(), scores),
)


def stats_for(names) -> st.SearchStrategy[dict[str, TopicStats]]:
    return st.dictionaries(st.sampled_from(names), stat, max_size=len(names))


def nonempty_subset(names) -> st.SearchStrategy[list[str]]:
    return st.lists(st.sampled_from(names), min_size=1, unique=True).map(
        lambda picked: [n for n in names if n in picked]
    )


# -- topic and style weighting ---------------------------------------------------------------


@SETTINGS
@given(s=st.one_of(st.none(), stat))
def test_topic_weight_matches_its_formula_and_is_never_below_one(s):
    if s is None or s.attempts == 0:
        expected = 3.0
    else:
        mean = 2.5 if s.mean_score is None else s.mean_score
        expected = 1.0 + max(0.0, 5.0 - mean) * 0.6
    assert topic_weight(s) == pytest.approx(expected)
    assert topic_weight(s) >= 1.0


@SETTINGS
@given(a=st.floats(0, 5), b=st.floats(0, 5), attempts=st.integers(1, 30))
def test_a_weaker_mean_never_weighs_less(a, b, attempts):
    weak, strong = sorted((a, b))
    w = topic_weight(TopicStats("x", attempts, weak, None))
    assert w >= topic_weight(TopicStats("x", attempts, strong, None))


@SETTINGS
@given(stats=stats_for(TOPIC_NAMES), topics=nonempty_subset(TOPIC_NAMES), seed=seeds)
def test_topic_choice_stays_in_the_allowed_topics_and_is_seed_deterministic(stats, topics, seed):
    pick = weighted_topic_choice(stats, random.Random(seed), topics)
    assert pick in topics
    assert weighted_topic_choice(stats, random.Random(seed), topics) == pick


@SETTINGS
@given(
    stats=stats_for(STYLE_NAMES),
    styles=nonempty_subset(STYLE_NAMES),
    previous=st.one_of(st.none(), st.sampled_from(STYLE_NAMES)),
    seed=seeds,
)
def test_style_choice_never_repeats_the_previous_style_when_another_is_allowed(
    stats, styles, previous, seed
):
    pick = weighted_style_choice(stats, random.Random(seed), styles, previous=previous)
    assert pick in styles
    if set(styles) - {previous}:
        assert pick != previous
    assert weighted_style_choice(stats, random.Random(seed), styles, previous=previous) == pick


@SLOW
@given(stats=stats_for(STYLE_NAMES), previous=st.sampled_from(STYLE_NAMES), seed=seeds)
def test_every_other_style_keeps_a_chance(stats, previous, seed):
    rng = random.Random(seed)
    picks = {weighted_style_choice(stats, rng, previous=previous) for _ in range(400)}
    assert picks == set(STYLE_NAMES) - {previous}


# -- difficulty levels ---------------------------------------------------------------------


history_item = st.tuples(maybe_level, scores)


@SETTINGS
@given(history=st.lists(history_item, max_size=30), start=levels)
def test_the_level_moves_one_step_at_most_per_streak(history, start):
    level = next_level(history, start)
    assert level in LEVELS
    assert abs(LEVELS.index(level) - LEVELS.index(start)) <= len(history) // 2
    # Adding one answer moves the level by at most one step.
    for n in range(len(history)):
        a = LEVELS.index(next_level(history[:n], start))
        b = LEVELS.index(next_level(history[: n + 1], start))
        assert abs(a - b) <= 1


@SETTINGS
@given(history=st.lists(st.tuples(maybe_level, st.integers(2, 3)), max_size=30), start=levels)
def test_middling_scores_never_move_the_level(history, start):
    assert next_level(history, start) == start


@SETTINGS
@given(answers=st.lists(scores, max_size=30), start=levels)
def test_answers_asked_at_the_current_level_promote_and_demote_in_pairs(answers, start):
    """The screener asks each question at the topic's current level. Replaying that flow, a
    level changes exactly when the last two answers since the previous change were both
    strong (up) or both weak (down), clamped at the ends."""
    history: list[tuple[str, int]] = []
    level = start
    streak: list[int] = []
    for score in answers:
        history.append((level, score))
        new = next_level(history, start)
        streak.append(score)
        expected = level
        if len(streak) >= 2 and all(s >= PROMOTE_SCORE for s in streak[-2:]):
            expected = LEVELS[min(LEVELS.index(level) + 1, len(LEVELS) - 1)]
            streak = []
        elif len(streak) >= 2 and all(s <= DEMOTE_SCORE for s in streak[-2:]):
            expected = LEVELS[max(LEVELS.index(level) - 1, 0)]
            streak = []
        assert new == expected
        level = new


@SETTINGS
@given(history=st.lists(history_item, max_size=20))
def test_answers_without_a_difficulty_count_as_the_default_level(history):
    filled = [(d or DEFAULT_LEVEL, s) for d, s in history]
    assert next_level(history) == next_level(filled)


# -- grade point validation ------------------------------------------------------------------


point_numbers = st.lists(st.integers(-2, 8), max_size=8)


def a_grade(covered, missed, score=3, follow_up=None, citations=()) -> Grade:
    return Grade(
        score=score,
        summary="Fine.",
        covered=covered,
        missed=missed,
        feedback="Some notes.",
        model_answer="A model answer.",
        citations=list(citations),
        follow_up=follow_up,
    )


@SETTINGS
@given(covered=point_numbers, missed=point_numbers, points=st.integers(1, 5))
def test_rubric_numbers_are_rejected_iff_out_of_range_or_in_both_lists(covered, missed, points):
    problems = _invalid_rubric_numbers(a_grade(covered, missed), points)
    out_of_range = any(not 1 <= n <= points for n in covered + missed)
    in_both = bool(set(covered) & set(missed))
    assert bool(problems) == (out_of_range or in_both)
    assert len(problems) == out_of_range + in_both


@SETTINGS
@given(covered=point_numbers, missed=point_numbers, points=st.integers(1, 5))
def test_a_stored_grade_puts_every_point_in_exactly_one_list(covered, missed, points):
    tidy = _tidy_grade(a_grade(covered, missed), points, set())
    every = list(range(1, points + 1))
    assert tidy.covered == sorted(tidy.covered) and tidy.missed == sorted(tidy.missed)
    assert sorted(tidy.covered + tidy.missed) == every
    # Covered only when the grader said covered, in range, and not also missed.
    assert set(tidy.covered) == {n for n in covered if 1 <= n <= points} - set(missed)
    assert _invalid_rubric_numbers(tidy, points) == []


class ScriptedGrader:
    """A chat stand-in whose structured output replays raw JSON strings in order."""

    def __init__(self, payloads: list[str]) -> None:
        self.payloads = list(payloads)
        self.calls = 0

    def with_structured_output(self, schema, **_):
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda

        def respond(_messages):
            self.calls += 1
            content = self.payloads.pop(0)
            try:
                parsed, err = schema.model_validate_json(content), None
            except Exception as exc:
                parsed, err = None, exc
            return {"raw": AIMessage(content=content), "parsed": parsed, "parsing_error": err}

        return RunnableLambda(respond)


QUESTION = Question.model_validate(
    {
        "topic": "rag",
        "style": "technical",
        "prompt": "How does hybrid search work?",
        "rubric": [{"point": f"point {n}", "chunk_id": "c1"} for n in range(1, 4)],
    }
)

ANSWER = "Dense and sparse rankings are fused with reciprocal rank fusion."

grader_reply = st.fixed_dictionaries(
    {
        "score": st.integers(-2, 8),
        "covered": point_numbers,
        "missed": point_numbers,
    }
)


@SETTINGS
@given(replies=st.lists(grader_reply, min_size=3, max_size=3), retries=st.integers(0, 2))
def test_grading_retries_bad_numbers_and_scores_and_stores_a_valid_grade(replies, retries):
    # Every covered number comes with the answer itself as its quote, so only the numbers and
    # the score are wrong in the ways this test explores.
    payloads = [
        json.dumps(
            {
                **r,
                "evidence": [{"point": n, "quote": ANSWER} for n in r["covered"]],
                "summary": "s",
                "feedback": "f",
                "model_answer": "m",
                "citations": [],
            }
        )
        for r in replies
    ]
    chat = ScriptedGrader(payloads)

    def valid_schema(r):
        return 0 <= r["score"] <= 5

    def acceptable(r):
        return valid_schema(r) and not _invalid_rubric_numbers(
            a_grade(r["covered"], r["missed"]), 3
        )

    tried = replies[: retries + 1]
    first_ok = next((n for n, r in enumerate(tried) if acceptable(r)), None)
    if not any(valid_schema(r) for r in tried):
        with pytest.raises(ScreenerGenerationError):
            grade_answer(
                chat, QUESTION, [], ANSWER, topic="rag", style="technical", max_retries=retries
            )
        assert chat.calls == retries + 1
        return
    out = grade_answer(
        chat, QUESTION, [], ANSWER, topic="rag", style="technical", max_retries=retries
    )
    assert out.llm_calls == chat.calls == (first_ok + 1 if first_ok is not None else retries + 1)
    used = tried[first_ok] if first_ok is not None else [r for r in tried if valid_schema(r)][-1]
    covered = {n for n in used["covered"] if 1 <= n <= 3} - set(used["missed"])
    # The score never exceeds the share of rubric points covered (5 times it, rounded up), so
    # an answer with no rubric point covered scores 0, whatever score the grader gave.
    cap = -(-5 * len(covered) // 3)
    assert out.grade.score == min(used["score"], cap) and 0 <= out.grade.score <= 5
    assert out.grader_score == used["score"]
    assert sorted(out.grade.covered + out.grade.missed) == [1, 2, 3]
    assert not set(out.grade.covered) & set(out.grade.missed)


# -- progress store round trips ----------------------------------------------------------------


answer_row = st.fixed_dictionaries(
    {
        "session": st.sampled_from(["s1", "s2", "s3"]),
        "topic": st.sampled_from(TOPIC_NAMES[:4]),
        "style": st.sampled_from(STYLE_NAMES),
        "score": scores,
        "difficulty": maybe_level,
    }
)


def fresh_db(tmp_path: Path) -> Path:
    return tmp_path / f"progress-{uuid.uuid4().hex}.sqlite"


def brute_stats(rows: list[dict], key: str) -> dict[str, tuple[int, float, int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        grouped[r[key]].append(r["score"])
    return {k: (len(v), sum(v) / len(v), v[-1]) for k, v in grouped.items()}


@SLOW
@given(rows=st.lists(answer_row, max_size=25))
def test_recorded_answers_read_back_as_their_aggregates(tmp_path, rows):
    db = fresh_db(tmp_path)
    for n, r in enumerate(rows):
        record_answer(
            db,
            r["session"],
            r["topic"],
            r["style"],
            f"q{n}",
            r["score"],
            n + 1,
            99,
            when=1000.0 + n,
            difficulty=r["difficulty"],
        )
    for got, key in ((topic_stats(db), "topic"), (style_stats(db), "style")):
        expected = brute_stats(rows, key)
        assert set(got) == set(expected)
        for k, (count, mean, last) in expected.items():
            assert got[k].attempts == count
            assert got[k].mean_score == pytest.approx(mean)
            assert got[k].last_score == last
    histories: dict[str, list] = defaultdict(list)
    for r in rows:
        histories[r["topic"]].append((r["difficulty"], r["score"]))
    expected_levels = {t: next_level(h) for t, h in histories.items()}
    assert topic_levels(db) == expected_levels
    assert {t: s.level for t, s in topic_stats(db).items()} == expected_levels
    trend = progress.session_trend(db)
    assert {sid: n for sid, _, _, n in trend} == {
        s: c for s, (c, _, _) in brute_stats(rows, "session").items()
    }
    assert [t[1] for t in trend] == sorted(t[1] for t in trend)


options = st.builds(
    SessionOptions,
    topics=st.lists(st.sampled_from(TOPIC_NAMES), unique=True).map(tuple),
    styles=st.lists(st.sampled_from(STYLE_NAMES), unique=True).map(tuple),
    difficulty=st.sampled_from(("auto", *LEVELS)),
    questions=st.sampled_from(("generate", "bank")),
)


@SETTINGS
@given(opts=options)
def test_session_options_round_trip_through_their_dict(opts):
    assert SessionOptions.from_dict(opts.to_dict()) == opts
    assert SessionOptions.from_dict(json.loads(json.dumps(opts.to_dict()))) == opts


@SLOW
@given(
    sessions=st.lists(st.tuples(st.integers(1, 10), options), min_size=1, max_size=5),
    progress_steps=st.lists(st.integers(1, 12), max_size=6),
)
def test_the_session_registry_round_trips(tmp_path, sessions, progress_steps):
    db = fresh_db(tmp_path)
    store = ProgressStore(db)
    try:
        ids = [f"sess-{n}" for n in range(len(sessions))]
        for sid, (target, opts) in zip(ids, sessions, strict=True):
            store.start_session(sid, target, opts)
        for sid, (target, opts) in zip(ids, sessions, strict=True):
            info = store.get_session(sid)
            assert info is not None
            assert (info.session_id, info.questions_target, info.questions_asked) == (
                sid,
                target,
                0,
            )
            assert info.options == opts and info.status == "active" and not info.done
        assert {s.session_id for s in store.list_sessions()} == set(ids)
        assert store.get_session("no-such-session") is None

        # Recording answers advances the first session; it is done once asked reaches target.
        sid, (target, _) = ids[0], sessions[0]
        for asked in progress_steps:
            record_answer(db, sid, "rag", "technical", "q", 3, asked, target)
            info = store.get_session(sid)
            assert info.questions_asked == asked
            assert info.done == (asked >= target)
    finally:
        store.close()


@SLOW
@given(rows=st.lists(st.tuples(st.sampled_from(TOPIC_NAMES[:3]), scores), max_size=12))
def test_a_database_from_before_styles_and_difficulty_keeps_its_history(tmp_path, rows):
    db = fresh_db(tmp_path)
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
            topic TEXT NOT NULL, style TEXT NOT NULL, question TEXT NOT NULL,
            score INTEGER NOT NULL CHECK (score BETWEEN 0 AND 5), created_at REAL NOT NULL);
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY, questions_target INTEGER NOT NULL,
            questions_asked INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'active',
            created_at REAL NOT NULL, updated_at REAL NOT NULL);
        INSERT INTO sessions VALUES ('old', 3, 0, 'active', 1.0, 1.0);
        """
    )
    conn.executemany(
        "INSERT INTO answers (session_id, topic, style, question, score, created_at) "
        "VALUES ('old', ?, 'technical', 'q', ?, ?)",
        [(t, s, float(n)) for n, (t, s) in enumerate(rows)],
    )
    conn.commit()
    conn.close()

    store = ProgressStore(db)
    try:
        info = store.get_session("old")
        assert info is not None and info.options == SessionOptions()
    finally:
        store.close()
    stats = topic_stats(db)
    expected = brute_stats([{"topic": t, "score": s} for t, s in rows], "topic")
    assert {t: s.attempts for t, s in stats.items()} == {t: c for t, (c, _, _) in expected.items()}
    histories: dict[str, list] = defaultdict(list)
    for t, s in rows:
        histories[t].append((DEFAULT_LEVEL, s))
    assert topic_levels(db) == {t: next_level(h) for t, h in histories.items()}


def test_record_answer_rejects_a_score_out_of_range(tmp_path):
    db = fresh_db(tmp_path)
    for bad in (-1, 6):
        with pytest.raises(sqlite3.IntegrityError):
            record_answer(db, "s", "rag", "technical", "q", bad, 1, 1)
    assert topic_stats(db) == {}
