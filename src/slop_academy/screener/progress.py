"""Screener progress: one SQLite row per graded answer, aggregated per topic so the next
question can be weighted toward weak spots, plus a light session registry for the CLI.

Each answer also records the question's difficulty. The per-topic level (`topic_levels`) is
derived from that history, so the screener asks harder questions on a topic once the answers
are consistently strong and easier ones after repeated misses.

Databases written before styles and difficulty existed are migrated in place on open: the new
columns are added as nullable, and an answer without a difficulty counts as intermediate.

Kept dependency-free (stdlib sqlite3 only) and easy to reason about: every write helper opens
a short-lived connection, so nothing here needs to coordinate with the graph's own checkpointer
connection or worry about being called from more than one place at a time.
"""

from __future__ import annotations

import json
import random
import sqlite3
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .styles import DEFAULT_LEVEL, LEVELS, STYLE_NAMES
from .topics import TOPIC_NAMES

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    style TEXT NOT NULL,
    question TEXT NOT NULL,
    score INTEGER NOT NULL CHECK (score BETWEEN 0 AND 5),
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_answers_topic ON answers(topic);
CREATE INDEX IF NOT EXISTS idx_answers_session ON answers(session_id);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    questions_target INTEGER NOT NULL,
    questions_asked INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


# Columns added after the first release, as (table, column, type). Added on open when missing,
# so an existing progress database keeps working and keeps its history.
_ADDED_COLUMNS = (
    ("answers", "difficulty", "TEXT"),
    ("sessions", "options", "TEXT"),
)


def _migrate(conn: sqlite3.Connection) -> None:
    for table, column, kind in _ADDED_COLUMNS:
        have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column not in have:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    _migrate(conn)
    conn.commit()
    return conn


@dataclass(frozen=True)
class TopicStats:
    """Aggregates for one topic (or, from `style_stats`, one question style)."""

    topic: str
    attempts: int
    mean_score: float | None
    last_score: int | None
    level: str = DEFAULT_LEVEL  # the difficulty the next question on this topic is asked at


@dataclass(frozen=True)
class SessionOptions:
    """What a session is restricted to. Empty tuples mean "everything"; difficulty "auto"
    means each topic's own level from `topic_levels`. `questions` is where questions come
    from: "generate" (written by the model from retrieved docs) or "bank" (the hand-written
    question bank)."""

    topics: tuple[str, ...] = ()
    styles: tuple[str, ...] = ()
    difficulty: str = "auto"
    questions: str = "generate"

    def to_dict(self) -> dict[str, Any]:
        return {
            "topics": list(self.topics),
            "styles": list(self.styles),
            "difficulty": self.difficulty,
            "questions": self.questions,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> SessionOptions:
        raw = raw or {}
        return cls(
            topics=tuple(raw.get("topics") or ()),
            styles=tuple(raw.get("styles") or ()),
            difficulty=raw.get("difficulty") or "auto",
            questions=raw.get("questions") or "generate",
        )


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    questions_target: int
    questions_asked: int
    status: str
    created_at: float
    updated_at: float
    options: SessionOptions = field(default_factory=SessionOptions)

    @property
    def done(self) -> bool:
        return self.status == "done"


def _session_info(row: tuple) -> SessionInfo:
    *base, options = row
    try:
        parsed = json.loads(options) if options else None
    except ValueError:
        parsed = None
    return SessionInfo(*base, options=SessionOptions.from_dict(parsed))


# -- difficulty levels --------------------------------------------------------------------------

# Two strong answers in a row at (or above) the current level move a topic up a level; two weak
# answers in a row at (or below) it move it down. A middling score resets both streaks, so one
# lucky or unlucky answer never moves the level on its own.
PROMOTE_SCORE = 4
DEMOTE_SCORE = 1
STREAK = 2


def next_level(history: Iterable[tuple[str | None, int]], start: str = DEFAULT_LEVEL) -> str:
    """The level to ask a topic at next, from its (difficulty, score) answers, oldest first.
    An answer with no recorded difficulty counts as `DEFAULT_LEVEL`. Pure, for testing."""
    level = LEVELS.index(start)
    up = down = 0
    for difficulty, score in history:
        asked = LEVELS.index(difficulty) if difficulty in LEVELS else LEVELS.index(DEFAULT_LEVEL)
        if score >= PROMOTE_SCORE and asked >= level:
            up, down = up + 1, 0
        elif score <= DEMOTE_SCORE and asked <= level:
            up, down = 0, down + 1
        else:
            up = down = 0
        if up >= STREAK:
            level, up = min(level + 1, len(LEVELS) - 1), 0
        elif down >= STREAK:
            level, down = max(level - 1, 0), 0
    return LEVELS[level]


def topic_levels(path: Path) -> dict[str, str]:
    """The current level of every topic that has an answer."""
    conn = _connect(path)
    try:
        rows = conn.execute("SELECT topic, difficulty, score FROM answers ORDER BY id").fetchall()
    finally:
        conn.close()
    history: dict[str, list[tuple[str | None, int]]] = {}
    for topic, difficulty, score in rows:
        history.setdefault(topic, []).append((difficulty, score))
    return {topic: next_level(h) for topic, h in history.items()}


# -- read/write helpers used directly by the graph nodes -------------------------------------


def _grouped_stats(path: Path, column: str) -> dict[str, TopicStats]:
    conn = _connect(path)
    try:
        rows = conn.execute(
            f"SELECT {column}, COUNT(*), AVG(score) FROM answers GROUP BY {column}"
        ).fetchall()
        stats = {key: TopicStats(key, count, mean, None) for key, count, mean in rows}
        for key in stats:
            row = conn.execute(
                f"SELECT score FROM answers WHERE {column} = ? ORDER BY id DESC LIMIT 1", (key,)
            ).fetchone()
            if row is not None:
                stats[key] = TopicStats(key, stats[key].attempts, stats[key].mean_score, row[0])
        return stats
    finally:
        conn.close()


def topic_stats(path: Path) -> dict[str, TopicStats]:
    """Attempt count, mean score, most recent score and current level for every topic that
    has an answer."""
    stats = _grouped_stats(path, "topic")
    levels = topic_levels(path)
    return {
        t: TopicStats(s.topic, s.attempts, s.mean_score, s.last_score, levels[t])
        for t, s in stats.items()
    }


def style_stats(path: Path) -> dict[str, TopicStats]:
    """The same aggregates per question style (the `level` field is unused here)."""
    return _grouped_stats(path, "style")


def session_trend(path: Path) -> list[tuple[str, float, float, int]]:
    """(session id, first answer time, mean score, answers) per session, oldest first."""
    conn = _connect(path)
    try:
        return conn.execute(
            "SELECT session_id, MIN(created_at), AVG(score), COUNT(*) FROM answers "
            "GROUP BY session_id ORDER BY MIN(created_at)"
        ).fetchall()
    finally:
        conn.close()


def record_answer(
    path: Path,
    session_id: str,
    topic: str,
    style: str,
    question: str,
    score: int,
    questions_asked: int,
    questions_target: int,
    when: float | None = None,
    difficulty: str | None = None,
) -> None:
    """Persist one graded answer and advance the session's progress counter/status."""
    ts = when if when is not None else time.time()
    conn = _connect(path)
    try:
        conn.execute(
            "INSERT INTO answers "
            "(session_id, topic, style, question, score, created_at, difficulty) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session_id, topic, style, question, score, ts, difficulty),
        )
        status = "done" if questions_asked >= questions_target else "active"
        conn.execute(
            "UPDATE sessions SET questions_asked = ?, status = ?, updated_at = ? "
            "WHERE session_id = ?",
            (questions_asked, status, ts, session_id),
        )
        conn.commit()
    finally:
        conn.close()


def answers_recorded(path: Path, session_id: str) -> int:
    """How many graded answers the progress database holds for one session."""
    conn = _connect(path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM answers WHERE session_id = ?", (session_id,)
        ).fetchone()
    finally:
        conn.close()
    return row[0]


def total_answers(path: Path) -> int:
    """How many graded answers the progress database holds across every session."""
    conn = _connect(path)
    try:
        row = conn.execute("SELECT COUNT(*) FROM answers").fetchone()
    finally:
        conn.close()
    return row[0]


# -- weighted topic choice -------------------------------------------------------------------


def topic_weight(stats: TopicStats | None) -> float:
    """A topic's chance of being picked next. Untried topics get a fixed 3.0; a tried topic
    gets 1 + 0.6 per point its mean is below 5, so a topic with a mean under about 1.7 outranks
    an untried one. Never zero, so every topic keeps some chance of coming up."""
    floor = 1.0
    if stats is None or stats.attempts == 0:
        return floor + 2.0
    mean = stats.mean_score if stats.mean_score is not None else 2.5
    return floor + max(0.0, 5.0 - mean) * 0.6


def weighted_topic_choice(
    stats: dict[str, TopicStats],
    rng: random.Random,
    topics: Sequence[str] = TOPIC_NAMES,
) -> str:
    """Pick the next topic, weighted toward unseen and weak ones. Pure and deterministic for
    a given rng state, so it is tested without any real randomness."""
    weights = [topic_weight(stats.get(t)) for t in topics]
    return rng.choices(list(topics), weights=weights, k=1)[0]


def weighted_style_choice(
    stats: dict[str, TopicStats],
    rng: random.Random,
    styles: Sequence[str] = STYLE_NAMES,
    previous: str | None = None,
) -> str:
    """Pick the next question style with the same weighting as topics (unseen and weak styles
    come up more), never repeating the previous style when another one is allowed."""
    pool = [s for s in styles if s != previous] or list(styles)
    weights = [topic_weight(stats.get(s)) for s in pool]
    return rng.choices(pool, weights=weights, k=1)[0]


# -- session registry, used by the CLI-facing session API ------------------------------------


class ProgressStore:
    """Session bookkeeping: start, look up, and list screener sessions."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.conn = _connect(path)

    def close(self) -> None:
        self.conn.close()

    def start_session(
        self, session_id: str, questions_target: int, options: SessionOptions | None = None
    ) -> None:
        now = time.time()
        self.conn.execute(
            "INSERT INTO sessions (session_id, questions_target, questions_asked, status, "
            "created_at, updated_at, options) VALUES (?, ?, 0, 'active', ?, ?, ?)",
            (
                session_id,
                questions_target,
                now,
                now,
                json.dumps((options or SessionOptions()).to_dict()),
            ),
        )
        self.conn.commit()

    _COLUMNS = (
        "session_id, questions_target, questions_asked, status, created_at, updated_at, options"
    )

    def get_session(self, session_id: str) -> SessionInfo | None:
        row = self.conn.execute(
            f"SELECT {self._COLUMNS} FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        return _session_info(row) if row else None

    def list_sessions(self) -> list[SessionInfo]:
        rows = self.conn.execute(
            f"SELECT {self._COLUMNS} FROM sessions ORDER BY created_at DESC"
        ).fetchall()
        return [_session_info(row) for row in rows]

    def topic_stats(self) -> dict[str, TopicStats]:
        return topic_stats(self.path)
