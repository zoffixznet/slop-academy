"""Screener progress: one SQLite row per graded answer, aggregated per topic so the next
question can be weighted toward weak spots, plus a light session registry for the CLI.

Kept dependency-free (stdlib sqlite3 only) and easy to reason about: every write helper opens
a short-lived connection, so nothing here needs to coordinate with the graph's own checkpointer
connection or worry about being called from more than one place at a time.
"""

from __future__ import annotations

import random
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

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


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    conn.commit()
    return conn


@dataclass(frozen=True)
class TopicStats:
    topic: str
    attempts: int
    mean_score: float | None
    last_score: int | None


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    questions_target: int
    questions_asked: int
    status: str
    created_at: float
    updated_at: float

    @property
    def done(self) -> bool:
        return self.status == "done"


# -- read/write helpers used directly by the graph nodes -------------------------------------


def topic_stats(path: Path) -> dict[str, TopicStats]:
    """Attempt count, mean score and most recent score for every topic that has an answer."""
    conn = _connect(path)
    try:
        rows = conn.execute(
            "SELECT topic, COUNT(*), AVG(score) FROM answers GROUP BY topic"
        ).fetchall()
        stats = {topic: TopicStats(topic, count, mean, None) for topic, count, mean in rows}
        for topic in stats:
            row = conn.execute(
                "SELECT score FROM answers WHERE topic = ? ORDER BY id DESC LIMIT 1", (topic,)
            ).fetchone()
            if row is not None:
                stats[topic] = TopicStats(
                    topic, stats[topic].attempts, stats[topic].mean_score, row[0]
                )
        return stats
    finally:
        conn.close()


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
) -> None:
    """Persist one graded answer and advance the session's progress counter/status."""
    ts = when if when is not None else time.time()
    conn = _connect(path)
    try:
        conn.execute(
            "INSERT INTO answers (session_id, topic, style, question, score, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, topic, style, question, score, ts),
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


# -- session registry, used by the CLI-facing session API ------------------------------------


class ProgressStore:
    """Session bookkeeping: start, look up, and list screener sessions."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.conn = _connect(path)

    def close(self) -> None:
        self.conn.close()

    def start_session(self, session_id: str, questions_target: int) -> None:
        now = time.time()
        self.conn.execute(
            "INSERT INTO sessions "
            "(session_id, questions_target, questions_asked, status, created_at, updated_at) "
            "VALUES (?, ?, 0, 'active', ?, ?)",
            (session_id, questions_target, now, now),
        )
        self.conn.commit()

    def get_session(self, session_id: str) -> SessionInfo | None:
        row = self.conn.execute(
            "SELECT session_id, questions_target, questions_asked, status, created_at, "
            "updated_at FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return SessionInfo(*row) if row else None

    def list_sessions(self) -> list[SessionInfo]:
        rows = self.conn.execute(
            "SELECT session_id, questions_target, questions_asked, status, created_at, "
            "updated_at FROM sessions ORDER BY created_at DESC"
        ).fetchall()
        return [SessionInfo(*row) for row in rows]

    def topic_stats(self) -> dict[str, TopicStats]:
        return topic_stats(self.path)
