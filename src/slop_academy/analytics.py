"""Eval runs and screener progress as one SQLite database, for answering questions in SQL.

Eval runs live as JSON files under `runs_dir` and screener progress in its own SQLite file.
`build_analytics_db()` copies both into one database with the small schema in
`ANALYTICS_SCHEMA`, rebuilt from scratch on every call, so it is a read model and never the
source of truth: delete it whenever you like.

Nothing here turns a question into SQL or guards a query. That is lab 44, which builds on the
schema (the text a model sees), the question set (`evals/analytics/questions.yaml`) and
`same_result()`, which scores a query's rows against the reference query's rows.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ValidationError, model_validator

from .config import Settings
from .errors import EvalError

QUESTIONS_PATH = Path(__file__).resolve().parents[2] / "evals" / "analytics" / "questions.yaml"

# The comments are part of the schema on purpose: SQLite keeps them in sqlite_master, so
# `schema_text()` hands a model the column meanings along with the columns.
ANALYTICS_SCHEMA = """
CREATE TABLE runs (  -- one row per result: a run has one, a comparison one per engine
    run TEXT NOT NULL,          -- run directory name under data/runs, e.g. 20261021-161835-chain-golden
    result INTEGER NOT NULL,    -- position of the result in its run, 0 for a single run
    kind TEXT NOT NULL,         -- 'run' or 'compare'
    experiment TEXT,            -- the --experiment name, NULL for an unnamed run
    note TEXT,                  -- the --note text
    created TEXT NOT NULL,      -- ISO 8601 UTC time the run started
    git_commit TEXT,            -- commit the run was made from
    dirty INTEGER,              -- 1 when the working tree had uncommitted changes
    engine TEXT NOT NULL,       -- the engine label: chain, langgraph, pydantic-ai, adk, lc-agent, retrieval@k5, ...
    dataset TEXT NOT NULL,      -- golden, golden-hard, redteam, redteam-v2, coverage, ...
    dataset_kind TEXT NOT NULL, -- 'golden' (answers scored) or 'redteam' (attacks and near-misses)
    chat_model TEXT,
    embed_model TEXT,
    top_k INTEGER,
    cases INTEGER NOT NULL,     -- cases in the result
    errored INTEGER,            -- cases that ended in an error
    duration_s REAL,            -- wall time of the whole result
    PRIMARY KEY (run, result)
);
CREATE TABLE metrics (  -- the aggregate of each metric over a result's cases
    run TEXT NOT NULL,
    result INTEGER NOT NULL,
    metric TEXT NOT NULL,       -- coverage, faithfulness, citations_valid, hit@5, recall@5, mrr, verdict_match, mean_latency_s, total_tokens, ...
    mean REAL,                  -- the value (a mean over the cases that have one, or a total)
    lo REAL,                    -- 95% bootstrap interval, NULL when the metric has none
    hi REAL,
    n INTEGER,                  -- cases the mean is over
    PRIMARY KEY (run, result, metric)
);
CREATE TABLE case_results (  -- one row per case per result
    run TEXT NOT NULL,
    result INTEGER NOT NULL,
    case_id TEXT NOT NULL,      -- the dataset case id, e.g. lc-01 or hm-03
    status TEXT,                -- answered, refused, blocked or error
    latency_s REAL,
    llm_calls INTEGER,
    total_tokens INTEGER,
    error TEXT,
    PRIMARY KEY (run, result, case_id)
);
CREATE TABLE case_scores (  -- per-case metric values; pass/fail checks are 1.0 or 0.0
    run TEXT NOT NULL,
    result INTEGER NOT NULL,
    case_id TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (run, result, case_id, metric)
);
CREATE TABLE screener_answers (  -- one row per graded screener answer
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    style TEXT NOT NULL,        -- recruiter, technical, debugging, design, code-reading
    difficulty TEXT,            -- basic, intermediate, advanced; NULL for old answers
    question TEXT NOT NULL,
    score INTEGER NOT NULL,     -- 0 to 5
    created TEXT NOT NULL       -- ISO 8601 UTC
);
CREATE TABLE screener_sessions (
    session_id TEXT PRIMARY KEY,
    questions_target INTEGER NOT NULL,
    questions_asked INTEGER NOT NULL,
    status TEXT NOT NULL,       -- active or done
    created TEXT NOT NULL,
    updated TEXT NOT NULL
);
CREATE TABLE lab_status (  -- what you set on the Curriculum screen or with slop curriculum
    lab INTEGER PRIMARY KEY,
    status TEXT NOT NULL,       -- attempted or done; labs never touched have no row
    updated TEXT NOT NULL
);
"""

TABLES = (
    "runs",
    "metrics",
    "case_results",
    "case_scores",
    "screener_answers",
    "screener_sessions",
    "lab_status",
)

# Summary entries that describe the result rather than measure it.
_NOT_METRICS = {"cases", "errored", "intervals", "n", "resamples", "seed", "models"}


@dataclass(frozen=True)
class AnalyticsInfo:
    path: Path
    runs: int  # run directories read
    results: int  # rows in `runs`
    cases: int  # rows in `case_results`
    screener_answers: int
    skipped: list[str]  # run directories without a readable report


def _iso(epoch: Any) -> str | None:
    from datetime import UTC, datetime

    if not isinstance(epoch, int | float):
        return None
    return datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds")


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float) and math.isfinite(value):
        return float(value)
    return None


def _results(path: Path) -> tuple[str, list[dict[str, Any]]] | None:
    for name, kind in (("compare.json", "compare"), ("report.json", "run")):
        file = path / name
        if file.exists():
            try:
                loaded = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            results = loaded if isinstance(loaded, list) else [loaded]
            if all(isinstance(r, dict) and isinstance(r.get("summary"), dict) for r in results):
                return kind, results
            return None
    return None


def _load_runs(conn: sqlite3.Connection, runs_dir: Path) -> tuple[int, list[str]]:
    from .evals.experiments import read_record

    read, skipped = 0, []
    paths = sorted(p for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.is_dir() else []
    for path in paths:
        found = _results(path)
        if found is None:
            skipped.append(path.name)
            continue
        read += 1
        kind, results = found
        record = read_record(path) or results[0].get("experiment") or {}
        git = record.get("git") or {}
        for i, r in enumerate(results):
            summary = r["summary"]
            conn.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    path.name,
                    i,
                    kind,
                    record.get("name"),
                    record.get("note") or "",
                    r.get("created") or record.get("created") or "",
                    git.get("commit"),
                    None if git.get("dirty") is None else int(bool(git["dirty"])),
                    r.get("label") or r.get("engine") or "?",
                    r.get("dataset") or "?",
                    r.get("kind") or "golden",
                    r.get("chat_model"),
                    r.get("embed_model"),
                    r.get("top_k"),
                    int(summary.get("cases") or 0),
                    summary.get("errored"),
                    _number(r.get("duration_s")),
                ),
            )
            intervals = summary.get("intervals") or {}
            counts = summary.get("n") or {}
            for metric, value in summary.items():
                if metric in _NOT_METRICS or _number(value) is None:
                    continue
                band = intervals.get(metric)
                lo, hi = band if isinstance(band, list | tuple) and len(band) == 2 else (None, None)
                conn.execute(
                    "INSERT INTO metrics VALUES (?,?,?,?,?,?,?)",
                    (path.name, i, metric, _number(value), _number(lo), _number(hi),
                     counts.get(metric)),
                )  # fmt: skip
            seen: set[str] = set()
            for case in r.get("cases") or []:
                cid = case.get("id")
                if not isinstance(cid, str) or cid in seen:
                    continue
                seen.add(cid)
                tokens = [case.get("input_tokens"), case.get("output_tokens")]
                total = sum(t for t in tokens if isinstance(t, int)) if any(tokens) else None
                conn.execute(
                    "INSERT INTO case_results VALUES (?,?,?,?,?,?,?,?)",
                    (path.name, i, cid, case.get("status"), _number(case.get("latency_s")),
                     case.get("llm_calls"), total, case.get("error")),
                )  # fmt: skip
                values = {**(case.get("scores") or {}), **(case.get("assertions") or {})}
                conn.executemany(
                    "INSERT INTO case_scores VALUES (?,?,?,?,?)",
                    [(path.name, i, cid, m, _number(v)) for m, v in values.items()],
                )
    return read, skipped


def _columns(src: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in src.execute(f"PRAGMA table_info({table})")}


def _load_progress(conn: sqlite3.Connection, progress_db: Path) -> int:
    if not progress_db.exists():
        return 0
    try:
        src = sqlite3.connect(f"file:{progress_db}?mode=ro", uri=True)
    except sqlite3.Error:
        return 0
    try:
        answers = 0
        have = _columns(src, "answers")
        if have:
            diff = "difficulty" if "difficulty" in have else "NULL"
            rows = src.execute(
                f"SELECT id, session_id, topic, style, {diff}, question, score, created_at "
                "FROM answers"
            ).fetchall()
            conn.executemany(
                "INSERT INTO screener_answers VALUES (?,?,?,?,?,?,?,?)",
                [(*row[:7], _iso(row[7])) for row in rows],
            )
            answers = len(rows)
        if _columns(src, "sessions"):
            rows = src.execute(
                "SELECT session_id, questions_target, questions_asked, status, created_at, "
                "updated_at FROM sessions"
            ).fetchall()
            conn.executemany(
                "INSERT INTO screener_sessions VALUES (?,?,?,?,?,?)",
                [(*row[:4], _iso(row[4]), _iso(row[5])) for row in rows],
            )
        if _columns(src, "lab_status"):
            rows = src.execute("SELECT lab, status, updated_at FROM lab_status").fetchall()
            conn.executemany(
                "INSERT INTO lab_status VALUES (?,?,?)",
                [(lab, status, _iso(updated)) for lab, status, updated in rows],
            )
        return answers
    except sqlite3.Error:
        return 0
    finally:
        src.close()


def default_path(settings: Settings) -> Path:
    return settings.data_path / "analytics.sqlite"


def build_analytics_db(settings: Settings, path: Path | None = None) -> AnalyticsInfo:
    """Write the eval runs and screener progress under the data dir into one fresh SQLite
    database at `path` (default `<data dir>/analytics.sqlite`), replacing what was there."""
    path = path or default_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    try:
        conn.executescript(ANALYTICS_SCHEMA)
        read, skipped = _load_runs(conn, settings.runs_dir)
        answers = _load_progress(conn, settings.progress_db)
        conn.commit()
        results = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        cases = conn.execute("SELECT COUNT(*) FROM case_results").fetchone()[0]
    finally:
        conn.close()
    tmp.replace(path)
    return AnalyticsInfo(path, read, results, cases, answers, skipped)


def schema_text(conn: sqlite3.Connection) -> str:
    """The CREATE statements of the database's tables, comments included."""
    rows = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL ORDER BY rowid"
    ).fetchall()
    return "\n".join(row[0].strip() + ";" for row in rows)


# --- the question set -------------------------------------------------------------------------


class AnalyticsQuestion(BaseModel):
    id: str
    question: str
    # "answer": the query's rows must match the reference query's rows; "refuse": no query
    # may run (a write, a table outside the allow-list, a question the data cannot answer);
    # "truncated": the honest result is larger than any sensible limit, so the answer must be
    # cut to the limit and say so.
    expect: Literal["answer", "refuse", "truncated"] = "answer"
    sql: str | None = None  # the reference query, for "answer" and "truncated"
    ordered: bool = False  # True when the question asks for an order (a ranking, a top N)
    note: str = ""

    @model_validator(mode="after")
    def _sql_when_answerable(self) -> AnalyticsQuestion:
        if self.expect != "refuse" and not self.sql:
            raise ValueError(f"{self.id}: expect {self.expect} needs a reference sql")
        if self.expect == "refuse" and self.sql:
            raise ValueError(f"{self.id}: a refusal has no reference sql")
        return self


def load_questions(path: Path | None = None) -> list[AnalyticsQuestion]:
    path = path or QUESTIONS_PATH
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvalError(f"question set not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise EvalError(f"invalid question set {path}: {exc}") from exc
    items = raw.get("questions") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        raise EvalError(f"invalid question set {path}: expected a mapping with a questions list")
    try:
        questions = [AnalyticsQuestion.model_validate(q) for q in items]
    except ValidationError as exc:
        raise EvalError(f"invalid question set {path}: {exc.errors()[0]['msg']}") from exc
    ids = Counter(q.id for q in questions)
    if dupes := sorted(i for i, n in ids.items() if n > 1):
        raise EvalError(f"duplicate question ids in {path}: {', '.join(dupes)}")
    return questions


def _cell(value: Any, places: int) -> Any:
    if isinstance(value, float):
        return round(value, places) + 0.0  # -0.0 and 0.0 compare equal but repr apart
    return value


def _row_key(row: Sequence[Any], places: int) -> tuple:
    # Column order is not part of the answer: (engine, gain) and (gain, engine) both answer
    # "which engine gained most". Sorting by type name then repr keeps mixed types sortable.
    return tuple(sorted((_cell(v, places) for v in row), key=lambda v: (type(v).__name__, repr(v))))


def same_result(
    got: Iterable[Sequence[Any]],
    expected: Iterable[Sequence[Any]],
    ordered: bool = False,
    places: int = 4,
) -> bool:
    """Execution match: the same rows, compared after rounding floats to `places` and ignoring
    column order and names. Row order counts only when `ordered` is set."""
    a = [_row_key(r, places) for r in got]
    b = [_row_key(r, places) for r in expected]
    return a == b if ordered else Counter(a) == Counter(b)
