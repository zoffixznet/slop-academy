"""Every answer `slop ask` and the web Study screen give, kept under an id.

Each answer is appended as one JSON line to `<data dir>/answers/answers.jsonl`, and its id is
set on the result (`EngineResult.answer_id`), so `slop ask --json` prints it and the web page
carries it on the answer (`data-answer-id`). The line holds what a later reader needs to judge
the answer without re-running it: the question, the engine and model, the status, the answer
and its citations, where the retrieved chunks came from, the guard verdicts that fired, the
usage, the trace id, and the settings that shaped it.

Nothing reads this log yet. It is the hook lab 45 builds the feedback loop on: thumbs up or
down stored against an answer id, a review of the disagreements, and new eval cases that point
back here through their provenance.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .logs import get_logger, log_event
from .schemas import EngineResult

log = get_logger("answers")

ANSWERS_FILE = "answers.jsonl"


def log_path(settings: Settings) -> Path:
    return settings.data_path / "answers" / ANSWERS_FILE


def new_answer_id() -> str:
    return uuid.uuid4().hex[:12]


def answer_entry(result: EngineResult, answer_id: str, source: str, settings: Settings) -> dict:
    from .evals.experiments import effective_settings

    answer = result.answer
    return {
        "id": answer_id,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source,
        "engine": result.engine,
        "model": result.model,
        "question": result.question,
        "status": result.status,
        "answer": answer.answer if answer else None,
        "citations": [c.model_dump(exclude_none=True) for c in answer.citations] if answer else [],
        "retrieved": [
            {
                "rank": h.rank,
                "chunk_id": h.chunk.id,
                "source": h.chunk.source,
                "path": h.chunk.path,
                "heading": h.chunk.heading,
            }
            for h in result.retrieved
        ],
        "flagged": [v.model_dump() for v in result.verdicts if v.status != "pass"],
        "usage": result.usage.model_dump(),
        "error": result.error,
        "trace_id": result.trace_id,
        "settings": effective_settings(settings),
    }


def record_answer(settings: Settings, result: EngineResult, source: str) -> EngineResult:
    """Append the answer to the log and set its `answer_id`. A log that cannot be written
    never costs the answer: the failure is logged and the result comes back without an id."""
    answer_id = new_answer_id()
    path = log_path(settings)
    try:
        line = json.dumps(answer_entry(result, answer_id, source, settings), default=str)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except (OSError, TypeError, ValueError) as exc:
        log_event(log, "answers.write_failed", path=str(path), error=str(exc))
        return result
    result.answer_id = answer_id
    return result


def read_answers(settings: Settings) -> list[dict[str, Any]]:
    """Every logged answer, oldest first. A line that does not parse (a write cut short) is
    skipped rather than failing the whole read."""
    path = log_path(settings)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("id"):
            out.append(entry)
    return out


def find_answer(settings: Settings, answer_id: str) -> dict[str, Any] | None:
    return next((a for a in read_answers(settings) if a["id"] == answer_id), None)
