"""Every answer `slop ask` and the web Study screen give, kept under an id.

Each answer is appended as one JSON line to `<data dir>/answers/answers.jsonl`, and its id is
set on the result (`EngineResult.answer_id`), so `slop ask --json` prints it and the web page
carries it on the answer (`data-answer-id`). The line holds what a later reader needs to judge
the answer without re-running it: the question, the engine and model, the status, the answer
and its citations, where the retrieved chunks came from, the guard verdicts that fired, the
usage, the trace id, and the settings that shaped it.

An answer built from any chunk with an access list (lab 70) is logged without its text, its
citation quotes and its error message, unless `SLOP_LOG_PRIVATE_TEXT` is on: the people who
read the log may not be allowed to read those chunks.

Nothing reads this log yet. It is the hook lab 45 builds the feedback loop on: thumbs up or
down stored against an answer id, a review of the disagreements, and new eval cases that point
back here through their provenance. Lab 48 turns rated answers into preference pairs:
`chain_messages()` rebuilds the prompt a logged `chain` answer was generated from, and
`logged_completion()` the structured reply, both in the chat format training libraries take.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Settings
from .errors import StoreMismatch
from .logs import get_logger, log_event
from .schemas import Answer, Citation, EngineResult, RetrievedChunk

log = get_logger("answers")

ANSWERS_FILE = "answers.jsonl"


def log_path(settings: Settings) -> Path:
    return settings.data_path / "answers" / ANSWERS_FILE


def new_answer_id() -> str:
    return uuid.uuid4().hex[:12]


def answer_entry(result: EngineResult, answer_id: str, source: str, settings: Settings) -> dict:
    from .evals.experiments import effective_settings

    answer = result.answer
    entry = {
        "id": answer_id,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source,
        "engine": result.engine,
        "model": result.model,
        "question": result.question,
        "question_sent": result.question_sent,
        "status": result.status,
        "answer": answer.answer if answer else None,
        "citations": [c.model_dump() for c in answer.citations] if answer else [],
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
    if settings.log_private_text or not any(h.chunk.allowed_groups for h in result.retrieved):
        return entry
    # Built from a chunk with an access list: whoever reads this log may not be allowed to
    # read that chunk. Keep what a reviewer needs to find and judge the answer again (ids,
    # lengths, a hash, the usage), not the text the chunk passed on.
    text = entry["answer"]
    entry["answer"] = None
    entry["withheld"] = "private sources"
    if text is not None:
        entry["answer_chars"] = len(text)
        entry["answer_sha"] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    entry["citations"] = [{"chunk_id": c["chunk_id"]} for c in entry["citations"]]
    if entry["error"]:
        entry["error"] = "withheld: private sources"
    return entry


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


def chain_messages(entry: dict[str, Any], store: Any, canary: str = "") -> list[dict[str, str]]:
    """The system and user messages the `chain` engine sent for a logged answer, as
    `[{"role": "system", ...}, {"role": "user", ...}]`, with the retrieved chunks read back
    from `store` (a `VectorStore`) in their logged rank order. Feedback messages from a
    retry are not part of it.

    The question is the logged `question_sent`, the PII-redacted text the engine saw, not
    the one the user typed; an entry logged before that field existed falls back to the
    asked question, with a warning. The system prompt carries a per-process canary in the
    live app; pass the one you want in training data (an empty one by default). Raises `StoreMismatch` naming the missing ids
    when the index no longer holds a chunk the answer was given: the corpus was re-ingested
    since, and the prompt cannot be rebuilt faithfully."""
    from .engines.common import SYSTEM_PROMPT, format_context

    ranked = sorted(entry.get("retrieved") or [], key=lambda r: r["rank"])
    ids = [r["chunk_id"] for r in ranked]
    found = {c.id: c for c in store.get_chunks(ids)}
    missing = [i for i in ids if i not in found]
    if missing:
        raise StoreMismatch(
            f"answer {entry.get('id')}: {len(missing)} retrieved chunk(s) are no longer in the "
            f"index ({', '.join(missing[:3])})",
            hint="the corpus was re-ingested after this answer; skip it or rebuild from its run",
        )
    retrieved = [
        RetrievedChunk(chunk=found[r["chunk_id"]], score=0.0, rank=r["rank"]) for r in ranked
    ]
    question = entry.get("question_sent")
    if question is None:
        log_event(log, "answers.question_sent_missing", answer_id=entry.get("id"))
        question = entry["question"]
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(canary=canary)},
        {
            "role": "user",
            "content": f"{format_context(retrieved)}\n\nQuestion: {question}",
        },
    ]


def logged_completion(entry: dict[str, Any]) -> str | None:
    """The logged answer as the JSON object the engine asks the model for (`Answer`), for the
    assistant turn of a training example. None for a result with no model answer behind it
    (blocked by the input guard, or failed). The logged text is what the user saw: after the
    output guard, so redacted and with any unverifiable quote dropped."""
    if entry.get("status") not in ("answered", "refused") or entry.get("answer") is None:
        return None
    answer = Answer(
        answer=entry["answer"],
        citations=[Citation.model_validate(c) for c in entry.get("citations") or []],
        refused=entry["status"] == "refused",
    )
    return answer.model_dump_json()
