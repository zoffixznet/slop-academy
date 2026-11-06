"""What a model wrote at ingest time, kept so it is never paid for twice.

The contextual and RAPTOR transforms (lab 60) call the chat model once per chunk or per
section. Every line they get back goes into one SQLite file under the data dir, keyed by the
transform's name (which carries the prompt version), the model, the document's hash and the
chunk or node it was written for. An ingest that dies part way through a source resumes
from the cache, a rebuild of the same index makes no model calls at all, and the token
counts and seconds recorded with each row are where the cost of an index comes from.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import Settings
from ..llm import langchain_chat_model


@dataclass
class Written:
    """One model answer: the cleaned text, whether a check rejected it (the row is kept so
    the call is not repeated, but the text is not used), and what the call cost."""

    text: str
    rejected: bool = False
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


class ContextCache:
    def __init__(self, path: Path | None = None) -> None:
        """`path` is the SQLite file; None keeps the cache in memory (tests)."""
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path) if path is not None else ":memory:")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS written ("
            " transform TEXT NOT NULL, model TEXT NOT NULL, doc_hash TEXT NOT NULL,"
            " key TEXT NOT NULL, text TEXT NOT NULL, rejected INTEGER NOT NULL,"
            " prompt_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,"
            " seconds REAL NOT NULL, PRIMARY KEY (transform, model, doc_hash, key))"
        )
        self.conn.commit()

    def get(self, transform: str, model: str, doc_hash: str, key: str) -> Written | None:
        row = self.conn.execute(
            "SELECT text, rejected, prompt_tokens, output_tokens, seconds FROM written"
            " WHERE transform = ? AND model = ? AND doc_hash = ? AND key = ?",
            (transform, model, doc_hash, key),
        ).fetchone()
        if row is None:
            return None
        text, rejected, prompt_tokens, output_tokens, seconds = row
        return Written(text, bool(rejected), prompt_tokens, output_tokens, seconds)

    def put(self, transform: str, model: str, doc_hash: str, key: str, written: Written) -> None:
        """Written and committed at once: a crash after this call loses nothing."""
        self.conn.execute(
            "INSERT OR REPLACE INTO written VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                transform,
                model,
                doc_hash,
                key,
                written.text,
                int(written.rejected),
                written.prompt_tokens,
                written.output_tokens,
                written.seconds,
            ),
        )
        self.conn.commit()

    def totals(self, transform: str, model: str) -> dict[str, Any]:
        """Calls, rejections, tokens and model seconds recorded for one transform and model."""
        row = self.conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(rejected), 0), COALESCE(SUM(prompt_tokens), 0),"
            " COALESCE(SUM(output_tokens), 0), COALESCE(SUM(seconds), 0.0) FROM written"
            " WHERE transform = ? AND model = ?",
            (transform, model),
        ).fetchone()
        calls, rejected, prompt_tokens, output_tokens, seconds = row
        return {
            "calls": calls,
            "rejected": rejected,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "seconds": round(seconds, 3),
        }

    def close(self) -> None:
        self.conn.close()


def cache_path(settings: Settings) -> Path:
    return settings.data_path / "chunk-context.sqlite"


def ollama_usage(message: Any) -> tuple[int, int, float]:
    """(prompt tokens, output tokens, seconds) from a chat response. ChatOllama puts Ollama's
    `prompt_eval_count`, `eval_count` and `total_duration` (nanoseconds) in
    `response_metadata`; the prompt count is the one that says whether the document prefix
    was reused from the KV cache (then it is the size of the chunk and the instructions, not
    of the document). Zeros when a model reports nothing."""
    meta = getattr(message, "response_metadata", None) or {}
    usage = getattr(message, "usage_metadata", None) or {}
    prompt = meta.get("prompt_eval_count") or usage.get("input_tokens") or 0
    output = meta.get("eval_count") or usage.get("output_tokens") or 0
    seconds = (meta.get("total_duration") or 0) / 1e9
    return int(prompt), int(output), round(seconds, 3)


def ingest_writer(settings: Settings, max_tokens: int):
    """The chat model an ingest-time transform writes with: the configured chat model at a
    low temperature, with its output capped at `max_tokens` so a model that starts to ramble
    stops early and the time per chunk stays predictable."""
    llm = langchain_chat_model(settings.chat, settings, temperature=0.1)
    if hasattr(llm, "num_predict"):
        llm.num_predict = max_tokens
    return llm
