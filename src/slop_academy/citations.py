"""Mechanical citation checks: cited ids must be retrieved, quotes must appear in the chunk."""

from __future__ import annotations

import re
import unicodedata

from .schemas import Answer, RetrievedChunk

_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalise_text(text: str) -> str:
    """Whitespace-collapsed, case-folded, with typographic quotes and dashes flattened."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_CHARS)
    text = re.sub(r"[`*_]", "", text)  # markdown emphasis/code markers
    return re.sub(r"\s+", " ", text).strip().casefold()


def citation_problems(answer: Answer, retrieved: list[RetrievedChunk]) -> list[str]:
    """Return human-readable problems; empty means the citations are valid.

    The messages are written to be fed back to the model on a retry.
    """
    if answer.refused:
        return []
    by_id = {r.chunk.id: r.chunk for r in retrieved}
    problems: list[str] = []
    if not answer.citations:
        problems.append("the answer cites no documents; cite at least one chunk id")
    for c in answer.citations:
        chunk = by_id.get(c.chunk_id.strip())
        if chunk is None:
            problems.append(
                f"chunk id {c.chunk_id!r} is not one of the provided documents "
                f"(valid ids: {', '.join(by_id)})"
            )
            continue
        quote = normalise_text(c.quote.strip().strip('"').strip("'").strip("."))
        if quote and quote not in normalise_text(chunk.text):
            problems.append(
                f"the quote for chunk {c.chunk_id} does not appear in that chunk; copy a short "
                "span verbatim or leave quote empty"
            )
    return problems
