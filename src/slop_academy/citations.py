"""Mechanical citation checks: cited ids must be retrieved, quotes must appear in the chunk."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from .schemas import Answer, RetrievedChunk

_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


# The (url at the end may be cut off by a quote that stops inside it ("[docs](https://ex").
_MD_LINK = re.compile(r"@?\[([^\]]*)\](?:\([^)]*\)|\([^)\s]*$|\[[^\]]*\])?")
# What is left of a link a quote cut through: its "](url" tail, possibly truncated.
_MD_LINK_TAIL = re.compile(r"\]\([^)\s]*\)?")


def normalise_text(text: str) -> str:
    """Whitespace-collapsed, case-folded, typographic quotes and dashes flattened, and markdown
    link syntax reduced to its text, so a quote of the rendered docs matches the source."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_CHARS)
    text = _MD_LINK.sub(r"\1", text)
    # A quote may start or end inside a link ("Read [the LCEL"), which the pattern above
    # cannot match; dropping the leftover tail and brackets on both sides lines it up.
    text = _MD_LINK_TAIL.sub("", text).replace("[", "").replace("]", "")
    text = re.sub(r"[`*_]", "", text)  # markdown emphasis/code markers
    return re.sub(r"\s+", " ", text).strip().casefold()


@dataclass
class CitationIssue:
    kind: Literal["uncited", "unknown_id", "bad_quote"]
    chunk_id: str
    message: str


def citation_issues(answer: Answer, retrieved: list[RetrievedChunk]) -> list[CitationIssue]:
    if answer.refused:
        return []
    by_id = {r.chunk.id: r.chunk for r in retrieved}
    issues: list[CitationIssue] = []
    if not answer.citations:
        issues.append(
            CitationIssue(
                "uncited",
                "",
                "the answer cites no excerpt spans; give each sentence the span ids that "
                "support it, like c1.s2"
                if answer.sentences is not None
                else "the answer cites no documents; cite at least one chunk id",
            )
        )
    for c in answer.citations:
        chunk = by_id.get(c.chunk_id.strip())
        if c.span is not None:
            # A span citation's quote is the span's own text (spans.to_answer), so the only
            # questions are whether the excerpt and the span exist.
            if chunk is None:
                issues.append(
                    CitationIssue(
                        "unknown_id",
                        c.chunk_id,
                        f"span id {c.span!r} is not in the provided documents; cite the ids "
                        "printed in brackets before each excerpt sentence, like c1.s2",
                    )
                )
            elif not quote_in_chunk(c.quote, chunk.text):
                issues.append(
                    CitationIssue(
                        "bad_quote",
                        c.chunk_id,
                        f"span {c.span!r} does not exist in that document; cite only the span "
                        "ids printed in it",
                    )
                )
            continue
        if chunk is None:
            issues.append(
                CitationIssue(
                    "unknown_id",
                    c.chunk_id,
                    f"chunk id {c.chunk_id!r} is not one of the provided documents "
                    f"(valid ids: {', '.join(by_id)})",
                )
            )
            continue
        if not quote_in_chunk(c.quote, chunk.text):
            issues.append(
                CitationIssue(
                    "bad_quote",
                    c.chunk_id,
                    f"the quote for chunk {c.chunk_id} does not appear in that chunk; copy a "
                    "short span character for character from it",
                )
            )
    return issues


def normalise_quote(quote: str) -> str:
    """`normalise_text` of a quote without the quotation marks and final period a model wraps
    it in. Normalising first means typographic marks (“...”, ‘...’) are dropped too."""
    q = normalise_text(quote).strip(" \"'").rstrip(".")
    return q.strip(" \"'")


def quote_in_chunk(quote: str, chunk_text: str) -> bool:
    """Whether the quote appears in the chunk. A quote with nothing left after normalisation
    (empty, spaces, only quotation marks or a period) verifies nothing, so it is not found."""
    q = normalise_quote(quote)
    return bool(q) and q in normalise_text(chunk_text)


def citation_problems(answer: Answer, retrieved: list[RetrievedChunk]) -> list[str]:
    """Human-readable problems, worded to be fed back to the model on a retry.
    Empty means every cited id was retrieved and every quote appears in its chunk."""
    return [i.message for i in citation_issues(answer, retrieved)]
