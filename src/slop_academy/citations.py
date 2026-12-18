"""Mechanical citation checks: cited ids must be retrieved, quotes must appear in the chunk."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from .schemas import Answer, RetrievedChunk

_QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
# A markdown backslash escape ("API\_KEY" renders as "API_KEY"): the backslash before any
# ASCII punctuation mark, which a quote of the rendered page never has.
_MD_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")
# Fewer words than this of a rejected quote matching the chunk say nothing: "the state of"
# appears in almost any chunk.
MIN_SPAN_WORDS = 4


# The (url at the end may be cut off by a quote that stops inside it ("[docs](https://ex").
_MD_LINK = re.compile(r"@?\[([^\]]*)\](?:\([^)]*\)|\([^)\s]*$|\[[^\]]*\])?")
# What is left of a link a quote cut through: its "](url" tail, possibly truncated.
_MD_LINK_TAIL = re.compile(r"\]\([^)\s]*\)?")


def normalise_text(text: str) -> str:
    """Whitespace-collapsed, case-folded, typographic quotes and dashes flattened, and markdown
    escapes and link syntax reduced to their text, so a quote of the rendered docs matches the
    source."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_CHARS)
    text = _MD_ESCAPE.sub(r"\1", text)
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
    # For a bad quote: another retrieved chunk the whole quote does appear in, and otherwise the
    # longest run of the quote's words the cited chunk does contain. Empty when neither exists.
    found_in: str = ""
    span: str = ""


def citation_issues(answer: Answer, retrieved: list[RetrievedChunk]) -> list[CitationIssue]:
    if answer.refused:
        return []
    by_id = {r.chunk.id: r.chunk for r in retrieved}
    issues: list[CitationIssue] = []
    if not answer.citations:
        issues.append(
            CitationIssue(
                "uncited", "", "the answer cites no documents; cite at least one chunk id"
            )
        )
    for c in answer.citations:
        chunk = by_id.get(c.chunk_id.strip())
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
            issues.append(bad_quote_issue(c.chunk_id, c.quote, chunk.text, retrieved))
    return issues


def escape_excerpt(text: str) -> str:
    """Document text made safe to put between `<doc>` markers: anything that could open or
    close one early is escaped."""
    return text.replace("</doc", "&lt;/doc").replace("<doc", "&lt;doc")


def bad_quote_issue(
    chunk_id: str, quote: str, chunk_text: str, retrieved: list[RetrievedChunk]
) -> CitationIssue:
    """The issue for a quote its chunk does not contain, worded to say what to change. A small
    model given only "copy a span character for character" sends the same quote back, so the
    message names the chunk the quote is really from, or the part of it that is verbatim. That
    part is document text, and the message is read as an instruction, so it goes between the
    same `<doc>` markers as the excerpts in the prompt and never outside them."""
    cid = chunk_id.strip()
    found_in = next(
        (
            r.chunk.id
            for r in retrieved
            if r.chunk.id != cid and quote_in_chunk(quote, r.chunk.text)
        ),
        "",
    )
    if found_in:
        return CitationIssue(
            "bad_quote",
            chunk_id,
            f"the quote for chunk {chunk_id} is not in that chunk but it is in chunk {found_in}; "
            f"cite {found_in} for that quote",
            found_in=found_in,
        )
    span = longest_quoted_span(quote, chunk_text)
    if span:
        return CitationIssue(
            "bad_quote",
            chunk_id,
            f"the quote for chunk {chunk_id} does not appear in that chunk as written; only the "
            f'part of it between these markers does: <doc id="{cid}">{escape_excerpt(span)}</doc>. '
            "Quote that part alone, or one other sentence copied exactly from the chunk, instead "
            "of joining separate sentences, lines, list items or code",
            span=span,
        )
    return CitationIssue(
        "bad_quote",
        chunk_id,
        f"the quote for chunk {chunk_id} does not appear in that chunk; copy a "
        "short span character for character from it",
    )


def longest_quoted_span(quote: str, chunk_text: str, min_words: int = MIN_SPAN_WORDS) -> str:
    """The longest run of the quote's own words that `quote_in_chunk` accepts, or "" when no run
    of `min_words` words is in the chunk. A quote that stitches two sentences together, turns a
    list into one line or tidies code usually still has a verbatim run in it."""
    words = quote.split()
    target = normalise_text(chunk_text)

    def found(run: str) -> bool:
        q = normalise_quote(run)
        return bool(q) and q in target

    best = ""
    best_len = min_words - 1
    for i in range(len(words)):
        j = i + best_len + 1
        while j <= len(words) and found(" ".join(words[i:j])):
            best, best_len = " ".join(words[i:j]), j - i
            j += 1
    return best.strip(" \"'").rstrip(".:;,").strip(" \"'")


def normalise_quote(quote: str) -> str:
    """`normalise_text` of a quote without the quotation marks a model wraps it in, and without
    the period, colon, semicolon or comma it ends on where the source goes on ("every retry:" for
    "every retry."). Normalising first means typographic marks (“...”, ‘...’) are dropped too."""
    q = normalise_text(quote).strip(" \"'").rstrip(".:;,")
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
