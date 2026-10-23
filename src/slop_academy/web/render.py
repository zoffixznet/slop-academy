"""Presentation helpers for the templates: quote highlighting and the comparison analysis."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from markupsafe import Markup, escape

from ..schemas import Chunk, EngineResult
from ..spans import parse_span_id, split_spans
from ..text import tidy_fences

_WORD = re.compile(r"\w+", re.UNICODE)


def highlight(text: str, quote: str) -> Markup:
    """The chunk text, escaped, with the quoted span wrapped in <mark>.

    Matches word by word, ignoring case, whitespace, punctuation and markdown markers between
    words, which is the same tolerance the citation check applies.
    """
    words = _WORD.findall(quote or "")
    if not words:
        return escape(text)
    pattern = re.compile(r"[\W_]+".join(re.escape(w) for w in words), re.IGNORECASE)
    m = pattern.search(text)
    if not m:
        return escape(text)
    return Markup("{}<mark>{}</mark>{}").format(
        text[: m.start()], text[m.start() : m.end()], text[m.end() :]
    )


def highlight_spans(chunk: Chunk, numbers: list[int]) -> Markup:
    """The chunk text, escaped, with each of the numbered spans wrapped in <mark>."""
    text = chunk.text
    wanted = set(numbers)
    out, pos = [], 0
    for span in split_spans(chunk):
        if span.n in wanted:
            out.append(escape(text[pos : span.start]))
            out.append(Markup("<mark>{}</mark>").format(text[span.start : span.end]))
            pos = span.end
    out.append(escape(text[pos:]))
    return Markup("").join(out)


def span_markers(result: EngineResult) -> list[dict[str, Any]]:
    """A span-cited answer as its sentences in order, each with the markers that follow it:
    one marker per cited chunk, numbered through the whole answer, with the span numbers to
    highlight and where they are ("lines L20-L27" for code from a file, "sentences 2, 3"
    otherwise). Empty for a quote-cited answer."""
    answer = result.answer
    if answer is None or answer.sentences is None:
        return []
    chunks = {r.chunk.id: r.chunk for r in result.retrieved}
    rows: list[dict[str, Any]] = [{"text": t, "markers": []} for t in answer.sentences]
    n = 0
    for i, row in enumerate(rows):
        by_chunk: dict[str, list[int]] = {}
        for c in answer.citations:
            if c.sentence != i:
                continue
            numbers = [s for _, s in parse_span_id(c.span)] if c.span else []
            by_chunk.setdefault(c.chunk_id, [])
            by_chunk[c.chunk_id].extend(x for x in numbers if x not in by_chunk[c.chunk_id])
        for chunk_id, numbers in by_chunk.items():
            n += 1
            chunk = chunks.get(chunk_id)
            row["markers"].append(
                {
                    "n": n,
                    "chunk_id": chunk_id,
                    "chunk": chunk,
                    "spans": sorted(numbers),
                    "where": _where(chunk, sorted(numbers)),
                    "marked": highlight_spans(chunk, numbers) if chunk else None,
                }
            )
    return rows


def _where(chunk: Chunk | None, numbers: list[int]) -> str:
    if chunk is None or not numbers:
        return ""
    spans = {s.n: s for s in split_spans(chunk)}
    lines = [spans[x] for x in numbers if x in spans and spans[x].line_start is not None]
    if lines and len(lines) == len(numbers):
        return "lines " + ", ".join(
            f"L{s.line_start}" if s.line_start == s.line_end else f"L{s.line_start}-L{s.line_end}"
            for s in lines
        )
    return ("sentence " if len(numbers) == 1 else "sentences ") + ", ".join(map(str, numbers))


_FENCED = re.compile(r"^ {0,3}(`{3,}|~{3,})[^\n`]*\n(.*?)\n {0,3}\1[`~]*[ \t]*$", re.M | re.S)


def inline_code(text: str | None) -> Markup:
    """Escape model-written text (fences tidied first) and render its fenced blocks as <pre>
    and its `backtick` spans as <code>."""
    # NUL delimits the stashed-block placeholders below, so none may come from the text.
    escaped = str(escape(tidy_fences(text or ""))).replace("\x00", "")
    blocks: list[str] = []

    def stash(m: re.Match) -> str:
        blocks.append(f'<pre class="codeblock"><code>{m.group(2)}</code></pre>')
        return f"\x00{len(blocks) - 1}\x00"

    escaped = _FENCED.sub(stash, escaped)
    escaped = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", escaped)
    return Markup(re.sub(r"\x00(\d+)\x00", lambda m: blocks[int(m.group(1))], escaped))


def verdict_counts(result: EngineResult) -> dict[str, int]:
    return dict(Counter(v.status for v in result.verdicts))


def compare_analysis(results: list[EngineResult]) -> dict[str, Any]:
    """What differs between engines on one question: which chunks each cited (and how many
    engines agree on each), and who was cheapest and fastest."""
    cited: dict[str, set[str]] = {}
    for r in results:
        ids = {c.chunk_id for c in (r.answer.citations if r.answer else [])}
        cited[r.engine] = ids
    counts = Counter(i for ids in cited.values() for i in ids)
    answered = [r for r in results if r.status == "answered"]
    shared = {i for i, n in counts.items() if n == len(answered) and len(answered) > 1}
    out: dict[str, Any] = {
        "cite_counts": dict(counts),
        "shared": shared,
        "engines": len(results),
        "fewest_calls": None,
        "fastest": None,
        "unique": {
            e: sorted(ids - {i for i, n in counts.items() if n > 1}) for e, ids in cited.items()
        },
    }
    if answered:
        out["fewest_calls"] = min(r.usage.llm_calls for r in answered)
        out["fastest"] = min(answered, key=lambda r: r.usage.latency_s).engine
    return out
