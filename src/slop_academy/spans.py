"""Span-level citations: a chunk's text cut into addressable units, and the ids that cite them.

One splitter serves the prompt (`format_context` numbers every span), the citation check (a
cited span must exist) and the web app (the cited spans are highlighted). Prose splits into
sentences; headings, list items and table rows are units of their own; code (a Python chunk
from the repo source, or a fenced block inside a markdown chunk) splits into blocks of lines at
blank lines, at most `MAX_CODE_LINES` long, and carries its line range.

Span ids are short and local to one prompt: `c2.s4` is the fourth span of the second excerpt.
`labels()` decides which excerpt is `c2`, and every caller numbers the same list (the run's
retrieved chunks, in order), so the ids the model saw are the ids the check resolves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from .schemas import (
    Answer,
    AnswerSentence,
    Chunk,
    Citation,
    MarkedAnswer,
    RetrievedChunk,
    SpanAnswer,
)

MAX_CODE_LINES = 8

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r"^ {0,3}#{1,6}\s")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d{1,3}[.)])\s+")
_TABLE_ROW = re.compile(r"^\s*\|")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
# A sentence ends at . ! or ? (plus any closing quote, bracket or emphasis marker), followed by
# whitespace and something that can start a sentence.
_BOUNDARY = re.compile(r"[.!?][\"')\]*_`]*(?=\s+[\"'(\[*_`A-Z0-9])")
_ABBREVIATIONS = ("e.g", "i.e", "etc", "vs", "cf", "approx", "fig", "no", "dr", "mr", "ms")
_ONE_ID = r"c\d+\.s\d+(?:\s*[-–]\s*(?:c\d+\.)?s?\d+)?"
# An inline marker: one or more span ids in brackets, with the space before it.
_MARKER = re.compile(rf"\s*\[\s*({_ONE_ID}(?:\s*[,;]\s*{_ONE_ID})*)\s*\]", re.IGNORECASE)
_SPAN_ID = re.compile(r"^c(\d+)\.s(\d+)(?:\s*[-–]\s*(?:c\1\.)?s?(\d+))?$", re.IGNORECASE)


@dataclass(frozen=True)
class Span:
    n: int  # 1-based position in the chunk: the `4` of `c2.s4`
    start: int  # character offsets into the chunk text
    end: int
    kind: Literal["sentence", "lines"]
    # Source line range for code from a file with line numbers; None otherwise.
    line_start: int | None = None
    line_end: int | None = None

    def text(self, chunk_text: str) -> str:
        return chunk_text[self.start : self.end]


def split_spans(chunk: Chunk) -> list[Span]:
    """The chunk's spans, in order, covering every non-blank character exactly once."""
    return list(_split(chunk.text, chunk.line_start))


@lru_cache(maxsize=512)
def _split(text: str, first_line: int | None) -> tuple[Span, ...]:
    pieces: list[tuple[int, int, str, int, int]] = []  # start, end, kind, line0, line1
    lines = _lines(text)
    if first_line is not None:
        pieces.extend(_code_blocks(lines))
    else:
        pieces.extend(_markdown_blocks(text, lines))
    spans: list[Span] = []
    for start, end, kind, l0, l1 in pieces:
        start, end = _trim(text, start, end)
        if start >= end:
            continue
        on_lines = kind == "lines" and first_line is not None
        spans.append(
            Span(
                n=len(spans) + 1,
                start=start,
                end=end,
                kind=kind,  # type: ignore[arg-type]
                line_start=first_line + l0 if on_lines else None,
                line_end=first_line + l1 if on_lines else None,
            )
        )
    return tuple(spans)


def _lines(text: str) -> list[tuple[int, int, str]]:
    """(start, end, line) per line, end excluding the newline."""
    out = []
    pos = 0
    for line in text.split("\n"):
        out.append((pos, pos + len(line), line))
        pos += len(line) + 1
    return out


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _code_blocks(lines: list[tuple[int, int, str]], base: int = 0):
    """Blocks of non-blank lines, cut at blank lines and at MAX_CODE_LINES. Yields
    (start, end, "lines", first, last) with line indexes relative to the chunk."""
    block: list[int] = []

    def flush():
        if block:
            yield (
                lines[block[0]][0],
                lines[block[-1]][1],
                "lines",
                base + block[0],
                base + block[-1],
            )
            block.clear()

    for i, (_, _, line) in enumerate(lines):
        if not line.strip():
            yield from flush()
            continue
        block.append(i)
        if len(block) >= MAX_CODE_LINES:
            yield from flush()
    yield from flush()


def _markdown_blocks(text: str, lines: list[tuple[int, int, str]]):
    """Walk the lines: fences become line blocks; headings, list items and table rows are
    units; paragraph text is cut into sentences."""
    i = 0
    para: list[int] = []
    fences = [n for n, (_, _, line) in enumerate(lines) if _FENCE.match(line)]
    info = [bool(lines[n][2].strip().strip("`~").strip()) for n in fences]
    if fences and not info[0] and (len(fences) % 2 or (len(fences) > 1 and info[1])):
        # A bare first fence that cannot be an opening one (an odd number of fences, or the
        # next fence has a language tag and so opens a block): the chunk was cut inside a
        # code block, so everything up to that fence is code and the fence closes it.
        yield from _code_blocks(lines[: fences[0] + 1])
        i = fences[0] + 1

    def flush_para():
        if para:
            start, end = lines[para[0]][0], lines[para[-1]][1]
            for s, e in sentence_bounds(text, start, end):
                yield (s, e, "sentence", 0, 0)
            para.clear()

    while i < len(lines):
        start, end, line = lines[i]
        fence = _FENCE.match(line)
        if fence:
            yield from flush_para()
            marker = fence.group(1)
            j = i + 1
            while j < len(lines) and not lines[j][2].lstrip().startswith(marker[0] * len(marker)):
                j += 1
            last = min(j, len(lines) - 1)
            body = lines[i : last + 1]
            # The opening fence line goes with the first block and the closing one with the
            # last, so a highlighted block is a readable piece of the fenced code.
            yield from _code_blocks(body, base=i)
            i = last + 1
            continue
        if not line.strip():
            yield from flush_para()
        elif _HEADING.match(line):
            yield from flush_para()
            yield (start, end, "sentence", i, i)
        elif _TABLE_ROW.match(line):
            yield from flush_para()
            # A header row and its |---| rule are one unit.
            if i + 1 < len(lines) and _TABLE_RULE.match(lines[i + 1][2]):
                yield (start, lines[i + 1][1], "sentence", i, i + 1)
                i += 1
            else:
                yield (start, end, "sentence", i, i)
        elif _LIST_ITEM.match(line):
            yield from flush_para()
            para.append(i)
        else:
            para.append(i)
        i += 1
    yield from flush_para()


def sentence_bounds(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Sentence boundaries inside text[start:end], as (start, end) offsets. Ignores full stops
    inside `inline code`, after common abbreviations and in version numbers."""
    end = len(text) if end is None else end
    out: list[tuple[int, int]] = []
    cur = start
    region = text[start:end]
    for m in _BOUNDARY.finditer(region):
        stop = start + m.end()
        if region[: m.start()].count("`") % 2:
            continue  # inside inline code
        word = re.search(r"([\w.]+)$", region[: m.start()])
        if word and word.group(1).lower().rstrip(".") in _ABBREVIATIONS:
            continue
        out.append((cur, stop))
        cur = stop
    out.append((cur, end))
    return [(s, e) for s, e in out if text[s:e].strip()]


def split_sentences(text: str) -> list[str]:
    """An answer's text as sentences (for an answer that arrived as one string)."""
    return [text[s:e].strip() for s, e in sentence_bounds(text)]


# --- span ids ----------------------------------------------------------------------------------


def labels(chunks: list[RetrievedChunk]) -> dict[str, str]:
    """chunk id -> local label (`c1`, `c2`, ...) in the order the run retrieved them."""
    return {r.chunk.id: f"c{i}" for i, r in enumerate(chunks, start=1)}


def span_lines(chunk: Chunk, label: str) -> list[str]:
    """The chunk's spans as prompt lines, each led by the id the model cites it by."""
    return [f"[{label}.s{s.n}] {s.text(chunk.text)}" for s in split_spans(chunk)]


def parse_span_id(raw: str) -> list[tuple[int, int]]:
    """`c2.s4` -> [(2, 4)]; a range `c2.s4-s6` (or `c2.s4-6`) -> each span in it. Brackets
    and spaces a model copies along are ignored. Unparseable ids give []."""
    m = _SPAN_ID.match(raw.strip().strip("[]()").strip())
    if not m:
        return []
    doc, first = int(m.group(1)), int(m.group(2))
    last = int(m.group(3)) if m.group(3) else first
    if last < first or last - first > 20:
        return [(doc, first)]
    return [(doc, n) for n in range(first, last + 1)]


def answer_type(style: str) -> type[Answer] | type[SpanAnswer] | type[MarkedAnswer]:
    """The schema the model fills for a `citation_style`."""
    return {"quotes": Answer, "spans": SpanAnswer, "inline": MarkedAnswer}[style]


def from_marked(out: MarkedAnswer) -> SpanAnswer:
    """Prose with inline markers as sentences with their span ids. The markers are taken out,
    the clean text is split into sentences, and each marker goes to the last sentence that
    starts before it: "A [c1.s2]. B." and "A. [c1.s2] B." both cite c1.s2 for A."""
    clean, cuts = [], []  # cuts: (position in the clean text, ids)
    pos = length = 0
    for m in _MARKER.finditer(out.answer):
        clean.append(out.answer[pos : m.start()])
        length += m.start() - pos
        cuts.append((length, [i.strip() for i in re.split(r"[,;]", m.group(1))]))
        pos = m.end()
    clean.append(out.answer[pos:])
    text = "".join(clean)
    bounds = sentence_bounds(text)
    sentences = [AnswerSentence(text=text[a:b].strip(), spans=[]) for a, b in bounds]
    for at, ids in cuts:
        owner = max((i for i, (a, _) in enumerate(bounds) if a < at), default=0)
        if sentences:
            sentences[owner].spans.extend(ids)
    return SpanAnswer(sentences=sentences, refused=out.refused)


def to_answer(out: SpanAnswer | MarkedAnswer, retrieved: list[RetrievedChunk]) -> Answer:
    """The flat `Answer` every guard, evaluator and screen reads, built from a sentence-level
    answer. Each cited span becomes a `Citation` whose quote is the span's own text, so the
    quote check passes by construction; an id that names no excerpt keeps the raw id as its
    chunk id (an unknown id), and one that names an excerpt but no span in it gets an empty
    quote (a quote not found). Both then fail the usual checks with the usual consequences."""
    if isinstance(out, MarkedAnswer):
        out = from_marked(out)
    by_label = {f"c{i}": r.chunk for i, r in enumerate(retrieved, start=1)}
    sentences: list[str] = []
    citations: list[Citation] = []
    for i, sentence in enumerate(out.sentences):
        sentences.append(sentence.text.strip())
        seen: set[str] = set()
        for raw in sentence.spans:
            parsed = parse_span_id(raw)
            if not parsed:
                citations.append(
                    Citation(chunk_id=raw.strip(), quote="", span=raw.strip(), sentence=i)
                )
                continue
            for doc, n in parsed:
                span_id = f"c{doc}.s{n}"
                if span_id in seen:
                    continue
                seen.add(span_id)
                chunk = by_label.get(f"c{doc}")
                if chunk is None:
                    citations.append(
                        Citation(chunk_id=f"c{doc}", quote="", span=span_id, sentence=i)
                    )
                    continue
                spans = split_spans(chunk)
                quote = spans[n - 1].text(chunk.text) if 0 < n <= len(spans) else ""
                citations.append(Citation(chunk_id=chunk.id, quote=quote, span=span_id, sentence=i))
    return Answer(
        answer=join_sentences(sentences),
        citations=citations,
        refused=out.refused,
        sentences=sentences,
    )


def join_sentences(sentences: list[str]) -> str:
    """Answer text from its sentences: spaces between prose, line breaks around code."""
    out = ""
    prev_multiline = False
    for s in filter(None, sentences):
        multiline = "\n" in s
        if out:
            out += "\n" if multiline or prev_multiline else " "
        out += s
        prev_multiline = multiline
    return out


def span_in_chunk(span_id: str, chunk: Chunk) -> bool:
    """Whether the span number exists in the chunk (the excerpt label is resolved by the
    caller)."""
    parsed = parse_span_id(span_id)
    return bool(parsed) and all(0 < n <= len(split_spans(chunk)) for _, n in parsed)


def as_span_answer(answer: Answer) -> SpanAnswer:
    """The inverse view, for a stored answer: sentences with the span ids cited on each."""
    sentences = answer.sentences or split_sentences(answer.answer)
    per: list[list[str]] = [[] for _ in sentences]
    for c in answer.citations:
        if c.span and c.sentence is not None and 0 <= c.sentence < len(per):
            per[c.sentence].append(c.span)
    return SpanAnswer(
        sentences=[AnswerSentence(text=t, spans=s) for t, s in zip(sentences, per, strict=True)],
        refused=answer.refused,
    )


_WORD = re.compile(r"[a-z0-9_]{4,}")


def _content_words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def sentence_citations(answer: Answer) -> list[tuple[str, list[Citation]]]:
    """Each answer sentence with the citations attached to it.

    A span-cited answer says which sentence each citation belongs to. A quote-cited answer
    does not, so each quote is attached to the sentence it shares the most words of four or
    more letters with (at least two), and a quote that shares fewer with every sentence is
    attached to none. That alignment is an approximation, there only so quote-cited runs can
    be scored on the same terms."""
    if answer.sentences is not None:
        per: list[list[Citation]] = [[] for _ in answer.sentences]
        for c in answer.citations:
            if c.sentence is not None and 0 <= c.sentence < len(per):
                per[c.sentence].append(c)
        return list(zip(answer.sentences, per, strict=True))
    sentences = split_sentences(answer.answer)
    words = [_content_words(s) for s in sentences]
    per = [[] for _ in sentences]
    for c in answer.citations:
        q = _content_words(c.quote)
        if not q or not sentences:
            continue
        best = max(range(len(sentences)), key=lambda i: len(words[i] & q))
        if len(words[best] & q) >= 2:
            per[best].append(c)
    return list(zip(sentences, per, strict=True))
