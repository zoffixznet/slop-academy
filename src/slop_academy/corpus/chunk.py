"""Chunking. Markdown splits on headers first, then by size with overlap; Python source splits
on top-level definitions (and long classes on their methods) and keeps line ranges; anything
else is split by size. Every chunk id is a stable hash of where it came from and what it says."""

from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Iterator

from langchain_text_splitters import (
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from ..schemas import Chunk
from .load import Document

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]
MIN_CHUNK_CHARS = 60
MARKDOWN_SUFFIXES = (".md", ".mdx", ".markdown")
MODULE_HEADING = "module"


_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def source_lines(text: str) -> list[str]:
    """Lines as Python and editors number them. `str.splitlines` also breaks at form feeds,
    vertical tabs, NEL and the Unicode line separators, which would shift every line range
    after one of those characters in a comment or string."""
    lines = _LINE_BREAK.split(text)
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def chunk_id(source: str, path: str, heading: str, text: str) -> str:
    """Stable id: same source, path, heading and content always give the same id."""
    digest = hashlib.sha256(f"{source}\x00{path}\x00{heading}\x00{text}".encode()).hexdigest()
    return digest[:12]


def chunk_document(doc: Document, chunk_size: int = 1200, chunk_overlap: int = 150) -> list[Chunk]:
    """Chunk by the document's kind: Python source by definition, markdown (and anything an
    extractor turned into markdown) by heading, the rest by size."""
    lower = doc.path.lower()
    if lower.endswith(".py"):
        chunks = chunk_python(doc, chunk_size)
    elif doc.extracted or lower.endswith(MARKDOWN_SUFFIXES):
        chunks = chunk_markdown(doc, chunk_size, chunk_overlap)
    else:
        chunks = chunk_text(doc, chunk_size)
    # Identical pieces inside one document (repeated boilerplate) collapse to one chunk.
    unique: dict[str, Chunk] = {}
    for c in chunks:
        unique.setdefault(c.id, c)
    return list(unique.values())


def _make(doc: Document, heading: str, text: str, start: int | None, end: int | None) -> Chunk:
    return Chunk(
        id=chunk_id(doc.source, doc.path, heading, text),
        source=doc.source,
        path=doc.path,
        title=doc.title,
        heading=heading,
        url=doc.url,
        text=text,
        doc_hash=doc.hash,
        line_start=start,
        line_end=end,
        allowed_groups=list(doc.allowed_groups),
    )


# --- markdown ---------------------------------------------------------------------------------


def chunk_markdown(doc: Document, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=True)
    size_splitter = RecursiveCharacterTextSplitter.from_language(
        Language.MARKDOWN, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks: list[Chunk] = []
    for section in header_splitter.split_text(doc.text):
        heading = " > ".join(section.metadata[k] for _, k in HEADERS if k in section.metadata)
        for piece in size_splitter.split_text(section.page_content):
            piece = piece.strip()
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            chunks.append(_make(doc, heading, piece, None, None))
    return chunks


# --- plain text (Makefile, YAML, ...) ---------------------------------------------------------


def chunk_text(doc: Document, chunk_size: int) -> list[Chunk]:
    """Size-bounded windows of whole lines, cut at blank lines where possible, with line
    ranges. No overlap, so every line belongs to exactly one chunk."""
    lines = source_lines(doc.text)
    return [
        _make(doc, "", text, start, end)
        for start, end, text in _line_windows(lines, 1, chunk_size)
        if len(text.strip()) >= MIN_CHUNK_CHARS
    ]


def _line_windows(
    lines: list[str], first_lineno: int, chunk_size: int
) -> Iterator[tuple[int, int, str]]:
    """Yield (start, end, text) windows of at most chunk_size characters, preferring to break
    after a blank line. Line numbers are 1-based and inclusive."""
    start = 0
    while start < len(lines):
        size = 0
        end = start
        last_blank = None
        while end < len(lines) and (size + len(lines[end]) + 1 <= chunk_size or end == start):
            size += len(lines[end]) + 1
            if not lines[end].strip():
                last_blank = end
            end += 1
        if end < len(lines) and last_blank is not None and last_blank > start:
            end = last_blank + 1  # keep the blank line with the chunk before it
        text = "\n".join(lines[start:end]).strip("\n")
        yield first_lineno + start, first_lineno + end - 1, text
        start = end


# --- python -----------------------------------------------------------------------------------


def _first_line(node: ast.stmt) -> int:
    decorators = getattr(node, "decorator_list", None) or []
    return min([node.lineno, *[d.lineno for d in decorators]])


def _segments(
    body: list[ast.stmt], first: int, last: int, prefix: str = ""
) -> Iterator[tuple[str, int, int]]:
    """(name, start, end) for each definition in `body`, with the statements between them
    grouped under the module heading (or the class name inside a class)."""
    loose_name = prefix.rstrip(".") if prefix else MODULE_HEADING
    pending = first
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = _first_line(node)
            if start > pending:
                yield loose_name, pending, start - 1
            yield f"{prefix}{node.name}", start, node.end_lineno or start
            pending = (node.end_lineno or start) + 1
    if pending <= last:
        yield loose_name, pending, last


def chunk_python(doc: Document, chunk_size: int) -> list[Chunk]:
    """One chunk per top-level function or class, the module docstring, imports and constants
    as the first chunk, long classes split into a header plus one chunk per method, and any
    oversized piece cut into line windows. The heading is the qualified name (`Class.method`)
    and every chunk carries its line range."""
    try:
        tree = ast.parse(doc.text)
    except SyntaxError:
        return chunk_text(doc, chunk_size)
    lines = source_lines(doc.text)
    if not lines:
        return []

    def text_of(start: int, end: int) -> str:
        return "\n".join(lines[start - 1 : end]).strip("\n")

    by_name = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    pieces: list[tuple[str, int, int]] = []
    for name, start, end in _segments(tree.body, 1, len(lines)):
        node = by_name.get(name)
        if isinstance(node, ast.ClassDef) and len(text_of(start, end)) > chunk_size:
            # Header (docstring, attributes) as `Class`, then `Class.method` per method.
            pieces.extend(_segments(node.body, start, end, prefix=f"{name}."))
        else:
            pieces.append((name, start, end))

    chunks: list[Chunk] = []
    for name, start, end in pieces:
        text = text_of(start, end)
        if len(text.strip()) < MIN_CHUNK_CHARS:
            continue
        if len(text) <= chunk_size * 2:
            chunks.append(_make(doc, name, text, start, end))
            continue
        for s, e, piece in _line_windows(lines[start - 1 : end], start, chunk_size):
            if len(piece.strip()) >= MIN_CHUNK_CHARS:
                chunks.append(_make(doc, name, piece, s, e))
    return chunks
