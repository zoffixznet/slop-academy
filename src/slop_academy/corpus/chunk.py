"""Markdown-aware chunking: split on headers first, then recursively by size with overlap."""

from __future__ import annotations

import hashlib

from langchain_text_splitters import (
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from ..schemas import Chunk
from .load import Document

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]
MIN_CHUNK_CHARS = 60


def chunk_id(source: str, path: str, heading: str, text: str) -> str:
    """Stable id: same source, path, heading and content always give the same id."""
    digest = hashlib.sha256(f"{source}\x00{path}\x00{heading}\x00{text}".encode()).hexdigest()
    return digest[:12]


def chunk_document(doc: Document, chunk_size: int = 1200, chunk_overlap: int = 150) -> list[Chunk]:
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
            chunks.append(
                Chunk(
                    id=chunk_id(doc.source, doc.path, heading, piece),
                    source=doc.source,
                    path=doc.path,
                    title=doc.title,
                    heading=heading,
                    url=doc.url,
                    text=piece,
                    doc_hash=doc.hash,
                )
            )
    # Identical pieces inside one document (repeated boilerplate) collapse to one chunk.
    unique: dict[str, Chunk] = {}
    for c in chunks:
        unique.setdefault(c.id, c)
    return list(unique.values())
