"""RAPTOR, per document (lab 60): a tree of summaries indexed beside the leaves.

The chunks under one heading become a section summary and the sections a document summary;
each summary is a synthetic `Chunk` (`kind` "summary") that carries the document's source,
path and hash, so it is replaced or removed with the document, and the ids of the leaves it
stands for in `children`. A summary has no heading an eval case expects and its text is the
model's, not the documentation's, so what a search does with a summary hit is a setting
(SLOP_SUMMARY_NODES): keep it, swap its children in (`SummaryExpander`), or search the
leaves only. The summaries are cached like context lines (store/context_cache.py).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..corpus.chunk import chunk_id
from ..corpus.load import Document
from ..llm import translate_errors
from ..logs import get_logger, log_event
from ..schemas import Chunk, RetrievedChunk
from .context_cache import ContextCache, Written, cache_path, ingest_writer, ollama_usage
from .qdrant import VectorStore
from .transform import ChunkTransform

if TYPE_CHECKING:
    from ..config import Settings
    from .embeddings import DenseEncoder

log = get_logger("ingest.raptor")

NAME = "raptor-v1"
SUMMARY = "summary"
SECTION_LEVELS = 2  # "H1 > H2" of the heading path; `Class` of `Class.method`
MIN_SECTION_CHUNKS = 2  # a one-chunk section is its own summary
MAX_INPUT_CHARS = 16_000
MAX_TOKENS = 220
EXCERPT_CHARS = 500

SYSTEM = (
    "You summarise software documentation and source code for a search index. Answer with "
    "the summary only, as plain prose, no preamble and no headings."
)
SECTION_PROMPT = (
    'Summarise this section of the page "{title}" ({heading}) in three to five sentences for '
    "a search index: name the product or framework and the concepts, classes, functions, "
    "options and commands it covers, and what a reader would use them for. Do not add "
    "anything the text does not say.\n\n<section>\n{text}\n</section>"
)
DOCUMENT_PROMPT = (
    'Summarise the page "{title}" in four to six sentences for a search index, from these '
    "summaries and excerpts of its sections: name the product or framework and the concepts, "
    "classes, functions, options and commands the page covers, and what a reader would use "
    "them for. Do not add anything the text does not say.\n\n<sections>\n{text}\n</sections>"
)


def section_key(chunk: Chunk) -> str:
    """The section a leaf belongs to: the first two levels of a heading path, or the class
    of a `Class.method` code chunk."""
    if chunk.line_start is not None:
        return chunk.heading.split(".", 1)[0]
    return " > ".join(chunk.heading.split(" > ")[:SECTION_LEVELS])


def summary_node(
    doc: Document, key: str, text: str, children: list[str], page: bool = False
) -> Chunk:
    """A summary as a chunk: the document's keys, an empty heading, the section named in the
    context line (so the embedder sees it) and the leaves in `children`. `page` marks the
    summary of the whole document; a section with an empty key is the untitled top of a page
    (the chunks above its first heading), which is not the same thing."""
    if page:
        context = f"A summary of the whole page {doc.title}."
    elif key:
        context = f"A summary of {doc.title} > {key}."
    else:
        context = f"A summary of the top of the page {doc.title}."
    return Chunk(
        id=chunk_id(doc.source, doc.path, f"{SUMMARY}:page" if page else f"{SUMMARY}:{key}", text),
        source=doc.source,
        path=doc.path,
        title=doc.title,
        heading="",
        url=doc.url,
        text=text,
        doc_hash=doc.hash,
        context=context,
        kind=SUMMARY,
        children=children,
    )


class RaptorTransform(ChunkTransform):
    name = NAME

    def __init__(
        self,
        llm: Any,
        cache: ContextCache,
        model: str,
        settings: Settings | None = None,
        max_input_chars: int = MAX_INPUT_CHARS,
    ) -> None:
        self.llm = llm
        self.cache = cache
        self.model = model
        self.settings = settings
        self.max_input_chars = max_input_chars
        self.calls = 0
        self.cached = 0
        self.nodes = 0
        self.prompt_tokens = 0
        self.output_tokens = 0

    def transform(self, doc: Document, chunks: list[Chunk]) -> list[Chunk]:
        leaves = [c for c in chunks if c.kind == "chunk"]
        if len(leaves) < MIN_SECTION_CHUNKS:
            return chunks
        began = time.perf_counter()
        calls_before = self.calls
        sections: dict[str, list[Chunk]] = {}
        for leaf in leaves:
            sections.setdefault(section_key(leaf), []).append(leaf)
        nodes: list[Chunk] = []
        parts: list[str] = []
        for key, members in sections.items():
            if len(members) < MIN_SECTION_CHUNKS:
                parts.append(f"{key or 'top'}: {members[0].text[:EXCERPT_CHARS]}")
                continue
            prompt = SECTION_PROMPT.format(
                title=doc.title,
                heading=key or "top of the page",
                text="\n\n".join(m.text for m in members)[: self.max_input_chars],
            )
            text = self._write(doc, f"section:{key}", prompt)
            if text:
                nodes.append(summary_node(doc, key, text, [m.id for m in members]))
                parts.append(f"{key or 'top'}: {text}")
            else:
                parts.append(f"{key or 'top'}: {members[0].text[:EXCERPT_CHARS]}")
        if len(sections) > 1:
            prompt = DOCUMENT_PROMPT.format(
                title=doc.title, text="\n\n".join(parts)[: self.max_input_chars]
            )
            text = self._write(doc, "document", prompt)
            if text:
                nodes.append(summary_node(doc, "", text, [c.id for c in leaves], page=True))
        self.nodes += len(nodes)
        log_event(
            log,
            "raptor.document",
            source=doc.source,
            path=doc.path,
            leaves=len(leaves),
            sections=len(sections),
            nodes=len(nodes),
            calls=self.calls - calls_before,
            seconds=round(time.perf_counter() - began, 3),
        )
        return [*chunks, *nodes]

    def _write(self, doc: Document, key: str, prompt: str) -> str:
        hit = self.cache.get(self.name, self.model, doc.hash, key)
        if hit is not None:
            self.cached += 1
            return "" if hit.rejected else hit.text
        messages = [SystemMessage(content=SYSTEM), HumanMessage(content=prompt)]
        started = time.perf_counter()
        if self.settings is not None:
            with translate_errors(self.settings):
                reply = self.llm.invoke(messages)
        else:
            reply = self.llm.invoke(messages)
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        text = " ".join(content.strip().strip("\"'` ").split())
        prompt_tokens, output_tokens, seconds = ollama_usage(reply)
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.output_tokens += output_tokens
        self.cache.put(
            self.name,
            self.model,
            doc.hash,
            key,
            Written(
                text,
                rejected=not text,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                seconds=seconds or round(time.perf_counter() - started, 3),
            ),
        )
        return text


def raptor_transform(settings: Settings) -> RaptorTransform:
    """The registry's factory: the configured chat model and the cache under the data dir."""
    return RaptorTransform(
        ingest_writer(settings, MAX_TOKENS),
        ContextCache(cache_path(settings)),
        str(settings.chat),
        settings=settings,
    )


def _children_filter(ids: list[str]):
    from qdrant_client import models

    return models.Filter(must=[models.FieldCondition(key="id", match=models.MatchAny(any=ids))])


class SummaryExpander:
    """In the retriever's reranker slot: every summary among the candidates is replaced by
    its children, ranked by their own dense similarity to the query and carrying their own
    dense scores (so the refusal floor reads real similarities), before the top-k cut. A
    child already among the candidates stays where it first appeared."""

    def __init__(self, store: VectorStore, dense: DenseEncoder) -> None:
        self.store = store
        self.dense = dense
        self.expanded = 0

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not any(c.chunk.kind == SUMMARY for c in candidates):
            return candidates
        qvec = self.dense.embed_query(query)
        out: list[RetrievedChunk] = []
        seen: set[str] = set()
        for hit in candidates:
            if hit.chunk.kind != SUMMARY:
                if hit.chunk.id not in seen:
                    seen.add(hit.chunk.id)
                    out.append(hit)
                continue
            self.expanded += 1
            if not hit.chunk.children:
                continue
            ranked = self.store.dense_search(
                qvec, len(hit.chunk.children), _children_filter(hit.chunk.children)
            )
            for child, score in ranked:
                if child.id in seen:
                    continue
                seen.add(child.id)
                out.append(
                    hit.model_copy(
                        update={"chunk": child, "dense_score": score, "dense_rank": None}
                    )
                )
        return out
