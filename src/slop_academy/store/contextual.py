"""Contextual retrieval (lab 60): a model-written line of context on every chunk.

For each chunk the chat model sees the document and the chunk and writes one or two
sentences that say which framework, which page and which concept the chunk is about. The
line goes into `Chunk.context`, which ingest embeds above the text in both the dense and the
sparse vector and never puts in the text a citation quotes.

The prompt is laid out for Ollama's KV cache: the document comes first, identical for every
chunk of the document, the chunk and the instructions last, and a document's chunks go
through back to back, so the server evaluates the document once per document rather than
once per chunk. A document longer than `head_chars` does not fit next to the chunk in the
model's context, so it goes in as its head plus a window around the chunk; the head is still
a shared prefix. The lines are cached (store/context_cache.py), so a crash or a rebuild with
the same name and model costs no calls.
"""

from __future__ import annotations

import logging
import re
import time
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..corpus.load import Document
from ..llm import translate_errors
from ..logs import get_logger, log_event
from ..schemas import Chunk
from .context_cache import ContextCache, Written, cache_path, ingest_writer, ollama_usage
from .spans import Spans
from .transform import ChunkTransform

if TYPE_CHECKING:
    from ..config import Settings

log = get_logger("ingest.context")

NAME = "contextual-v1"
# About 3,000 tokens of document in the prompt before a long one is cut (the chat model's
# window is 8K and the chunk, the instructions and the answer need their share).
HEAD_CHARS = 10_000
WINDOW_CHARS = 5_000
MAX_TOKENS = 96

SYSTEM = (
    "You annotate chunks of software documentation and source code for a search index. "
    "Answer with the annotation only, no preamble and no quotation marks."
)
DOCUMENT = "<document>\n{document}\n</document>\n\n"
INSTRUCTIONS = (
    "Here is the chunk we want to situate within the whole document:\n"
    "<chunk>\n{chunk}\n</chunk>\n\n"
    "Write one or two sentences that say which product or framework and which page or file "
    "the chunk is from and which concept, class, function, option or command it is about, so "
    "that a search for those finds the chunk. Do not summarise or restate the chunk."
)

_LABEL = re.compile(r"^\s*(context|annotation|note)\s*:\s*", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?](\s|$)")


def document_prefix(
    doc: Document, span: tuple[int, int] | None, head_chars: int, window: int
) -> str:
    """The document as the prompt carries it: whole when it fits in `head_chars`, otherwise
    its head and a window of `window` characters around the chunk (or the head alone when
    the chunk was not found). The cut is marked, so the model does not take the two parts for
    adjacent text."""
    text = doc.text
    if len(text) <= head_chars:
        return text
    head = text[:head_chars]
    if span is None or span[0] < head_chars:
        return head + "\n[...]\n"
    start, end = span
    lead = max(head_chars, start - (window - (end - start)) // 2)
    piece = text[lead : lead + window]
    tail = "" if lead + window >= len(text) else "\n[...]\n"
    return f"{head}\n[...]\n{piece}{tail}"


def clean(answer: str) -> str:
    """The model's answer as a context line: labels and wrapping quotes dropped, whitespace
    collapsed."""
    text = _LABEL.sub("", answer.strip())
    text = text.strip("\"'` \n")
    return " ".join(text.split())


def rejection(line: str, chunk_text: str) -> str | None:
    """Why a line is not usable: empty, longer than the chunk it annotates (then it is a
    rewrite, not a note), or repeating the chunk's first sentence (then it adds nothing the
    embedder did not have). None when it passes."""
    if not line:
        return "empty"
    if len(line) > len(chunk_text):
        return "longer than the chunk"
    first = chunk_text.strip()
    cut = _SENTENCE_END.search(first)
    first = first[: cut.end()] if cut else first.split("\n", 1)[0]
    first = " ".join(first.split()).lower()
    if len(first) >= 30 and first in line.lower():
        return "repeats the chunk"
    return None


class ContextualTransform(ChunkTransform):
    name = NAME

    def __init__(
        self,
        llm: Any,
        cache: ContextCache,
        model: str,
        settings: Settings | None = None,
        head_chars: int = HEAD_CHARS,
        window_chars: int = WINDOW_CHARS,
    ) -> None:
        self.llm = llm
        self.cache = cache
        self.model = model
        self.settings = settings
        self.head_chars = head_chars
        self.window_chars = window_chars
        self.calls = 0
        self.cached = 0
        self.rejected = 0
        self.prompt_tokens = 0
        self.output_tokens = 0

    def transform(self, doc: Document, chunks: list[Chunk]) -> list[Chunk]:
        began = time.perf_counter()
        spans = Spans(doc)
        calls = cached = rejected = 0
        counts: list[int] = []  # prompt tokens per call, in order: the prefix-reuse check
        out: list[Chunk] = []
        for chunk in chunks:
            hit = self.cache.get(self.name, self.model, doc.hash, chunk.id)
            if hit is None:
                hit = self._write(doc, chunk, spans.find(chunk))
                self.cache.put(self.name, self.model, doc.hash, chunk.id, hit)
                calls += 1
                counts.append(hit.prompt_tokens)
                self.prompt_tokens += hit.prompt_tokens
                self.output_tokens += hit.output_tokens
            else:
                cached += 1
            rejected += hit.rejected
            out.append(chunk.model_copy(update={"context": "" if hit.rejected else hit.text}))
        self.calls += calls
        self.cached += cached
        self.rejected += rejected
        log_event(
            log,
            "context.document",
            source=doc.source,
            path=doc.path,
            chars=len(doc.text),
            chunks=len(chunks),
            calls=calls,
            cached=cached,
            rejected=rejected,
            prompt_tokens=sum(counts),
            first_prompt_tokens=counts[0] if counts else 0,
            later_prompt_tokens=max(counts[1:], default=0),
            seconds=round(time.perf_counter() - began, 3),
        )
        return out

    def _write(self, doc: Document, chunk: Chunk, span: tuple[int, int] | None) -> Written:
        prefix = document_prefix(doc, span, self.head_chars, self.window_chars)
        messages = [
            SystemMessage(content=SYSTEM),
            HumanMessage(
                content=DOCUMENT.format(document=prefix) + INSTRUCTIONS.format(chunk=chunk.text)
            ),
        ]
        started = time.perf_counter()
        if self.settings is not None:
            with translate_errors(self.settings):
                reply = self.llm.invoke(messages)
        else:
            reply = self.llm.invoke(messages)
        line = clean(reply.content if isinstance(reply.content, str) else str(reply.content))
        why = rejection(line, chunk.text)
        prompt_tokens, output_tokens, seconds = ollama_usage(reply)
        if why is not None:
            log_event(
                log,
                "context.rejected",
                level=logging.WARNING,
                path=doc.path,
                chunk=chunk.id,
                reason=why,
                line=line[:120],
            )
        return Written(
            line,
            rejected=why is not None,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            seconds=seconds or round(time.perf_counter() - started, 3),
        )


def contextual_transform(settings: Settings) -> ContextualTransform:
    """The registry's factory: the configured chat model and the cache under the data dir."""
    return ContextualTransform(
        ingest_writer(settings, MAX_TOKENS),
        ContextCache(cache_path(settings)),
        str(settings.chat),
        settings=settings,
    )
