"""Lab 60's chunk transforms: contextual retrieval, late chunking and the RAPTOR tree, with
the cache they share, the span finder, the summary expander and the registry entries."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient

from slop_academy.config import Settings
from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.load import Document
from slop_academy.errors import ConfigError
from slop_academy.evals.experiments import SETTING_KEYS
from slop_academy.runtime import build_runtime
from slop_academy.schemas import Chunk, RetrievedChunk
from slop_academy.store import contextual, late, raptor
from slop_academy.store.context_cache import ContextCache, Written, ollama_usage
from slop_academy.store.contextual import ContextualTransform, document_prefix
from slop_academy.store.embeddings import DENSE_PROVIDERS, HashEmbedder, HashingBM25, encoder_name
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.late import LateChunkingTransform, pool, windows
from slop_academy.store.qdrant import VectorStore
from slop_academy.store.raptor import RaptorTransform, SummaryExpander, section_key, summary_node
from slop_academy.store.retriever import Retriever
from slop_academy.store.spans import Spans
from slop_academy.store.transform import CHUNK_TRANSFORMS, ScopedTransform, chunk_transform

MARKDOWN = """# Output validators

## The hook

An output validator runs after the model answered and before the result is returned.

    agent = Agent(model)
    @agent.output_validator
    def check(ctx, value):
        return value

The second argument is the value the model returned, and the callback may raise ModelRetry
to ask for another attempt with a message the model sees.

## Retries

Each retry counts against the agent's retries setting, which defaults to one more attempt.
After that the run fails with an UnexpectedModelBehavior error and the last validation
message attached so that the caller can see why.
"""

PYTHON = '''"""Module docstring about retries and validators for the output step of an agent."""

import math


def first(value):
    """The first helper, returning the value doubled for the output validator example."""
    return value * 2


class Agent:
    """A tiny agent with two methods so that the class splits into section chunks."""

    def run(self, question):
        """Run the question through the model and return the validated output value."""
        return question

    def validate(self, value):
        """Validate the output value and raise when the model answered with nothing."""
        if not value:
            raise ValueError("empty")
        return value
'''


def _doc(
    text: str = MARKDOWN, path: str = "validators.md", source: str = "pydantic-ai"
) -> Document:
    return Document(source, path, "Output validators", None, text)


def _store() -> VectorStore:
    return VectorStore(QdrantClient(":memory:"), "t")


def reply(text: str, prompt_tokens: int = 300, output_tokens: int = 20) -> AIMessage:
    return AIMessage(
        content=text,
        response_metadata={
            "prompt_eval_count": prompt_tokens,
            "eval_count": output_tokens,
            "total_duration": 1_500_000_000,
        },
    )


PROMPTS: list[list] = []  # every prompt the fake chat model was given since `_chat()`


class RecordingChat(FakeMessagesListChatModel):
    """Replays scripted replies and keeps every prompt it was given in PROMPTS."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        PROMPTS.append(messages)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _chat(*texts: str) -> RecordingChat:
    chat = RecordingChat(responses=[reply(t) for t in texts])
    PROMPTS.clear()
    return chat


# --- the cache ------------------------------------------------------------------------------


def test_the_cache_keeps_what_was_written_and_its_cost_across_reopening(tmp_path):
    path = tmp_path / "chunk-context.sqlite"
    cache = ContextCache(path)
    assert cache.get("ctx-v1", "m", "h", "c1") is None
    cache.put(
        "ctx-v1",
        "m",
        "h",
        "c1",
        Written("A line.", prompt_tokens=120, output_tokens=9, seconds=0.4),
    )
    cache.put("ctx-v1", "m", "h", "c2", Written("", rejected=True, prompt_tokens=100, seconds=0.2))
    cache.close()
    again = ContextCache(path)
    assert again.get("ctx-v1", "m", "h", "c1") == Written("A line.", False, 120, 9, 0.4)
    assert again.get("ctx-v1", "m", "h", "c2").rejected
    assert again.get("ctx-v2", "m", "h", "c1") is None  # another prompt version
    assert again.totals("ctx-v1", "m") == {
        "calls": 2,
        "rejected": 1,
        "prompt_tokens": 220,
        "output_tokens": 9,
        "seconds": 0.6,
    }
    assert again.totals("ctx-v1", "other-model")["calls"] == 0


def test_usage_comes_from_ollama_metadata_or_the_usage_block_or_is_zero():
    assert ollama_usage(reply("x", 250, 12)) == (250, 12, 1.5)
    fallback = AIMessage(
        content="x", usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    )
    assert ollama_usage(fallback) == (7, 3, 0.0)
    assert ollama_usage(AIMessage(content="x")) == (0, 0, 0.0)


# --- spans ----------------------------------------------------------------------------------


def test_spans_find_markdown_chunks_despite_stripped_indentation_and_code_chunks_by_text():
    doc = _doc()
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=0)
    assert len(chunks) >= 3
    spans = Spans(doc)
    for c in chunks:
        span = spans.find(c)
        assert span is not None, c.text[:40]
        start, end = span
        # The same text once whitespace is ignored, since the splitter stripped the code block's indentation.
        assert "".join(doc.text[start:end].split()) == "".join(c.text.split())
    code = Document("repo", "agent.py", "agent.py", None, PYTHON)
    for c in chunk_document(code, chunk_size=200):
        span = Spans(code).find(c)
        assert span is not None and "".join(code.text[span[0] : span[1]].split()) == "".join(
            c.text.split()
        )
    stranger = Chunk(
        id="x", source="a", path="validators.md", text="Nothing like this is in the page at all."
    )
    assert spans.find(stranger) is None
    assert spans.find(stranger.model_copy(update={"text": "   "})) is None


# --- contextual retrieval -------------------------------------------------------------------


def test_the_prompt_carries_the_whole_document_when_it_fits_and_a_head_plus_window_when_not():
    doc = _doc()
    assert document_prefix(doc, (10, 20), head_chars=10_000, window=100) == doc.text
    long = Document(
        "a", "long.md", "Long", None, "".join(f"line {i:05d} of the page\n" for i in range(2000))
    )
    span = (30_000, 30_040)
    prefix = document_prefix(long, span, head_chars=4_000, window=400)
    assert prefix.startswith(long.text[:4_000])
    assert "[...]" in prefix and long.text[span[0] : span[1]] in prefix
    assert len(prefix) < 4_000 + 400 + 20
    assert prefix.endswith("[...]\n")  # the page goes on after the window
    assert (
        document_prefix(long, None, head_chars=4_000, window=400) == long.text[:4_000] + "\n[...]\n"
    )
    assert (
        document_prefix(long, (100, 140), head_chars=4_000, window=400)
        == long.text[:4_000] + "\n[...]\n"
    )
    at_end = document_prefix(
        long, (len(long.text) - 50, len(long.text) - 10), head_chars=4_000, window=400
    )
    assert not at_end.endswith("[...]\n")


def test_answers_are_cleaned_and_bad_lines_rejected():
    assert (
        contextual.clean('Context: "From PydanticAI\'s page on validators."\n')
        == "From PydanticAI's page on validators."
    )
    assert contextual.clean("  one\n\n two  ") == "one two"
    chunk = "The second argument is the value the model returned. It may raise ModelRetry."
    assert contextual.rejection("", chunk) == "empty"
    assert contextual.rejection("x" * (len(chunk) + 1), chunk) == "longer than the chunk"
    assert (
        contextual.rejection(
            "In PydanticAI, the second argument is the value the model returned.", chunk
        )
        == "repeats the chunk"
    )
    assert (
        contextual.rejection("PydanticAI output validators: the callback's second argument.", chunk)
        is None
    )
    assert contextual.rejection("Hi there.", "Hi. A short first sentence is not a repeat.") is None


def test_contextual_transform_writes_a_line_per_chunk_with_the_document_first_and_caches_it():
    doc = _doc()
    chunks = chunk_document(doc, chunk_size=300, chunk_overlap=0)
    lines = [f"PydanticAI output validators, about chunk {i}." for i in range(len(chunks))]
    chat = _chat(*lines)
    cache = ContextCache()
    transform = ContextualTransform(chat, cache, "ollama:test")
    out = transform.transform(doc, chunks)
    assert [c.context for c in out] == lines
    assert [c.text for c in out] == [c.text for c in chunks] and [c.id for c in out] == [
        c.id for c in chunks
    ]
    assert (transform.calls, transform.cached, transform.rejected) == (len(chunks), 0, 0)
    assert transform.prompt_tokens == 300 * len(chunks) and transform.output_tokens == 20 * len(
        chunks
    )
    # Document first and identical in every prompt, so the server can reuse its KV cache; the chunk last.
    humans = [m[1].content for m in PROMPTS]
    assert all(h.startswith(f"<document>\n{doc.text}\n</document>") for h in humans)
    assert all(h.index("<document>") < h.index("<chunk>") for h in humans)
    assert all(chunks[i].text in humans[i] for i in range(len(chunks)))
    assert all(m[0].content == contextual.SYSTEM for m in PROMPTS)

    # The second pass makes no call: every line comes from the cache.
    again = ContextualTransform(_chat(), cache, "ollama:test")
    assert [c.context for c in again.transform(doc, chunks)] == lines
    assert (again.calls, again.cached) == (0, len(chunks))
    # Another model, or another prompt version (the name), starts over.
    assert cache.get("contextual-v1", "ollama:other", doc.hash, chunks[0].id) is None


def test_a_rejected_line_is_cached_as_rejected_and_leaves_the_chunk_without_context(caplog):
    doc = _doc()
    [chunk, *_rest] = chunk_document(doc, chunk_size=300, chunk_overlap=0)
    cache = ContextCache()
    transform = ContextualTransform(_chat(chunk.text + " and more"), cache, "ollama:test")
    [out] = transform.transform(doc, [chunk])
    assert out.context == "" and transform.rejected == 1
    assert cache.get("contextual-v1", "ollama:test", doc.hash, chunk.id).rejected
    [event] = [
        r.slop for r in caplog.records if getattr(r, "slop", {}).get("event") == "context.rejected"
    ]
    assert event["reason"] == "longer than the chunk"
    again = ContextualTransform(_chat(), cache, "ollama:test")
    assert again.transform(doc, [chunk])[0].context == "" and again.calls == 0


def test_contextual_lines_reach_the_index_through_ingest():
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    doc = _doc()
    n = len(chunk_document(doc))
    transform = ContextualTransform(
        _chat(*["PydanticAI validators page."] * n), ContextCache(), "ollama:test"
    )
    report = ingest_documents([doc], store, dense, sparse, transform=transform)
    assert (report.transform, report.transform_calls) == ("contextual-v1", n)
    assert all(c.context == "PydanticAI validators page." for c in store.all_chunks())


def test_a_scoped_transform_spends_calls_only_on_documents_the_dataset_can_retrieve(tmp_path):
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    inside, outside = _doc(), _doc(path="docs/other.md", source="repo")
    n = len(chunk_document(inside))
    inner = ContextualTransform(_chat(*["PydanticAI validators page."] * n), ContextCache(), "m")
    scoped = ScopedTransform(inner, "golden-hard", lambda source, path: source != "repo")
    report = ingest_documents([inside, outside], store, dense, sparse, transform=scoped)
    assert (report.transform, report.transform_calls) == ("contextual-v1@golden-hard", n)
    assert scoped.skipped == 1
    by_source = {c.source: c.context for c in store.all_chunks()}
    assert by_source == {"pydantic-ai": "PydanticAI validators page.", "repo": ""}
    built = chunk_transform(
        Settings(data_dir=tmp_path, chunk_transform="raptor-v1", transform_scope="golden-hard")
    )
    assert isinstance(built, ScopedTransform) and built.name == "raptor-v1@golden-hard"
    assert built.allows("repo", "src/slop_academy/vram.py")
    assert not built.allows("repo", "docs/labs/01-first-run.md")
    with pytest.raises(ConfigError):
        chunk_transform(
            Settings(data_dir=tmp_path, chunk_transform="raptor-v1", transform_scope="golden")
        )


# --- late chunking --------------------------------------------------------------------------


class FakeTokenEncoder:
    """Whitespace tokens, one deterministic vector per distinct token, like a model whose
    token vectors could be pooled. Counts the forward passes."""

    name = "st:fake"
    doc_prefix = "search_document: "
    query_prefix = "search_query: "
    max_seq_length = 64
    dim = 16

    def __init__(self) -> None:
        self.passes: list[str] = []
        self.batches: list[list[str]] = []

    def _vec(self, token: str) -> np.ndarray:
        rng = np.random.default_rng(int(hashlib.md5(token.encode()).hexdigest()[:8], 16))
        return rng.standard_normal(self.dim)

    def offsets(self, text: str) -> list[tuple[int, int]]:
        out, pos = [], 0
        for tok in text.split(" "):
            if tok:
                out.append((pos, pos + len(tok)))
            pos += len(tok) + 1
        return out

    def token_embeddings(self, text: str):
        self.passes.append(text)
        offsets = [(0, 0), *self.offsets(text)[: self.max_seq_length - 2], (0, 0)]
        vectors = np.stack(
            [self._vec(text[a:b]) if b > a else np.zeros(self.dim) for a, b in offsets]
        )
        return offsets, vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(texts)
        return [(self._vec(t) / np.linalg.norm(self._vec(t))).tolist() for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def test_pooling_averages_the_tokens_inside_the_span_and_normalises():
    offsets = [(0, 0), (0, 3), (4, 7), (8, 12), (0, 0)]
    vectors = np.array([[9.0, 9.0], [1.0, 0.0], [0.0, 1.0], [3.0, 4.0], [9.0, 9.0]])
    pooled = pool(vectors, offsets, 0, 7)  # the first two tokens, never the special ones
    assert pooled == pytest.approx([0.5 / np.hypot(0.5, 0.5), 0.5 / np.hypot(0.5, 0.5)])
    assert pool(vectors, offsets, 5, 9) == pytest.approx(
        [1.5 / np.hypot(1.5, 2.5), 2.5 / np.hypot(1.5, 2.5)]
    )
    assert pool(vectors, offsets, 13, 20) is None
    assert pool(np.zeros((5, 2)), offsets, 0, 7) is None


def test_windows_group_chunks_in_document_order_within_the_token_budget():
    text = " ".join(f"w{i}" for i in range(40))  # 40 tokens of 2 or 3 characters
    enc = FakeTokenEncoder()
    offsets = enc.offsets(text)
    spans = [
        (offsets[0][0], offsets[9][1]),
        (offsets[10][0], offsets[19][1]),
        None,
        (offsets[20][0], offsets[39][1]),
    ]
    assert windows(spans, offsets, max_tokens=100, lead_chars=5) == [(0, len(text), [0, 1, 3])]
    grouped = windows(spans, offsets, max_tokens=12, lead_chars=5)
    assert [members for _, _, members in grouped] == [[0], [1], [3]]
    first, second, third = grouped
    assert first[0] == 0 and first[1] == spans[0][1]
    assert second[0] == max(first[1], spans[1][0] - 5) and second[1] == spans[1][1]
    assert third[0] == max(second[1], spans[3][0] - 5) and third[1] == spans[3][1]
    assert windows([None, None], offsets, 12) == []


def test_a_window_starts_no_later_than_its_first_chunk_when_chunks_overlap():
    text = " ".join(f"w{i}" for i in range(30))
    enc = FakeTokenEncoder()
    offsets = enc.offsets(text)
    # The chunker's overlap: the second chunk starts five tokens before the first one ends.
    spans = [(offsets[0][0], offsets[14][1]), (offsets[10][0], offsets[29][1])]
    first, second = windows(spans, offsets, max_tokens=20, lead_chars=5)
    assert first == (0, spans[0][1], [0])
    assert second == (spans[1][0], spans[1][1], [1])  # not the first window's end
    vectors = LateChunkingTransform(enc, lead_chars=5).embed(
        Document("a", "p.md", "P", None, text),
        [
            Chunk(id=f"c{i}", source="a", path="p.md", text=text[a:b])
            for i, (a, b) in enumerate(spans)
        ],
        ["", ""],
    )
    expected = np.mean([enc._vec(f"w{i}") for i in range(10, 30)], axis=0)
    assert vectors[1] == pytest.approx((expected / np.linalg.norm(expected)).tolist())


def test_late_chunking_pools_each_chunk_from_the_document_pass_and_falls_back_for_nodes():
    doc = Document("a", "p.md", "P", None, " ".join(f"w{i}" for i in range(50)))
    chunks = [
        Chunk(id="c1", source="a", path="p.md", text=" ".join(f"w{i}" for i in range(0, 10))),
        Chunk(id="c2", source="a", path="p.md", text=" ".join(f"w{i}" for i in range(10, 25))),
        Chunk(
            id="s",
            source="a",
            path="p.md",
            text="A summary.",
            kind="summary",
            children=["c1", "c2"],
        ),
    ]
    enc = FakeTokenEncoder()
    transform = LateChunkingTransform(enc, lead_chars=0)
    assert transform.max_tokens == 64 - 2 - 1  # the specials and the prefix's one fake token
    vectors = transform.embed(doc, chunks, ["P\n\n" + c.text for c in chunks])
    assert len(vectors) == 3 and all(len(v) == 16 for v in vectors)
    # One pass over the document up to the last chunk's end (the summary node has no span).
    assert enc.passes == [
        "search_document: " + doc.text[: len(chunks[0].text) + 1 + len(chunks[1].text)]
    ]
    assert transform.calls == 2
    expected = np.mean([enc._vec(f"w{i}") for i in range(10)], axis=0)
    assert vectors[0] == pytest.approx((expected / np.linalg.norm(expected)).tolist())
    assert transform.fallbacks == 1 and enc.batches == [["P\n\nA summary."]]
    assert transform.truncated == 0


def test_late_chunking_splits_a_long_document_into_windows_and_counts_truncation():
    enc = FakeTokenEncoder()
    enc.max_seq_length = 24
    doc = Document("a", "p.md", "P", None, " ".join(f"w{i}" for i in range(60)))
    chunks = [
        Chunk(
            id=f"c{j}",
            source="a",
            path="p.md",
            text=" ".join(f"w{i}" for i in range(j * 15, j * 15 + 15)),
        )
        for j in range(4)
    ]
    transform = LateChunkingTransform(enc, lead_chars=0)
    vectors = transform.embed(doc, chunks, [c.text for c in chunks])
    assert len(vectors) == 4 and len(enc.passes) == 4 and transform.truncated == 0
    assert all(p.startswith("search_document: w") for p in enc.passes)
    # One chunk longer than the window: pooled over what fits, counted as truncated.
    wide = [Chunk(id="big", source="a", path="p.md", text=doc.text)]
    enc.passes.clear()
    assert len(transform.embed(doc, wide, [doc.text])) == 1 and transform.truncated == 1


def test_the_st_provider_is_registered_and_late_chunking_needs_it(tmp_path):
    assert "st" in DENSE_PROVIDERS
    assert encoder_name(Settings(embed_provider="st", embed_model="org/ckpt")) == "st:org/ckpt"
    with pytest.raises(ConfigError, match="needs the in-process embedder"):
        chunk_transform(Settings(data_dir=tmp_path, chunk_transform="late-v1"))


def test_only_listed_checkpoints_may_run_code_from_their_repository(monkeypatch):
    """`trust_remote_code` runs Python from the checkpoint's repository at load time, so the
    encoder passes it only for the checkpoints listed in the module, and says what to do
    when another one asks for it."""
    import sys
    import types

    loaded: list[tuple[str, dict]] = []

    class FakeST:
        def __init__(self, model, **kwargs):
            if model == "org/needs-code" and not kwargs.get("trust_remote_code"):
                raise ValueError(
                    "Loading org/needs-code requires you to execute the "
                    "configuration file in that repo. Set trust_remote_code=True"
                )
            loaded.append((model, kwargs))

    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False), float16="fp16"
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST)
    )
    assert "nomic-ai/nomic-embed-text-v1.5" in late.REMOTE_CODE_CHECKPOINTS
    late.SentenceTransformerEncoder("nomic-ai/nomic-embed-text-v1.5")
    late.SentenceTransformerEncoder("org/plain-bert")
    assert [(m, k["trust_remote_code"]) for m, k in loaded] == [
        ("nomic-ai/nomic-embed-text-v1.5", True),
        ("org/plain-bert", False),
    ]
    with pytest.raises(ConfigError, match="org/needs-code needs code from its repository") as exc:
        late.SentenceTransformerEncoder("org/needs-code")
    assert "REMOTE_CODE_CHECKPOINTS" in exc.value.hint


# --- RAPTOR ---------------------------------------------------------------------------------


def test_section_keys_take_two_heading_levels_or_the_class_of_a_method():
    assert (
        section_key(Chunk(id="x", source="a", path="p.md", heading="H1 > H2 > H3", text="t"))
        == "H1 > H2"
    )
    assert section_key(Chunk(id="x", source="a", path="p.md", heading="", text="t")) == ""
    code = Chunk(
        id="x", source="repo", path="a.py", heading="Agent.run", text="t", line_start=1, line_end=2
    )
    assert section_key(code) == "Agent"


def test_raptor_summarises_multi_chunk_sections_and_the_page_and_caches_both():
    doc = _doc()
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=0)
    by_section: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_section.setdefault(section_key(c), []).append(c)
    multi = [k for k, v in by_section.items() if len(v) >= 2]
    assert multi, "the fixture needs a section with two chunks"
    replies = [f"Summary of section {k}." for k in multi] + ["Summary of the page."]
    chat = _chat(*replies)
    cache = ContextCache()
    transform = RaptorTransform(chat, cache, "ollama:test")
    out = transform.transform(doc, chunks)
    nodes = [c for c in out if c.kind == "summary"]
    assert out[: len(chunks)] == chunks and len(nodes) == len(multi) + 1
    assert transform.calls == len(replies) and transform.nodes == len(nodes)
    for node, key in zip(nodes, multi, strict=False):
        assert node.text == f"Summary of section {key}." and node.heading == ""
        assert node.children == [c.id for c in by_section[key]]
        assert node.context == f"A summary of {doc.title} > {key}." and node.doc_hash == doc.hash
    page = nodes[-1]
    assert page.children == [c.id for c in chunks] and page.text == "Summary of the page."
    assert page.context == f"A summary of the whole page {doc.title}."
    # Section text in the section prompt, section summaries in the page prompt.
    prompts = [m[1].content for m in PROMPTS]
    assert by_section[multi[0]][0].text in prompts[0]
    assert f"Summary of section {multi[0]}." in prompts[-1]
    again = RaptorTransform(_chat(), cache, "ollama:test")
    assert [c.id for c in again.transform(doc, chunks)] == [c.id for c in out]
    assert (again.calls, again.cached) == (0, len(replies))


def test_raptor_leaves_a_one_chunk_document_alone_and_skips_an_empty_summary():
    doc = Document(
        "a",
        "short.md",
        "Short",
        None,
        "# Short\n\nOne paragraph that is long enough to be a chunk on its own, and then some more words.\n",
    )
    [chunk] = chunk_document(doc)
    assert RaptorTransform(_chat(), ContextCache(), "m").transform(doc, [chunk]) == [chunk]
    full = _doc()
    chunks = chunk_document(full, chunk_size=200, chunk_overlap=0)
    transform = RaptorTransform(_chat("", "", "", "", ""), ContextCache(), "m")
    assert [c.kind for c in transform.transform(full, chunks)] == ["chunk"] * len(chunks)


def test_the_untitled_top_of_a_page_is_summarised_as_a_section_not_as_the_page():
    """Chunks above the first heading share the empty section key. Their summary stands for
    those chunks only, so its context line must not call it the whole page."""
    intro = " ".join(f"Sentence {i} of the introduction before any heading." for i in range(12))
    later = "One paragraph under the first heading, long enough to be a chunk of its own here."
    doc = _doc(f"{intro}\n\n## Later\n\n{later}\n")
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=0)
    top = [c for c in chunks if section_key(c) == ""]
    assert len(top) >= 2 and len(top) < len(chunks), "the fixture needs an untitled top"
    transform = RaptorTransform(_chat("About the top.", "About the page."), ContextCache(), "m")
    section, page = [c for c in transform.transform(doc, chunks) if c.kind == "summary"]
    assert section.children == [c.id for c in top]
    assert section.context == f"A summary of the top of the page {doc.title}."
    assert page.children == [c.id for c in chunks]
    assert page.context == f"A summary of the whole page {doc.title}."
    assert section.id != page.id
    # The same text under both keys still gives two nodes.
    assert (
        summary_node(doc, "", "Same.", ["c1"]).id
        != summary_node(doc, "", "Same.", ["c1"], page=True).id
    )


def test_the_summary_node_id_depends_on_the_text_and_the_section():
    doc = _doc()
    a = summary_node(doc, "The hook", "Summary A.", ["c1"])
    b = summary_node(doc, "The hook", "Summary B.", ["c1"])
    c = summary_node(doc, "Retries", "Summary A.", ["c1"])
    assert len({a.id, b.id, c.id}) == 3 and a.kind == "summary" and a.url is None


def _indexed_tree():
    """An in-memory store with one document's leaves and a summary node over two of them."""
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    doc = _doc()
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=0)
    node = summary_node(
        doc, "The hook", "Validators and retries, summarised.", [chunks[0].id, chunks[1].id]
    )
    ingest_documents([doc], store, dense, sparse, transform=_Static([*chunks, node]))
    return store, dense, sparse, chunks, node


class _Static(raptor.ChunkTransform):
    name = "static-v1"

    def __init__(self, out):
        self.out = out

    def transform(self, doc, chunks):
        return self.out


def test_the_expander_swaps_a_summary_hit_for_its_children_with_their_own_dense_scores():
    store, dense, _sparse, chunks, node = _indexed_tree()
    hit = RetrievedChunk(chunk=node, score=0.03, rank=1, dense_score=0.9, dense_rank=1)
    other = RetrievedChunk(chunk=chunks[2], score=0.02, rank=2, dense_score=0.4, dense_rank=2)
    dup = RetrievedChunk(chunk=chunks[0], score=0.01, rank=3, dense_score=0.3, dense_rank=3)
    expander = SummaryExpander(store, dense)
    out = expander.rerank("validators", [hit, other, dup])
    assert [h.chunk.id for h in out][:2] == sorted(
        [chunks[0].id, chunks[1].id], key=lambda cid: [h.chunk.id for h in out].index(cid)
    )
    assert {h.chunk.id for h in out} == {chunks[0].id, chunks[1].id, chunks[2].id}
    assert all(h.chunk.kind == "chunk" for h in out) and expander.expanded == 1
    assert all(h.dense_score is not None for h in out)
    assert out[-1].chunk.id == chunks[2].id  # the leaf after the summary keeps its place
    assert expander.rerank("validators", [other]) == [other]  # nothing to expand, untouched
    bare = RetrievedChunk(chunk=node.model_copy(update={"children": []}), score=0.1, rank=1)
    assert expander.rerank("validators", [bare, other]) == [other]


def test_the_retriever_can_hide_summary_nodes_and_the_runtime_wires_the_setting(tmp_path):
    store, dense, sparse, chunks, _node = _indexed_tree()
    keep = Retriever(store, dense, sparse, top_k=10)
    assert any(h.chunk.kind == "summary" for h in keep.search("validators and retries summarised"))
    hide = Retriever(store, dense, sparse, top_k=10, exclude_kinds=("summary",))
    assert not any(
        h.chunk.kind == "summary" for h in hide.search("validators and retries summarised")
    )
    expand = Retriever(store, dense, sparse, top_k=10, reranker=SummaryExpander(store, dense))
    hits = expand.search("validators and retries summarised")
    assert not any(h.chunk.kind == "summary" for h in hits) and {chunks[0].id, chunks[1].id} <= {
        h.chunk.id for h in hits
    }

    assert "summary_nodes" in SETTING_KEYS and Settings().summary_nodes == "keep"
    for mode in ("keep", "expand", "hide"):
        rt = build_runtime(
            Settings(data_dir=tmp_path, summary_nodes=mode),
            create_store=True,
            dense=HashEmbedder(),
            sparse=HashingBM25(),
        )
        try:
            assert isinstance(rt.retriever.reranker, SummaryExpander) == (mode == "expand")
            assert rt.retriever.exclude_kinds == (("summary",) if mode == "hide" else ())
        finally:
            rt.close()


# --- the registry ---------------------------------------------------------------------------


def test_the_registry_builds_each_transform_under_its_own_name(tmp_path):
    assert set(CHUNK_TRANSFORMS) == {"contextual-v1", "late-v1", "raptor-v1"}
    for name, cls in (("contextual-v1", ContextualTransform), ("raptor-v1", RaptorTransform)):
        built = chunk_transform(Settings(data_dir=tmp_path, chunk_transform=name))
        assert isinstance(built, cls) and built.name == name
        assert (
            built.cache.path == tmp_path / "chunk-context.sqlite"
            and built.model == "ollama:slop-qwen3-4b-instruct"
        )
        assert built.llm.num_predict in (contextual.MAX_TOKENS, raptor.MAX_TOKENS)
    assert late.NAME == "late-v1"


# --- the build script -----------------------------------------------------------------------

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "lab60_build_indexes.sh"
# Stands in for `uv`: records each command with the settings it ran under, prints the
# ingest report in $STUB_REPORT, and fails an ingest of a source listed in $STUB_FAIL.
STUB_UV = """#!/usr/bin/env bash
echo "$* | $SLOP_COLLECTION $SLOP_CHUNK_TRANSFORM $SLOP_EMBED_PROVIDER $SLOP_SUMMARY_NODES" >>"$STUB_LOG"
case "$*" in
  *"slop ingest"*)
    for src in $STUB_FAIL; do
      case " $* " in *" -s $src "*) exit 1 ;; esac
    done
    echo "$STUB_REPORT"
    ;;
esac
"""


def _report(written: int, calls: int = 0) -> str:
    return json.dumps(
        {
            "transform": "contextual-v1",
            "transform_calls": calls,
            "chunks_written": written,
            "collection_chunks": 40,
            "timings": {"transform": 1.0, "embed": 2.0},
            "seconds": 3.5,
        }
    )


def _run_script(tmp_path, *args, report: str = "", fail: str = ""):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "uv"
    stub.write_text(STUB_UV)
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLOP_", "LAB60_", "STUB_"))}
    env.update(
        PATH=f"{bin_dir}{os.pathsep}{env.get('PATH', '')}",
        LAB60_OUT=str(tmp_path / "out"),
        STUB_LOG=str(tmp_path / "calls.log"),
        STUB_REPORT=report,
        STUB_FAIL=fail,
    )
    return subprocess.run(
        ["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, check=False
    )


def _calls(tmp_path) -> list[str]:
    log = tmp_path / "calls.log"
    lines = log.read_text().splitlines() if log.exists() else []
    log.unlink(missing_ok=True)
    return lines


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_build_script_counts_a_source_done_only_when_its_ingest_finished(tmp_path):
    out = tmp_path / "out"
    failed = _run_script(tmp_path, "ctx", "langchain", report=_report(10, 10), fail="langchain")
    assert failed.returncode != 0
    assert not (out / "ingest-ctx-langchain.json").exists()
    rest = ["pydantic-ai", "adk", "field-guide", "repo"]
    assert _run_script(tmp_path, "ctx", *rest, report=_report(10, 10)).returncode == 0
    assert not any("slop eval run" in line for line in _calls(tmp_path))
    assert _run_script(tmp_path, "ctx", "langchain", report=_report(10, 10)).returncode == 0
    (evals,) = [line for line in _calls(tmp_path) if "slop eval run" in line]
    assert "-x lab60-ctx " in evals and "| lab60-ctx contextual-v1 " in evals


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_repeated_ingest_that_wrote_nothing_keeps_the_first_report(tmp_path):
    out = tmp_path / "out"
    assert _run_script(tmp_path, "plain", report=_report(25)).returncode == 0
    assert json.loads((out / "ingest-plain.json").read_text())["chunks_written"] == 25
    again = _run_script(tmp_path, "plain", report=_report(0))
    assert again.returncode == 0 and "keeping" in again.stderr
    assert json.loads((out / "ingest-plain.json").read_text())["chunks_written"] == 25
    assert len(list((out / "repeats").glob("ingest-plain-*.json"))) == 1
    assert sorted(p.name for p in out.glob("ingest-plain*.json")) == ["ingest-plain.json"]
    assert _run_script(tmp_path, "plain", report=_report(3)).returncode == 0
    assert json.loads((out / "ingest-plain.json").read_text())["chunks_written"] == 3


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_build_script_runs_one_answer_run_per_index_with_its_build_settings(tmp_path):
    assert _run_script(tmp_path, "answer", "late").returncode == 0
    (run,) = _calls(tmp_path)
    assert "slop eval run -d golden-hard -e chain -x lab60-late-answers" in run
    assert run.endswith("| lab60-late late-v1 st ")
    assert _run_script(tmp_path, "answers", "raptor").returncode == 0
    plain, tree = _calls(tmp_path)
    assert "-x lab60-plain-answers" in plain and plain.endswith("|    ")
    assert "-x lab60-raptor-answers" in tree and tree.endswith("| lab60-raptor raptor-v1  expand")
    assert _run_script(tmp_path, "answer", "bm25").returncode == 2


def test_the_report_reads_only_the_searches_a_run_made(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "lab60_report", SCRIPT.with_name("lab60_report.py")
    )
    report_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report_mod)
    settings = Settings(data_dir=tmp_path)
    settings.logs_dir.mkdir(parents=True)

    def line(at: datetime, top: str) -> str:
        stamp = at.astimezone().strftime("%Y-%m-%d %H:%M:%S,%f")[:23]
        return f'{stamp} INFO slop.retrieval event=retrieval query="q1" k=5 top=["{top}"]'

    end = datetime(2026, 1, 2, 12, 0, 30, tzinfo=UTC)
    (settings.logs_dir / "slop.log").write_text(
        "\n".join(
            [
                line(end - timedelta(seconds=60), "before"),
                line(end - timedelta(seconds=10), "this run"),
                line(end + timedelta(seconds=20), "a later run"),
            ]
        )
    )
    window = report_mod.run_window({"created": end.isoformat(), "duration_s": 20.0})
    assert [e["top"] for e in report_mod.events(settings, "retrieval", window)] == [["this run"]]
    assert len(report_mod.events(settings, "retrieval")) == 3


def test_the_prefix_report_reads_reuse_from_call_times_not_the_token_counter(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "lab60_report", SCRIPT.with_name("lab60_report.py")
    )
    report_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report_mod)
    settings = Settings(data_dir=tmp_path)
    settings.logs_dir.mkdir(parents=True)
    (settings.logs_dir / "slop.log").write_text("")
    model = str(settings.chat)
    cache = ContextCache(report_mod.cache_path(settings))
    calls = {  # in call order; the counter reports the whole prompt on every call
        "kept": [(2000, 1.0), (2050, 0.5), (1980, 0.6)],
        "again": [(1000, 0.5), (1010, 0.52)],
        "single": [(900, 0.4)],
    }
    for doc, rows in calls.items():
        for i, (tokens, seconds) in enumerate(rows):
            cache.put(
                "contextual-v1", model, doc, f"c{i}", Written("line", False, tokens, 40, seconds)
            )
    cache.put("raptor-v1", model, "kept", "summary", Written("s", False, 9000, 200, 9.0))

    docs = report_mod.calls_by_document(cache, "contextual-v1", model)
    cache.close()
    assert docs["kept"] == calls["kept"] and set(docs) == set(calls)
    timed = report_mod.timed_reuse(docs)
    assert timed["documents"] == 2 and timed["faster"] == 1
    assert timed["time"] == pytest.approx((0.55 + 1.04) / 2)

    report_mod.prefix(settings)
    out = capsys.readouterr().out
    assert "documents with 2+ calls: 2;" in out and "at least a fifth faster in 1 of 2" in out


def test_the_pooled_report_places_each_chunk_where_its_window_pass_saw_it():
    spec = importlib.util.spec_from_file_location(
        "lab60_report", SCRIPT.with_name("lab60_report.py")
    )
    report_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report_mod)
    enc = FakeTokenEncoder()
    doc = Document("a", "p.md", "P", None, " ".join(f"w{i}" for i in range(50)))
    chunks = [
        Chunk(id="c1", source="a", path="p.md", text=" ".join(f"w{i}" for i in range(0, 10))),
        Chunk(id="c2", source="a", path="p.md", text=" ".join(f"w{i}" for i in range(10, 25))),
        Chunk(id="s", source="a", path="p.md", text="A summary.", kind="summary"),
    ]
    # One pass: [CLS], the prefix's one token, then the document; nodes have no position.
    assert report_mod.start_tokens(enc, doc, chunks) == {"c1": 2, "c2": 12}
    enc.max_seq_length = 24  # 21 document tokens a window: each chunk gets its own pass
    assert report_mod.start_tokens(enc, doc, chunks) == {"c1": 2, "c2": 2}


def _report_module():
    spec = importlib.util.spec_from_file_location(
        "lab60_report", SCRIPT.with_name("lab60_report.py")
    )
    report_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report_mod)
    return report_mod


class MeanPoolingEncoder(FakeTokenEncoder):
    """Embeds a text as the mean of every token row, special tokens included, the way
    sentence-transformers pools nomic's checkpoint; the special tokens carry a vector."""

    def token_embeddings(self, text: str):
        offsets, vectors = super().token_embeddings(text)
        vectors[[i for i, (a, b) in enumerate(offsets) if b == a]] = self._vec("[SPECIAL]")
        return offsets, vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            mean = self.token_embeddings(self.doc_prefix + t)[1].mean(axis=0)
            out.append((mean / np.linalg.norm(mean)).tolist())
        return out


def test_the_pooling_report_tells_every_row_from_the_content_tokens():
    report_mod = _report_module()
    count, every_row, content = report_mod.pooling_cosines(MeanPoolingEncoder(), "a b c")
    assert count == 6  # [CLS], the prefix's one token, three words, [SEP]
    assert every_row == pytest.approx(1.0)
    assert content < 0.99
    # The longer the text, the less the two special rows weigh.
    long_text = " ".join(f"w{i}" for i in range(40))
    assert report_mod.pooling_cosines(MeanPoolingEncoder(), long_text)[2] > content


def test_the_fixture_report_compares_every_chunk_of_a_document():
    report_mod = _report_module()
    enc = FakeTokenEncoder()
    doc = _doc()
    values = report_mod.pooled_against_alone(enc, LateChunkingTransform(enc), doc, 200, 0)
    assert len(values) == len(chunk_document(doc, chunk_size=200, chunk_overlap=0)) > 1
    assert all(-1.0 <= v <= 1.0 for v in values)
