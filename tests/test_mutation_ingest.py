"""Ingest, written against the mutants `make mutate` found alive in `store/ingest.py`: every
count in the report and the `ingest` log event, the phase timings, the chunking settings the
collection records, what gets embedded, and the rebuild refusal. In-memory Qdrant and fake
encoders only."""

from __future__ import annotations

import itertools
import logging

import pytest
from qdrant_client import QdrantClient

from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.load import Document
from slop_academy.errors import ConfigError
from slop_academy.logs import LOGGER_NAME
from slop_academy.schemas import Chunk
from slop_academy.store import ingest as ingest_mod
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import _embed_text, ingest_documents
from slop_academy.store.qdrant import VectorStore


def _doc(source: str, name: str, version: str = "one") -> Document:
    body = f"{name} explains retrieval and fusion, version {version}, with enough words here."
    return Document(source, f"{name}.md", name.title(), None, f"# {name.title()}\n\n{body}\n")


def _store() -> VectorStore:
    return VectorStore(QdrantClient(":memory:"), "t")


@pytest.fixture
def clock(monkeypatch):
    """perf_counter advancing 0.0625 s per call, so every timing is a known number."""
    ticks = itertools.count()
    monkeypatch.setattr(ingest_mod.time, "perf_counter", lambda: 100 + next(ticks) * 0.0625)


def test_report_and_log_event_count_every_kind_of_change(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    first = [_doc("a", "one"), _doc("a", "two"), _doc("a", "three"), _doc("a", "four")]
    first += [_doc("b", "five"), _doc("b", "six")]
    report = ingest_documents(first, store, dense, sparse)
    assert (report.documents, report.added, report.per_source) == (6, 6, {"a": 4, "b": 2})

    caplog.clear()
    second = [_doc("a", "one", "two"), _doc("a", "two", "two"), _doc("b", "five")]
    report = ingest_documents(second, store, dense, sparse)
    assert report.per_source == {"a": 2, "b": 1}
    assert (report.added, report.updated, report.unchanged, report.removed) == (0, 2, 1, 3)
    assert report.chunks_written == 2 and report.chunks_deleted == 5
    [event] = [r.slop for r in caplog.records if getattr(r, "slop", {}).get("event") == "ingest"]
    assert event == {
        "event": "ingest",
        "documents": 3,
        "added": 0,
        "updated": 2,
        "unchanged": 1,
        "removed": 3,
        "chunks_written": 2,
        "seconds": report.seconds,
    }


def test_only_sources_named_lose_documents_that_disappeared():
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    ingest_documents([_doc("a", "one"), _doc("b", "two")], store, dense, sparse)
    kept = ingest_documents([_doc("a", "one")], store, dense, sparse)
    assert kept.removed == 0  # b was not loaded, so it is left alone
    gone = ingest_documents([_doc("a", "one")], store, dense, sparse, sources={"a", "b"})
    assert gone.removed == 1
    assert {s for s, _ in store.document_hashes()} == {"a"}


def test_timings_cover_only_the_phases_that_ran(clock):
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    report = ingest_documents([_doc("a", "one"), _doc("a", "two")], store, dense, sparse)
    # each phase took 0.0625 s, rounded to milliseconds
    assert report.timings == {"compare": 0.062, "embed": 0.062, "write": 0.062}
    assert report.seconds == 0.186

    unchanged = ingest_documents([_doc("a", "one"), _doc("a", "two")], store, dense, sparse)
    assert list(unchanged.timings) == ["compare"]

    removed = ingest_documents([_doc("a", "one")], store, dense, sparse)
    assert removed.removed == 1 and list(removed.timings) == ["compare", "write"]
    assert removed.timings["write"] == 0.062


def test_the_collection_records_the_chunking_it_was_built_with():
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    ingest_documents([_doc("a", "one")], store, dense, sparse)
    meta = store.meta()
    assert (meta["chunk_size"], meta["chunk_overlap"]) == (1200, 150)

    long = Document(
        "a", "long.md", "Long", None, "# Long\n\n" + " ".join(f"w{i}" for i in range(400))
    )
    other = _store()
    ingest_documents([long], other, dense, sparse, chunk_size=300, chunk_overlap=0)
    stored = {c.id for c in other.all_chunks()}
    assert stored == {c.id for c in chunk_document(long, 300, 0)}
    assert stored != {c.id for c in chunk_document(long, 300, 150)}


def test_a_rebuild_names_the_sources_it_would_lose():
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    ingest_documents([_doc("a", "one"), _doc("c", "two"), _doc("b", "three")], store, dense, sparse)
    with pytest.raises(ConfigError) as exc:
        ingest_documents([_doc("a", "one")], store, dense, sparse, chunk_size=400)
    assert exc.value.message == (
        "the embedder or chunking settings changed, so the whole index must be rebuilt, "
        "but these indexed sources are not being loaded: b, c"
    )
    assert exc.value.hint == "run `./slop corpus fetch`, then `./slop ingest` without --source"


def test_embedded_text_starts_with_the_heading_path():
    chunk = Chunk(id="x", source="s", path="p.md", title="Guide", heading="Setup", text="Body")
    assert _embed_text(chunk) == "Guide > Setup\n\nBody"
    assert _embed_text(chunk.model_copy(update={"heading": ""})) == "Guide\n\nBody"
