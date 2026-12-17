from qdrant_client import QdrantClient

from slop_academy.corpus.load import Document
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.qdrant import VectorStore
from slop_academy.store.retriever import Retriever, rrf_fuse


def test_rrf_fuse_rewards_agreement():
    fused = rrf_fuse({"dense": ["a", "b", "c"], "sparse": ["b", "c", "d"]})
    ids = [d for d, _ in fused]
    assert ids[0] == "b"  # ranked well by both
    assert set(ids) == {"a", "b", "c", "d"}
    score = dict(fused)
    assert abs(score["b"] - (1 / 62 + 1 / 61)) < 1e-12


def test_retrieval_finds_relevant_fixture_chunk(runtime):
    hits = runtime.retriever.search("How does interrupt and Command resume work in LangGraph?", k=3)
    assert hits and hits[0].rank == 1
    assert any(h.chunk.source == "langgraph" and "interrupt" in h.chunk.text for h in hits)
    assert all(h.dense_score is not None or h.sparse_rank is not None for h in hits)


def test_source_filter(runtime):
    hits = runtime.retriever.search("agents and tools", k=5, source="adk")
    assert hits and {h.chunk.source for h in hits} == {"adk"}


def _docs(text_b="Beta document about vectors and embeddings, version one, with enough words."):
    return [
        Document(
            "s",
            "a.md",
            "A",
            None,
            "# A\n\nAlpha document about chunking and splitters, long enough to be kept.\n",
        ),
        Document("s", "b.md", "B", None, f"# B\n\n{text_b}\n"),
    ]


def test_ingest_is_idempotent_and_tracks_changes():
    store = VectorStore(QdrantClient(":memory:"), "t")
    dense, sparse = HashEmbedder(), HashingBM25()
    r1 = ingest_documents(_docs(), store, dense, sparse)
    assert r1.added == 2 and r1.chunks_written == 2
    r2 = ingest_documents(_docs(), store, dense, sparse)
    assert r2.unchanged == 2 and r2.chunks_written == 0
    r3 = ingest_documents(
        _docs("Beta document, now about rerankers instead of vectors, still long enough."),
        store,
        dense,
        sparse,
    )
    assert r3.updated == 1 and r3.unchanged == 1 and r3.chunks_deleted == 1
    assert store.count() == 2
    r4 = ingest_documents(_docs()[:1], store, dense, sparse, sources={"s"})
    assert r4.removed == 1 and store.count() == 1


def test_a_document_too_small_to_chunk_is_unchanged_on_the_next_run():
    """Nothing of it is stored, so without care every incremental ingest reported it as
    added, on a checkout where nothing had changed."""
    store = VectorStore(QdrantClient(":memory:"), "t")
    dense, sparse = HashEmbedder(), HashingBM25()
    stub = Document(
        "s", "pkg/__init__.py", "init", None, 'from . import agent\n\n__all__ = ["agent"]\n'
    )
    first = ingest_documents([*_docs(), stub], store, dense, sparse)
    assert (first.added, first.unchanged, first.chunks_written) == (3, 0, 2)
    again = ingest_documents([*_docs(), stub], store, dense, sparse)
    assert (again.added, again.unchanged, again.chunks_written) == (0, 3, 0)


def test_reranker_hook_reorders():
    class Reverse:
        def rerank(self, query, candidates):
            return list(reversed(candidates))

    store = VectorStore(QdrantClient(":memory:"), "t")
    dense, sparse = HashEmbedder(), HashingBM25()
    ingest_documents(_docs(), store, dense, sparse)
    plain = Retriever(store, dense, sparse, top_k=2).search("chunking splitters")
    reranked = Retriever(store, dense, sparse, top_k=2, reranker=Reverse()).search(
        "chunking splitters"
    )
    assert [h.chunk.id for h in reranked] == [h.chunk.id for h in reversed(plain)]
    assert [h.rank for h in reranked] == [1, 2]


def test_embedder_mismatch_is_a_clear_error_and_ingest_rebuilds():
    import pytest

    from slop_academy.errors import StoreMismatch

    store = VectorStore(QdrantClient(":memory:"), "t")
    ingest_documents(_docs(), store, HashEmbedder(dim=64), HashingBM25())
    other = HashEmbedder(dim=32)  # a different embedder (name "hash:32")
    with pytest.raises(StoreMismatch, match=r"\./slop ingest"):
        Retriever(store, other, HashingBM25()).search("chunking")
    report = ingest_documents(_docs(), store, other, HashingBM25())
    assert report.rebuilt and report.added == 2
    assert Retriever(store, other, HashingBM25()).search("chunking")


def test_rebuild_refuses_to_drop_sources_that_are_not_reloaded():
    import pytest

    from slop_academy.errors import ConfigError

    store = VectorStore(QdrantClient(":memory:"), "t")
    dense, sparse = HashEmbedder(), HashingBM25()
    other = Document(
        "t",
        "c.md",
        "C",
        None,
        "# C\n\nGamma document about retrieval and reranking, version one, long enough.\n",
    )
    ingest_documents([*_docs(), other], store, dense, sparse)
    before = store.count()
    with pytest.raises(ConfigError, match="rebuilt"):
        ingest_documents(_docs(), store, dense, sparse, chunk_size=400, chunk_overlap=40)
    assert store.count() == before  # nothing was dropped


def test_changing_chunking_settings_rebuilds_the_index():
    store = VectorStore(QdrantClient(":memory:"), "t")
    dense, sparse = HashEmbedder(), HashingBM25()
    ingest_documents(_docs(), store, dense, sparse, chunk_size=1200, chunk_overlap=150)
    same = ingest_documents(_docs(), store, dense, sparse, chunk_size=1200, chunk_overlap=150)
    assert not same.rebuilt and same.chunks_written == 0
    changed = ingest_documents(_docs(), store, dense, sparse, chunk_size=400, chunk_overlap=40)
    assert changed.rebuilt and changed.added == 2
    assert store.meta()["chunk_size"] == 400


def test_sparse_model_load_failure_is_a_one_line_error(monkeypatch, tmp_path):
    import fastembed
    import pytest

    from slop_academy.errors import SlopError
    from slop_academy.store.embeddings import FastEmbedBM25

    def offline(*a, **k):
        raise ValueError("Could not load model Qdrant/bm25 from any source.")

    monkeypatch.setattr(fastembed, "SparseTextEmbedding", offline)
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))
    with pytest.raises(SlopError, match="bm25"):
        FastEmbedBM25()


def test_same_name_with_a_new_dimension_is_caught_and_rebuilt():
    import pytest

    from slop_academy.errors import StoreMismatch

    store = VectorStore(QdrantClient(":memory:"), "t")
    ingest_documents(_docs(), store, HashEmbedder(dim=64), HashingBM25())
    repointed = HashEmbedder(dim=32)
    repointed.name = "hash:64"  # same tag name, different model behind it
    with pytest.raises(StoreMismatch, match="dimensions"):
        Retriever(store, repointed, HashingBM25()).search("chunking")
    report = ingest_documents(_docs(), store, repointed, HashingBM25())
    assert report.rebuilt
    assert Retriever(store, repointed, HashingBM25()).search("chunking")
