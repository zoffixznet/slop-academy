"""The ColBERT and SPLADE legs and the configs that fuse them (lab 59), with fastembed swapped
for fakes the way the BM25 tests do, so the unit suite never loads or downloads a model. One
slow test runs the real small models on three strings when they are already in the cache."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import fastembed
import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from slop_academy import doctor
from slop_academy.config import Settings
from slop_academy.errors import ConfigError, StoreMismatch
from slop_academy.runtime import build_runtime
from slop_academy.store.embeddings import (
    HashEmbedder,
    HashingBM25,
    SparseVec,
    _tokens,
    default_model_cache,
    fastembed_cache,
)
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.late_interaction import COLBERT_SMALL, ColbertLeg
from slop_academy.store.learned_sparse import SPLADE_PP, SpladeLeg
from slop_academy.store.qdrant import VectorStore
from slop_academy.store.retriever import Retriever
from slop_academy.store.vectors import (
    VECTOR_CONFIGS,
    VectorConfig,
    leg_empty,
    leg_query,
    vector_config,
)

Q = "How does interrupt and Command resume work in LangGraph?"
VOCAB = 30522


def _unit(token: str, dim: int) -> np.ndarray:
    h = int(hashlib.md5(token.encode()).hexdigest(), 16)
    v = np.zeros(dim, dtype=np.float32)
    v[h % dim] = 1.0
    v[(h >> 8) % dim] += 0.5
    return v / np.linalg.norm(v)


class FakeColbert:
    """The shape of fastembed's `LateInteractionTextEmbedding`: one row per token for a
    document, 32 rows for a query, float32, and a static model list with the vector size."""

    loads = 0

    def __init__(self, model_name: str, cache_dir=None, threads=None, **kwargs) -> None:
        type(self).loads += 1
        self.model_name, self.cache_dir, self.threads = model_name, cache_dir, threads

    @classmethod
    def list_supported_models(cls):
        return [{"model": COLBERT_SMALL, "dim": 96}]

    def embed(self, texts, batch_size=256, **kwargs):
        for text in texts:
            yield np.stack([_unit(t, 96) for t in _tokens(text) or [""]])

    def query_embed(self, query, **kwargs):
        tokens = _tokens(query)[:32]
        tokens += ["[MASK]"] * (32 - len(tokens))
        yield np.stack([_unit(t, 96) for t in tokens])


class _Sparse:
    def __init__(self, counts: dict[int, int]) -> None:
        self.indices = np.array(sorted(counts), dtype=np.int64)
        self.values = np.array([math.log1p(counts[i]) for i in sorted(counts)], dtype=np.float32)


class FakeSplade:
    """The shape of fastembed's `SparseTextEmbedding`: word-piece ids under the BERT
    vocabulary size with positive weights, as NumPy arrays."""

    loads = 0

    def __init__(self, model_name: str, cache_dir=None, threads=None, **kwargs) -> None:
        type(self).loads += 1
        self.model_name, self.cache_dir, self.threads = model_name, cache_dir, threads

    @classmethod
    def list_supported_models(cls):
        return [{"model": SPLADE_PP}]

    def _vec(self, text: str) -> _Sparse:
        counts: dict[int, int] = {}
        for t in _tokens(text):
            i = int(hashlib.md5(t.encode()).hexdigest(), 16) % VOCAB
            counts[i] = counts.get(i, 0) + 1
        return _Sparse(counts)

    def embed(self, texts, batch_size=256, **kwargs):
        for text in texts:
            yield self._vec(text)

    def query_embed(self, query, **kwargs):
        yield self._vec(query)


@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setattr(fastembed, "LateInteractionTextEmbedding", FakeColbert)
    monkeypatch.setattr(fastembed, "SparseTextEmbedding", FakeSplade)
    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)
    FakeColbert.loads = FakeSplade.loads = 0


# --- the legs -------------------------------------------------------------------------------


def test_the_colbert_leg_is_a_maxsim_multivector_loaded_on_first_use(fake_models, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", "/tmp/xdg-for-this-test")
    leg = ColbertLeg(threads=2)
    params = leg.params()
    assert params.size == 96 and params.distance == models.Distance.COSINE
    assert params.multivector_config.comparator == models.MultiVectorComparator.MAX_SIM
    assert FakeColbert.loads == 0, "params() must not load the model"

    docs = leg.encode_documents(["interrupt pauses the graph", "a"])
    assert FakeColbert.loads == 1
    assert [d.shape for d in docs] == [(3, 96), (1, 96)]
    assert all(d.dtype == np.float32 for d in docs)
    query = leg.encode_query("resume after interrupt")
    assert query.shape == (32, 96) and query.dtype == np.float32
    assert FakeColbert.loads == 1, "one load serves documents and queries"
    assert leg.load().model_name == COLBERT_SMALL and leg.load().threads == 2
    assert leg.load().cache_dir == str(default_model_cache()) == fastembed_cache()


def test_the_splade_leg_is_a_sparse_vector_without_idf_loaded_on_first_use(fake_models):
    leg = SpladeLeg()
    assert leg.params() == models.SparseVectorParams(modifier=models.Modifier.NONE)
    assert FakeSplade.loads == 0
    docs = leg.encode_documents(["interrupt pauses the graph", "the the"])
    assert FakeSplade.loads == 1
    assert all(isinstance(d, SparseVec) for d in docs)
    assert len(docs[0].indices) == 3 and docs[1].indices == []
    assert all(isinstance(i, int) for i in docs[0].indices)
    assert all(isinstance(v, float) and v > 0 for v in docs[0].values)
    query = leg.encode_query("interrupt")
    assert len(query.indices) == 1 and query.indices[0] in docs[0].indices
    assert leg.load().model_name == SPLADE_PP


def test_an_unknown_late_interaction_model_is_refused():
    with pytest.raises(ConfigError, match="not a late-interaction model") as exc:
        ColbertLeg("nope/none").params()
    assert COLBERT_SMALL in exc.value.hint


def test_a_model_that_cannot_load_is_a_config_error(monkeypatch):
    class Unavailable:
        def __init__(self, *a, **k):
            raise ValueError("no such model in the cache")

    monkeypatch.setattr(fastembed, "LateInteractionTextEmbedding", Unavailable)
    monkeypatch.setattr(fastembed, "SparseTextEmbedding", Unavailable)
    with pytest.raises(ConfigError, match="could not load the answerdotai") as exc:
        ColbertLeg().encode_query("x")
    assert "FASTEMBED_CACHE_PATH" in exc.value.hint
    with pytest.raises(ConfigError, match="could not load the prithivida"):
        SpladeLeg().encode_documents(["x"])


def test_leg_query_and_leg_empty_take_arrays_and_sparse_vectors():
    rows = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert leg_query(rows) == [[1.0, 0.0], [0.0, 1.0]]
    assert leg_query([0.5, 0.5]) == [0.5, 0.5]
    assert leg_query(SparseVec([3], [0.5])) == models.SparseVector(indices=[3], values=[0.5])
    assert not leg_empty(rows) and not leg_empty(SparseVec([3], [0.5]))
    assert leg_empty(np.zeros((0, 2), dtype=np.float32)) and leg_empty(SparseVec([], []))
    assert leg_empty([])


# --- the configs ----------------------------------------------------------------------------


EXPECTED = {
    "hybrid": ((), ["dense", "sparse"]),
    "colbert": (("colbert",), ["dense", "sparse", "colbert"]),
    "colbert-only": (("colbert",), ["colbert"]),
    "colbert-dense": (("colbert",), ["dense", "colbert"]),
    "splade": (("splade",), ["dense", "sparse", "splade"]),
    "splade-only": (("splade",), ["splade"]),
    "splade-dense": (("splade",), ["dense", "splade"]),
    "all": (("colbert", "splade"), ["dense", "sparse", "colbert", "splade"]),
}


def test_the_registered_configs_name_their_legs_and_what_they_fuse(fake_models):
    assert set(VECTOR_CONFIGS) == set(EXPECTED)
    for name, (legs, fused) in EXPECTED.items():
        config = vector_config(Settings(vector_config=name))
        assert config.name == name and config.leg_names == legs, name
        got = [n for n in ("dense", "sparse", *config.leg_names) if config.fused(n)]
        assert got == fused, name
    assert FakeColbert.loads == 0 and FakeSplade.loads == 0, "naming a config loads nothing"
    assert vector_config(Settings(vector_config="all")).searchable_on(["colbert", "splade"])
    assert not vector_config(Settings(vector_config="all")).searchable_on(["colbert"])
    assert vector_config(Settings(vector_config="hybrid")).searchable_on([])
    assert VectorConfig("x", (ColbertLeg(),)).searchable_on(["splade", "colbert"])


def memory_runtime(settings, docs):
    rt = build_runtime(
        settings, client=QdrantClient(":memory:"), dense=HashEmbedder(), sparse=HashingBM25()
    )
    report = ingest_documents(docs, rt.store, rt.dense, rt.sparse)
    return rt, report


def test_one_index_with_every_leg_serves_every_config(fake_models, tmp_path, fixture_docs):
    rt, report = memory_runtime(Settings(data_dir=tmp_path, vector_config="all"), fixture_docs)
    info = rt.client.get_collection(rt.store.collection)
    assert set(info.config.params.vectors) == {"dense", "colbert"}
    colbert = info.config.params.vectors["colbert"]
    assert colbert.size == 96 and colbert.multivector_config.comparator == "max_sim"
    assert info.config.params.sparse_vectors["splade"].modifier == models.Modifier.NONE
    assert rt.store.meta()["legs"] == ["colbert", "splade"]
    assert rt.store.built_legs() == ["colbert", "splade"]
    assert {"embed:colbert", "embed:splade"} <= set(report.timings)
    assert FakeColbert.loads == 1 and FakeSplade.loads == 1

    chunking = {"chunk_size": 1200, "chunk_overlap": 150}
    for name, (legs, fused) in EXPECTED.items():
        config = vector_config(Settings(vector_config=name))
        store = VectorStore(rt.client, rt.store.collection, vectors=config)
        store.check_vector_config()
        hits = Retriever(store, rt.dense, rt.sparse, top_k=5).search(Q)
        assert hits, name
        queried = {n for h in hits for n in h.leg_ranks}
        assert queried <= set(legs), (name, queried)
        if "sparse" not in fused:
            assert all(h.sparse_rank is None for h in hits), name
        # Only the "all" config writes every leg: an ingest under any other rebuilds.
        assert store.matches_build(rt.dense.name, chunking) == (name == "all"), name
    # Each config built its own legs, and a leg loads once; four configs query each model.
    assert FakeColbert.loads == 1 + 4 and FakeSplade.loads == 1 + 4


def test_an_index_without_a_leg_refuses_the_configs_that_query_it(
    fake_models, tmp_path, fixture_docs
):
    rt, _ = memory_runtime(Settings(data_dir=tmp_path, vector_config="colbert"), fixture_docs)
    for name in ("colbert-only", "colbert-dense", "hybrid"):
        store = VectorStore(
            rt.client, rt.store.collection, vectors=vector_config(Settings(vector_config=name))
        )
        store.check_vector_config()
    for name in ("splade", "splade-only", "all"):
        store = VectorStore(
            rt.client, rt.store.collection, vectors=vector_config(Settings(vector_config=name))
        )
        with pytest.raises(StoreMismatch, match="built with the colbert vector config") as exc:
            Retriever(store, rt.dense, rt.sparse).search(Q)
        assert (
            "needs the splade leg" in str(exc.value)
            and "one index per vector config" in exc.value.hint
        )
    assert FakeSplade.loads == 0, "a refused search never loads the missing leg's model"


def test_upsert_writes_array_legs_in_batches_without_building_every_point(
    fake_models, fixture_docs
):
    store = VectorStore(
        QdrantClient(":memory:"), "t", vectors=vector_config(Settings(vector_config="colbert"))
    )
    dense, sparse = HashEmbedder(), HashingBM25()
    ingest_documents(fixture_docs[:1], store, dense, sparse)
    base = store.all_chunks()[0]
    chunks = [
        base.model_copy(update={"id": f"{base.id}-{i}", "text": f"{base.text} {i}"})
        for i in range(300)
    ]
    texts = [c.text for c in chunks]
    extra = {"colbert": store.vectors.legs[0].encode_documents(texts)}
    assert all(isinstance(v, np.ndarray) for v in extra["colbert"])
    batches: list[int] = []
    real = store.client.upsert

    def counting(collection, points, **kw):
        batches.append(len(points))
        return real(collection, points=points, **kw)

    store.client.upsert = counting  # type: ignore[method-assign]
    before = store.count()
    store.upsert(chunks, dense.embed_documents(texts), sparse.encode_documents(texts), extra)
    assert batches == [128, 128, 44]
    assert store.count() == before + 300
    with pytest.raises(ValueError, match="299 dense"):
        store.upsert(
            chunks, dense.embed_documents(texts)[:299], sparse.encode_documents(texts), extra
        )
    assert batches == [128, 128, 44], "a wrong count is refused before any write"


def on_disk_index(settings: Settings, docs, monkeypatch) -> None:
    rt = build_runtime(settings, create_store=True, dense=HashEmbedder(), sparse=HashingBM25())
    ingest_documents(docs, rt.store, rt.dense, rt.sparse)
    rt.close()
    monkeypatch.setattr("slop_academy.runtime.dense_encoder", lambda s: HashEmbedder())
    monkeypatch.setattr("slop_academy.runtime.FastEmbedBM25", HashingBM25)


def test_the_doctor_accepts_a_config_the_index_serves_and_names_a_missing_leg(
    fake_models, tmp_path, fixture_docs, monkeypatch
):
    on_disk_index(
        Settings(
            data_dir=tmp_path / "all", embed_provider="hash", embed_model="256", vector_config="all"
        ),
        fixture_docs,
        monkeypatch,
    )
    for name in ("all", "colbert-only", "splade-dense", "hybrid"):
        check = doctor._index_embedder_check(
            Settings(
                data_dir=tmp_path / "all",
                embed_provider="hash",
                embed_model="256",
                vector_config=name,
            )
        )
        assert check.ok and check.detail == "hash:256, 256-d + colbert, splade", name
    on_disk_index(
        Settings(
            data_dir=tmp_path / "splade",
            embed_provider="hash",
            embed_model="256",
            vector_config="splade",
        ),
        fixture_docs,
        monkeypatch,
    )
    check = doctor._index_embedder_check(
        Settings(
            data_dir=tmp_path / "splade",
            embed_provider="hash",
            embed_model="256",
            vector_config="all",
        )
    )
    assert not check.ok
    assert "built with the splade vector config (splade)" in check.detail
    assert "SLOP_VECTOR_CONFIG is all, which needs the colbert leg" in check.detail
    check = doctor._index_embedder_check(
        Settings(
            data_dir=tmp_path / "splade",
            embed_provider="hash",
            embed_model="256",
            vector_config="nope",
        )
    )
    assert not check.ok and "unknown vector config" in check.detail


# --- the real models, when they are in the cache --------------------------------------------


def _cached(repo: str) -> bool:
    return (Path(fastembed_cache()) / f"models--{repo.replace('/', '--')}").is_dir()


@pytest.mark.slow
@pytest.mark.skipif(
    not (_cached("answerdotai/answerai-colbert-small-v1") and _cached("Qdrant/Splade_PP_en_v1")),
    reason="the lab's fastembed models are not in the cache",
)
def test_the_real_small_models_rank_the_matching_chunk_first(monkeypatch, fixture_docs):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    texts = [
        "LangGraph > interrupt\n\nCall interrupt() inside a node to pause the graph and resume "
        "it later with Command(resume=value).",
        "ADK > callbacks\n\nA before_tool_callback runs before every tool call and can change "
        "the arguments or skip the call.",
        "Ollama > KV cache\n\nOLLAMA_KV_CACHE_TYPE selects the quantization of the key and "
        "value cache, q8_0 halves its size.",
    ]
    colbert, splade = ColbertLeg(threads=4), SpladeLeg(threads=4)
    docs = colbert.encode_documents(texts)
    assert all(d.shape[1] == 96 and 4 < d.shape[0] <= 512 for d in docs)
    assert np.allclose(np.linalg.norm(docs[0], axis=1), 1.0, atol=1e-3), "unit token vectors"
    query = colbert.encode_query("how do I pause a graph and continue it")
    assert query.shape == (32, 96)
    maxsim = [float((query @ d.T).max(axis=1).sum()) for d in docs]
    assert maxsim.index(max(maxsim)) == 0, maxsim

    sparse = splade.encode_documents(texts)
    assert all(0 < len(v.indices) < 512 and max(v.indices) < VOCAB for v in sparse)
    assert all(min(v.values) > 0 for v in sparse)
    q = splade.encode_query("how do I pause a graph and continue it")
    dots = [
        sum(
            w * dict(zip(v.indices, v.values, strict=True)).get(i, 0.0)
            for i, w in zip(q.indices, q.values, strict=True)
        )
        for v in sparse
    ]
    assert dots.index(max(dots)) == 0, dots

    # The same scores through the embedded store, which applies MaxSim and no IDF.
    store = VectorStore(
        QdrantClient(":memory:"), "t", vectors=vector_config(Settings(vector_config="all"))
    )
    store.vectors.legs[0]._model, store.vectors.legs[1]._model = colbert.load(), splade.load()
    base = fixture_docs[0]
    chunks = [base_chunk for base_chunk in _chunks(base, texts)]
    dense, bm25 = HashEmbedder(), HashingBM25()
    store.ensure(256, dense.name, {"chunk_size": 1200, "chunk_overlap": 150})
    store.upsert(
        chunks,
        dense.embed_documents(texts),
        bm25.encode_documents(texts),
        {"colbert": docs, "splade": sparse},
    )
    top = store.leg_search("colbert", query, 3)
    assert top[0][0].text == texts[0]
    assert abs(top[0][1] - max(maxsim)) < 1e-2
    top = store.leg_search("splade", q, 3)
    assert top[0][0].text == texts[0]
    assert abs(top[0][1] - max(dots)) < 1e-2


def _chunks(doc, texts):
    from slop_academy.corpus.chunk import chunk_document

    first = chunk_document(doc, 1200, 150)[0]
    return [
        first.model_copy(update={"id": f"{first.id}-{i}", "text": t}) for i, t in enumerate(texts)
    ]
