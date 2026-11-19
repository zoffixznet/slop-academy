"""The vector config lab 59 builds on, and the lab page itself.

A `VectorConfig` (`store/vectors.py`) adds named vectors beside the dense and sparse pair:
each `VectorLeg` says how Qdrant stores its vector and encodes documents and queries, the
store creates and writes the vectors, the retriever searches every leg and fuses the legs the
config names, and `SLOP_VECTOR_CONFIG` selects a registered config. Nothing changes under the
default "hybrid" config. The fakes here are the shape of a late-interaction leg (one small
vector per token, MaxSim) and of a learned sparse leg (weights that carry their own IDF)
without any model."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models
from typer.testing import CliRunner

import test_lab_pages_27_38 as base
from slop_academy import doctor
from slop_academy.cli import app
from slop_academy.config import Settings
from slop_academy.errors import ConfigError, StoreMismatch
from slop_academy.evals.experiments import effective_settings
from slop_academy.runtime import build_runtime
from slop_academy.store.embeddings import HashEmbedder, HashingBM25, SparseVec, _tokens
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.qdrant import VectorStore
from slop_academy.store.retriever import RRF_K, Retriever
from slop_academy.store.vectors import HYBRID, VECTOR_CONFIGS, VectorConfig, vector_config

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "docs" / "labs" / "59-multi-vector-and-learned-sparse-retrieval.md"
Q = "How does interrupt and Command resume work in LangGraph?"


class TokenMultiLeg:
    """One hashed unit vector per token, compared with MaxSim."""

    name = "multi"

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def params(self) -> models.VectorParams:
        return models.VectorParams(
            size=self.dim,
            distance=models.Distance.COSINE,
            multivector_config=models.MultiVectorConfig(
                comparator=models.MultiVectorComparator.MAX_SIM
            ),
        )

    def _vec(self, token: str) -> list[float]:
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        v = [0.0] * self.dim
        v[h % self.dim] = 1.0
        v[(h >> 8) % self.dim] += 0.5
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    def encode_documents(self, texts: list[str]) -> list[list[list[float]]]:
        return [[self._vec(t) for t in _tokens(text)[:64]] or [self._vec("")] for text in texts]

    def encode_query(self, text: str) -> list[list[float]]:
        return [self._vec(t) for t in _tokens(text)] or [self._vec("")]


class LearnedSparseLeg:
    """A second sparse vector whose weights are taken as they are (no IDF modifier)."""

    name = "learned"

    def __init__(self) -> None:
        self._bm25 = HashingBM25()

    def params(self) -> models.SparseVectorParams:
        return models.SparseVectorParams(modifier=models.Modifier.NONE)

    def encode_documents(self, texts: list[str]) -> list[SparseVec]:
        return self._bm25.encode_documents(texts)

    def encode_query(self, text: str) -> SparseVec:
        return self._bm25.encode_query(text)


def two_legs(fuse: tuple[str, ...] | None = None) -> VectorConfig:
    return VectorConfig("test", (TokenMultiLeg(), LearnedSparseLeg()), fuse=fuse)


@pytest.fixture
def registered(monkeypatch):
    """The "test" config registered for the duration of a test; settings pick it by name."""
    config = two_legs()
    monkeypatch.setitem(VECTOR_CONFIGS, "test", lambda settings: config)
    return config


def memory_runtime(settings, docs):
    rt = build_runtime(
        settings, client=QdrantClient(":memory:"), dense=HashEmbedder(), sparse=HashingBM25()
    )
    report = ingest_documents(docs, rt.store, rt.dense, rt.sparse)
    return rt, report


# --- the default adds nothing ---------------------------------------------------------------


def test_the_hybrid_config_is_the_default_and_adds_no_legs(runtime):
    assert runtime.store.vectors == VectorConfig(HYBRID)
    assert runtime.store.meta()["vector_config"] == HYBRID and runtime.store.meta()["legs"] == []
    hits = runtime.retriever.search(Q, k=3)
    assert hits and all(h.leg_ranks == {} for h in hits)
    assert vector_config(Settings()).name == HYBRID


# --- a config with legs ---------------------------------------------------------------------


def test_a_config_with_legs_is_built_written_and_fused(registered, tmp_path, fixture_docs):
    rt, report = memory_runtime(Settings(data_dir=tmp_path, vector_config="test"), fixture_docs)
    assert rt.store.vectors is registered
    info = rt.client.get_collection(rt.store.collection)
    assert set(info.config.params.vectors) == {"dense", "multi"}
    multi = info.config.params.vectors["multi"]
    assert multi.size == 16 and multi.multivector_config.comparator == "max_sim"
    assert set(info.config.params.sparse_vectors) == {"sparse", "learned"}
    assert info.config.params.sparse_vectors["learned"].modifier == models.Modifier.NONE
    assert rt.store.meta()["vector_config"] == "test"
    assert rt.store.meta()["legs"] == ["multi", "learned"]
    assert {"embed", "embed:multi", "embed:learned"} <= set(report.timings)

    hits = rt.retriever.search(Q, k=5)
    assert hits and any(set(h.leg_ranks) == {"multi", "learned"} for h in hits)
    for h in hits:
        ranks = [h.dense_rank, h.sparse_rank, *h.leg_ranks.values()]
        expected = math.fsum(1.0 / (RRF_K + r) for r in ranks if r is not None)
        assert abs(h.score - expected) < 1e-12, (h.chunk.id, ranks, h.score)
    assert all(1 <= r <= rt.retriever.fetch_k for h in hits for r in h.leg_ranks.values())


def test_a_second_ingest_under_the_same_config_changes_nothing(registered, tmp_path, fixture_docs):
    rt, _ = memory_runtime(Settings(data_dir=tmp_path, vector_config="test"), fixture_docs)
    again = ingest_documents(fixture_docs, rt.store, rt.dense, rt.sparse)
    assert not again.rebuilt and again.unchanged == len(fixture_docs) and again.chunks_written == 0


def test_fuse_names_the_legs_a_search_fuses(monkeypatch, tmp_path, fixture_docs):
    config = two_legs(fuse=("multi",))
    monkeypatch.setitem(VECTOR_CONFIGS, "test", lambda settings: config)
    rt, _ = memory_runtime(Settings(data_dir=tmp_path, vector_config="test"), fixture_docs)
    hits = rt.retriever.search(Q, k=5)
    leg = config.legs[0]
    own = rt.store.leg_search("multi", leg.encode_query(Q), rt.retriever.fetch_k)
    assert [h.chunk.id for h in hits] == [c.id for c, _ in own][:5]
    assert all(h.sparse_rank is None for h in hits), "the sparse leg was not queried"
    assert all(abs(h.score - 1.0 / (RRF_K + h.leg_ranks["multi"])) < 1e-12 for h in hits)
    # The dense leg still runs: the refusal floor reads its best score.
    assert any(h.dense_score is not None for h in hits)


def test_a_config_can_leave_the_base_pair_out_and_keep_one_of_them(tmp_path, fixture_docs):
    only_sparse = VectorConfig("sparse-only", fuse=("sparse",))
    store = VectorStore(QdrantClient(":memory:"), "t", vectors=only_sparse)
    dense, sparse = HashEmbedder(), HashingBM25()
    ingest_documents(fixture_docs, store, dense, sparse)
    hits = Retriever(store, dense, sparse, top_k=3).search(Q)
    assert hits and all(h.sparse_rank == h.rank for h in hits)


# --- the collection remembers its config ----------------------------------------------------


def test_a_search_needing_a_missing_leg_is_refused_and_an_ingest_rebuilds(tmp_path, fixture_docs):
    client = QdrantClient(":memory:")
    hybrid = VectorStore(client, "t")
    dense, sparse = HashEmbedder(), HashingBM25()
    first = ingest_documents(fixture_docs, hybrid, dense, sparse)
    assert first.added == len(fixture_docs)

    legs = VectorStore(client, "t", vectors=two_legs())
    assert legs.built_vectors() == HYBRID and legs.built_legs() == []
    assert not legs.matches_build(dense.name, {"chunk_size": 1200, "chunk_overlap": 150})
    with pytest.raises(StoreMismatch, match="built with the hybrid vector config"):
        Retriever(legs, dense, sparse).search(Q)
    with pytest.raises(StoreMismatch, match="one index per vector config") as exc:
        legs.check_vector_config()
    assert "needs the multi, learned leg" in str(exc.value)

    rebuilt = ingest_documents(fixture_docs, legs, dense, sparse)
    assert rebuilt.rebuilt and rebuilt.added == len(fixture_docs)
    assert legs.meta()["vector_config"] == "test" and legs.built_legs() == ["multi", "learned"]
    assert set(client.get_collection("t").config.params.vectors) == {"dense", "multi"}

    # The other way round is fine: a config searches a collection that holds its legs and
    # more (one index with every leg serves the configs that fuse subsets of them), while an
    # ingest under it, which would write fewer legs, still rebuilds.
    hybrid = VectorStore(client, "t")
    hybrid.check_vector_config()
    hits = Retriever(hybrid, dense, sparse).search(Q)
    assert hits and all(h.leg_ranks == {} for h in hits)
    assert not hybrid.matches_build(dense.name, {"chunk_size": 1200, "chunk_overlap": 150})
    again = ingest_documents(fixture_docs, hybrid, dense, sparse)
    assert again.rebuilt and hybrid.built_legs() == []


def test_a_collection_from_before_configs_counts_as_hybrid():
    client = QdrantClient(":memory:")
    client.create_collection(
        "old",
        vectors_config={"dense": models.VectorParams(size=4, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
        metadata={"embed_model": "hash:4", "dim": 4, "chunk_size": 1200, "chunk_overlap": 150},
    )
    store = VectorStore(client, "old")
    assert store.built_vectors() == HYBRID
    assert store.matches_build("hash:4", {"chunk_size": 1200, "chunk_overlap": 150}, dim=4)
    store.check_vector_config()
    with pytest.raises(StoreMismatch):
        VectorStore(client, "old", vectors=two_legs()).check_vector_config()


# --- the setting and the registry -----------------------------------------------------------


def test_the_setting_selects_a_registered_config_and_names_the_choices(registered, monkeypatch):
    assert vector_config(Settings(vector_config="test")) is registered
    with pytest.raises(ConfigError, match="unknown vector config 'nope'") as exc:
        vector_config(Settings(vector_config="nope"))
    assert "hybrid" in exc.value.hint and "test" in exc.value.hint
    monkeypatch.setitem(VECTOR_CONFIGS, "wrong", lambda settings: VectorConfig("other"))
    with pytest.raises(ConfigError, match="built a config named 'other'"):
        vector_config(Settings(vector_config="wrong"))
    assert effective_settings(Settings(vector_config="test"))["vector_config"] == "test"


def test_a_config_checks_its_legs_and_its_fuse_list():
    with pytest.raises(ConfigError, match="dense"):
        VectorConfig("x", (type("Dense", (), {"name": "dense"})(),))
    with pytest.raises(ConfigError, match="twice"):
        VectorConfig("x", (TokenMultiLeg(), TokenMultiLeg()))
    with pytest.raises(ConfigError, match="does not have: colbert"):
        VectorConfig("x", (TokenMultiLeg(),), fuse=("multi", "colbert"))
    with pytest.raises(ConfigError, match="fuses nothing"):
        VectorConfig("x", (TokenMultiLeg(),), fuse=())
    config = two_legs(fuse=("dense", "learned"))
    assert config.leg_names == ("multi", "learned")
    assert config.fused("dense") and config.fused("learned") and not config.fused("multi")
    assert config.describe() == {"vector_config": "test", "legs": ["multi", "learned"]}


def test_upsert_needs_a_vector_per_chunk_for_every_leg(fixture_docs):
    store = VectorStore(QdrantClient(":memory:"), "t", vectors=two_legs())
    dense, sparse = HashEmbedder(), HashingBM25()
    ingest_documents(fixture_docs[:1], store, dense, sparse)
    chunks = store.all_chunks()[:2]
    texts = [c.text for c in chunks]
    dense_vecs, sparse_vecs = dense.embed_documents(texts), sparse.encode_documents(texts)
    with pytest.raises(ValueError, match="no vectors for the multi, learned leg"):
        store.upsert(chunks, dense_vecs, sparse_vecs)
    multi, learned = (leg.encode_documents(texts) for leg in store.vectors.legs)
    with pytest.raises(ValueError, match="1 multi vectors for 2 chunks"):
        store.upsert(chunks, dense_vecs, sparse_vecs, {"multi": multi[:1], "learned": learned})
    store.upsert(chunks, dense_vecs, sparse_vecs, {"multi": multi, "learned": learned})


def test_an_empty_leg_query_matches_nothing(fixture_docs):
    store = VectorStore(QdrantClient(":memory:"), "t", vectors=two_legs())
    ingest_documents(fixture_docs, store, HashEmbedder(), HashingBM25())
    assert store.leg_search("learned", SparseVec([], []), 5) == []
    assert store.leg_search("multi", [], 5) == []
    assert store.leg_search("learned", store.vectors.legs[1].encode_query("interrupt"), 5)


# --- the command line and the doctor --------------------------------------------------------


def on_disk_index(settings: Settings, docs, monkeypatch) -> None:
    """Build an index under the settings' data dir with the fake encoders, and make the CLI's
    runtime use the same fakes."""
    rt = build_runtime(settings, create_store=True, dense=HashEmbedder(), sparse=HashingBM25())
    ingest_documents(docs, rt.store, rt.dense, rt.sparse)
    rt.close()
    monkeypatch.setattr("slop_academy.runtime.dense_encoder", lambda s: HashEmbedder())
    monkeypatch.setattr("slop_academy.runtime.FastEmbedBM25", HashingBM25)


def test_search_prints_the_rank_of_every_leg(registered, fixture_docs, monkeypatch):
    monkeypatch.setenv("SLOP_VECTOR_CONFIG", "test")
    on_disk_index(Settings(), fixture_docs, monkeypatch)
    out = CliRunner().invoke(app, ["search", "-k", "3", Q])
    assert out.exit_code == 0, out.output
    assert re.search(r"\(dense#\S+ sparse#\S+ multi#\d+ learned#\d+\)", out.output), out.output
    out = CliRunner().invoke(app, ["search", "-k", "3", "--json", Q])
    assert out.exit_code == 0, out.output
    hits = json.loads(out.stdout[out.stdout.index("[") :])
    assert all(set(h["leg_ranks"]) <= {"multi", "learned"} for h in hits)
    assert any(h["leg_ranks"] for h in hits)


def test_the_doctor_reports_the_index_vector_config(
    registered, fixture_docs, monkeypatch, tmp_path
):
    built = Settings(embed_provider="hash", embed_model="256", vector_config="test")
    on_disk_index(built, fixture_docs, monkeypatch)
    check = doctor._index_embedder_check(built)
    assert check.ok and check.detail == "hash:256, 256-d + multi, learned"
    # The hybrid config queries no extra leg, so the same index serves it.
    check = doctor._index_embedder_check(Settings(embed_provider="hash", embed_model="256"))
    assert check.ok and check.detail == "hash:256, 256-d + multi, learned"
    plain = Settings(data_dir=tmp_path / "plain", embed_provider="hash", embed_model="256")
    on_disk_index(plain, fixture_docs, monkeypatch)
    check = doctor._index_embedder_check(
        Settings(
            data_dir=plain.data_dir, embed_provider="hash", embed_model="256", vector_config="test"
        )
    )
    assert not check.ok and "built with the hybrid vector config (no extra legs)" in check.detail
    assert "SLOP_VECTOR_CONFIG is test, which needs the multi, learned leg(s)" in check.detail


# --- the lab page ---------------------------------------------------------------------------


def test_the_lab_exists_with_the_usual_layout():
    assert LAB.is_file()
    base.test_sections_in_order(LAB)
    base.test_links_and_anchors_resolve(LAB)
    base.test_reading_list_quotes_name_real_sections(LAB)
    base.test_checkpoint_questions_are_numbered(LAB)
    base.test_eval_commands_name_the_lab(LAB)


def test_the_lab_states_time_gpu_and_dependencies():
    part = base.section(base.read(LAB), "Time and requirements")
    assert re.search(r"About \d+ hours hands-on", part)
    assert "GPU" in part and "Dependenc" in part
    assert "fastembed==0.9.1" in part, "the lab pins the library it names"


def test_the_lab_names_the_models_and_the_placement_rule():
    text = base.read(LAB)
    for name in ("answerdotai/answerai-colbert-small-v1", "prithivida/Splade_PP_en_v1"):
        assert name in text
    assert "CPU" in text and "VRAM" in text


def test_call_forms_in_the_lab_are_defined():
    source = "\n".join(
        base.read(p) for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = set(re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M))
    names = {a or b for a, b in defined}
    # Calls into fastembed and the Qdrant client, checked against those packages by hand.
    library = {"embed", "query_embed", "list_supported_models", "get_collection", "count"}
    missing = []
    for a, b in base.CALL_RE.findall(base.read(LAB)):
        name = a or b
        if name not in names and name not in library:
            missing.append(f"{name}()")
    assert not missing, "\n".join(missing)


@pytest.mark.parametrize(
    "path",
    [
        "src/slop_academy/store/vectors.py",
        "src/slop_academy/store/qdrant.py",
        "src/slop_academy/store/retriever.py",
        "src/slop_academy/store/ingest.py",
        "src/slop_academy/config.py",
    ],
)
def test_files_the_lab_points_at_exist(path: str):
    assert f"`{path}`" in base.flat(base.read(LAB)) or path in base.read(LAB)
    assert (ROOT / path).is_file()
