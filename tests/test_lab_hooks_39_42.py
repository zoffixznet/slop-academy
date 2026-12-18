"""The hooks labs 39 to 42 build on: an embedder mismatch that says how to keep both indexes,
ingest timings and the indexed document hashes, and a conversation dataset whose turns reach
an engine in order with their ids. None of them changes an answer until a lab uses it."""

from __future__ import annotations

from typing import ClassVar

import pytest
import yaml
from qdrant_client import QdrantClient

from slop_academy import doctor, tracing
from slop_academy.config import Settings
from slop_academy.corpus.load import Document
from slop_academy.engines import base
from slop_academy.engines.base import Engine
from slop_academy.errors import EvalError, StoreMismatch
from slop_academy.evals.conversations import load_conversations, turn_of
from slop_academy.evals.datasets import load_dataset
from slop_academy.evals.runner import run_eval
from slop_academy.runtime import run_ingest
from slop_academy.schemas import Answer, EngineResult
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.qdrant import VectorStore, open_client, rebuild_hint
from slop_academy.store.retriever import Retriever


def _docs(b_text: str = "Beta document about vectors and embeddings, long enough to keep."):
    return [
        Document(
            "s",
            "a.md",
            "A",
            None,
            "# A\n\nAlpha document about chunking, splitters and overlap, long enough to keep.\n",
        ),
        Document("s", "b.md", "B", None, f"# B\n\n{b_text}\n"),
    ]


# --- lab 39: one index per embedding model ---------------------------------------------------


def test_embedder_mismatch_names_both_models_and_how_to_keep_the_index():
    store = VectorStore(QdrantClient(":memory:"), "t")
    ingest_documents(_docs(), store, HashEmbedder(dim=64), HashingBM25())
    with pytest.raises(StoreMismatch) as exc:
        Retriever(store, HashEmbedder(dim=32), HashingBM25()).search("chunking")
    text = str(exc.value)
    assert "built with hash:64 (64-dimensional vectors)" in text
    assert "configured embedder is hash:32" in text
    assert "SLOP_DATA_DIR=<dir> ./slop ingest" in text and "rebuild" in text


def test_dimension_mismatch_names_the_model_and_both_sizes():
    store = VectorStore(QdrantClient(":memory:"), "t")
    ingest_documents(_docs(), store, HashEmbedder(dim=64), HashingBM25())
    repointed = HashEmbedder(dim=32)
    repointed.name = "hash:64"
    with pytest.raises(StoreMismatch) as exc:
        Retriever(store, repointed, HashingBM25()).search("chunking")
    text = str(exc.value)
    assert "64-dimensional vectors from hash:64" in text and "returns 32 dimensions" in text
    assert "SLOP_DATA_DIR" in text


def test_rebuild_hint_offers_the_old_model_back_only_for_ollama_tags():
    assert rebuild_hint("ollama:slop-nomic-embed-text").endswith(
        "or set SLOP_EMBED_MODEL back to slop-nomic-embed-text"
    )
    assert "SLOP_EMBED_MODEL" not in rebuild_hint("hash:64")
    assert "or run `./slop ingest`" in rebuild_hint(None)


def _built(settings: Settings, dense) -> None:
    client = open_client(settings, create=True)
    try:
        ingest_documents(
            _docs(), VectorStore(client, settings.collection_name()), dense, HashingBM25()
        )
    finally:
        client.close()


def test_doctor_reports_the_embedder_the_index_was_built_with(tmp_path):
    s = Settings(data_dir=tmp_path, embed_model="hash")
    dense = HashEmbedder(dim=48)
    dense.name = "ollama:hash"  # what an OllamaEncoder for SLOP_EMBED_MODEL=hash is called
    _built(s, dense)
    check = doctor._index_embedder_check(s)
    assert check.ok and check.detail == "ollama:hash, 48-d"


def test_doctor_names_the_embedder_like_the_runtime_in_cpu_mode(tmp_path):
    s = Settings(data_dir=tmp_path, embed_model="slop-nomic-embed-text", ollama_device="cpu")
    dense = HashEmbedder(dim=48)
    # The runtime sends slop-nomic-embed-text-cpu:latest and names the encoder after its base.
    dense.name = "ollama:slop-nomic-embed-text:latest"
    _built(s, dense)
    check = doctor._index_embedder_check(s)
    assert check.ok, check.detail


def test_doctor_flags_an_index_built_with_another_embedder(tmp_path):
    s = Settings(data_dir=tmp_path, embed_model="bge-m3")
    _built(s, HashEmbedder(dim=48))
    check = doctor._index_embedder_check(s)
    assert not check.ok
    assert "built with hash:48, 48-d, but SLOP_EMBED_MODEL is bge-m3" in check.detail
    assert "SLOP_DATA_DIR" in check.detail


# --- labs 39 and 40: ingest timings and the indexed hashes ------------------------------------


def test_ingest_reports_time_per_phase():
    store = VectorStore(QdrantClient(":memory:"), "t")
    first = ingest_documents(_docs(), store, HashEmbedder(), HashingBM25())
    assert set(first.timings) == {"compare", "embed", "write"}
    assert first.seconds == pytest.approx(sum(first.timings.values()), abs=0.01)
    again = ingest_documents(_docs(), store, HashEmbedder(), HashingBM25())
    assert set(again.timings) == {"compare"}  # nothing changed: nothing embedded or written


def test_run_ingest_adds_the_load_phase(runtime):
    report, _missing = run_ingest(runtime)
    assert next(iter(report.timings)) == "load" and report.unchanged == report.documents


def test_document_hashes_are_what_ingest_compares_against():
    store = VectorStore(QdrantClient(":memory:"), "t")
    assert store.document_hashes() == {}
    docs = _docs()
    ingest_documents(docs, store, HashEmbedder(), HashingBM25())
    hashes = store.document_hashes()
    assert {k: h for k, (h, _ids) in hashes.items()} == {(d.source, d.path): d.hash for d in docs}
    assert all(ids for _h, ids in hashes.values())


def test_ingesting_a_subset_without_its_source_leaves_the_rest_alone():
    """The shape an incremental ingest starts from: load only the changed documents and pass
    `sources=set()`, so documents that were not loaded are not taken for deleted."""
    store = VectorStore(QdrantClient(":memory:"), "t")
    ingest_documents(_docs(), store, HashEmbedder(), HashingBM25())
    changed = _docs("Beta document, now about rerankers, still long enough to keep.")[1:]
    report = ingest_documents(changed, store, HashEmbedder(), HashingBM25(), sources=set())
    assert (report.updated, report.removed) == (1, 0)
    assert set(store.document_hashes()) == {("s", "a.md"), ("s", "b.md")}


# --- lab 41: conversations --------------------------------------------------------------------


def test_the_conversation_set_loads_as_turns_and_as_a_golden_set():
    convs = load_conversations()
    golden = load_dataset("conversations")
    assert [c.id for c in convs.cases] == [c.id for c in golden.cases]
    groups = convs.conversations()
    assert len(groups) >= 8 and all(len(turns) >= 2 for turns in groups.values())
    assert any(c.reuses_retrieval for c in convs.cases)
    assert any(c.should_refuse and c.turn > 1 for c in convs.cases)
    assert all(c.depends_on == [] for turns in groups.values() for c in turns[:1])


def test_conversation_turns_reuse_golden_cases_unchanged():
    golden = {c.id: c for c in load_dataset("golden").cases}
    for case in load_conversations().cases:
        source = golden[case.from_case]
        if case.reuses_retrieval:
            assert set(case.key_points) <= set(source.key_points), case.id
            assert all(s in source.expected_sources for s in case.expected_sources), case.id
        else:
            assert case.key_points == source.key_points, case.id
            assert case.expected_sources == source.expected_sources, case.id
            assert case.should_refuse == source.should_refuse, case.id
            if case.depends_on == [] and case.turn == 1:
                assert case.question == source.question == case.standalone


def test_turn_of_splits_case_ids():
    assert turn_of("cv-03-t2") == ("cv-03", 2)
    assert turn_of("my-chat-t10") == ("my-chat", 10)
    assert turn_of("lg-05") is None and turn_of(None) is None and turn_of("cv-01-t0") is None


def _write(tmp_path, cases):
    path = tmp_path / "conv.yaml"
    path.write_text(yaml.safe_dump({"kind": "golden", "name": "conv", "cases": cases}))
    return str(path)


def _turn(conv, n, **extra):
    return {
        "id": f"{conv}-t{n}",
        "conversation": conv,
        "turn": n,
        "topic": "langgraph",
        "question": f"q{n}",
        "standalone": f"standalone {n}",
        **extra,
    }


@pytest.mark.parametrize(
    "cases, message",
    [
        ([_turn("a", 2)], "expected turn 1"),
        ([_turn("a", 1), _turn("b", 1), _turn("a", 2)], "one block"),
        ([_turn("a", 1, depends_on=[1])], "earlier"),
        ([{**_turn("a", 1), "id": "a-1"}], "should be a-t1"),
        (
            [
                _turn("a", 1, expected_sources=[{"source": "s", "path": "x.md"}]),
                _turn(
                    "a", 2, reuses_retrieval=1, expected_sources=[{"source": "s", "path": "y.md"}]
                ),
            ],
            "does not",
        ),
    ],
)
def test_a_malformed_conversation_is_a_clear_error(tmp_path, cases, message):
    with pytest.raises(EvalError, match=message):
        load_conversations(_write(tmp_path, cases))


class _SeesTurns(Engine):
    """Records which conversation turn each question arrived as."""

    name = "sees-turns"
    seen: ClassVar[list] = []

    def answer(self, question: str) -> EngineResult:
        _SeesTurns.seen.append((turn_of(tracing.current_case_id()), question))
        return EngineResult(
            engine=self.name,
            question=question,
            status="refused",
            answer=Answer(answer="no", citations=[], refused=True),
        )


def test_turns_reach_the_engine_in_order_with_their_ids(runtime, tmp_path, monkeypatch):
    monkeypatch.setitem(base.REGISTRY, "sees-turns", f"{__name__}:_SeesTurns")
    _SeesTurns.seen = []
    cases = [_turn("a", 1), _turn("a", 2), _turn("a", 3), _turn("b", 1), _turn("b", 2)]
    run_eval(runtime, "sees-turns", _write(tmp_path, cases))
    assert _SeesTurns.seen == [
        (("a", 1), "q1"),
        (("a", 2), "q2"),
        (("a", 3), "q3"),
        (("b", 1), "q1"),
        (("b", 2), "q2"),
    ]


def test_doctor_has_nothing_to_compare_without_an_index(tmp_path):
    assert doctor._index_embedder_check(Settings(data_dir=tmp_path)) is None
