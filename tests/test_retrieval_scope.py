"""A dataset's retrieval scope: what its runs may retrieve, and that nothing outside it comes back."""

from __future__ import annotations

import pytest
import yaml
from qdrant_client import QdrantClient

from slop_academy.corpus.load import Document
from slop_academy.errors import EvalError, StoreNotBuilt
from slop_academy.evals.datasets import DATASETS_DIR, RetrievalScope, load_dataset
from slop_academy.evals.runner import run_eval
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.qdrant import VectorStore
from slop_academy.store.retriever import Retriever

BODY = (
    "Retrieval, chunking, embeddings, agents, tools, graphs and evals are discussed here, "
    "with enough words that every document in this store answers every query a little."
)
QUERIES = ["chunking and embeddings", "agents and tools", "graphs", "evals", "retrieval"]


@pytest.fixture
def mixed() -> Retriever:
    """Three sources; `repo` has code under src/ and pages elsewhere, like the real corpus."""
    docs = [
        Document(src, path, path, None, f"# {path}\n\n{BODY} ({src} {path})\n")
        for src, path in [
            ("langchain", "lcel.md"),
            ("langchain", "agents.md"),
            ("repo", "src/pkg/retriever.py"),
            ("repo", "src/pkg/engines/chain.py"),
            ("repo", "README.md"),
            ("repo", "docs/cookbook.md"),
            ("repo", "docs/labs/01-chunking.md"),
            ("field-guide", "evals.md"),
            ("field-guide", "walkthroughs/chain.md"),
        ]
    ]
    store = VectorStore(QdrantClient(":memory:"), "scope")
    dense, sparse = HashEmbedder(), HashingBM25()
    ingest_documents(docs, store, dense, sparse)
    return Retriever(store, dense, sparse, top_k=9, fetch_k=20)


def test_a_scoped_search_never_returns_a_chunk_outside_its_scope(mixed):
    scope = RetrievalScope(
        sources=["langchain", "repo", "field-guide"],
        include_paths={"repo": ["src/**"], "field-guide": ["evals.md"]},
    )
    unscoped = {(h.chunk.source, h.chunk.path) for q in QUERIES for h in mixed.search(q)}
    assert ("repo", "README.md") in unscoped  # the store does hold what the scope leaves out
    with mixed.scoped(scope.sources, scope.include_paths):
        seen = {(h.chunk.source, h.chunk.path) for q in QUERIES for h in mixed.search(q)}
    assert seen and all(scope.allows(s, p) for s, p in seen)
    assert ("repo", "src/pkg/engines/chain.py") in seen  # globs reach into subdirectories
    assert ("langchain", "lcel.md") in seen  # a source without globs is searched whole


def test_the_scope_ends_with_its_block_and_narrows_an_explicit_source(mixed):
    with mixed.scoped(["repo"], {"repo": ["src/**"]}):
        assert mixed.search("agents", source="langchain") == []  # outside the scope: nothing
        assert {h.chunk.path for h in mixed.search("agents", source="repo")} <= {
            "src/pkg/retriever.py",
            "src/pkg/engines/chain.py",
        }
    after = {h.chunk.source for q in QUERIES for h in mixed.search(q)}
    assert after == {"langchain", "repo", "field-guide"}


def test_a_scope_that_matches_nothing_indexed_is_an_error_not_an_empty_search(mixed):
    with (
        pytest.raises(StoreNotBuilt, match="matches no indexed chunk"),
        mixed.scoped(["repo"], {"repo": ["lib/**"]}),
    ):
        pass


@pytest.mark.parametrize(
    "card, message",
    [
        ({"sources": []}, "at least 1"),
        ({"sources": ["repo"], "include_paths": {"adk": ["*"]}}, "not in sources: adk"),
        ({"sources": ["repo"], "include_paths": {"repo": []}}, "no globs for: repo"),
    ],
)
def test_a_malformed_scope_is_refused_when_the_dataset_loads(tmp_path, card, message):
    path = tmp_path / "scoped.yaml"
    path.write_text(
        yaml.safe_dump({"kind": "golden", "name": "scoped", "retrieval": card, "cases": []}),
        encoding="utf-8",
    )
    with pytest.raises(EvalError, match=message):
        load_dataset(str(path))


def test_an_eval_run_applies_its_dataset_scope_to_every_search(runtime, tmp_path):
    path = tmp_path / "scoped.yaml"
    questions = ["How does interrupt and Command resume work?", "What is LCEL?", "agents"]
    path.write_text(
        yaml.safe_dump(
            {
                "kind": "golden",
                "name": "scoped",
                "retrieval": {
                    "sources": ["langgraph", "guide"],
                    "include_paths": {"guide": ["rag-*"]},
                },
                "cases": [
                    {
                        "id": f"s-{i}",
                        "topic": "rag",
                        "question": q,
                        "expected_sources": [{"source": "langgraph", "path": "graphs.md"}],
                    }
                    for i, q in enumerate(questions)
                ],
            }
        ),
        encoding="utf-8",
    )
    seen: list[tuple[str, str]] = []
    search = runtime.retriever._search

    def spy(query, k, source):
        hits = search(query, k, source)
        seen.extend((h.chunk.source, h.chunk.path) for h in hits)
        return hits

    runtime.retriever._search = spy
    result = run_eval(runtime, "chain", str(path), retrieval_only=True)
    assert seen and {s for s, _ in seen} <= {"langgraph", "guide"}
    assert all(p.startswith("rag-") for s, p in seen if s == "guide")
    assert result["retrieval_scope"]["sources"] == ["langgraph", "guide"]
    assert runtime.retriever._scope is None  # the run leaves the retriever unscoped


def test_golden_hard_is_scoped_and_every_expected_source_is_inside_the_scope():
    ds = load_dataset("golden-hard")
    assert ds.retrieval is not None
    assert ds.retrieval.include_paths["repo"] == ["src/**"]
    outside = [
        (c.id, s.source, s.path)
        for c in ds.cases
        for s in c.expected_sources
        if not ds.retrieval.allows(s.source, s.path)
    ]
    assert not outside


def test_every_other_committed_dataset_searches_the_whole_corpus():
    for path in sorted(DATASETS_DIR.glob("*.yaml")):
        if path.stem in ("golden-hard", "documents"):
            continue  # documents: lab 49's sample set, a corpus of its own
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "retrieval" not in raw, f"{path.name} sets a retrieval scope"
