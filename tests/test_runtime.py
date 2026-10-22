"""Runtime wiring and `run_ingest`: default encoders, source filtering, sources with no local
documents, and the context-manager close."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from qdrant_client import QdrantClient

from conftest import FIXTURE_MANIFEST
from slop_academy.config import Settings
from slop_academy.runtime import build_runtime, run_ingest
from slop_academy.store.embeddings import HashEmbedder, HashingBM25, OllamaEncoder


def fresh_runtime(settings: Settings):
    return build_runtime(
        settings, client=QdrantClient(":memory:"), dense=HashEmbedder(), sparse=HashingBM25()
    )


def test_default_dense_encoder_is_ollama_with_budgeted_tag(tmp_path):
    s = Settings(data_dir=tmp_path, embed_model="slop-nomic-embed-text", ollama_keep_alive="2m")
    with build_runtime(s, client=QdrantClient(":memory:"), sparse=HashingBM25()) as rt:
        assert isinstance(rt.dense, OllamaEncoder)
        assert rt.dense.model == "slop-nomic-embed-text" and rt.dense.keep_alive == "2m"
        assert rt.dense.client.timeout == s.embed_timeout_s
        assert rt.retriever.top_k == s.top_k
        assert rt.answer_cache is None


def test_build_runtime_opens_the_on_disk_store_when_asked(tmp_path):
    s = Settings(data_dir=tmp_path)
    rt = build_runtime(s, create_store=True, dense=HashEmbedder(), sparse=HashingBM25())
    try:
        assert s.qdrant_dir.is_dir() and not rt.store.exists()
    finally:
        rt.close()


def test_run_ingest_indexes_every_fixture_source(tmp_path):
    with fresh_runtime(Settings(data_dir=tmp_path)) as rt:
        report, missing = run_ingest(rt)
        assert missing == []
        assert report.documents > 0 and report.chunks_written == rt.store.count()
        again, _ = run_ingest(rt)
        assert again.unchanged == report.documents and again.chunks_written == 0


def test_run_ingest_only_some_sources(tmp_path):
    with fresh_runtime(Settings(data_dir=tmp_path)) as rt:
        report, missing = run_ingest(rt, only=["langgraph"])
        assert missing == [] and report.documents > 0
        sources = {h.chunk.source for h in rt.retriever.search("interrupt resume", k=20)}
        assert sources == {"langgraph"}


@pytest.fixture
def manifest_with_an_empty_source(tmp_path, monkeypatch) -> Path:
    raw = yaml.safe_load(FIXTURE_MANIFEST.read_text())
    for s in raw["sources"]:
        s["path"] = str(FIXTURE_MANIFEST.parent / s["path"])
    (tmp_path / "empty").mkdir()
    raw["sources"].append(
        {
            "name": "nothing-here",
            "kind": "local",
            "path": str(tmp_path / "empty"),
            "format": "markdown",
        }
    )
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("SLOP_CORPUS_MANIFEST", str(path))
    return path


def test_run_ingest_reports_sources_without_documents(tmp_path, manifest_with_an_empty_source):
    with fresh_runtime(Settings(data_dir=tmp_path / "data")) as rt:
        report, missing = run_ingest(rt, only=["guide", "nothing-here"])
        assert missing == ["nothing-here"]
        assert report.documents > 0


def test_runtime_closes_its_client(tmp_path):
    closed = []
    rt = fresh_runtime(Settings(data_dir=tmp_path))
    rt.client.close = lambda: closed.append(True)
    with rt as same:
        assert same is rt
    assert closed == [True]
