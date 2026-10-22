"""Shared fixtures. Unit tests never touch the network, Ollama, or the user's data dir."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from slop_academy.config import Settings, reset_settings_cache
from slop_academy.corpus.load import load_source
from slop_academy.corpus.manifest import load_manifest
from slop_academy.runtime import Runtime, build_runtime
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_MANIFEST = FIXTURES / "corpus" / "sources.yaml"


class NetworkBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _block_network(request, monkeypatch):
    """Fail any test that opens an internet socket. Smoke tests are exempt."""
    if request.node.get_closest_marker("smoke"):
        return
    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise NetworkBlocked(f"unit tests must not use the network (tried {address!r})")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *a, **k: (_ for _ in ()).throw(NetworkBlocked("network disabled in unit tests")),
    )


@pytest.fixture(autouse=True)
def _isolated_env(request, tmp_path, monkeypatch):
    """Every test gets its own data dir and the fixture corpus manifest."""
    if request.node.get_closest_marker("smoke"):
        yield
        return
    for key in list(__import__("os").environ):
        if key.startswith("SLOP_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SLOP_HOME", str(tmp_path))
    monkeypatch.setenv("SLOP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SLOP_CORPUS_MANIFEST", str(FIXTURE_MANIFEST))
    # FastAPI's TestClient sends `Host: testserver`; the web app refuses unknown hosts.
    monkeypatch.setenv("SLOP_WEB_ALLOWED_HOSTS", "testserver")
    monkeypatch.chdir(tmp_path)
    reset_settings_cache()
    try:
        import pydantic_ai.models

        monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", False)
    except ImportError:
        pass
    yield
    reset_settings_cache()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data", min_dense_score=0.05)


@pytest.fixture
def fixture_docs():
    manifest = load_manifest(FIXTURE_MANIFEST)
    docs = []
    for source in manifest.sources:
        docs.extend(load_source(manifest, source, Path("/nonexistent")))
    return docs


@pytest.fixture
def runtime(settings, fixture_docs) -> Runtime:
    """In-memory Qdrant with the fixture corpus indexed by fake encoders."""
    rt = build_runtime(
        settings, client=QdrantClient(":memory:"), dense=HashEmbedder(), sparse=HashingBM25()
    )
    ingest_documents(fixture_docs, rt.store, rt.dense, rt.sparse)
    yield rt
    rt.close()
