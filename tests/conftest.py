"""Shared fixtures. Unit tests never touch the network, Ollama, or the user's data dir."""

from __future__ import annotations

import dataclasses
import fcntl
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from slop_academy.config import Settings, reset_settings_cache
from slop_academy.corpus.load import Document, load_source
from slop_academy.corpus.manifest import load_manifest
from slop_academy.runtime import Runtime, build_runtime
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_MANIFEST = FIXTURES / "corpus" / "sources.yaml"
ROOT = Path(__file__).resolve().parents[1]


def pytest_configure(config):
    """Plain output, whatever the shell or CI sets. FORCE_COLOR makes Rich (and the pytest runs
    some tests start) write colour codes into the output the tests match, and the CLI builds
    its consoles when it is imported, so the setting has to go before collection imports it."""
    os.environ.pop("FORCE_COLOR", None)
    os.environ["NO_COLOR"] = "1"


@pytest.fixture(autouse=True)
def _plain_output(monkeypatch):
    """Keep every test's output free of colour codes, even if something set FORCE_COLOR again."""
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")


def pytest_collection_modifyitems(items):
    """Property tests run many generated examples each, so they count as slow too:
    `make test-fast` leaves them out, `make test` runs them."""
    for item in items:
        if getattr(getattr(item, "obj", None), "is_hypothesis_test", False):
            item.add_marker(pytest.mark.slow)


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


@pytest.fixture(scope="session")
def _fixture_corpus() -> tuple[Document, ...]:
    """The fixture corpus, read and parsed once per run (per worker under pytest-xdist)."""
    manifest = load_manifest(FIXTURE_MANIFEST)
    docs = []
    for source in manifest.sources:
        docs.extend(load_source(manifest, source, Path("/nonexistent")))
    return tuple(docs)


@pytest.fixture
def fixture_docs(_fixture_corpus) -> list[Document]:
    """A fresh list of fresh copies, so a test that edits a document or the list leaves the
    next test's corpus alone."""
    return [dataclasses.replace(doc) for doc in _fixture_corpus]


@pytest.fixture
def runtime(settings, fixture_docs) -> Runtime:
    """In-memory Qdrant with the fixture corpus indexed by fake encoders."""
    rt = build_runtime(
        settings, client=QdrantClient(":memory:"), dense=HashEmbedder(), sparse=HashingBM25()
    )
    ingest_documents(fixture_docs, rt.store, rt.dense, rt.sparse)
    yield rt
    rt.close()


@pytest.fixture(scope="session")
def checkout_snapshot(tmp_path_factory) -> str:
    """A commit to build a throwaway worktree of this checkout from: the current commit plus
    uncommitted changes to tracked files (`git stash create`), or HEAD when nothing changed.

    Made once per run and shared by every pytest-xdist worker. `git stash create` takes the
    index lock, so two of them at once (or one next to a `git status` elsewhere in the suite)
    can fail; the first worker creates it under a file lock and the others read it back, and
    a busy index is retried for a few seconds.
    """
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs git and a git checkout")
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    result = shared / "checkout-snapshot"
    with open(shared / "checkout-snapshot.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if result.exists():
            return result.read_text().strip()
        for _ in range(50):
            out = subprocess.run(
                ["git", "stash", "create"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if out.returncode == 0:
                break
            time.sleep(0.1)
        else:
            raise AssertionError(f"git stash create failed:\n{out.stdout}{out.stderr}")
        snapshot = out.stdout.strip() or "HEAD"
        result.write_text(snapshot)
        return snapshot
