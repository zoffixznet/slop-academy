"""Dense and sparse encoders: the Ollama encoder's batching, prefixes and keep-alive, and the
BM25 model's load failure turning into a ConfigError with a fix."""

from __future__ import annotations

import pytest

from slop_academy.errors import ConfigError
from slop_academy.store import embeddings
from slop_academy.store.embeddings import FastEmbedBM25, OllamaEncoder, prefixes_for


class RecordingClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], str | None]] = []

    def embed(self, model, inputs, keep_alive=None):
        self.calls.append((model, list(inputs), keep_alive))
        return [[float(len(t))] for t in inputs]


def test_ollama_encoder_batches_documents_with_the_document_prefix():
    client = RecordingClient()
    enc = OllamaEncoder(client, "slop-nomic-embed-text", batch_size=2, keep_alive="1m")
    texts = ["a", "bb", "ccc", "dddd", "e"]
    vectors = enc.embed_documents(texts)
    assert [len(c[1]) for c in client.calls] == [2, 2, 1]
    assert all(t.startswith("search_document: ") for c in client.calls for t in c[1])
    assert all(c[2] == "1m" for c in client.calls)
    assert len(vectors) == len(texts)
    assert vectors[0] == [float(len("search_document: a"))]


def test_ollama_encoder_query_uses_the_query_prefix():
    client = RecordingClient()
    enc = OllamaEncoder(client, "qwen3-embedding-cpu:0.6b")
    assert enc.name == "ollama:qwen3-embedding:0.6b"
    enc.embed_query("what is RRF?")
    sent = client.calls[0][1][0]
    assert sent.startswith("Instruct: ") and sent.endswith("Query: what is RRF?")
    assert client.calls[0][2] is None


def test_unknown_embedding_family_gets_no_prefixes():
    assert prefixes_for("some-other-embedder:latest") == ("", "")


def test_bm25_model_that_cannot_load_is_a_config_error(monkeypatch, tmp_path):
    import fastembed

    def unavailable(*a, **k):
        raise ValueError("Could not load model Qdrant/bm25 from any source.")

    monkeypatch.setattr(fastembed, "SparseTextEmbedding", unavailable)
    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)
    with pytest.raises(ConfigError, match="Qdrant/bm25") as exc:
        FastEmbedBM25(cache_dir=tmp_path)
    assert "FASTEMBED_CACHE_PATH" in str(exc.value)


def test_bm25_cache_dir_prefers_the_environment(monkeypatch, tmp_path):
    import fastembed

    seen = {}

    class Model:
        def __init__(self, name, cache_dir):
            seen["cache"] = cache_dir

    monkeypatch.setattr(fastembed, "SparseTextEmbedding", Model)
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "env"))
    FastEmbedBM25(cache_dir=tmp_path / "arg")
    assert seen["cache"] == str(tmp_path / "env")
    monkeypatch.delenv("FASTEMBED_CACHE_PATH")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    FastEmbedBM25()
    assert seen["cache"] == str(tmp_path / "xdg" / "fastembed")
    assert embeddings.default_model_cache() == tmp_path / "xdg" / "fastembed"
