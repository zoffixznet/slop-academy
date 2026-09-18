import pytest
from typer.testing import CliRunner

from slop_academy.cli import app
from slop_academy.config import ModelSpec, Settings


def test_model_spec_parsing():
    spec = ModelSpec("ollama:qwen3:8b")
    assert spec.provider == "ollama" and spec.name == "qwen3:8b"
    with pytest.raises(ValueError):
        ModelSpec("qwen3:8b")


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SLOP_TOP_K", "7")
    monkeypatch.setenv("SLOP_JUDGE_MODEL", "anthropic:claude-x")
    s = Settings()
    assert s.top_k == 7
    assert s.judge.provider == "anthropic" and s.chat.provider == "ollama"
    assert s.data_path == (tmp_path / "data").resolve()
    assert s.collection_name() == "docs"


def test_settings_from_toml(tmp_path):
    (tmp_path / "slop.toml").write_text('top_k = 3\nchat_model = "ollama:llama3.1:8b"\n')
    s = Settings()
    assert s.top_k == 3 and s.chat.name == "llama3.1:8b"


def test_search_without_store_is_one_line_error():
    result = CliRunner().invoke(app, ["search", "anything"], standalone_mode=False)
    assert result.exception is not None
    assert "make ingest" in str(result.exception)


def test_cpu_device_maps_ollama_tags(monkeypatch):
    from slop_academy.config import cpu_base

    s = Settings(ollama_device="cpu", embed_model="qwen3-embedding:0.6b")
    assert s.ollama_tag("qwen3:8b") == "qwen3-cpu:8b"
    assert s.ollama_tag("nomic-embed-text") == "nomic-embed-text-cpu:latest"
    assert s.ollama_tag("qwen3-cpu:8b") == "qwen3-cpu:8b"  # already a CPU variant
    assert Settings().ollama_tag("qwen3:8b") == "qwen3:8b"
    assert cpu_base("qwen3-embedding-cpu:0.6b") == "qwen3-embedding:0.6b"


def test_embedding_prefixes_ignore_cpu_suffix():
    from slop_academy.store.embeddings import prefixes_for

    assert prefixes_for("nomic-embed-text-cpu:latest") == prefixes_for("nomic-embed-text")
    assert prefixes_for("qwen3-embedding-cpu:0.6b")[1].startswith("Instruct:")
    assert prefixes_for("slop-nomic-embed-text") == ("search_document: ", "search_query: ")
