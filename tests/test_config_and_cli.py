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
    assert s.collection_name() == "docs__qwen3-embedding-0-6b"


def test_settings_from_toml(tmp_path):
    (tmp_path / "slop.toml").write_text('top_k = 3\nchat_model = "ollama:llama3.1:8b"\n')
    s = Settings()
    assert s.top_k == 3 and s.chat.name == "llama3.1:8b"


def test_search_without_store_is_one_line_error():
    result = CliRunner().invoke(app, ["search", "anything"], standalone_mode=False)
    assert result.exception is not None
    assert "make ingest" in str(result.exception)
