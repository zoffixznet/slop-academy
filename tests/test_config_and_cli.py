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
    assert "slop ingest" in str(result.exception)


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


def test_study_repl_scripted(runtime, monkeypatch):
    import slop_academy.runtime as rt_mod
    from fakes import FakeStructuredChat, ai, answer_json
    from slop_academy.engines import chain

    q = "How does interrupt and Command resume work in LangGraph?"
    top = runtime.retriever.search(q)[0].chunk
    monkeypatch.setattr(rt_mod, "build_runtime", lambda s: _NoClose(runtime))
    monkeypatch.setattr(
        chain,
        "langchain_chat_model",
        lambda *a, **k: FakeStructuredChat(responses=[ai(answer_json(top))]),
    )
    monkeypatch.setattr("slop_academy.cli.vram_preflight", lambda: None)
    result = CliRunner().invoke(app, ["study"], input=f"/engines\n{q}\n/engine nope\n/quit\n")
    assert result.exit_code == 0, result.output
    assert "lc-agent" in result.output
    assert "answered via chain" in result.output
    assert "unknown engine" in result.output


class _NoClose:
    def __init__(self, rt):
        self.rt = rt

    def __enter__(self):
        return self.rt

    def __exit__(self, *exc):
        return False


def test_invalid_setting_is_a_config_error(monkeypatch):
    from slop_academy.config import get_settings, reset_settings_cache
    from slop_academy.errors import ConfigError

    monkeypatch.setenv("SLOP_TOP_K", "abc")
    reset_settings_cache()
    try:
        with pytest.raises(ConfigError, match="top_k"):
            get_settings()
    finally:
        reset_settings_cache()


def test_gemini_builds_for_pydantic_ai_without_network(monkeypatch):
    from slop_academy.llm import pydantic_ai_model

    monkeypatch.setenv("GOOGLE_API_KEY", "placeholder-key")
    model = pydantic_ai_model(ModelSpec("google:gemini-2.5-flash"), Settings())
    assert "gemini-2.5-flash" in model.model_name


def test_model_override_keeps_the_judge_and_is_validated(monkeypatch):
    from slop_academy import cli
    from slop_academy.errors import ConfigError

    base = Settings(chat_model="ollama:base-model")
    monkeypatch.setattr(cli, "settings", lambda: base)
    s = cli._eval_settings("ollama:other-model")
    assert str(s.chat) == "ollama:other-model" and str(s.judge) == "ollama:base-model"
    with pytest.raises(ConfigError):
        cli._eval_settings("no-provider")


def _fake_result(engine, question):
    from slop_academy.schemas import Answer, EngineResult

    return EngineResult(
        engine=engine,
        question=question,
        status="answered",
        answer=Answer(answer=f"echo: {question}", citations=[], refused=False),
    )


def test_ask_reads_the_question_from_stdin(monkeypatch):
    seen = {}

    def fake(engine, question, top_k=None):
        seen.update(engine=engine, question=question, top_k=top_k)
        return _fake_result(engine, question)

    monkeypatch.setattr("slop_academy.cli.run_question", fake)
    result = CliRunner().invoke(
        app, ["ask", "--json", "-e", "langgraph", "-k", "7"], input="Why RRF?\n"
    )
    assert result.exit_code == 0, result.output
    assert seen == {"engine": "langgraph", "question": "Why RRF?", "top_k": 7}
    assert '"status": "answered"' in result.output

    result = CliRunner().invoke(app, ["ask", "--json", "positional wins"], input="ignored")
    assert seen["question"] == "positional wins"


def test_engine_is_a_closed_choice():
    result = CliRunner().invoke(app, ["ask", "-e", "nope", "q"])
    assert result.exit_code == 2
    assert "lc-agent" in result.output


def test_every_command_help_has_examples():
    import typer.main

    group = typer.main.get_command(app)
    commands = [("",), *[(name,) for name in group.commands]]
    for sub in ("corpus", "eval"):
        commands += [(sub, name) for name in group.commands[sub].commands]
    for path in commands:
        out = CliRunner().invoke(app, [*filter(None, path), "--help"]).output
        assert "Examples" in out, f"slop {' '.join(path)} --help has no examples"


def test_bare_command_and_groups_print_help(monkeypatch, capsys):
    from slop_academy import cli

    for argv in (["slop"], ["slop", "eval"], ["slop", "corpus"]):
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 0
        assert "Usage" in capsys.readouterr().out
