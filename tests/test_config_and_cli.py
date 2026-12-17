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
    assert "./slop ingest" in str(result.exception)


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


def _write_run(runs_dir, name, label, values, experiment=None):
    import json

    from slop_academy.evals.runner import aggregate

    rows = [
        {
            "id": f"c{i}",
            "status": "answered",
            "question": f"q{i}",
            "scores": {"mrr": v},
            "assertions": {"citations_valid": v > 0.5},
            "latency_s": 1.0,
            "llm_calls": 1,
            "tool_calls": 0,
        }
        for i, v in enumerate(values)
    ]
    report = {
        "engine": label,
        "label": label,
        "dataset": "golden",
        "kind": "golden",
        "created": f"2026-01-0{len(name) % 9 + 1}T00:00:00+00:00",
        "chat_model": "ollama:example",
        "judge_model": None,
        "embed_model": "e",
        "top_k": 5,
        "summary": aggregate(rows),
        "cases": rows,
    }
    out = runs_dir / name
    out.mkdir(parents=True)
    if experiment:
        report["experiment"] = experiment
        (out / "experiment.json").write_text(json.dumps(experiment))
    (out / "report.json").write_text(json.dumps(report))


def test_eval_list_and_diff_commands(tmp_path):
    import json

    runs = tmp_path / "data" / "runs"
    record = {
        "name": "before",
        "note": "stock settings",
        "git": {"commit": "a" * 40, "dirty": False},
        "settings": {"top_k": 5},
        "datasets": [{"name": "golden", "sha": "abc", "cases": 4}],
    }
    _write_run(runs, "20260101-000000-chain-golden", "chain", [1.0, 1.0, 0.0, 1.0], record)
    _write_run(
        runs,
        "20260102-000000-langgraph-golden",
        "langgraph",
        [1.0, 0.0, 1.0, 1.0],
        {**record, "name": "after", "settings": {"top_k": 8}},
    )
    runner = CliRunner()
    listed = runner.invoke(app, ["eval", "list"], standalone_mode=False)
    assert listed.exit_code == 0, listed.output
    assert "before" in listed.output and "after" in listed.output
    as_json = json.loads(runner.invoke(app, ["eval", "list", "--json"]).stdout)
    assert [r["experiment"] for r in as_json] == ["after", "before"]  # newest first
    assert as_json[0]["headline"]["langgraph/golden"]["hit@5"] is None
    assert as_json[1]["commit"] == "a" * 40

    diff = runner.invoke(
        app,
        ["eval", "diff", "20260101-000000-chain-golden", "20260102-000000-langgraph-golden"],
        standalone_mode=False,
    )
    assert diff.exit_code == 0, diff.output
    assert "no detectable difference" in diff.output
    assert "c1" in diff.output and "c2" in diff.output  # the two flipped cases
    assert "top_k: 5 -> 8" in diff.output
    payload = json.loads(
        runner.invoke(
            app,
            [
                "eval",
                "diff",
                "20260101-000000-chain-golden",
                "20260102-000000-langgraph-golden",
                "--json",
            ],
        ).stdout
    )
    assert payload["diffs"][0]["shared_cases"] == 4
    assert payload["settings_changed"] == {"top_k": [5, 8]}
    missing = runner.invoke(app, ["eval", "diff", "nope", "nope2"], standalone_mode=False)
    assert "no eval run named" in str(missing.exception)


def test_pydantic_ai_ollama_path_reports_settings_it_cannot_send(caplog):
    import logging

    from slop_academy.llm import pydantic_ai_model

    with caplog.at_level(logging.WARNING):
        pydantic_ai_model(ModelSpec("ollama:m"), Settings())
    assert "llm.settings_ignored" not in caplog.text

    s = Settings(num_ctx=4096, ollama_keep_alive="0")
    with caplog.at_level(logging.WARNING):
        pydantic_ai_model(s.chat, s)
    assert "llm.settings_ignored" in caplog.text
    assert "num_ctx=4096" in caplog.text and "keep_alive=0" in caplog.text


def test_cloud_models_get_the_configured_temperature_and_timeout(monkeypatch):
    from slop_academy.llm import adk_model, pydantic_ai_model

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    s = Settings(temperature=0.3, llm_timeout_s=45)
    model = pydantic_ai_model(ModelSpec("openai:gpt-4o-mini"), s)
    assert model.settings["temperature"] == 0.3 and model.settings["timeout"] == 45
    lite = adk_model(ModelSpec("anthropic:claude-x"), s)
    assert lite._additional_args["temperature"] == 0.3


@pytest.mark.parametrize(
    "spec", ["openai:gpt-4o-mini", "anthropic:claude-x", "google:gemini-2.5-flash"]
)
def test_cloud_models_are_the_class_infer_model_would_pick(monkeypatch, spec):
    from pydantic_ai.models import infer_model

    from slop_academy.llm import KEY_ENV, pydantic_ai_model

    m = ModelSpec(spec)
    monkeypatch.setenv(KEY_ENV[m.provider], "placeholder-key")
    try:
        expected = infer_model(spec)
    except ImportError:
        pytest.skip(f"pydantic-ai-slim[{m.provider}] is not installed")
    model = pydantic_ai_model(m, Settings(temperature=0.2))
    assert type(model) is type(expected)
    assert model.model_name == expected.model_name
    assert model.settings["temperature"] == 0.2


def test_pydantic_ai_ollama_path_makes_no_transport_retries():
    from slop_academy.llm import pydantic_ai_model

    model = pydantic_ai_model(ModelSpec("ollama:m"), Settings())
    assert model.client.max_retries == 0


# A first agent run in a fresh process, through the model factory and a canned transport, in an
# environment where PydanticAI would show its first-run banner (a coding agent's marker, and none
# of the pytest or CI variables that hide it). argv[1] says whether to turn the switch back on.
_FIRST_RUN = """
import sys, httpx, pydantic_ai, pydantic_ai.models
from pydantic_ai import Agent
from slop_academy import llm
from slop_academy.config import ModelSpec, Settings
pydantic_ai.models.ALLOW_MODEL_REQUESTS = True
reply = {"id": "c", "object": "chat.completion", "created": 0, "model": "m",
         "choices": [{"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": "ok"}}],
         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
with llm.model_transport(httpx.MockTransport(lambda request: httpx.Response(200, json=reply))):
    model = llm.pydantic_ai_model(ModelSpec("ollama:m"), Settings())
if sys.argv[1] == "on":
    pydantic_ai.BANNER_ENABLED = True
print(Agent(model, name="probe").run_sync("hi").output)
"""


@pytest.mark.parametrize("switch", ["as built", "on"])
def test_pydantic_ai_first_run_banner_stays_out_of_the_output(tmp_path, switch):
    """PydanticAI prints an ASCII-art banner to stderr on a process's first agent run, to a
    terminal or to a coding agent. pydantic_ai_model() turns it off; with the switch turned back
    on the same run shows it, so the check would notice a banner that found another way out."""
    import os
    import subprocess
    import sys

    hidden = {"PYTEST_VERSION", "PYTEST_XDIST_WORKER", "CI", "PYDANTIC_AI_NO_BANNER"}
    env = {k: v for k, v in os.environ.items() if k not in hidden}
    env.update(AI_AGENT="1", SLOP_HOME=str(tmp_path))
    done = subprocess.run(
        [sys.executable, "-c", _FIRST_RUN, switch],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
    shown = "agent: probe" in done.stderr
    assert shown is (switch == "on"), done.stderr


def test_pydantic_ai_ollama_path_keeps_the_cloud_guard_for_plain_tags():
    from slop_academy.llm import pydantic_ai_model

    local = pydantic_ai_model(ModelSpec("ollama:m"), Settings())
    assert local.profile["supports_json_schema_output"] is True
    cloud_tag = pydantic_ai_model(ModelSpec("ollama:gpt-oss:120b-cloud"), Settings())
    assert cloud_tag.profile["supports_json_schema_output"] is False
    cloud_host = pydantic_ai_model(
        ModelSpec("ollama:m"), Settings(ollama_base_url="https://ollama.com")
    )
    assert cloud_host.profile["supports_json_schema_output"] is False


@pytest.mark.parametrize("device", ["auto", "cpu"])
def test_pydantic_ai_ollama_path_profiles_a_derived_tag_as_its_base_model(device):
    from pydantic_ai.models.ollama import OllamaModel
    from pydantic_ai.profiles import InlineDefsJsonSchemaTransformer

    from slop_academy.llm import pydantic_ai_model

    s = Settings(chat_model="ollama:slop-qwen3-4b-instruct", ollama_device=device)
    model = pydantic_ai_model(s.chat, s)
    assert model.model_name.startswith("slop-qwen3-4b-instruct")
    base = OllamaModel("qwen3:4b-instruct", provider=model.provider)
    assert model.profile == base.profile
    # the Qwen family profile, with the Ollama overrides on top
    assert model.profile["json_schema_transformer"] is InlineDefsJsonSchemaTransformer
    assert model.profile["ignore_streamed_leading_whitespace"]
    assert model.profile["supports_json_schema_output"]


def test_derived_tag_bases_match_the_modelfiles():
    from slop_academy.config import checkout_root
    from slop_academy.llm import DERIVED_TAG_BASES, profile_model_name

    root = checkout_root()
    assert root is not None
    froms = {}
    for f in sorted((root / "ollama").glob("*.Modelfile")):
        line = next(ln for ln in f.read_text().splitlines() if ln.startswith("FROM "))
        froms[f.name.removesuffix(".Modelfile")] = line.split()[1]
    assert froms == DERIVED_TAG_BASES
    assert profile_model_name("qwen3:8b") == "qwen3:8b"


def test_every_example_setting_can_be_uncommented(tmp_path):
    # Uncommenting a line in .env.example must give a working value, not the line's trailing
    # comment (python-dotenv reads `KEY=   # note` as the text "# note").
    from pathlib import Path

    from dotenv import dotenv_values

    example = Path(__file__).resolve().parents[1] / ".env.example"
    lines = [
        line[2:]
        for line in example.read_text(encoding="utf-8").splitlines()
        if line.startswith("# SLOP_")
    ]
    env = tmp_path / ".env"
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    values = dotenv_values(env)
    assert len(values) == len(lines)
    assert not {k: v for k, v in values.items() if (v or "").startswith("#")}
    Settings()
