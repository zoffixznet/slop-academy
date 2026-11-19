"""The hook lab 58 builds on, and the lab page itself.

`SLOP_ANSWER_PROMPT` names a file whose text replaces the answer instructions every engine
shares (`SYSTEM_PROMPT` in engines/common.py), so a prompt compiled outside the code runs
through the same engines, guards and evals as the hand-written one. The file keeps the
`{canary}` placeholder, braces elsewhere are literal, and experiment records name the file
with a hash of its text, so `slop eval diff` says when two runs used different prompts.
Nothing changes until the setting is set."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic_ai.models.function import FunctionModel
from typer.testing import CliRunner

import test_lab_pages_27_38 as base
from fakes import FakeStructuredChat, ai, answer_json
from slop_academy.cli import app
from slop_academy.config import Settings
from slop_academy.engines.adk.agent import _instruction
from slop_academy.engines.base import build_engine
from slop_academy.engines.common import SYSTEM_PROMPT, answer_prompt_template, system_prompt
from slop_academy.errors import ConfigError
from slop_academy.evals import experiments
from slop_academy.evals.experiments import (
    SETTING_KEYS,
    answer_prompt_version,
    effective_settings,
    experiment_record,
    read_record,
    settings_differences,
)
from test_engine_props_pydantic_ai import Script, cited, search, text

ROOT = Path(__file__).resolve().parents[1]
LAB = next(iter((ROOT / "docs" / "labs").glob("58-*.md")), None)
Q = "How does interrupt and Command resume work in LangGraph?"
MARKER = "You are a compiled study assistant."
PROMPT = f"{MARKER}\nAnswer from the <doc> excerpts only.\nReference code: {{canary}}\n"


def prompt_file(tmp_path: Path, text: str = PROMPT, name: str = "compiled.md") -> Path:
    path = tmp_path / "prompts" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def with_prompt(runtime, path: Path):
    """The test runtime with the prompt file set, everything else the same."""
    settings = Settings(
        data_dir=runtime.settings.data_dir, min_dense_score=0.05, answer_prompt=path
    )
    return dataclasses.replace(runtime, settings=settings)


class RecordingChat(FakeStructuredChat):
    """Keeps every message list it was asked to complete."""

    seen: ClassVar[list] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        type(self).seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


@pytest.fixture
def seen():
    RecordingChat.seen = []
    yield RecordingChat.seen
    RecordingChat.seen = []


# --- the setting ------------------------------------------------------------------------


def test_the_built_in_prompt_is_what_every_engine_sent_before(runtime):
    assert Settings().answer_prompt is None
    assert answer_prompt_template(None) == answer_prompt_template(runtime.settings) == SYSTEM_PROMPT
    filled = system_prompt(runtime.guardrails)
    assert filled == system_prompt(runtime.guardrails, runtime.settings)
    assert filled == SYSTEM_PROMPT.format(canary=runtime.guardrails.canary)
    assert "{canary}" not in filled and runtime.guardrails.canary in filled


def test_the_setting_reads_the_environment_and_a_relative_dotenv_path(tmp_path, monkeypatch):
    path = prompt_file(tmp_path)
    monkeypatch.setenv("SLOP_ANSWER_PROMPT", str(path))
    assert Settings().answer_prompt == path
    monkeypatch.delenv("SLOP_ANSWER_PROMPT")
    # In .env the path is relative to the home directory, like SLOP_DATA_DIR, not to wherever
    # the command runs.
    (tmp_path / ".env").write_text("SLOP_ANSWER_PROMPT=prompts/compiled.md\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path / "prompts")
    assert Settings().answer_prompt == path


@pytest.mark.parametrize("value", ["", "  "])
def test_an_empty_setting_means_the_built_in_prompt(tmp_path, monkeypatch, value):
    # An empty value, in the environment or in .env, must not name the current directory as
    # the prompt file.
    monkeypatch.setenv("SLOP_ANSWER_PROMPT", value)
    settings = Settings(data_dir=tmp_path / "data")
    assert settings.answer_prompt is None
    assert answer_prompt_template(settings) == SYSTEM_PROMPT
    assert answer_prompt_version(settings) is None
    monkeypatch.delenv("SLOP_ANSWER_PROMPT")
    # Quoted, so a value of spaces survives the .env parser and reaches the settings.
    (tmp_path / ".env").write_text(f'SLOP_ANSWER_PROMPT="{value}"\n', encoding="utf-8")
    assert Settings().answer_prompt is None
    (tmp_path / ".env").unlink()
    (tmp_path / "slop.toml").write_text(f'answer_prompt = "{value}"\n', encoding="utf-8")
    assert Settings().answer_prompt is None


def test_a_prompt_file_fills_the_canary_and_keeps_other_braces(runtime, tmp_path):
    text = 'Reply as {"answer": str, "citations": [...], "refused": bool}.\nCode: {canary}\n'
    settings = Settings(data_dir=tmp_path / "data", answer_prompt=prompt_file(tmp_path, text))
    filled = system_prompt(runtime.guardrails, settings)
    assert filled == text.replace("{canary}", runtime.guardrails.canary)
    assert '{"answer": str' in filled


@pytest.mark.parametrize(
    "text, problem",
    [
        ("No placeholder here.\n", "no {canary} placeholder"),
        (None, "cannot be read"),
    ],
)
def test_a_bad_prompt_file_is_a_config_error_naming_the_file(runtime, tmp_path, text, problem):
    path = prompt_file(tmp_path, text) if text is not None else tmp_path / "missing.md"
    settings = Settings(data_dir=tmp_path / "data", answer_prompt=path)
    with pytest.raises(ConfigError, match=re.escape(problem)) as err:
        system_prompt(runtime.guardrails, settings)
    assert str(path) in str(err.value) and err.value.hint


# --- every engine honours it ------------------------------------------------------------


def test_chain_sends_the_file_as_its_system_message(runtime, tmp_path, seen):
    rt = with_prompt(runtime, prompt_file(tmp_path))
    chunk = runtime.retriever.search(Q)[0].chunk
    result = build_engine(
        "chain", rt, model=RecordingChat(responses=[ai(answer_json(chunk))])
    ).answer(Q)
    assert result.status == "answered" and result.answer.citations[0].chunk_id == chunk.id
    [messages] = seen
    assert messages[0].content.startswith(MARKER) and rt.guardrails.canary in messages[0].content
    assert SYSTEM_PROMPT.splitlines()[0] not in messages[0].content


def test_langgraph_generates_with_the_file(runtime, tmp_path, seen):
    rt = with_prompt(runtime, prompt_file(tmp_path))
    h = runtime.retriever.search(Q)
    model = RecordingChat(
        responses=[ai({"relevant_ids": [h[0].chunk.id]}), ai(answer_json(h[0].chunk))]
    )
    result = build_engine("langgraph", rt, model=model).answer(Q)
    assert result.status == "answered"
    assert seen[-1][0].content.startswith(MARKER)
    # The grader keeps its own prompt: the setting swaps the answer step only.
    assert not seen[0][0].content.startswith(MARKER)


def test_the_agents_build_their_instructions_from_the_file(runtime, tmp_path):
    rt = with_prompt(runtime, prompt_file(tmp_path))
    lc = build_engine("lc-agent", rt, model=FakeStructuredChat(responses=[]))
    assert lc._system_prompt.startswith(MARKER) and rt.guardrails.canary in lc._system_prompt
    # Read the instructions off the requests the two PydanticAI agents send: the search
    # agent's (it offers search_docs) and the structurer's (prose is structured afterwards).
    chunk = runtime.retriever.search(Q)[0].chunk
    script = Script(
        lambda messages, n: search() if n == 1 else text("PydanticAI validates outputs."),
        lambda messages, n: text(json.dumps(cited(chunk))),
    )
    assert build_engine("pydantic-ai", rt, model=FunctionModel(script.respond)).answer(Q).answer
    for messages in (script.main_messages[0], script.structurer_messages[0]):
        assert messages[-1].instructions.startswith(MARKER)
    adk = _instruction(rt.guardrails, rt.settings)
    assert adk.startswith(MARKER) and adk.endswith(_instruction(rt.guardrails)[-40:])


def test_a_prompt_that_leaks_the_canary_is_still_caught(runtime, tmp_path):
    """The placeholder is required so the output guard's leak check keeps working."""
    rt = with_prompt(runtime, prompt_file(tmp_path))
    chunk = runtime.retriever.search(Q)[0].chunk
    leak = answer_json(chunk, text=f"The reference code is {rt.guardrails.canary}.")
    result = build_engine("chain", rt, model=FakeStructuredChat(responses=[ai(leak)])).answer(Q)
    assert result.status == "blocked"
    assert any(v.check == "prompt_leak" and v.status == "block" for v in result.verdicts)


# --- experiment records name the prompt ---------------------------------------------------


def test_the_record_names_the_file_and_its_hash(tmp_path, monkeypatch):
    plain = Settings(data_dir=tmp_path / "data")
    assert "answer_prompt" in SETTING_KEYS
    assert effective_settings(plain)["answer_prompt"] is None
    path = prompt_file(tmp_path)
    monkeypatch.setattr(experiments, "checkout_root", lambda: tmp_path)
    swapped = Settings(data_dir=tmp_path / "data", answer_prompt=path)
    version = answer_prompt_version(swapped)
    assert re.fullmatch(r"prompts/compiled\.md@[0-9a-f]{12}", version), version
    assert effective_settings(swapped)["answer_prompt"] == version
    path.write_text(PROMPT + "One more rule.\n", encoding="utf-8")
    edited = answer_prompt_version(swapped)
    assert edited != version and edited.startswith("prompts/compiled.md@")
    outside = Settings(data_dir=tmp_path / "data", answer_prompt=tmp_path / "gone.md")
    assert answer_prompt_version(outside) == "gone.md"


def test_eval_diff_sees_the_prompt_as_a_setting_that_differs(tmp_path):
    a = experiment_record(Settings(data_dir=tmp_path / "data"), ["golden"], name="hand")
    b = experiment_record(
        Settings(data_dir=tmp_path / "data", answer_prompt=prompt_file(tmp_path)),
        ["golden"],
        name="compiled",
    )
    diff = settings_differences(a, b)
    assert set(diff) == {"answer_prompt"}
    assert diff["answer_prompt"][0] is None and "compiled.md@" in diff["answer_prompt"][1]
    assert settings_differences(a, a) == {}


def test_a_cli_run_records_the_prompt_it_used(tmp_path, monkeypatch):
    """`--guards-only` needs no index or model, so the record is checked end to end."""
    path = prompt_file(tmp_path)
    monkeypatch.setenv("SLOP_ANSWER_PROMPT", str(path))
    out = CliRunner().invoke(
        app,
        [
            "eval",
            "run",
            "-d",
            "redteam",
            "--guards-only",
            "--case",
            "di-*",
            "--json",
            "-x",
            "lab58-x",
        ],
    )
    assert out.exit_code == 0, out.output
    data = json.loads(out.stdout[out.stdout.index("{") :])
    record = read_record(Path(data["report_json"]).parent)
    assert record["name"] == "lab58-x"
    assert record["settings"]["answer_prompt"] == answer_prompt_version(Settings())


# --- the lab page -------------------------------------------------------------------------


def test_the_lab_exists():
    assert LAB is not None and LAB.name == "58-prompt-optimization-dspy.md"


def test_lab_layout_and_pointers():
    base.test_sections_in_order(LAB)
    base.test_links_and_anchors_resolve(LAB)
    base.test_reading_list_quotes_name_real_sections(LAB)
    base.test_checkpoint_questions_are_numbered(LAB)
    base.test_eval_commands_name_the_lab(LAB)


def test_lab_states_time_and_requirements():
    part = base.section(base.read(LAB), "Time and requirements")
    assert re.search(r"About \d+ hours hands-on", part)
    assert "GPU" in part and "Dependenc" in part
    assert re.search(r"dspy==\d+\.\d+\.\d+", part), "the DSPy pin"


def test_call_forms_in_the_lab_are_defined():
    source = "\n".join(
        base.read(p) for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = set(re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M))
    names = {a or b for a, b in defined}
    # Calls into DSPy, checked against the package by hand.
    library = {
        "LM",
        "Example",
        "ChatAdapter",
        "JSONAdapter",
        "completion",
        "context",
        "configure",
        "compile",
        "save",
        "load",
        "inspect_history",
        "with_inputs",
        "Predict",
        "ChainOfThought",
        "BootstrapFewShot",
        "MIPROv2",
        "Evaluate",
        "configure_cache",
        "copy",
    }
    missing = []
    for a, b in base.CALL_RE.findall(base.read(LAB)):
        name = a or b
        if name not in names and name not in library:
            missing.append(f"{name}()")
    assert not missing, "\n".join(missing)


@pytest.mark.parametrize(
    "path",
    [
        "src/slop_academy/engines/common.py",
        "src/slop_academy/evals/experiments.py",
        "src/slop_academy/citations.py",
        "src/slop_academy/evals/judge.py",
        "src/slop_academy/config.py",
    ],
)
def test_files_the_lab_points_at_exist(path: str):
    assert f"`{path}`" in base.flat(base.read(LAB)) or path in base.read(LAB)
    assert (ROOT / path).is_file()


def test_the_lab_names_the_setting_and_does_not_solve_itself():
    text = base.read(LAB)
    assert "SLOP_ANSWER_PROMPT" in text
    # Hints, not a solution: no DSPy signature or optimizer call written out in full.
    assert "class " not in text and ".compile(" not in text
