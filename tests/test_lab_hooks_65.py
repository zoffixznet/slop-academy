"""The hooks lab 65 builds on, and the lab page and field-guide page that go with it.

SLOP_SAMPLING_TOP_P, SLOP_SAMPLING_TOP_K and SLOP_SAMPLING_SEED are the engines' sampler on
top of SLOP_TEMPERATURE. `Sampling.from_settings()` reads them, every engine passes the result
to its model factory, and each factory sends what its path takes: all three options on
Ollama's native API (LangChain and ADK), top_p and seed on the OpenAI-compatible endpoint
(PydanticAI), with top_k reported as ignored there and every option reported as ignored on a
cloud provider. Unset, nothing is sent, so the model's own defaults apply. The judge and the
other helpers never get them. Experiment records name them, so `slop eval diff` shows a
sampling change.

`OllamaClient.generate()`, `chat_once()` and `count_tokens()` make one native call and return the
prompt's token count and, when asked, per-token log probabilities as `TokenLogprob`s."""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import re
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

import test_lab_pages_27_38 as base
from fakes import FakeStructuredChat
from slop_academy import llm
from slop_academy.config import Settings
from slop_academy.engines.base import build_engine
from slop_academy.errors import ModelNotPulled
from slop_academy.evals.experiments import (
    SETTING_DEFAULTS,
    SETTING_KEYS,
    effective_settings,
    settings_differences,
)
from slop_academy.ollama_api import Generation, TokenLogprob
from test_adk_idioms import _generate, ollama_wire  # noqa: F401  (a fixture)
from test_engine_adk import ScriptedAdkModel
from test_field_guide_whole import environment_names
from test_lab_hooks_49_51 import Recorder
from test_lab_hooks_61 import _chat_completion, _ollama_reply
from test_ollama_api import body, ollama  # noqa: F401  (a fixture)
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "docs" / "labs" / "65-tokens-sampling-logprobs.md"
GUIDE = ROOT / "docs" / "field-guide"
PAGE = GUIDE / "tokens-and-sampling.md"
SET = llm.Sampling(top_p=0.8, top_k=20, seed=7)


# --- the settings -----------------------------------------------------------------------------


def test_sampling_is_unset_by_default_and_validated(monkeypatch):
    s = Settings()
    assert (s.sampling_top_p, s.sampling_top_k, s.sampling_seed) == (None, None, None)
    assert llm.Sampling.from_settings(s) == llm.Sampling()
    assert llm.Sampling().options() == {}
    monkeypatch.setenv("SLOP_SAMPLING_TOP_P", "0.9")
    monkeypatch.setenv("SLOP_SAMPLING_TOP_K", "40")
    monkeypatch.setenv("SLOP_SAMPLING_SEED", "-3")
    assert llm.Sampling.from_settings(Settings()) == llm.Sampling(0.9, 40, -3)
    # Retrieval's top-k is another setting.
    assert Settings().top_k == 5


@pytest.mark.parametrize(
    "field, value",
    [("sampling_top_p", 0), ("sampling_top_p", 1.5), ("sampling_top_k", 0)],
)
def test_out_of_range_sampling_is_refused(field, value):
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_options_holds_only_what_is_set():
    assert SET.options() == {"top_p": 0.8, "top_k": 20, "seed": 7}
    assert llm.Sampling(seed=0).options() == {"seed": 0}  # a zero seed is still a seed


# --- what each path sends ---------------------------------------------------------------------


def _options(recorder: Recorder) -> dict:
    return json.loads(recorder.requests[0].content).get("options") or {}


def test_langchain_sends_every_option_in_the_request():
    s = Settings()
    recorder = Recorder(lambda request: _ollama_reply("ok"))
    with llm.model_transport(recorder):
        llm.langchain_chat_model(s.chat, s, sampling=SET).invoke("hi")
    options = _options(recorder)
    assert (options["top_p"], options["top_k"], options["seed"]) == (0.8, 20, 7)
    assert options["temperature"] == s.temperature


def test_langchain_without_sampling_leaves_the_options_out():
    s = Settings(sampling_top_p=0.5, sampling_top_k=3, sampling_seed=1)
    recorder = Recorder(lambda request: _ollama_reply("ok"))
    with llm.model_transport(recorder):
        llm.langchain_chat_model(s.chat, s).invoke("hi")
        llm.langchain_chat_model(s.chat, s, sampling=llm.Sampling()).invoke("hi")
    for request in recorder.requests:
        options = json.loads(request.content)["options"]
        assert not {"top_p", "top_k", "seed"} & set(options)


def test_pydantic_ai_sends_top_p_and_seed_and_reports_top_k_ignored(monkeypatch, caplog):
    import pydantic_ai.models

    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", True)
    s = Settings()
    recorder = Recorder(lambda request: _chat_completion("ok"))
    with caplog.at_level("WARNING"), llm.model_transport(recorder):
        model = llm.pydantic_ai_model(s.chat, s, sampling=SET)
    Agent(model).run_sync("hi")
    sent = json.loads(recorder.requests[0].content)
    assert (sent["top_p"], sent["seed"]) == (0.8, 7)
    assert "top_k" not in sent and "top_k" not in sent.get("extra_body", {})
    assert "llm.settings_ignored" in caplog.text and "sampling_top_k" in caplog.text


def test_pydantic_ai_without_top_k_warns_about_nothing(monkeypatch, caplog):
    s = Settings()
    with caplog.at_level("WARNING"):
        model = llm.pydantic_ai_model(s.chat, s, sampling=llm.Sampling(top_p=0.8, seed=1))
    assert model.settings["top_p"] == 0.8 and model.settings["seed"] == 1
    assert "sampling_" not in caplog.text
    assert "top_p" not in llm.pydantic_ai_model(s.chat, s).settings


def test_litellm_sends_every_option_for_adk(ollama_wire):  # noqa: F811
    calls, _ = ollama_wire
    s = Settings()
    _generate(llm.adk_model(s.chat, s, sampling=SET))
    sent = calls[0]["body"]
    sent = json.loads(sent) if isinstance(sent, str) else sent
    options = sent["options"]
    assert (options["top_p"], options["top_k"], options["seed"]) == (0.8, 20, 7)


def test_litellm_without_sampling_sends_none(ollama_wire):  # noqa: F811
    calls, _ = ollama_wire
    s = Settings(sampling_top_p=0.5, sampling_top_k=3, sampling_seed=1)
    _generate(llm.adk_model(s.chat, s))
    sent = calls[0]["body"]
    sent = json.loads(sent) if isinstance(sent, str) else sent
    assert not {"top_p", "top_k", "seed"} & (set(sent.get("options") or {}) | set(sent))


def test_the_judge_never_gets_the_engines_sampling():
    """The judge, the screener, `slop eval synth` and `slop explain` build their models
    without a sampling argument, so a sweep over the engines' sampler keeps one judge."""
    s = Settings(sampling_top_p=0.5, sampling_seed=3)
    judge = llm.pydantic_ai_model(s.judge, s)
    assert "top_p" not in judge.settings and "seed" not in judge.settings


@pytest.mark.parametrize("factory", ["langchain_chat_model", "pydantic_ai_model", "adk_model"])
def test_sampling_is_reported_ignored_on_a_cloud_provider(monkeypatch, caplog, factory):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-FAKE-0000")
    s = Settings(chat_model="anthropic:claude-x")
    # A missing provider package raises after the warning; the warning is what counts.
    with caplog.at_level("WARNING"), contextlib.suppress(Exception):
        getattr(llm, factory)(s.chat, s, sampling=llm.Sampling(seed=5))
    assert "llm.settings_ignored" in caplog.text and "sampling_seed" in caplog.text


# --- every engine passes the setting ----------------------------------------------------------


@pytest.mark.parametrize(
    "engine_name, module, factory",
    [
        ("chain", "slop_academy.engines.chain", "langchain_chat_model"),
        ("langgraph", "slop_academy.engines.langgraph_rag", "langchain_chat_model"),
        ("lc-agent", "slop_academy.engines.lc_agent", "langchain_chat_model"),
        ("pydantic-ai", "slop_academy.engines.pydantic_ai", "pydantic_ai_model"),
        ("adk", "slop_academy.engines.adk.engine", "adk_model"),
    ],
)
def test_every_engine_builds_its_model_with_the_settings_sampling(
    runtime, monkeypatch, engine_name, module, factory
):
    asked: list = []

    def fake(spec, settings, *args, sampling=None, **kwargs):
        asked.append(sampling)
        if factory == "pydantic_ai_model":
            return FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("x")]))
        if factory == "adk_model":
            return ScriptedAdkModel(model="fake-adk", script=[])
        return FakeStructuredChat(responses=[])

    monkeypatch.setattr(importlib.import_module(module), factory, fake)
    rt = runtime
    rt.settings = runtime.settings.model_copy(
        update={"sampling_top_p": 0.8, "sampling_top_k": 20, "sampling_seed": 7}
    )
    build_engine(engine_name, rt)
    assert asked == [SET]


def test_the_adk_web_entry_point_builds_its_model_with_the_settings_sampling(runtime, monkeypatch):
    """`adk web` imports slop_study.agent, which builds its own model beside ADKEngine's."""
    import sys

    from slop_academy import runtime as runtime_module
    from slop_academy.store.embeddings import HashingBM25

    monkeypatch.setattr(runtime_module, "FastEmbedBM25", HashingBM25)
    monkeypatch.setenv("SLOP_SAMPLING_TOP_P", "0.8")
    monkeypatch.setenv("SLOP_SAMPLING_TOP_K", "20")
    monkeypatch.setenv("SLOP_SAMPLING_SEED", "7")
    from slop_academy.config import get_settings

    get_settings.cache_clear()
    asked: list = []

    def fake(spec, settings, *args, sampling=None, **kwargs):
        asked.append(sampling)
        return ScriptedAdkModel(model="fake-adk", script=[])

    monkeypatch.setattr(llm, "adk_model", fake)
    name = "slop_academy.engines.adk.web.slop_study.agent"
    sys.modules.pop(name, None)  # it builds on import, so import it under these settings
    try:
        importlib.import_module(name)
    finally:
        sys.modules.pop(name, None)
        get_settings.cache_clear()
    assert asked == [SET]


# --- experiment records -----------------------------------------------------------------------


def test_records_name_the_sampling_and_older_records_mean_unset():
    keys = ("sampling_top_p", "sampling_top_k", "sampling_seed")
    assert set(keys) <= set(SETTING_KEYS)
    assert all(SETTING_DEFAULTS[k] is None for k in keys)
    values = effective_settings(Settings(sampling_seed=7))
    assert values["sampling_seed"] == 7 and values["sampling_top_p"] is None


def test_eval_diff_shows_a_seed_change_and_not_an_older_record():
    """A record from before these settings existed means they were unset."""
    old = {k: v for k, v in effective_settings(Settings()).items() if not k.startswith("sampl")}
    seeded = effective_settings(Settings(sampling_seed=7))
    assert settings_differences({"settings": old}, {"settings": seeded}) == {
        "sampling_seed": (None, 7)
    }
    now = effective_settings(Settings())
    assert settings_differences({"settings": old}, {"settings": now}) == {}


# --- one native call: token counts and logprobs -----------------------------------------------


def _generated(**extra) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "m",
            "response": " The",
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": 19,
            "eval_count": 1,
            **extra,
        },
    )


WIRE_LOGPROBS = [
    {
        "token": "yes",
        "logprob": -0.0305,
        "bytes": [121, 101, 115],
        "top_logprobs": [
            {"token": "yes", "logprob": -0.0305, "bytes": [121, 101, 115]},
            {"token": "Yes", "logprob": -3.65, "bytes": [89, 101, 115]},
        ],
    }
]


def test_count_tokens_is_a_raw_call_that_stops_after_one_token(ollama):  # noqa: F811
    client, log, routes = ollama
    routes["POST", "/api/generate"] = _generated()
    assert client.count_tokens("slop-qwen3-4b-instruct", "The quick brown fox") == 19
    sent = body(log[0])
    assert sent["raw"] is True and sent["stream"] is False
    assert sent["options"] == {"num_predict": 1}
    assert "system" not in sent and "logprobs" not in sent
    # Without this /api/generate cuts a text longer than the window and counts what is left.
    assert sent["truncate"] is False


OVER_WINDOW = (
    '{"error":{"code":400,"message":"request (23830 tokens) exceeds the available context '
    'size (8192 tokens), try increasing it","type":"exceed_context_size_error"}}'
)


@pytest.mark.parametrize("error", [OVER_WINDOW, "prompt too long"])
def test_count_tokens_of_a_text_over_the_window_is_an_error_not_a_smaller_count(ollama, error):  # noqa: F811
    client, _, routes = ollama
    routes["POST", "/api/generate"] = httpx.Response(400, json={"error": error})
    wanted = "23830 tokens.*context size" if error is OVER_WINDOW else "prompt too long"
    with pytest.raises(ValueError, match=wanted) as caught:
        client.count_tokens("m", "x" * 100_000)
    assert "{" not in str(caught.value)  # the message, not the JSON around it


def test_count_tokens_passes_other_server_errors_on(ollama):  # noqa: F811
    client, _, routes = ollama
    routes["POST", "/api/generate"] = httpx.Response(500, json={"error": "boom"})
    with pytest.raises(httpx.HTTPStatusError):
        client.count_tokens("m", "hi")


def test_generate_sends_truncate_only_when_asked(ollama):  # noqa: F811
    client, log, routes = ollama
    routes["POST", "/api/generate"] = _generated()
    client.generate("m", "hello")
    client.generate("m", "hello", truncate=False)
    client.generate("m", "hello", truncate=True)
    assert ["truncate" in body(r) for r in log] == [False, True, True]
    assert (body(log[1])["truncate"], body(log[2])["truncate"]) == (False, True)


def test_count_tokens_of_nothing_makes_no_call(ollama):  # noqa: F811
    client, log, _ = ollama
    assert client.count_tokens("m", "") == 0 and log == []


def test_count_tokens_without_a_count_is_an_error(ollama):  # noqa: F811
    client, _, routes = ollama
    routes["POST", "/api/generate"] = httpx.Response(200, json={"response": "", "done": True})
    with pytest.raises(ValueError, match="prompt_eval_count"):
        client.count_tokens("m", "hi")


def test_generate_templated_with_options_and_a_system_prompt(ollama):  # noqa: F811
    client, log, routes = ollama
    routes["POST", "/api/generate"] = _generated()
    g = client.generate(
        "m", "hello", system="Be brief.", options={"temperature": 0, "seed": 1}, keep_alive="30s"
    )
    sent = body(log[0])
    assert "raw" not in sent and sent["system"] == "Be brief."
    assert sent["options"] == {"temperature": 0, "seed": 1} and sent["keep_alive"] == "30s"
    assert "think" not in sent
    assert g == Generation(" The", 19, 1, "length")


def test_chat_with_top_logprobs_asks_for_logprobs_and_parses_them(ollama):  # noqa: F811
    client, log, routes = ollama
    routes["POST", "/api/chat"] = httpx.Response(
        200,
        json={
            "message": {"role": "assistant", "content": "yes"},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 22,
            "eval_count": 1,
            "logprobs": WIRE_LOGPROBS,
        },
    )
    messages = [{"role": "user", "content": "Is a tomato a fruit? yes or no"}]
    g = client.chat_once("m", messages, top_logprobs=2, think=False, format="json")
    sent = body(log[0])
    assert sent["logprobs"] is True and sent["top_logprobs"] == 2
    assert sent["think"] is False and sent["format"] == "json" and sent["messages"] == messages
    assert (g.text, g.prompt_tokens, g.output_tokens) == ("yes", 22, 1)
    [first] = g.logprobs
    assert first.token == "yes" and first.bytes == (121, 101, 115)
    assert [t.token for t in first.top] == ["yes", "Yes"]
    assert math.isclose(first.prob, math.exp(-0.0305))
    assert first.top[1].top == ()


def test_logprobs_alone_does_not_ask_for_alternatives(ollama):  # noqa: F811
    client, log, routes = ollama
    routes["POST", "/api/chat"] = httpx.Response(200, json={"message": {"content": "x"}})
    g = client.chat_once("m", [{"role": "user", "content": "hi"}], logprobs=True)
    sent = body(log[0])
    assert sent["logprobs"] is True and "top_logprobs" not in sent
    assert g.logprobs == () and g.prompt_tokens is None


@pytest.mark.parametrize("top", [-1, 21])
def test_top_logprobs_outside_ollamas_range_is_refused_before_any_call(ollama, top):  # noqa: F811
    client, log, _ = ollama
    with pytest.raises(ValueError, match="between 0 and 20"):
        client.chat_once("m", [{"role": "user", "content": "hi"}], top_logprobs=top)
    assert log == []


def test_thinking_is_kept_apart_from_the_text(ollama):  # noqa: F811
    client, _, routes = ollama
    routes["POST", "/api/chat"] = httpx.Response(
        200, json={"message": {"content": "391", "thinking": "17 times 23"}, "done": True}
    )
    g = client.chat_once("m", [{"role": "user", "content": "17*23?"}], think=True)
    assert (g.text, g.thinking) == ("391", "17 times 23")


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat"])
def test_a_model_that_is_not_pulled_is_named(ollama, path):  # noqa: F811
    client, _, routes = ollama
    routes["POST", path] = httpx.Response(404, json={"error": "model 'nope' not found"})
    with pytest.raises(ModelNotPulled, match="nope"):
        if path == "/api/chat":
            client.chat_once("nope", [{"role": "user", "content": "hi"}])
        else:
            client.generate("nope", "hi")


def test_token_logprob_from_a_sparse_record():
    t = TokenLogprob.from_wire({"token": "a", "logprob": -1})
    assert (t.token, t.logprob, t.bytes, t.top) == ("a", -1.0, (), ())


# --- the lab page -----------------------------------------------------------------------------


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


def test_call_forms_in_the_lab_are_defined():
    source = "\n".join(
        base.read(p) for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = set(re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M))
    names = {a or b for a, b in defined}
    missing = [
        f"{a or b}()" for a, b in base.CALL_RE.findall(base.read(LAB)) if (a or b) not in names
    ]
    assert not missing, missing


@pytest.mark.parametrize(
    "path",
    [
        "src/slop_academy/ollama_api.py",
        "src/slop_academy/llm.py",
        "src/slop_academy/config.py",
        "src/slop_academy/engines/common.py",
        "src/slop_academy/evals/stats.py",
    ],
)
def test_the_lab_names_files_that_exist(path):
    assert path in base.read(LAB)
    assert (ROOT / path).is_file()


def test_the_lab_names_the_extension_points_it_gives():
    text = base.read(LAB)
    for name in (
        "SLOP_SAMPLING_TOP_P",
        "SLOP_SAMPLING_TOP_K",
        "SLOP_SAMPLING_SEED",
        "Sampling.from_settings",
        "count_tokens",
        "TokenLogprob",
        "Generation",
        "top_logprobs",
    ):
        assert name in text, name
    assert "tokens-and-sampling.md" in text


def test_both_pages_tell_the_two_endpoints_apart_on_a_prompt_over_the_window(ollama):  # noqa: F811
    """/api/chat refuses such a prompt and /api/generate cuts it unless told `truncate` false,
    which is what `count_tokens()` sends. The pages say so rather than "Ollama refuses it"."""
    client, log, routes = ollama
    routes["POST", "/api/generate"] = _generated()
    client.count_tokens("m", "hi")
    assert body(log[0])["truncate"] is False
    for path in (LAB, PAGE):
        text = " ".join(base.read(path).split())
        assert "`/api/chat`, which every engine uses" in text, path.name
        assert "`truncate` false" in text and "`/api/generate`" in text, path.name
    assert "`ValueError`" in " ".join(base.read(LAB).split())
    assert "off by a third on code" not in " ".join(base.read(PAGE).split())


# --- the field-guide page ---------------------------------------------------------------------

GUIDE_SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)


@pytest.fixture(scope="module")
def page() -> str:
    return PAGE.read_text(encoding="utf-8")


def test_page_sections_in_order(page):
    assert [line for line in page.splitlines() if line.startswith("## ")] == GUIDE_SECTIONS


def test_page_questions_have_answers(page):
    part = page.partition("## Questions you should be able to answer")[2]
    bullets = re.split(r"\n(?=- )", part.strip())
    assert len(bullets) >= 10
    for bullet in bullets:
        flat = " ".join(bullet.split())
        assert re.fullmatch(r"- \*\*[^*]+\?\*\* \S.{40,}", flat), flat[:80]


def test_page_pointers_resolve(page):
    missing = []
    for rel, symbol in CITE_RE.findall(page):
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
        elif symbol and not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, missing


def test_page_settings_and_labs_exist(page):
    fields = {name.upper() for name in Settings.model_fields} | environment_names()
    assert set(re.findall(r"\bSLOP_([A-Z0-9_]+)\b", page)) <= fields
    for number in set(re.findall(r"\b[Ll]abs? (\d{2})\b", page)):
        assert list((ROOT / "docs" / "labs").glob(f"{number}-*.md")), number


@pytest.mark.parametrize(
    "linking", ["reasoning-models.md", "cost-and-routing.md", "structured-output.md"]
)
def test_the_pages_that_touch_sampling_or_token_counts_link_here(linking):
    assert "tokens-and-sampling.md" in (GUIDE / linking).read_text(encoding="utf-8")
