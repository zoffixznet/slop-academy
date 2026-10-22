"""The VRAM checker end to end without Ollama: `collect` over canned API payloads, preflight's
skip paths, the KV cache type setting, and the `slop vram` table and JSON output."""

from __future__ import annotations

import json

import httpx
import pytest
from typer.testing import CliRunner

import slop_academy.vram as vram
from slop_academy.cli import app
from slop_academy.config import Settings
from slop_academy.errors import OllamaUnavailable
from test_vram import CHAT, EMBED, SHOWS, SIZES

MB = vram.MB


class CannedOllama:
    """Answers /api/tags, /api/show and /api/ps from the fixture payloads."""

    def __init__(self, loaded=(), shows=SHOWS):
        self.shows = shows
        self._loaded = list(loaded)
        self.shown: list[str] = []

    def _request(self, method, path, json=None, timeout=None):
        if path == "/api/tags":
            models = [{"name": n, "size": s} for n, s in SIZES.items()]
            return httpx.Response(200, json={"models": models})
        if path == "/api/show":
            self.shown.append(json["model"])
            key = vram._norm(json["model"])
            if key in self.shows:
                return httpx.Response(200, json=self.shows[key])
            return httpx.Response(404, json={"error": "not found"})
        raise AssertionError(path)

    def loaded(self):
        return self._loaded


def settings(**kw):
    return Settings(
        chat_model="ollama:slop-qwen3-4b-instruct", embed_model="slop-nomic-embed-text", **kw
    )


def test_collect_estimates_every_configured_model(monkeypatch):
    monkeypatch.delenv("OLLAMA_KV_CACHE_TYPE", raising=False)
    client = CannedOllama(loaded=[{"name": EMBED, "size": 300 * MB, "size_vram": 300 * MB}])
    report = vram.collect(settings(vram_budget_mb=5000), client)
    assert client.shown == ["slop-nomic-embed-text", "slop-qwen3-4b-instruct"]
    roles = {m.role: m for m in report.models}
    assert roles["chat"].error is None and roles["chat"].kv_mb > 0
    assert roles["embedding"].loaded_mb == pytest.approx(300)
    assert report.problems() == []


def test_collect_marks_a_model_ollama_does_not_have(monkeypatch):
    client = CannedOllama(shows={EMBED: SHOWS[EMBED]})
    report = vram.collect(settings(), client)
    chat = next(m for m in report.models if m.role == "chat")
    assert chat.error == "not found in Ollama"
    assert any("not found in Ollama" in p for p in report.problems())


@pytest.mark.parametrize(
    ("value", "expected"), [("q8_0", 1.0), ("Q4_0", 0.5), ("f16", 2.0), ("nonsense", 2.0)]
)
def test_kv_cache_type_comes_from_the_ollama_setting(monkeypatch, value, expected):
    monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", value)
    assert vram.kv_bytes_per_element() == expected


def test_quantised_kv_cache_halves_the_estimate(monkeypatch):
    monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", "f16")
    full = vram.collect(settings(), CannedOllama())
    monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")
    half = vram.collect(settings(), CannedOllama())
    kv = {m.role: m.kv_mb for m in full.models}
    assert {m.role: m.kv_mb for m in half.models}["chat"] == pytest.approx(kv["chat"] / 2)


def test_preflight_is_quiet_when_ollama_is_down(monkeypatch):
    def down(s, client=None):
        raise OllamaUnavailable("cannot reach Ollama")

    monkeypatch.setattr(vram, "collect", down)
    warned = []
    assert vram.preflight(settings(vram_strict=True), warn=warned.append) is None
    assert warned == []


def test_preflight_skips_a_fully_cloud_setup(monkeypatch):
    monkeypatch.setattr(vram, "collect", lambda *a, **k: pytest.fail("should not ask Ollama"))
    s = Settings(chat_model="anthropic:claude-x", embed_model="")
    assert vram.preflight(s) is None


def test_preflight_without_a_warn_callback_still_returns_the_report(monkeypatch):
    monkeypatch.setattr(
        vram, "collect", lambda s, client=None: vram.build_report(s, SHOWS, SIZES, [])
    )
    report = vram.preflight(settings(vram_budget_mb=100))
    assert report is not None and report.problems()


# --- slop vram -------------------------------------------------------------------------


@pytest.fixture
def canned(monkeypatch):
    from rich.console import Console

    from slop_academy import cli

    # Wide consoles so table cells and warnings are not wrapped mid-word.
    monkeypatch.setattr(cli, "console", Console(width=250))
    monkeypatch.setattr(cli, "err", Console(stderr=True, width=250))
    state = {"loaded": [], "settings": {}}

    def collect(s, client=None):
        s = s.model_copy(update=state["settings"])
        return vram.build_report(s, SHOWS, SIZES, state["loaded"])

    monkeypatch.setenv("SLOP_CHAT_MODEL", "ollama:slop-qwen3-4b-instruct")
    monkeypatch.setenv("SLOP_EMBED_MODEL", "slop-nomic-embed-text")
    monkeypatch.setattr(vram, "collect", collect)
    return state


def test_vram_command_within_budget(canned):
    canned["settings"] = {"vram_budget_mb": 6000}
    res = CliRunner().invoke(app, ["vram"])
    assert res.exit_code == 0, res.output
    assert "slop-qwen3-4b-instruct" in res.output and "budget 6000 MB" in res.output
    assert "warning" not in res.output


def test_vram_command_flags_offload_other_models_and_missing(canned):
    canned["settings"] = {"vram_budget_mb": 3000, "guard_classifier": True}
    canned["loaded"] = [
        {"name": CHAT, "size": 4000 * MB, "size_vram": 3000 * MB},
        {"name": "someone-else:7b", "size": 900 * MB, "size_vram": 900 * MB},
    ]
    res = CliRunner().invoke(app, ["vram"])
    assert res.exit_code == 9
    assert "MB in RAM" in res.output  # the offloaded part of the chat model
    assert "someone-else:7b" in res.output and "other" in res.output
    assert "not found in Ollama" in res.output
    assert res.output.count("warning:") >= 3


def test_vram_command_json(canned):
    canned["settings"] = {"vram_budget_mb": 100}
    res = CliRunner().invoke(app, ["vram", "--json"])
    data = json.loads(res.stdout)
    assert res.exit_code == 9
    assert data["budget_mb"] == 100 and data["estimate_mb"] > 100
    assert {m["role"] for m in data["models"]} == {"chat", "embedding"}
    assert all(isinstance(m["estimate_mb"], int) for m in data["models"])
    assert data["problems"]


def test_cli_preflight_prints_a_warning(canned, capsys):
    from slop_academy import cli

    canned["settings"] = {"vram_budget_mb": 100}
    cli.vram_preflight()
    assert "over the 100 MB budget" in capsys.readouterr().err
