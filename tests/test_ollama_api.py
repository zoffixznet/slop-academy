"""The thin Ollama REST client: each endpoint's happy path, 404 handling, and how transport
failures map to SlopErrors. Requests go to an httpx MockTransport, never the network."""

from __future__ import annotations

import json

import httpx
import pytest

from slop_academy.errors import LLMTimeout, ModelNotPulled, OllamaUnavailable
from slop_academy.ollama_api import OllamaClient


@pytest.fixture
def ollama(monkeypatch):
    """Route `httpx.request` through a MockTransport; returns (client, request log, routes)."""
    log: list[httpx.Request] = []
    routes: dict[tuple[str, str], httpx.Response] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        log.append(request)
        key = (request.method, request.url.path)
        if key not in routes:
            return httpx.Response(500, json={"error": f"unexpected {key}"})
        return routes[key]

    transport = httpx.MockTransport(handler)

    def fake_request(method, url, **kwargs):
        with httpx.Client(transport=transport) as c:
            return c.request(method, url, **kwargs)

    monkeypatch.setattr(httpx, "request", fake_request)
    return OllamaClient("http://ollama.test:11434/", timeout=12.0), log, routes


def body(req: httpx.Request) -> dict:
    return json.loads(req.content)


def test_base_url_trailing_slash_is_dropped(ollama):
    client, log, routes = ollama
    routes["GET", "/api/version"] = httpx.Response(200, json={"version": "0.12.3"})
    assert client.base_url == "http://ollama.test:11434"
    assert client.version() == "0.12.3"
    assert str(log[0].url) == "http://ollama.test:11434/api/version"


def test_version_without_a_version_field(ollama):
    client, _, routes = ollama
    routes["GET", "/api/version"] = httpx.Response(200, json={})
    assert client.version() == "?"


def test_list_models_adds_names_without_latest(ollama):
    client, _, routes = ollama
    routes["GET", "/api/tags"] = httpx.Response(
        200,
        json={
            "models": [
                {"name": "slop-nomic-embed-text:latest"},
                {"model": "qwen3:8b"},
                {},
            ]
        },
    )
    names = client.list_models()
    assert {"slop-nomic-embed-text:latest", "slop-nomic-embed-text", "qwen3:8b"} <= names


def test_tags_returns_each_entry_whole(ollama):
    client, log, routes = ollama
    entry = {
        "name": "slop-qwen3-4b-instruct:latest",
        "size": 2_500_000_000,
        "digest": "a" * 64,
        "modified_at": "2026-01-02T03:04:05Z",
        "details": {"format": "gguf", "family": "qwen3", "quantization_level": "Q4_K_M"},
    }
    routes["GET", "/api/tags"] = httpx.Response(200, json={"models": [entry, {"name": "m"}]})
    assert client.tags() == [entry, {"name": "m"}]
    assert (log[-1].method, log[-1].url.path) == ("GET", "/api/tags")


@pytest.mark.parametrize("payload", [{}, {"models": None}, {"models": []}])
def test_tags_and_list_models_on_a_server_with_no_models(ollama, payload):
    client, _, routes = ollama
    routes["GET", "/api/tags"] = httpx.Response(200, json=payload)
    assert client.tags() == []
    assert client.list_models() == set()


def test_list_models_server_error_raises_http_error(ollama):
    client, _, routes = ollama
    routes["GET", "/api/tags"] = httpx.Response(500, json={"error": "boom"})
    with pytest.raises(httpx.HTTPStatusError):
        client.list_models()


def test_loaded_handles_null_models(ollama):
    client, _, routes = ollama
    routes["GET", "/api/ps"] = httpx.Response(200, json={"models": None})
    assert client.loaded() == []
    routes["GET", "/api/ps"] = httpx.Response(
        200, json={"models": [{"name": "m", "size_vram": 1024}]}
    )
    assert client.loaded() == [{"name": "m", "size_vram": 1024}]


def test_unload_sends_keep_alive_zero_and_reports_missing_models(ollama):
    client, log, routes = ollama
    routes["POST", "/api/generate"] = httpx.Response(200, json={"done": True})
    assert client.unload("m") is True
    assert body(log[-1]) == {"model": "m", "keep_alive": 0}
    routes["POST", "/api/generate"] = httpx.Response(404, json={"error": "not found"})
    assert client.unload("m") is False


def test_capabilities(ollama):
    client, log, routes = ollama
    routes["POST", "/api/show"] = httpx.Response(
        200, json={"capabilities": ["completion", "tools"]}
    )
    assert client.capabilities("m") == ["completion", "tools"]
    assert body(log[-1]) == {"model": "m"}
    routes["POST", "/api/show"] = httpx.Response(200, json={"capabilities": None})
    assert client.capabilities("m") == []
    routes["POST", "/api/show"] = httpx.Response(404, json={"error": "not found"})
    with pytest.raises(ModelNotPulled, match="make models"):
        client.capabilities("m")


def test_embed_passes_keep_alive_only_when_set(ollama):
    client, log, routes = ollama
    routes["POST", "/api/embed"] = httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})
    assert client.embed("e", ["hi"]) == [[0.1, 0.2]]
    assert body(log[-1]) == {"model": "e", "input": ["hi"]}
    client.embed("e", ["hi"], keep_alive="30s")
    assert body(log[-1])["keep_alive"] == "30s"


def test_embed_missing_model(ollama):
    client, _, routes = ollama
    routes["POST", "/api/embed"] = httpx.Response(404, json={"error": "model not found"})
    with pytest.raises(ModelNotPulled, match="embedding model 'e'"):
        client.embed("e", ["hi"])


def test_require_model(ollama):
    client, _, routes = ollama
    routes["GET", "/api/tags"] = httpx.Response(200, json={"models": [{"name": "a:latest"}]})
    client.require_model("a")
    with pytest.raises(ModelNotPulled) as exc:
        client.require_model("b")
    assert exc.value.exit_code == 3


def test_timeouts_map_to_llm_timeout(monkeypatch):
    def slow(*a, **k):
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx, "request", slow)
    with pytest.raises(LLMTimeout, match="within 7s"):
        OllamaClient("http://ollama.test", timeout=7).embed("e", ["x"])


def test_per_call_timeout_overrides_the_default(monkeypatch):
    seen = {}

    def record(method, url, timeout=None, **k):
        seen[url] = timeout
        return httpx.Response(200, json={"version": "1"}, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", record)
    OllamaClient("http://ollama.test", timeout=99).version()
    assert seen == {"http://ollama.test/api/version": 5.0}


def test_other_transport_errors_map_to_unavailable(monkeypatch):
    def broken(*a, **k):
        raise httpx.RemoteProtocolError("server hung up")

    monkeypatch.setattr(httpx, "request", broken)
    with pytest.raises(OllamaUnavailable) as exc:
        OllamaClient("http://ollama.test").loaded()
    assert "SLOP_OLLAMA_BASE_URL" in str(exc.value)
    assert exc.value.exit_code == 3
