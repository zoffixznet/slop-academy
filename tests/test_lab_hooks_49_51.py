"""The hooks labs 49 to 51 build on: a registry of file extractors in the corpus loader and a
generated sample set of PDFs and HTML pages with its question set, `openai:` models on a local
OpenAI-compatible server, and a transport that the LangChain and PydanticAI model clients
send their HTTP through. None of them changes an answer until a lab uses it."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path

import httpx
import pytest

from slop_academy import llm
from slop_academy.config import Settings
from slop_academy.corpus import load as corpus_load
from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.load import EXTRACTORS, load_source
from slop_academy.corpus.manifest import load_manifest
from slop_academy.engines.base import build_engine
from slop_academy.errors import OllamaUnavailable, ProviderUnavailable
from slop_academy.evals.datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "evals" / "documents"
FILES = DOCUMENTS / "files"


def _generator():
    spec = importlib.util.spec_from_file_location(
        "make_sample_documents", ROOT / "scripts" / "make_sample_documents.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while being defined
    spec.loader.exec_module(module)
    return module


def _documents_source():
    manifest = load_manifest(DOCUMENTS / "sources.yaml")
    return manifest, manifest.get("documents")


# --- lab 49: documents beyond markdown -------------------------------------------------------


def test_the_sample_documents_are_what_the_script_writes(tmp_path):
    written = _generator().build(tmp_path)
    names = sorted(p.relative_to(tmp_path).as_posix() for p in written)
    committed = sorted(p.relative_to(FILES).as_posix() for p in FILES.rglob("*") if p.is_file())
    assert names == committed
    for name in names:
        if name == "scanned-incident-memo.pdf":
            continue  # drawn by Pillow; its bytes follow the Pillow and FreeType versions
        assert (tmp_path / name).read_bytes() == (FILES / name).read_bytes(), name


def test_the_scanned_page_has_an_image_and_no_text_layer():
    pdf = (FILES / "scanned-incident-memo.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-1.4") and b"/Subtype /Image" in pdf
    assert b"BT /F" not in pdf  # no text drawn: OCR is the only way in
    report = (FILES / "fleet-report-2026q2.pdf").read_bytes()
    assert report.count(b"/Type /Page ") == 2 and b"(4,610) Tj" in report


def test_without_extractors_html_is_read_as_text_and_pdfs_are_skipped(caplog):
    manifest, source = _documents_source()
    with caplog.at_level(logging.INFO, logger=corpus_load.log.name):
        docs = load_source(manifest, source, Path("unused"))
    assert sorted(d.path for d in docs) == [
        "mirror/release-notes.html",
        "onboarding-faq.html",
        "price-list.html",
        "release-notes.html",
    ]
    price = next(d for d in docs if d.path == "price-list.html")
    assert '<td colspan="3">Not offered</td>' in price.text  # raw markup, nothing parsed
    skipped = [
        r.slop["path"]
        for r in caplog.records
        if getattr(r, "slop", {}).get("event") == "corpus.skip"
    ]
    assert sorted(skipped) == [
        "fleet-report-2026q2.pdf",
        "price-list-export.pdf",
        "quantization-notes.pdf",
        "scanned-incident-memo.pdf",
    ]


def test_a_registered_extractor_turns_a_file_into_markdown(monkeypatch):
    seen = []

    def extract(path: Path) -> str:
        seen.append(path.name)
        if path.name == "scanned-incident-memo.pdf":
            return ""  # nothing extracted: the file is left out
        return f"# {path.stem}\n\n## Section\n\n" + "Words the extractor found. " * 10

    monkeypatch.setitem(EXTRACTORS, ".pdf", extract)
    manifest, source = _documents_source()
    docs = {d.path: d for d in load_source(manifest, source, Path("unused"))}
    assert sorted(seen) == [
        "fleet-report-2026q2.pdf",
        "price-list-export.pdf",
        "quantization-notes.pdf",
        "scanned-incident-memo.pdf",
    ]
    assert "scanned-incident-memo.pdf" not in docs
    report = docs["fleet-report-2026q2.pdf"]
    assert report.title == "fleet-report-2026q2" and report.source == "documents"
    chunks = chunk_document(report)
    assert [c.heading for c in chunks] == ["fleet-report-2026q2 > Section"]  # split by heading
    assert "price-list.html" in docs  # suffixes without an extractor are read as before


def test_an_extractor_that_raises_skips_that_file_and_the_ingest_goes_on(monkeypatch, caplog):
    def extract(path: Path) -> str:
        if path.name == "fleet-report-2026q2.pdf":
            raise RecursionError("maximum recursion depth exceeded")
        if path.name == "price-list-export.pdf":
            raise ValueError("bad table")
        return f"# {path.stem}\n\n" + "Words the extractor found. " * 10

    monkeypatch.setitem(EXTRACTORS, ".pdf", extract)
    manifest, source = _documents_source()
    with caplog.at_level(logging.INFO, logger=corpus_load.log.name):
        docs = {d.path: d for d in load_source(manifest, source, Path("unused"))}
    assert "fleet-report-2026q2.pdf" not in docs and "price-list-export.pdf" not in docs
    assert "quantization-notes.pdf" in docs and "price-list.html" in docs
    skips = {
        r.slop["path"]: r.slop["reason"]
        for r in caplog.records
        if getattr(r, "slop", {}).get("event") == "corpus.skip"
    }
    assert skips["fleet-report-2026q2.pdf"].startswith("extractor failed: RecursionError")
    assert skips["price-list-export.pdf"] == "extractor failed: ValueError: bad table"


def test_the_extractor_registry_ships_empty():
    assert EXTRACTORS == {}
    assert ".pdf" in corpus_load.BINARY_SUFFIXES and ".html" not in corpus_load.BINARY_SUFFIXES


def test_the_documents_question_set_cites_the_canonical_copies():
    ds = load_dataset("documents")
    assert ds.retrieval is not None and ds.retrieval.sources == ["documents"]
    kinds = {c.id[:3] for c in ds.cases}
    assert kinds == {"dt-", "dc-", "ds-", "dd-", "dh-", "dn-"}
    for case in ds.cases:
        if case.should_refuse:
            assert not case.expected_sources and not case.key_points, case.id
            continue
        assert case.key_points and case.expected_sources, case.id
        for s in case.expected_sources:
            assert s.source == "documents" and s.heading is None, case.id
            assert (FILES / s.path).is_file(), f"{case.id}: {s.path}"
            assert s.path not in ("price-list-export.pdf", "mirror/release-notes.html"), case.id


# --- lab 50: an OpenAI-compatible server ------------------------------------------------------

LOCAL = "http://127.0.0.1:8000/v1"


def _local(**extra) -> Settings:
    return Settings(chat_model="openai:qwen3-4b-instruct", openai_base_url=LOCAL, **extra)


def test_openai_models_go_to_the_configured_server_without_a_key(monkeypatch):
    from pydantic_ai.models.openai import OpenAIChatModel

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = _local()
    model = llm.pydantic_ai_model(s.chat, s)
    assert isinstance(model, OpenAIChatModel)  # Chat Completions, not the Responses API
    assert model.model_name == "qwen3-4b-instruct"
    assert str(model.client.base_url) == LOCAL + "/"
    assert model.client.api_key == "unused" and model.client.max_retries == 0
    keyed = _local(openai_base_url_api_key="sk-local")
    assert llm.pydantic_ai_model(keyed.chat, keyed).client.api_key == "sk-local"


def test_the_cloud_key_never_goes_to_a_local_server(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-cloud-FAKE-0000")
    s = _local()
    assert llm.pydantic_ai_model(s.chat, s).client.api_key == "unused"
    assert llm.adk_model(s.chat, s)._additional_args["api_key"] == "unused"
    try:
        import langchain_openai  # noqa: F401
    except ImportError:
        pass
    else:  # pragma: no cover - only where the lab installed it
        key = llm.langchain_chat_model(s.chat, s).openai_api_key.get_secret_value()
        assert key == "unused"


def test_adk_and_langchain_point_at_the_same_server(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = _local()
    adk = llm.adk_model(s.chat, s)
    assert adk.model == "openai/qwen3-4b-instruct"
    assert adk._additional_args["api_base"] == LOCAL
    assert adk._additional_args["api_key"] == "unused"
    try:
        import langchain_openai  # noqa: F401
    except ImportError:
        with pytest.raises(ProviderUnavailable, match="langchain-openai"):
            llm.langchain_chat_model(s.chat, s)
    else:  # pragma: no cover - only where the lab installed it
        assert llm.langchain_chat_model(s.chat, s).openai_api_base == LOCAL


def test_without_a_base_url_openai_still_needs_a_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = Settings(chat_model="openai:gpt-5-mini")
    with pytest.raises(ProviderUnavailable, match="OPENAI_API_KEY"):
        llm.pydantic_ai_model(s.chat, s)
    with pytest.raises(ProviderUnavailable, match="OPENAI_API_KEY"):
        llm.adk_model(s.chat, s)


def test_an_unreachable_local_server_is_named():
    err = llm.classify_error(httpx.ConnectError("All connection attempts failed"), _local())
    assert isinstance(err, ProviderUnavailable)
    assert LOCAL in str(err) and "SLOP_OPENAI_BASE_URL" in err.hint


def test_the_failing_model_decides_which_server_is_blamed():
    refused = httpx.ConnectError("All connection attempts failed")
    # Chat on Ollama, grader on the local server: the grader's refused call names the server.
    mixed = Settings(grader_model="openai:qwen3-4b-instruct", openai_base_url=LOCAL)
    err = llm.classify_error(refused, mixed, mixed.grader)
    assert isinstance(err, ProviderUnavailable) and LOCAL in str(err)
    assert isinstance(llm.classify_error(refused, mixed), OllamaUnavailable)
    with (
        pytest.raises(ProviderUnavailable, match="OpenAI-compatible"),
        llm.translate_errors(mixed, mixed.grader),
    ):
        raise refused


def test_an_ollama_outage_under_a_local_chat_model_still_names_ollama():
    # The embedder's own error already says what failed; it must not be re-blamed on the
    # OpenAI-compatible server the chat model uses.
    s = _local()
    with pytest.raises(OllamaUnavailable, match="cannot reach Ollama"), llm.translate_errors(s):
        try:
            raise httpx.ConnectError("All connection attempts failed")
        except httpx.ConnectError as exc:
            raise OllamaUnavailable("cannot reach Ollama at http://localhost:11434") from exc


def test_the_screener_blames_the_grader_server_when_grading_fails(runtime, monkeypatch):
    from slop_academy.screener import graph as g
    from slop_academy.screener.session import run_scripted
    from test_screener import DocGroundedChat

    class Refused:
        def with_structured_output(self, *a, **k):
            return self

        def invoke(self, *a, **k):
            raise httpx.ConnectError("All connection attempts failed")

    monkeypatch.setattr(g, "langchain_chat_model", lambda spec, s: Refused())
    runtime.settings = runtime.settings.model_copy(
        update={"grader_model": "openai:qwen3-4b-instruct", "openai_base_url": LOCAL}
    )
    with pytest.raises(ProviderUnavailable, match="OpenAI-compatible"):
        run_scripted(
            runtime,
            answers=["Hybrid search fuses dense and sparse rankings."],
            questions=1,
            model=DocGroundedChat(),
        )
    ollama = llm.classify_error(httpx.ConnectError("connection refused"), Settings())
    assert "Ollama" in str(ollama)


# --- lab 51: a transport for model HTTP -------------------------------------------------------


class Recorder:
    """A transport that answers every request from `respond` and keeps what it was sent."""

    def __init__(self, respond):
        self.requests: list[httpx.Request] = []
        self._mock = httpx.MockTransport(self._handle)
        self._respond = respond

    def _handle(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        return self._respond(request)

    def handle_request(self, request):
        return self._mock.handle_request(request)

    async def handle_async_request(self, request):
        return await self._mock.handle_async_request(request)


def _ollama_reply(content: str) -> httpx.Response:
    line = {
        "model": "slop-qwen3-4b-instruct",
        "created_at": "2026-01-01T00:00:00Z",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 120,
        "eval_count": 30,
    }
    return httpx.Response(200, text=json.dumps(line) + "\n")


def _chat_completion(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "cmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "qwen3-4b-instruct",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
        },
    )


def test_without_a_transport_the_clients_are_the_frameworks_own():
    s = Settings()
    chat = llm.langchain_chat_model(s.chat, s)
    assert chat.sync_client_kwargs == {} and chat.async_client_kwargs == {}
    assert llm._transport is None


def test_a_chain_answer_runs_through_an_installed_transport(runtime):
    from fakes import answer_json

    chunk = runtime.retriever.search("How does interrupt and Command resume work?")[0].chunk
    recorder = Recorder(lambda request: _ollama_reply(json.dumps(answer_json(chunk))))
    with llm.model_transport(recorder):
        engine = build_engine("chain", runtime)  # the real ChatOllama, no fake model
    assert llm._transport is None  # restored on leaving the block
    result = engine.answer("How does interrupt and Command resume work?")
    assert result.status == "answered", result.error
    assert result.answer.citations[0].chunk_id == chunk.id
    assert [r.url.path for r in recorder.requests] == ["/api/chat"]
    body = json.loads(recorder.requests[0].content)
    assert body["model"] == "slop-qwen3-4b-instruct"
    assert any(chunk.id in m["content"] for m in body["messages"])  # the prompt it was sent


def test_a_langchain_model_on_a_local_server_gets_the_transport(monkeypatch):
    import langchain.chat_models

    built: list[dict] = []
    monkeypatch.setattr(
        langchain.chat_models, "init_chat_model", lambda name, **kw: built.append(kw) or kw
    )
    s = _local()
    recorder = Recorder(lambda request: _chat_completion("replayed"))
    with llm.model_transport(recorder):
        llm.langchain_chat_model(s.chat, s)
    llm.langchain_chat_model(s.chat, s)  # outside the block: the framework's own clients
    inside, outside = built
    assert inside["base_url"] == LOCAL
    assert inside["http_client"].send(httpx.Request("GET", LOCAL)).status_code == 200
    assert inside["http_async_client"]._transport is recorder
    assert len(recorder.requests) == 1
    assert "http_client" not in outside and "http_async_client" not in outside


@pytest.mark.parametrize("settings_for", ["ollama", "local"])
def test_pydantic_ai_models_send_through_the_transport(monkeypatch, settings_for):
    import pydantic_ai.models
    from pydantic_ai import Agent

    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", True)
    s = Settings() if settings_for == "ollama" else _local()
    recorder = Recorder(lambda request: _chat_completion("replayed"))
    with llm.model_transport(recorder):
        model = llm.pydantic_ai_model(s.chat, s)
    result = Agent(model).run_sync("say something")
    assert result.output == "replayed"
    (request,) = recorder.requests
    assert request.url.path.endswith("/v1/chat/completions")
    assert json.loads(request.content)["messages"][-1]["content"] == "say something"
