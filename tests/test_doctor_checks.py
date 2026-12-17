"""`slop doctor`: every check's pass and fail path, with a fake Ollama client and an on-disk
Qdrant store under the test's temporary data dir."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import pytest
from typer.testing import CliRunner

from slop_academy import doctor
from slop_academy.cli import app
from slop_academy.config import Settings
from slop_academy.errors import OllamaUnavailable, StoreLocked
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.qdrant import VectorStore, open_client


class FakeOllama:
    """Stands in for OllamaClient; class attributes configure every instance."""

    pulled: ClassVar[set[str]] = set()
    caps: ClassVar[dict[str, list[str]]] = {}
    in_memory: ClassVar[list[dict]] = []
    down = False

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self.base_url = base_url

    def version(self) -> str:
        if self.down:
            raise OllamaUnavailable("cannot reach Ollama at x", hint="start it")
        return "0.12.0"

    def list_models(self) -> set[str]:
        return set(self.pulled)

    def capabilities(self, model: str) -> list[str]:
        return self.caps.get(model, ["completion", "tools"])

    def loaded(self) -> list[dict]:
        return list(self.in_memory)


@pytest.fixture
def fake_ollama(monkeypatch):
    monkeypatch.setattr(doctor, "OllamaClient", FakeOllama)
    FakeOllama.pulled = {"slop-nomic-embed-text", "slop-qwen3-4b-instruct", "slop-llama-guard3"}
    FakeOllama.caps = {}
    FakeOllama.in_memory = []
    FakeOllama.down = False
    for key in ("GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    return FakeOllama


def by_name(checks):
    return {c.name: c for c in checks}


def test_everything_present(fake_ollama, tmp_path):
    checks = by_name(doctor.run_checks(Settings(data_dir=tmp_path / "d"), check_store=False))
    assert checks["data dir writable"].ok
    assert checks["ollama reachable"].ok and "v0.12.0" in checks["ollama reachable"].detail
    assert checks["embedding model"].ok
    assert checks["chat model"].ok and checks["chat model"].detail.endswith("(tools)")
    assert checks["guard classifier model"].ok
    assert "vector store" not in checks
    assert checks["GOOGLE_API_KEY"].ok is False and checks["GOOGLE_API_KEY"].required is False


def test_missing_models_name_the_make_target(fake_ollama, tmp_path):
    fake_ollama.pulled = set()
    checks = by_name(doctor.run_checks(Settings(data_dir=tmp_path), check_store=False))
    assert not checks["embedding model"].ok
    assert "run `make models`" in checks["embedding model"].detail
    # The guard classifier is optional unless it is switched on.
    assert checks["guard classifier model"].required is False
    on = Settings(data_dir=tmp_path, guard_classifier=True)
    assert by_name(doctor.run_checks(on, check_store=False))["guard classifier model"].required


def test_chat_model_without_tools(fake_ollama, tmp_path):
    fake_ollama.caps = {"slop-qwen3-4b-instruct": ["completion"]}
    chat = by_name(doctor.run_checks(Settings(data_dir=tmp_path), check_store=False))["chat model"]
    assert not chat.ok and "lacks the tools capability" in chat.detail


def test_separate_judge_model_is_checked(fake_ollama, tmp_path):
    s = Settings(data_dir=tmp_path, judge_model="ollama:other-judge")
    judge = by_name(doctor.run_checks(s, check_store=False))["judge model"]
    assert not judge.ok and "other-judge" in judge.detail
    # A cloud chat model is not looked for in Ollama.
    cloud = Settings(data_dir=tmp_path, chat_model="anthropic:claude-x")
    names = by_name(doctor.run_checks(cloud, check_store=False))
    assert "chat model" not in names and "judge model" not in names


def test_cpu_device_checks_placement_and_suggests_cpu_target(fake_ollama, tmp_path):
    s = Settings(data_dir=tmp_path, ollama_device="cpu")
    fake_ollama.pulled = set()
    checks = by_name(doctor.run_checks(s, check_store=False))
    assert "make models-cpu" in checks["embedding model"].detail
    assert checks["cpu-only placement"].ok and checks["cpu-only placement"].detail == (
        "no model in VRAM"
    )
    fake_ollama.in_memory = [{"name": "big", "size_vram": 10}, {"name": "cpu", "size_vram": 0}]
    placement = by_name(doctor.run_checks(s, check_store=False))["cpu-only placement"]
    assert not placement.ok and placement.detail == "loaded on GPU: big"
    assert placement.required is False


def test_ollama_down_is_one_failed_check(fake_ollama, tmp_path):
    fake_ollama.down = True
    checks = doctor.run_checks(Settings(data_dir=tmp_path), check_store=False)
    failed = [c for c in checks if not c.ok and c.required]
    assert [c.name for c in failed] == ["ollama reachable"]
    assert "start it" in failed[0].detail


def test_unwritable_data_dir(fake_ollama, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    check = by_name(doctor.run_checks(Settings(data_dir=blocker / "d"), check_store=False))
    assert not check["data dir writable"].ok
    assert doctor.shown_path(blocker / "d") in check["data dir writable"].detail


def test_store_not_built(tmp_path):
    check = doctor._store_check(Settings(data_dir=tmp_path))
    assert not check.ok and "`./slop corpus fetch`" in check.detail


def test_store_collection_missing_then_built(tmp_path, fixture_docs):
    s = Settings(data_dir=tmp_path)
    open_client(s, create=True).close()
    check = doctor._store_check(s)
    assert not check.ok and f"collection {s.collection_name()} missing" in check.detail

    client = open_client(s)
    try:
        store = VectorStore(client, s.collection_name())
        ingest_documents(fixture_docs[:2], store, HashEmbedder(), HashingBM25())
    finally:
        client.close()
    check = doctor._store_check(s)
    assert check.ok and check.detail.endswith("chunks") and ": 0 chunks" not in check.detail


def test_store_locked_is_a_failed_check(tmp_path, monkeypatch):
    s = Settings(data_dir=tmp_path)
    s.qdrant_dir.mkdir(parents=True)

    def locked(settings):
        raise StoreLocked("the vector store is in use by another slop process")

    monkeypatch.setattr("slop_academy.store.qdrant.open_client", locked)
    check = doctor._store_check(s)
    assert not check.ok and "in use" in check.detail


def test_env_summary_lists_only_slop_settings(monkeypatch):
    monkeypatch.setenv("SLOP_TOP_K", "3")
    monkeypatch.setenv("UNRELATED", "x")
    env = doctor.env_summary()
    assert env["SLOP_TOP_K"] == "3" and "UNRELATED" not in env


def test_doctor_command_table_and_json(fake_ollama):
    runner = CliRunner()
    res = runner.invoke(app, ["doctor"])
    # The store is not built in a fresh data dir, so doctor fails with exit code 1.
    assert res.exit_code == 1
    assert "FAIL" in res.output and "vector store" in res.output
    res = runner.invoke(app, ["doctor", "--json"])
    data = json.loads(res.stdout)
    assert res.exit_code == 1 and data["ok"] is False
    assert {c["name"] for c in data["checks"]} >= {"ollama reachable", "vector store"}


def test_doctor_command_passes_when_only_optional_checks_fail(fake_ollama, monkeypatch):
    monkeypatch.setattr(
        doctor, "_store_check", lambda s: doctor.Check("vector store", True, "docs: 9 chunks")
    )
    res = CliRunner().invoke(app, ["doctor"])
    assert res.exit_code == 0, res.output
    assert "--" in res.output  # optional cloud keys shown as not set, not as failures


# --- a guard classifier served over http ------------------------------------------------------


def _http_guard(tmp_path, url=""):
    return Settings(data_dir=tmp_path, guard_classifier=True, guard_provider="http", guard_url=url)


def test_the_http_guard_without_a_url_fails_doctor(fake_ollama, tmp_path):
    check = by_name(doctor.run_checks(_http_guard(tmp_path), check_store=False))["guard classifier"]
    assert not check.ok and check.required and "SLOP_GUARD_URL" in check.detail


def test_the_http_guard_is_probed_once(fake_ollama, tmp_path, monkeypatch):
    import httpx

    url = "http://127.0.0.1:8431/classify"
    sent = []

    def answer(label=None, status=200, down=False):
        def post(target, json, timeout):
            sent.append((target, json))
            if down:
                raise httpx.ConnectError("All connection attempts failed")
            request = httpx.Request("POST", target)
            return httpx.Response(status, json={"label": label}, request=request)

        monkeypatch.setattr(httpx, "post", post)

    def check():
        return by_name(doctor.run_checks(_http_guard(tmp_path, url), check_store=False))[
            "guard classifier"
        ]

    answer("safe")
    ok = check()
    assert ok.ok and url in ok.detail and sent == [(url, {"text": "hello"})]
    answer(down=True)
    down = check()
    assert not down.ok and down.required and "start the classifier server" in down.detail
    answer("safe", status=503)
    assert "503" in check().detail and not check().ok
    answer("maybe")
    assert not check().ok


def test_urls_are_shown_without_their_credentials(fake_ollama, tmp_path, monkeypatch):
    import httpx

    def post(target, json, timeout):
        return httpx.Response(200, json={"label": "safe"}, request=httpx.Request("POST", target))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("SLOP_OLLAMA_BASE_URL", "http://ollama-user:s3cret-pw@gpu-box:11434")
    monkeypatch.setenv("SLOP_GUARD_CLASSIFIER", "true")
    monkeypatch.setenv("SLOP_GUARD_PROVIDER", "http")
    monkeypatch.setenv("SLOP_GUARD_URL", "https://guard:t0ken-value@guard.example.com/classify")
    res = CliRunner().invoke(app, ["doctor", "--json"])
    assert "s3cret-pw" not in res.output and "t0ken-value" not in res.output
    assert "ollama-user" not in res.output
    details = {c["name"]: c["detail"] for c in json.loads(res.stdout)["checks"]}
    assert details["ollama reachable"].startswith("http://***@gpu-box:11434 ")
    assert details["guard classifier"] == "https://***@guard.example.com/classify (http)"
    res = CliRunner().invoke(app, ["doctor"])
    assert "s3cret-pw" not in res.output and "t0ken-value" not in res.output
    # an error message that quotes the URL loses the credentials too
    fake_ollama.down = True
    monkeypatch.setattr(
        FakeOllama,
        "version",
        lambda self: (_ for _ in ()).throw(
            OllamaUnavailable(f"cannot reach Ollama at {self.base_url}", hint="start it")
        ),
    )
    detail = by_name(doctor.run_checks(Settings(), check_store=False))["ollama reachable"].detail
    assert "s3cret-pw" not in detail and "http://***@gpu-box:11434" in detail
    assert doctor.without_credentials("see http://host:1/x and ftp://u@h/") == (
        "see http://host:1/x and ftp://***@h/"
    )


def test_an_ollama_guard_or_one_switched_off_gets_no_http_check(fake_ollama, tmp_path):
    off = Settings(data_dir=tmp_path, guard_provider="http")
    assert "guard classifier" not in by_name(doctor.run_checks(off, check_store=False))
    on = Settings(data_dir=tmp_path, guard_classifier=True)
    assert "guard classifier" not in by_name(doctor.run_checks(on, check_store=False))


def test_a_data_dir_under_the_working_directory_is_shown_relative(
    fake_ollama, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    checks = by_name(doctor.run_checks(Settings(data_dir=tmp_path / "data"), check_store=False))
    assert checks["data dir writable"].detail == "./data"
    elsewhere = tmp_path.parent / f"{tmp_path.name}-elsewhere"
    assert doctor.shown_path(elsewhere) == str(elsewhere)
    assert doctor.shown_path(tmp_path) == "."


def test_the_doctor_warns_about_tool_entries_that_name_no_server(fake_ollama, tmp_path):
    def tool_checks(**kw):
        checks = by_name(doctor.run_checks(Settings(data_dir=tmp_path, **kw), check_store=False))
        return {k: v for k, v in checks.items() if k.startswith("tool ")}

    assert tool_checks() == {}  # nothing set, nothing to say
    bound = tool_checks(tool_allowlist="docs:search_docs", tool_trusted_output="docs:define")
    assert set(bound) == {"tool allow-list", "tool trusted output"}
    assert all(c.ok and not c.required for c in bound.values())
    bare = tool_checks(tool_allowlist="docs:search_docs, define, add")
    assert set(bare) == {"tool allow-list"}
    check = bare["tool allow-list"]
    assert not check.ok and not check.required  # a warning, never a failed doctor
    assert "SLOP_TOOL_ALLOWLIST: add, define matched by name on any server" in check.detail
    assert "<server>:add" in check.detail and "search_docs" not in check.detail
    trusted = tool_checks(tool_trusted_output="define")["tool trusted output"]
    assert not trusted.ok and "SLOP_TOOL_TRUSTED_OUTPUT: define" in trusted.detail


def test_the_doctor_reference_names_the_tool_lists_it_warns_about(tmp_path):
    page = (Path(__file__).resolve().parents[1] / "docs" / "cli.md").read_text(encoding="utf-8")
    section = page.split("### slop doctor\n", 1)[1].split("<!-- cli-reference:", 1)[0]
    reads = section.split("**Reads:**", 1)[1].split("\n- **", 1)[0]
    rows = doctor._tool_binding_checks(
        Settings(data_dir=tmp_path, tool_allowlist="define", tool_trusted_output="define")
    )
    keys = {c.detail.split(":", 1)[0] for c in rows}
    assert keys == {"SLOP_TOOL_ALLOWLIST", "SLOP_TOOL_TRUSTED_OUTPUT"}
    assert all(f"`{key}`" in reads for key in keys), reads
