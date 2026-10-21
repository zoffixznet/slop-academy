"""Predictable failures end in one-line errors and specific exit codes, never tracebacks."""

import subprocess
import sys

import httpx
import pytest

from slop_academy import cli
from slop_academy.config import Settings
from slop_academy.corpus.fetch import fetch_all
from slop_academy.corpus.manifest import Manifest, Source
from slop_academy.engines.base import build_engine
from slop_academy.errors import (
    LLMTimeout,
    ModelNotPulled,
    OllamaUnavailable,
    StoreLocked,
)
from slop_academy.llm import classify_error
from slop_academy.ollama_api import OllamaClient
from slop_academy.store.qdrant import open_client


def test_classify_framework_errors():
    s = Settings()
    assert isinstance(classify_error(httpx.ConnectError("refused"), s), OllamaUnavailable)
    assert isinstance(classify_error(httpx.ReadTimeout("slow"), s), LLMTimeout)
    wrapped = RuntimeError("call failed")
    wrapped.__cause__ = Exception("model 'x' not found, try pulling it first")
    assert isinstance(classify_error(wrapped, s), ModelNotPulled)
    assert classify_error(ValueError("something else"), s) is None


def test_ollama_client_maps_connection_errors(monkeypatch):
    def refuse(*a, **k):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "request", refuse)
    with pytest.raises(OllamaUnavailable, match="ollama serve"):
        OllamaClient("http://localhost:1").version()


def run_main(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["slop", *args])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code, capsys.readouterr()


def test_store_not_built_exit_code(monkeypatch, capsys):
    code, out = run_main(monkeypatch, capsys, "search", "anything")
    assert code == 4
    assert out.err.startswith("error: the vector store has not been built")
    assert "Traceback" not in out.err and len(out.err.strip().splitlines()) <= 2


def test_unknown_engine_is_config_error(monkeypatch, capsys, runtime):
    monkeypatch.setattr("slop_academy.runtime.build_runtime", lambda s: _Ctx(runtime))
    monkeypatch.setattr(cli, "vram_preflight", lambda: None)
    code, out = run_main(monkeypatch, capsys, "ask", "--engine", "nope", "what is RAG?")
    assert code == 2 and "is not one of" in out.err  # rejected by the CLI's closed choice

    from slop_academy.engines.base import build_engine
    from slop_academy.errors import ConfigError

    with pytest.raises(ConfigError, match="unknown engine"):
        build_engine("nope", runtime)


def test_debug_flag_shows_traceback(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["slop", "--debug", "search", "x"])
    with pytest.raises(Exception, match="vector store"):
        cli.main()


def test_store_locked_by_another_process(tmp_path):
    s = Settings(data_dir=tmp_path)
    first = open_client(s, create=True)
    try:
        # A second client in this process would share the lock; use a real second process.
        code = (
            "import sys\n"
            "from slop_academy.config import Settings\n"
            "from slop_academy.store.qdrant import open_client\n"
            "from slop_academy.errors import StoreLocked\n"
            f"s = Settings(data_dir={str(tmp_path)!r})\n"
            "try:\n    open_client(s)\nexcept StoreLocked as e:\n    print('LOCKED', e); sys.exit(0)\n"
            "sys.exit(1)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
        )
        assert proc.returncode == 0, proc.stderr
        assert "in use by another slop process" in proc.stdout
    finally:
        first.close()
    assert StoreLocked.exit_code == 4


def test_one_failing_source_does_not_stop_the_others(tmp_path, monkeypatch):
    import slop_academy.corpus.fetch as fetch_mod
    from slop_academy.errors import CorpusError

    def fake_git(args, cwd):
        if args[0] == "remote":
            cwd.joinpath("remote").write_text(args[-1])
        if args[0] == "fetch" and "missing" in cwd.joinpath("remote").read_text():
            raise CorpusError("git fetch failed: repository not found")
        if args[0] == "checkout":
            (cwd / ".git").mkdir(exist_ok=True)
        if args[0] == "rev-parse":
            return "a" * 40
        return ""

    monkeypatch.setattr(fetch_mod, "_git", fake_git)
    good = Source(
        name="good", kind="git", repo="https://example.com/good.git", ref="a" * 40, paths=["docs"]
    )
    bad = Source(
        name="bad", kind="git", repo="https://example.com/missing.git", ref="b" * 40, paths=["docs"]
    )
    results = fetch_all(Manifest(sources=[bad, good]), tmp_path / "corpus")
    assert {r.source: r.status for r in results} == {"bad": "failed", "good": "fetched"}
    assert not (tmp_path / "corpus" / "bad.partial").exists()  # no half-fetched leftovers
    assert fetch_all(Manifest(sources=[good]), tmp_path / "corpus")[0].status == "up-to-date"


def test_llm_timeout_surfaces_as_llm_timeout(runtime):
    from fakes import FakeStructuredChat

    class SlowModel(FakeStructuredChat):
        def _generate(self, *a, **k):
            raise httpx.ReadTimeout("timed out")

        _stream = _generate  # the engines stream, so the timeout comes from here

    engine = build_engine("chain", runtime, model=SlowModel(responses=[]))
    with pytest.raises(LLMTimeout):
        engine.answer("How does interrupt and Command resume work in LangGraph?")


class _Ctx:
    def __init__(self, rt):
        self.rt = rt

    def __enter__(self):
        return self.rt

    def __exit__(self, *exc):
        return False


def test_library_errors_never_print_tracebacks_without_debug(tmp_path, capfd, monkeypatch):
    import logging

    from slop_academy.logs import setup_logging

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])  # as in the CLI: no handlers on the root logger
    setup_logging(tmp_path, debug=False)
    try:
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            logging.getLogger("google_adk.workflow").exception("Node execution failed")
        assert "Traceback" not in capfd.readouterr().err
        assert "Node execution failed" in (tmp_path / "slop.log").read_text(encoding="utf-8")
    finally:
        setup_logging(None)
