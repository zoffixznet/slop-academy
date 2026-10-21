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


# --- transport retries, rate limit, cost -------------------------------------------------


def _scripted(statuses):
    """A MockTransport answering the given status codes in order; an exception class in the
    list is raised instead of answered. Records how many requests arrived."""
    seen = []

    def handler(request):
        step = statuses[min(len(seen), len(statuses) - 1)]
        seen.append(request.url.path)
        if isinstance(step, type) and issubclass(step, Exception):
            raise step("induced", request=request)
        return httpx.Response(step, json={"ok": step == 200})

    return httpx.MockTransport(handler), seen


def _policy(retries=3):
    from slop_academy.resilience import RetryPolicy

    return RetryPolicy(retries=retries, backoff_s=0.5, jitter=False)


def test_transport_retries_5xx_with_backoff_and_counts_the_retries():
    from slop_academy.resilience import RetryingTransport, count_retries

    inner, seen = _scripted([503, 500, 200])
    sleeps = []
    transport = RetryingTransport(_policy(), inner=inner, sleep=sleeps.append)
    counter = count_retries()
    with httpx.Client(transport=transport, base_url="http://model") as client:
        assert client.post("/api/chat", json={"q": 1}).status_code == 200
    assert len(seen) == 3 and counter[0] == 2
    assert sleeps == [0.5, 1.0]  # exponential, no jitter in the test policy


def test_transport_gives_up_after_the_last_attempt():
    from slop_academy.resilience import RetryingTransport, count_retries

    inner, seen = _scripted([httpx.ConnectError])
    transport = RetryingTransport(_policy(retries=2), inner=inner, sleep=lambda s: None)
    counter = count_retries()
    with httpx.Client(transport=transport, base_url="http://model") as client:  # noqa: SIM117
        with pytest.raises(httpx.ConnectError):
            client.get("/api/version")
    assert len(seen) == 3 and counter[0] == 2
    inner, seen = _scripted([503])
    transport = RetryingTransport(_policy(retries=1), inner=inner, sleep=lambda s: None)
    with httpx.Client(transport=transport, base_url="http://model") as client:
        assert client.get("/api/chat").status_code == 503  # the final answer is handed back


def test_transport_never_retries_client_errors_or_read_timeouts():
    from slop_academy.resilience import RetryingTransport

    inner, seen = _scripted([400, 200])
    transport = RetryingTransport(_policy(), inner=inner, sleep=lambda s: None)
    with httpx.Client(transport=transport, base_url="http://model") as client:
        assert client.get("/api/chat").status_code == 400
    assert len(seen) == 1
    inner, seen = _scripted([httpx.ReadTimeout])
    transport = RetryingTransport(_policy(), inner=inner, sleep=lambda s: None)
    with httpx.Client(transport=transport, base_url="http://model") as client:  # noqa: SIM117
        with pytest.raises(httpx.ReadTimeout):
            client.get("/api/chat")
    assert len(seen) == 1


def test_retry_after_header_is_honoured_up_to_the_cap():
    from slop_academy.resilience import RetryPolicy

    policy = RetryPolicy(retries=3, backoff_s=0.5, max_backoff_s=8.0, jitter=False)
    assert policy.delay(0) == 0.5 and policy.delay(1) == 1.0 and policy.delay(5) == 8.0
    assert policy.delay(0, retry_after="3") == 3.0
    assert policy.delay(0, retry_after="60") == 8.0
    assert policy.delay(0, retry_after="soon") == 0.5


async def test_async_transport_retries_too():
    from slop_academy.resilience import RetryingAsyncTransport, count_retries

    inner, seen = _scripted([httpx.RemoteProtocolError, 429, 200])
    sleeps = []

    async def sleep(s):
        sleeps.append(s)

    transport = RetryingAsyncTransport(_policy(), inner=inner, sleep=sleep)
    counter = count_retries()
    async with httpx.AsyncClient(transport=transport, base_url="http://model") as client:
        assert (await client.post("/v1/chat/completions", json={})).status_code == 200
    assert len(seen) == 3 and counter[0] == 2 and sleeps == [0.5, 1.0]


def test_token_bucket_spaces_requests_at_the_configured_rate():
    from slop_academy.resilience import TokenBucket, bucket_for

    now = [0.0]
    bucket = TokenBucket(rpm=60, clock=lambda: now[0])
    assert bucket.reserve() == 0.0
    assert bucket.reserve() == pytest.approx(1.0)  # one a second: the next waits
    assert bucket.reserve() == pytest.approx(2.0)  # callers queue in order
    now[0] = 10.0
    assert bucket.reserve() == 0.0  # refilled (capacity 1: no burst)
    assert bucket_for("ollama:x", 0) is None
    assert bucket_for("ollama:x", 30) is bucket_for("ollama:x", 30)  # shared per model
    assert bucket_for("ollama:x", 30) is not bucket_for("google:y", 30)


def test_rate_limited_transport_waits_before_sending():
    from slop_academy.resilience import RetryingTransport, TokenBucket

    now = [0.0]
    inner, seen = _scripted([200])
    sleeps = []
    transport = RetryingTransport(
        _policy(),
        bucket=TokenBucket(rpm=120, clock=lambda: now[0]),
        inner=inner,
        sleep=sleeps.append,
    )
    with httpx.Client(transport=transport, base_url="http://model") as client:
        client.get("/api/chat")
        client.get("/api/chat")
    assert len(seen) == 2 and sleeps == [pytest.approx(0.5)]


def test_factories_install_the_retry_transport_and_server_errors_map_to_one_line():
    from slop_academy.errors import LLMServerError
    from slop_academy.llm import langchain_chat_model, pydantic_ai_model
    from slop_academy.resilience import RetryingAsyncTransport, RetryingTransport

    s = Settings(llm_retries=2, llm_rpm=30)
    chat = langchain_chat_model(s.chat, s)
    sync_t = chat._client._client._transport
    async_t = chat._async_client._client._transport
    assert isinstance(sync_t, RetryingTransport) and isinstance(async_t, RetryingAsyncTransport)
    assert sync_t.policy.retries == 2 and sync_t.bucket is async_t.bucket
    assert sync_t.bucket.rpm == 30
    model = pydantic_ai_model(s.chat, s)
    client = model.client  # the AsyncOpenAI client underneath
    assert client.max_retries == 0  # one retry layer, not two multiplied
    assert isinstance(client._client._transport, RetryingAsyncTransport)

    class Status(Exception):
        status_code = 503

    mapped = classify_error(Status("boom"), s)
    assert (
        isinstance(mapped, LLMServerError)
        and "HTTP 503" in str(mapped)
        and "3 attempts" in str(mapped)
    )
    assert "SLOP_LLM_RETRIES" in str(classify_error(Status("boom"), Settings(llm_retries=0)))
    assert classify_error(type("Other", (Exception,), {"status_code": 404})("x"), s) is None


def test_cost_comes_from_the_price_table_and_is_unknown_without_tokens(monkeypatch):
    from slop_academy.cost import price_for, run_cost, token_cost
    from slop_academy.schemas import Usage

    prices = {"ollama:*": (0.0, 0.0), "google:gemini-2.5-flash": (0.30, 2.50)}
    assert price_for("google:gemini-2.5-flash", prices) == (0.30, 2.50)
    assert price_for("ollama:slop-qwen3-4b-instruct", prices) == (0.0, 0.0)
    assert price_for("anthropic:claude-sonnet-4-5", prices) is None
    assert token_cost(1_000_000, 100_000, (0.30, 2.50)) == pytest.approx(0.55)
    assert token_cost(None, 10, (0.30, 2.50)) is None
    assert token_cost(10, 10, None) is None
    s = Settings(chat_model="google:gemini-2.5-flash", llm_prices=prices)
    assert run_cost(Usage(input_tokens=2000, output_tokens=400), s) == pytest.approx(0.0016)
    assert run_cost(Usage(), s) is None
    monkeypatch.setenv("SLOP_LLM_PRICES", '{"ollama:*": [0.003, 0.1]}')  # JSON in the env
    assert Settings().llm_prices == {"ollama:*": (0.003, 0.1)}


def test_engine_runs_carry_transport_retries_and_cost(runtime):
    import dataclasses

    from fakes import FakeStructuredChat, ai, answer_json
    from slop_academy.resilience import note_retry

    class FlakyFake(FakeStructuredChat):
        def _generate(self, *a, **k):
            note_retry("HTTP 503", 0.5, 1, 3)  # what the transport does under a 503
            return super()._generate(*a, **k)

    priced = dataclasses.replace(
        runtime,
        settings=runtime.settings.model_copy(update={"llm_prices": {"ollama:*": (0.003, 0.1)}}),
    )
    chunk = runtime.retriever.search("How does interrupt and Command resume work in LangGraph?")[0]
    engine = build_engine(
        "chain", priced, model=FlakyFake(responses=[ai(answer_json(chunk.chunk))])
    )
    result = engine.answer("How does interrupt and Command resume work in LangGraph?")
    assert result.status == "answered" and result.usage.transport_retries == 1
    # 100 input and 20 output tokens from the fake, at $0.003 and $0.10 per million
    assert result.usage.cost_usd == pytest.approx((100 * 0.003 + 20 * 0.1) / 1e6)
    unpriced = build_engine(
        "chain", runtime, model=FakeStructuredChat(responses=[ai(answer_json(chunk.chunk))])
    )
    assert (
        unpriced.answer("How does interrupt and Command resume work in LangGraph?").usage.cost_usd
        == 0.0
    )
