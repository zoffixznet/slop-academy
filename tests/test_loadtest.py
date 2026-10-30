"""The load generator (scripts/loadtest.py) reads a chat-completions stream the way the
servers send it, keeps the same work across concurrency levels, and summarises what it
measured; the prompt set script's scramble breaks every shared prefix and nothing else."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while being defined
    spec.loader.exec_module(module)
    return module


loadtest = _load("loadtest")
prompts_script = _load("lab50_prompts")

PROMPTS = [{"id": f"p{i}", "messages": [{"role": "user", "content": f"q{i}"}]} for i in range(3)]


def _sse(*chunks: dict, done: bool = True) -> bytes:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (body + ("data: [DONE]\n\n" if done else "")).encode()


def _delta(text: str) -> dict:
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}


ROLE_ONLY = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
USAGE = {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 7}}


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url="http://test/v1", transport=httpx.MockTransport(handler))


def _kw(**over):
    kw = dict(
        label="t",
        concurrency=1,
        model="m",
        max_tokens=8,
        temperature=0.0,
        extra_body={},
        timeout=5.0,
        t0=0.0,
    )
    kw.update(over)
    return kw


def test_parse_sse_keeps_json_events_only():
    text = _sse(ROLE_ONLY, _delta("a"), USAGE).decode() + ": keep-alive\n\n"
    events = loadtest.parse_sse(text.splitlines())
    assert events == [ROLE_ONLY, _delta("a"), USAGE]


async def test_a_stream_yields_first_token_and_usage_counts():
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            content=_sse(
                ROLE_ONLY,
                _delta("a"),
                _delta("b"),
                _delta("c"),
                {**USAGE, "timings": {"cache_n": 90}},
            ),
        )

    async with _client(handler) as client:
        rec = await loadtest.stream_request(
            client, prompt=PROMPTS[0], **_kw(extra_body={"ignore_eos": True})
        )
    assert rec.status == "ok" and rec.error is None
    assert rec.first_token is not None and rec.start <= rec.first_token <= rec.end
    assert (rec.prompt_tokens, rec.completion_tokens, rec.chunks) == (100, 7, 3)
    assert rec.timings == {"cache_n": 90} and rec.prompt_id == "p0"
    assert rec.ttft is not None and rec.tpot is not None and rec.e2e >= rec.ttft
    # The request carries what every server needs to be measured the same way.
    assert seen["stream"] is True and seen["stream_options"] == {"include_usage": True}
    assert (seen["max_tokens"], seen["temperature"], seen["ignore_eos"]) == (8, 0.0, True)
    assert seen["messages"] == PROMPTS[0]["messages"] and seen["model"] == "m"


async def test_without_a_usage_chunk_tokens_are_counted_from_chunks():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_sse(_delta("a"), _delta("b"), done=False))

    async with _client(handler) as client:
        rec = await loadtest.stream_request(client, prompt=PROMPTS[1], **_kw())
    assert rec.status == "ok" and rec.completion_tokens == 2 and rec.prompt_tokens is None
    assert rec.tpot is not None  # two tokens: one interval


async def test_server_and_transport_errors_are_recorded_not_raised():
    async def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="loading model")

    async with _client(failing) as client:
        rec = await loadtest.stream_request(client, prompt=PROMPTS[0], **_kw())
    assert rec.status == "error" and rec.error == "HTTP 503: loading model"
    assert rec.first_token is None and rec.ttft is None and rec.tpot is None

    async def dropping(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    async with _client(dropping) as client:
        rec = await loadtest.stream_request(client, prompt=PROMPTS[0], **_kw())
    assert rec.status == "error" and rec.error.startswith("ReadTimeout")


async def test_a_connection_dropped_before_any_byte_is_resent_and_counted():
    calls = 0

    async def stale_then_ok(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(200, content=_sse(_delta("a"), _delta("b"), USAGE))

    async with _client(stale_then_ok) as client:
        rec = await loadtest.stream_request(client, prompt=PROMPTS[0], **_kw())
    assert rec.status == "ok" and rec.retries == 1 and calls == 2
    assert rec.completion_tokens == 7 and rec.ttft is not None

    async def always_stale(request: httpx.Request) -> httpx.Response:
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.")

    async with _client(always_stale) as client:
        rec = await loadtest.stream_request(client, prompt=PROMPTS[0], **_kw(retries=2))
    assert rec.status == "error" and rec.retries == 2
    assert rec.error.startswith("RemoteProtocolError")


async def test_a_drop_after_the_first_byte_is_not_resent():
    calls = 0

    class _Cut(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _sse(_delta("a"), done=False)
            raise httpx.RemoteProtocolError("peer closed connection")

    async def cut_mid_stream(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, stream=_Cut())

    async with _client(cut_mid_stream) as client:
        rec = await loadtest.stream_request(client, prompt=PROMPTS[0], **_kw())
    assert rec.status == "error" and rec.retries == 0 and calls == 1
    assert rec.chunks == 1  # the server had started answering: never re-sent


async def test_a_level_sends_the_prompts_in_order_cycling_over_workers():
    bodies = []

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(200, content=_sse(_delta("x"), USAGE))

    async with _client(handler) as client:
        level = await loadtest.run_level(
            client,
            PROMPTS,
            label="t",
            concurrency=2,
            requests=5,
            model="m",
            max_tokens=8,
            temperature=0.0,
            extra_body={},
            timeout=5.0,
        )
    assert sorted(bodies) == sorted(["q0", "q1", "q2", "q0", "q1"])
    starts = [r.start for r in level.records]
    assert starts == sorted(starts)  # kept in start order
    assert level.concurrency == 2 and len(level.records) == 5 and level.wall_s > 0
    assert all(r.status == "ok" and r.concurrency == 2 for r in level.records)


def _record(start, first, end, tokens, status="ok", cache=None):
    return loadtest.Record(
        label="t",
        concurrency=4,
        prompt_id="p",
        start=start,
        first_token=first,
        end=end,
        prompt_tokens=100,
        completion_tokens=tokens,
        status=status,
        timings={"cache_n": cache} if cache is not None else None,
    )


def test_summarise_reports_latency_percentiles_intervals_and_throughput():
    level = loadtest.Level(
        concurrency=4,
        wall_s=10.0,
        records=[
            _record(0.0, 0.5, 4.5, 41, cache=90),  # ttft 0.5, tpot 0.1, e2e 4.5
            _record(0.0, 1.0, 3.0, 21, cache=10),  # ttft 1.0, tpot 0.1, e2e 3.0
            _record(1.0, 1.5, 2.5, 1),  # one token: no tpot
            _record(2.0, None, 2.1, 0, status="error"),
        ],
    )
    s = loadtest.summarise(level)
    assert (s["n"], s["ok"], s["errors"], s["wall_s"]) == (4, 3, 1, 10.0)
    assert s["ttft_s"]["p50"] == 0.5 and s["ttft_s"]["mean"] == pytest.approx(2 / 3)
    assert s["ttft_s"]["lo"] <= s["ttft_s"]["mean"] <= s["ttft_s"]["hi"]
    assert s["tpot_s"]["n"] == 2 and s["tpot_s"]["mean"] == pytest.approx(0.1)
    assert s["e2e_s"]["p95"] == pytest.approx(4.35)
    assert s["output_tokens"] == 63 and s["output_tokens_per_s"] == pytest.approx(6.3)
    assert s["completion_tokens_mean"] == pytest.approx(21.0)
    assert s["cache_n_mean"] == pytest.approx(50.0) and s["prompt_tokens_mean"] == 100.0

    row = loadtest.markdown_row("ollama", s)
    assert row.startswith("| ollama | 4 | 3 | 0.67 [") and row.endswith("| 6.3 | 21 | 1 |")
    empty = loadtest.summarise(loadtest.Level(1, 1.0, [_record(0, None, 1, 0, "error")]))
    assert loadtest.markdown_row("x", empty) == "| x | 1 | 0 | - | - | - | - | - | - | - | 1 |"


def test_scramble_breaks_the_shared_prefix_and_nothing_else():
    shared = {"role": "system", "content": "You are the study assistant.\n\nRules: ..."}
    a = {"id": "a", "messages": [shared, {"role": "user", "content": "<documents>...q1"}]}
    b = {"id": "b", "messages": [shared, {"role": "user", "content": "<documents>...q2"}]}
    sa, sb = prompts_script.scramble(a, "0123abcd"), prompts_script.scramble(b, "ffff0000")
    assert sa["messages"][0]["content"] == "Session 0123abcd\n\n" + shared["content"]
    assert sa["messages"][0]["content"][:10] != sb["messages"][0]["content"][:10]
    assert sa["messages"][1] == a["messages"][1] and sb["id"] == "b"
    assert a["messages"][0] is shared  # the input is left alone


def test_load_prompts_reads_jsonl(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text("".join(json.dumps(p) + "\n" for p in PROMPTS) + "\n", encoding="utf-8")
    assert loadtest.load_prompts(path) == PROMPTS
    (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        loadtest.load_prompts(tmp_path / "empty.jsonl")


def test_compare_pairs_requests_by_prompt_and_level(tmp_path):
    def records(label, ttft_shift, start=0.0):
        out = []
        for c in (1, 4):
            for i in range(6):
                ttft = 0.5 + i * 0.05 + ttft_shift
                out.append(
                    loadtest.Record(
                        label=label,
                        concurrency=c,
                        prompt_id=f"p{i}",
                        start=start,
                        first_token=start + ttft,
                        end=start + ttft + 1.0,
                        prompt_tokens=10,
                        completion_tokens=11,
                        status="ok",
                    )
                )
        out.append(  # an error on B only: that prompt drops out of the pairing
            loadtest.Record(
                label=label,
                concurrency=1,
                prompt_id="p9",
                start=0,
                first_token=None,
                end=1,
                prompt_tokens=None,
                completion_tokens=0,
                status="error",
            )
        )
        return out

    a, b = records("a", 0.0), records("b", -0.1)
    rows = loadtest.compare(a, b)
    assert [(r["concurrency"], r["metric"]) for r in rows] == [
        (1, "TTFT s"),
        (1, "TPOT ms"),
        (1, "E2E s"),
        (4, "TTFT s"),
        (4, "TPOT ms"),
        (4, "E2E s"),
    ]
    ttft = rows[0]
    assert ttft["n"] == 6 and ttft["delta"] == pytest.approx(-0.1)
    assert ttft["verdict"].startswith("B better by 0.10")
    assert rows[1]["metric"] == "TPOT ms" and rows[1]["a"] == pytest.approx(100.0)
    assert rows[1]["verdict"] == "no detectable difference"
    assert loadtest.compare_row(ttft).startswith("| 1 | TTFT s | 6 | 0.62 | 0.53 | -0.10 [")

    path_a, path_b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for path, recs in ((path_a, a), (path_b, b)):
        path.write_text("".join(json.dumps(loadtest.asdict(r)) + "\n" for r in recs))
    assert loadtest.load_records(path_a)[0] == a[0]
    assert loadtest.main(["--compare", str(path_a), str(path_b)]) == 0


def test_main_requires_a_server_or_compare():
    with pytest.raises(SystemExit):
        loadtest.main(["--model", "m"])


def test_the_cloud_key_is_never_sent_to_the_server_under_test(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-cloud-key")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps(PROMPTS[0]) + "\n", encoding="utf-8")
    sent: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers.get("authorization"))
        return httpx.Response(200, content=_sse(_delta("hi"), USAGE))

    real = httpx.AsyncClient
    monkeypatch.setattr(
        loadtest.httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
    )
    args = ["--base-url", "http://test/v1", "--model", "m", "--prompts", str(prompts)]
    assert loadtest.main([*args, "--concurrency", "1"]) == 0
    assert sent and set(sent) == {"Bearer unused"}
    sent.clear()
    assert loadtest.main([*args, "--concurrency", "1", "--api-key", "local-key"]) == 0
    assert sent and set(sent) == {"Bearer local-key"}
