"""Load-test an OpenAI-compatible chat server with streaming requests at several concurrency
levels, and summarise latency and throughput with bootstrap intervals.

One client measures every server (Ollama's own `/v1`, llama.cpp's `llama-server`, vLLM): each
request streams `/v1/chat/completions` and records when it started, when the first content
token arrived, when it finished, and the token counts from the usage chunk the stream ends
with (`stream_options: {"include_usage": true}`; chunks are counted when a server sends no
usage). Per concurrency level the summary gives time to first token, time per output token
and end-to-end latency (each as a mean with a 95% bootstrap interval, plus p50 and p95) and
the aggregate output tokens per second over the level's wall-clock time.

    uv run python scripts/loadtest.py --base-url http://127.0.0.1:11434/v1 \\
        --model slop-qwen3-4b-instruct --prompts prompts.jsonl --label ollama \\
        --concurrency 1,2,4,8,16 --requests 32 --out ollama.jsonl

The prompt file has one JSON object per line with a `messages` list and an optional `id`;
`scripts/lab50_prompts.py` writes one with the shape the app's engines send. Every level
sends the same prompts in the same order, after `--warmup` discarded requests, so two
servers get the same work. `--extra-body` passes server-specific fields through unchanged
(`'{"ignore_eos": true}'` on llama-server or vLLM fixes the output length;
`'{"timings_per_token": true}'` makes llama-server report `cache_n`, the prompt tokens it
reused from its cache). `--compare A.jsonl B.jsonl` takes two record files from earlier runs
and prints the paired difference (B minus A) per level and metric over the prompts both have,
with a bootstrap interval, so two servers or two prompt sets are compared the way
`slop eval diff` compares runs.

A request whose connection drops before the server has sent a byte is re-sent on a fresh
connection, up to `--retries` times, and the record counts the re-sends: a server that
closes idle keep-alive connections races the client that reuses them (failure mode 13 in the
field guide), and that is a property of the connection, not of the server's throughput. A
drop after the first byte is never re-sent, because the server has already done the work.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slop_academy.evals.stats import bootstrap_mean, paired_bootstrap, verdict

DEFAULT_LEVELS = (1, 2, 4, 8, 16)
DEFAULT_RETRIES = 2


@dataclass
class Record:
    """One request. Times are seconds since the level started."""

    label: str
    concurrency: int
    prompt_id: str
    start: float
    first_token: float | None
    end: float
    prompt_tokens: int | None
    completion_tokens: int
    status: str  # "ok" or "error"
    error: str | None = None
    chunks: int = 0
    # Re-sends after a connection dropped before any response byte (see the module docstring).
    retries: int = 0
    # llama-server's `timings` (prompt_n, cache_n, predicted_n, ...) when the request asked
    # for them; other servers send none.
    timings: dict[str, Any] | None = None

    @property
    def ttft(self) -> float | None:
        return None if self.first_token is None else self.first_token - self.start

    @property
    def tpot(self) -> float | None:
        """Seconds per output token after the first; None for a one-token answer."""
        if self.first_token is None or self.completion_tokens < 2:
            return None
        return (self.end - self.first_token) / (self.completion_tokens - 1)

    @property
    def e2e(self) -> float:
        return self.end - self.start


@dataclass
class Level:
    concurrency: int
    wall_s: float
    records: list[Record] = field(default_factory=list)


def parse_sse(lines: list[str]) -> list[dict[str, Any]]:
    """The JSON objects of a chat-completions event stream, in order, without `[DONE]`."""
    out = []
    for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        out.append(json.loads(data))
    return out


def _delta_has_token(chunk: dict[str, Any]) -> bool:
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
            return True
    return False


async def stream_request(
    client: httpx.AsyncClient,
    *,
    label: str,
    concurrency: int,
    prompt: dict[str, Any],
    model: str,
    max_tokens: int,
    temperature: float,
    extra_body: dict[str, Any],
    timeout: float,
    t0: float,
    retries: int = DEFAULT_RETRIES,
) -> Record:
    body = {
        "model": model,
        "messages": prompt["messages"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temperature,
        **extra_body,
    }
    start = time.perf_counter()
    attempts = 0
    while True:
        first: float | None = None
        chunks = 0
        prompt_tokens: int | None = None
        completion: int | None = None
        timings = None
        status, error = "ok", None
        responded = False
        try:
            async with client.stream("POST", "/chat/completions", json=body, timeout=timeout) as r:
                responded = True
                if r.status_code != 200:
                    text = (await r.aread()).decode(errors="replace")
                    status, error = "error", f"HTTP {r.status_code}: {text[:200]}"
                else:
                    async for line in r.aiter_lines():
                        for chunk in parse_sse([line]):
                            if _delta_has_token(chunk):
                                chunks += 1
                                if first is None:
                                    first = time.perf_counter()
                            usage = chunk.get("usage")
                            if usage:
                                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                                completion = usage.get("completion_tokens", completion)
                            if chunk.get("timings"):
                                timings = chunk["timings"]
        except (TimeoutError, httpx.HTTPError, json.JSONDecodeError) as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"
            if isinstance(exc, httpx.RemoteProtocolError) and not responded and attempts < retries:
                attempts += 1  # a stale keep-alive connection: the server never saw the request
                continue
        break
    end = time.perf_counter()
    return Record(
        label=label,
        concurrency=concurrency,
        prompt_id=str(prompt.get("id", "")),
        start=start - t0,
        first_token=None if first is None else first - t0,
        end=end - t0,
        prompt_tokens=prompt_tokens,
        completion_tokens=chunks if completion is None else completion,
        status=status,
        error=error,
        chunks=chunks,
        retries=attempts,
        timings=timings,
    )


async def run_level(
    client: httpx.AsyncClient,
    prompts: list[dict[str, Any]],
    *,
    label: str,
    concurrency: int,
    requests: int,
    **kw: Any,
) -> Level:
    """`requests` requests over `concurrency` workers, prompts taken in order (cycling)."""
    t0 = time.perf_counter()
    next_index = 0
    records: list[Record] = []

    async def worker() -> None:
        nonlocal next_index
        while next_index < requests:
            i = next_index
            next_index += 1
            rec = await stream_request(
                client,
                label=label,
                concurrency=concurrency,
                prompt=prompts[i % len(prompts)],
                t0=t0,
                **kw,
            )
            records.append(rec)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    records.sort(key=lambda r: r.start)
    return Level(concurrency, time.perf_counter() - t0, records)


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    iv = bootstrap_mean(values)
    assert iv is not None
    return {
        "mean": iv.mean,
        "lo": iv.lo,
        "hi": iv.hi,
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "n": len(values),
    }


def summarise(level: Level) -> dict[str, Any]:
    ok = [r for r in level.records if r.status == "ok" and r.first_token is not None]
    ttft = [r.ttft for r in ok if r.ttft is not None]
    tpot = [r.tpot for r in ok if r.tpot is not None]
    out_tokens = sum(r.completion_tokens for r in ok)
    cache = [r.timings["cache_n"] for r in ok if r.timings and "cache_n" in r.timings]
    prompt_n = [r.prompt_tokens for r in ok if r.prompt_tokens is not None]
    return {
        "concurrency": level.concurrency,
        "n": len(level.records),
        "ok": len(ok),
        "errors": len(level.records) - len(ok),
        "retried": sum(1 for r in level.records if r.retries),
        "wall_s": level.wall_s,
        "ttft_s": _stats(ttft),
        "tpot_s": _stats(tpot),
        "e2e_s": _stats([r.e2e for r in ok]),
        "output_tokens": out_tokens,
        "output_tokens_per_s": out_tokens / level.wall_s if level.wall_s else None,
        "prompt_tokens_mean": float(np.mean(prompt_n)) if prompt_n else None,
        "completion_tokens_mean": float(np.mean([r.completion_tokens for r in ok])) if ok else None,
        "cache_n_mean": float(np.mean(cache)) if cache else None,
    }


def _fmt(s: dict[str, float] | None, scale: float = 1.0, digits: int = 2) -> str:
    if s is None:
        return "-"
    return (
        f"{s['mean'] * scale:.{digits}f} "
        f"[{s['lo'] * scale:.{digits}f}, {s['hi'] * scale:.{digits}f}]"
    )


MARKDOWN_HEADER = (
    "| server | c | n | TTFT s mean [lo, hi] | TTFT p95 | TPOT ms mean [lo, hi] "
    "| E2E p50 | E2E p95 | out tok/s | out tok | errors |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|"
)


def markdown_row(label: str, s: dict[str, Any]) -> str:
    ttft, tpot, e2e, tps = s["ttft_s"], s["tpot_s"], s["e2e_s"], s["output_tokens_per_s"]
    cells = [label, str(s["concurrency"]), str(s["ok"])]
    if ttft and tpot and e2e and tps is not None:
        cells += [
            _fmt(ttft),
            f"{ttft['p95']:.2f}",
            _fmt(tpot, 1000, 1),
            f"{e2e['p50']:.1f}",
            f"{e2e['p95']:.1f}",
            f"{tps:.1f}",
            f"{s['completion_tokens_mean']:.0f}",
        ]
    else:
        cells += ["-"] * 7
    cells.append(str(s["errors"]))
    return "| " + " | ".join(cells) + " |"


COMPARE_METRICS = (("ttft", "TTFT s", 1.0), ("tpot", "TPOT ms", 1000.0), ("e2e", "E2E s", 1.0))


def _by_prompt(records: list[Record], metric: str, scale: float) -> dict[str, float]:
    """One value per request, keyed by prompt id (and its occurrence when prompts cycle)."""
    seen: dict[str, int] = {}
    out: dict[str, float] = {}
    for r in records:
        value = getattr(r, metric) if r.status == "ok" else None
        if value is None:
            continue
        n = seen.get(r.prompt_id, 0)
        seen[r.prompt_id] = n + 1
        out[f"{r.prompt_id}#{n}"] = value * scale
    return out


def compare(a: list[Record], b: list[Record]) -> list[dict[str, Any]]:
    """Paired differences (B minus A) over the prompts both files have, per concurrency
    level and metric, with the verdict wording the eval diff uses (lower is better)."""
    rows = []
    for c in sorted({r.concurrency for r in a} & {r.concurrency for r in b}):
        ra = [r for r in a if r.concurrency == c]
        rb = [r for r in b if r.concurrency == c]
        for metric, name, scale in COMPARE_METRICS:
            va, vb = _by_prompt(ra, metric, scale), _by_prompt(rb, metric, scale)
            delta = paired_bootstrap(va, vb)
            if delta is None:
                continue
            common = sorted(set(va) & set(vb))
            rows.append(
                {
                    "concurrency": c,
                    "metric": name,
                    "n": len(common),
                    "a": float(np.mean([va[k] for k in common])),
                    "b": float(np.mean([vb[k] for k in common])),
                    "delta": delta.mean,
                    "lo": delta.lo,
                    "hi": delta.hi,
                    "verdict": verdict(delta, higher_is_better=False),
                }
            )
    return rows


COMPARE_HEADER = (
    "| c | metric | n | A | B | B - A [lo, hi] | verdict |\n|---|---|---|---|---|---|---|"
)


def compare_row(row: dict[str, Any]) -> str:
    digits = 1 if row["metric"].endswith("ms") else 2
    return (
        f"| {row['concurrency']} | {row['metric']} | {row['n']} | {row['a']:.{digits}f} | "
        f"{row['b']:.{digits}f} | {row['delta']:+.{digits}f} [{row['lo']:+.{digits}f}, "
        f"{row['hi']:+.{digits}f}] | {row['verdict']} |"
    )


def load_records(path: Path) -> list[Record]:
    return [
        Record(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line
    ]


def load_prompts(path: Path) -> list[dict[str, Any]]:
    prompts = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not prompts:
        raise SystemExit(f"{path}: no prompts")
    return prompts


async def main_async(args: argparse.Namespace) -> int:
    prompts = load_prompts(args.prompts)
    levels = [int(x) for x in args.concurrency.split(",")]
    requests = args.requests or len(prompts)
    extra = json.loads(args.extra_body) if args.extra_body else {}
    # The server under test gets its own key or none; the cloud key is never sent to it.
    key = args.api_key or "unused"
    headers = {"Authorization": f"Bearer {key}"}
    kw = dict(
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        extra_body=extra,
        timeout=args.timeout,
        retries=args.retries,
    )
    summaries = []
    out = args.out.open("a", encoding="utf-8") if args.out else None
    limits = httpx.Limits(max_connections=max(levels) + 1, max_keepalive_connections=max(levels))
    async with httpx.AsyncClient(base_url=args.base_url, headers=headers, limits=limits) as client:
        for c in levels:
            if args.warmup:
                warm = await run_level(
                    client,
                    prompts,
                    label=args.label,
                    concurrency=min(c, args.warmup),
                    requests=args.warmup,
                    **kw,
                )
                failed = [r.error for r in warm.records if r.status != "ok"]
                if failed:
                    print(f"warm-up failed: {failed[0]}", file=sys.stderr)
                    return 1
            level = await run_level(
                client, prompts, label=args.label, concurrency=c, requests=requests, **kw
            )
            if out:
                for r in level.records:
                    out.write(json.dumps(asdict(r)) + "\n")
                out.flush()
            s = summarise(level)
            summaries.append(s)
            print(markdown_row(args.label, s), flush=True)
            for r in level.records:
                if r.status != "ok":
                    print(f"  error at c={c} ({r.prompt_id}): {r.error}", file=sys.stderr)
                elif r.retries:
                    print(f"  re-sent at c={c} ({r.prompt_id}): {r.retries}x", file=sys.stderr)
    if out:
        out.close()
    if args.summary:
        args.summary.write_text(
            json.dumps(
                {
                    "label": args.label,
                    "base_url": args.base_url,
                    "model": args.model,
                    "max_tokens": args.max_tokens,
                    "requests": requests,
                    "extra_body": extra,
                    "levels": summaries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", help="e.g. http://127.0.0.1:8080/v1")
    parser.add_argument("--model", help="the model name the server answers to")
    parser.add_argument("--prompts", type=Path, help="JSONL with `messages`")
    parser.add_argument("--label", default="server", help="name for the rows and records")
    parser.add_argument(
        "--concurrency", default=",".join(map(str, DEFAULT_LEVELS)), help="levels, comma-separated"
    )
    parser.add_argument(
        "--requests", type=int, default=0, help="per level (default: one per prompt)"
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--warmup", type=int, default=2, help="discarded requests before each level"
    )
    parser.add_argument("--timeout", type=float, default=600.0, help="per request, seconds")
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help="re-sends when the connection drops before any response byte",
    )
    parser.add_argument("--out", type=Path, help="append one JSON line per request here")
    parser.add_argument("--summary", type=Path, help="write the per-level summary JSON here")
    parser.add_argument("--extra-body", help="JSON merged into every request body")
    parser.add_argument("--api-key", help="bearer token for the server (default: 'unused')")
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("A", "B"),
        help="no load: paired differences between two --out files, per level and metric",
    )
    args = parser.parse_args(argv)
    if args.compare:
        print(COMPARE_HEADER)
        for row in compare(load_records(args.compare[0]), load_records(args.compare[1])):
            print(compare_row(row))
        return 0
    if not (args.base_url and args.model and args.prompts):
        parser.error("--base-url, --model and --prompts are required (or --compare A B)")
    print(MARKDOWN_HEADER, flush=True)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
