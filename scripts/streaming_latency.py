"""Time to first token against full-answer latency, through the running web app.

Asks the first N golden questions through the Study screen's job API (POST /api/ask, then the
job's event stream) and again through the OpenAI-compatible endpoint with `stream: true`. For
each answer it records when the first token arrived and when the checked answer was done, next
to the engine's own latency and output tokens from the result, and prints the means with
bootstrap intervals. One question at a time: the server's queue runs one job anyway. The
OpenAI endpoint forwards draft tokens only when the server runs with the streaming setting on.

    SLOP_WEB_API_STREAMING=true slop serve
    uv run python scripts/streaming_latency.py --n 10 --engine chain
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slop_academy.evals.datasets import load_dataset
from slop_academy.evals.stats import bootstrap_mean


def through_jobs(client: httpx.Client, engine: str, question: str) -> dict:
    t0 = time.perf_counter()
    job = client.post("/api/ask", json={"question": question, "engine": engine}).json()
    first = None
    tokens = 0
    retries = 0
    with client.stream("GET", f"/api/jobs/{job['id']}/events", timeout=None) as res:
        for line in res.iter_lines():
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: ") and kind == "token":
                tokens += 1
                first = first or time.perf_counter() - t0
            elif line.startswith("data: ") and kind == "progress":
                retries += json.loads(line[6:]).get("step") == "generate_retry"
    done = time.perf_counter() - t0
    result = client.get(f"/api/jobs/{job['id']}").json()["result"]
    return {
        "first_token_s": first,
        "done_s": done,
        "engine_s": result["usage"]["latency_s"],
        "output_tokens": result["usage"]["output_tokens"],
        "token_events": tokens,
        "retries": retries,
        "status": result["status"],
    }


def through_openai(client: httpx.Client, engine: str, question: str) -> dict:
    t0 = time.perf_counter()
    first = None
    superseded = None
    body = {"model": engine, "messages": [{"role": "user", "content": question}], "stream": True}
    with client.stream("POST", "/v1/chat/completions", json=body, timeout=None) as res:
        for line in res.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("choices", [{}])[0].get("delta", {}).get("content"):
                first = first or time.perf_counter() - t0
            if "slop" in chunk:
                superseded = chunk["slop"]["superseded"]
    return {"first_token_s": first, "done_s": time.perf_counter() - t0, "superseded": superseded}


def row(name: str, values: list[float | None]) -> str:
    kept = [v for v in values if v is not None]
    iv = bootstrap_mean(kept)
    if iv is None:
        return f"{name:<28} (no values)"
    return f"{name:<28} {iv.mean:6.2f} [{iv.lo:.2f}, {iv.hi:.2f}]  n={iv.n}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:8420")
    ap.add_argument("--engine", default="chain")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--json", action="store_true", help="print the per-question records")
    args = ap.parse_args()

    questions = [c.question for c in load_dataset("golden").cases[: args.n]]
    client = httpx.Client(base_url=args.base, timeout=60.0)
    client.get("/api/status").raise_for_status()
    jobs, openai = [], []
    for i, q in enumerate(questions, 1):
        jobs.append(through_jobs(client, args.engine, q))
        openai.append(through_openai(client, args.engine, q))
        print(
            f"{i:>3}/{len(questions)} {q[:60]!r}: first token {jobs[-1]['first_token_s']}",
            file=sys.stderr,
        )
    if args.json:
        print(json.dumps({"jobs": jobs, "openai": openai}, indent=1))
    print(f"engine {args.engine}, {len(questions)} golden questions, seconds, mean [95% interval]")
    print(row("jobs: first token", [j["first_token_s"] for j in jobs]))
    print(row("jobs: done (page)", [j["done_s"] for j in jobs]))
    print(row("jobs: engine latency", [j["engine_s"] for j in jobs]))
    print(row("jobs: output tokens", [j["output_tokens"] for j in jobs]))
    print(row("openai: first token", [o["first_token_s"] for o in openai]))
    print(row("openai: done", [o["done_s"] for o in openai]))
    print(
        f"retries {sum(j['retries'] for j in jobs)}, "
        f"streamed text superseded {sum(bool(o['superseded']) for o in openai)} of {len(openai)}, "
        f"statuses {sorted({j['status'] for j in jobs})}"
    )


if __name__ == "__main__":
    main()
