"""Probe a model's thinking controls on the wire (lab 61), without the app in between.

Sends golden questions straight to Ollama and records, per control, whether thinking came
back and how long it was:

  /api/chat              `think` absent, false, true, "low", "high", each with the question
                         as it is, with " /think" and with " /no_think" appended
  /v1/chat/completions   `reasoning_effort` absent, "none", "low", "medium", "high"

and checks that `render_chatml` (the prompt the thinking budget continues) is the prompt
Ollama builds itself: right after a chat call, a raw generate of the rendered prompt should
find the whole prefix in the KV cache and evaluate almost nothing.

    uv run python scripts/think_probe.py --model slop-qwen3-4b -n 6 > probe.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from typing import Any

import httpx
import yaml

from slop_academy.config import Settings, checkout_root
from slop_academy.thinking_budget import render_chatml

THINK = {"absent": None, "false": False, "true": True, "low": "low", "high": "high"}
SUFFIX = {"plain": "", "/think": " /think", "/no_think": " /no_think"}
EFFORT = ["absent", "none", "low", "medium", "high"]


def questions(n: int) -> list[str]:
    root = checkout_root()
    data = yaml.safe_load((root / "evals" / "datasets" / "golden.yaml").read_text())
    picked = [c for c in data["cases"] if not c.get("should_refuse")]
    step = max(len(picked) // n, 1)
    return [c["question"] for c in picked[::step][:n]]


def _safe(fn, *args) -> dict[str, Any]:
    """One call's row; a timeout or HTTP error becomes a row with `error` (a thinking call
    can run for minutes when the model loops), so one stuck call does not end the probe."""
    t0 = time.monotonic()
    try:
        return fn(*args)
    except httpx.HTTPError as exc:
        return {"error": type(exc).__name__, "seconds": round(time.monotonic() - t0, 2)}


def chat(client: httpx.Client, model: str, q: str, think: Any, cap: int) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": q}],
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": cap},
    }
    if think is not None:
        body["think"] = think
    t0 = time.monotonic()
    out = client.post("/api/chat", json=body).json()
    msg = out.get("message") or {}
    return {
        "thinking_chars": len(msg.get("thinking") or ""),
        "think_tag_in_content": "<think>" in (msg.get("content") or ""),
        "content_chars": len(msg.get("content") or ""),
        "eval_count": out.get("eval_count"),
        "done_reason": out.get("done_reason"),
        "seconds": round(time.monotonic() - t0, 2),
        "error": out.get("error"),
    }


def v1(client: httpx.Client, model: str, q: str, effort: str, cap: int) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": q}],
        "temperature": 0.1,
        "max_tokens": cap,
    }
    if effort != "absent":
        body["reasoning_effort"] = effort
    t0 = time.monotonic()
    out = client.post("/v1/chat/completions", json=body).json()
    if "choices" not in out:
        return {"error": out.get("error"), "seconds": round(time.monotonic() - t0, 2)}
    msg = out["choices"][0]["message"]
    return {
        "thinking_chars": len(msg.get("reasoning") or ""),
        "content_chars": len(msg.get("content") or ""),
        "completion_tokens": out.get("usage", {}).get("completion_tokens"),
        "finish_reason": out["choices"][0].get("finish_reason"),
        "seconds": round(time.monotonic() - t0, 2),
    }


def template_check(client: httpx.Client, model: str, q: str) -> dict[str, Any]:
    msgs = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": q}]
    options = {"temperature": 0.1, "num_predict": 1}
    a = client.post(
        "/api/chat",
        json={"model": model, "messages": msgs, "think": True, "stream": False, "options": options},
    ).json()
    b = client.post(
        "/api/generate",
        json={
            "model": model,
            "prompt": render_chatml(msgs),
            "raw": True,
            "stream": False,
            "options": options,
        },
    ).json()
    return {
        "chat_prompt_tokens": a.get("prompt_eval_count"),
        "raw_prompt_tokens": b.get("prompt_eval_count"),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    thought = [r for r in rows if r.get("thinking_chars")]
    return {
        "n": len(rows),
        "thought": len(thought),
        "mean_thinking_chars": round(statistics.mean(r["thinking_chars"] for r in thought))
        if thought
        else 0,
        "mean_seconds": round(statistics.mean(r["seconds"] for r in rows), 2),
        "max_seconds": max(r["seconds"] for r in rows),
        "capped": sum(
            1
            for r in rows
            if r.get("done_reason") == "length" or r.get("finish_reason") == "length"
        ),
        "errors": sum(1 for r in rows if r.get("error")),
        "think_tag_in_content": sum(1 for r in rows if r.get("think_tag_in_content")),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("-n", type=int, default=6, help="golden questions to send")
    ap.add_argument("--cap", type=int, default=1536, help="num_predict / max_tokens per call")
    ap.add_argument("--skip-v1", action="store_true")
    ap.add_argument("--think", default=",".join(THINK), help="which think values to send")
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds per call")
    args = ap.parse_args()
    s = Settings()
    qs = questions(args.n)
    result: dict[str, Any] = {"model": args.model, "questions": len(qs), "cap": args.cap}
    with httpx.Client(base_url=s.ollama_base_url, timeout=args.timeout) as client:
        result["template"] = template_check(client, args.model, qs[0])
        chat_rows: dict[str, list] = {}
        for tname in args.think.split(","):
            think = THINK[tname]
            for sname, suffix in SUFFIX.items():
                key = f"think={tname} {sname}"
                chat_rows[key] = [
                    _safe(chat, client, args.model, q + suffix, think, args.cap) for q in qs
                ]
                print(key, summarize(chat_rows[key]), file=sys.stderr)
        result["chat"] = {k: summarize(v) for k, v in chat_rows.items()}
        result["chat_rows"] = chat_rows
        if not args.skip_v1:
            v1_rows = {
                e: [_safe(v1, client, args.model, q, e, args.cap) for q in qs] for e in EFFORT
            }
            result["v1"] = {k: summarize(v) for k, v in v1_rows.items()}
            result["v1_rows"] = v1_rows
            print("v1", result["v1"], file=sys.stderr)
    json.dump(result, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
