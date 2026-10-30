"""Capture the README screenshots from the running web app.

Starts `slop serve` on a free port with the small fixture corpus in a scratch data dir
(`data-screenshots/` in the checkout, removed afterwards), runs
a few real questions, a two-case eval and one screener round against the configured Ollama
models, marks a few labs on the curriculum, adds an invented history of named experiments for
the Experiments screen, and saves full-page PNGs with headless Chromium. Your own data dir is
never touched.

    uv run python scripts/screenshots.py --out docs/assets
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SLOP = str(ROOT / "slop")
LONG = 300_000
QUESTION = "How do you resume a LangGraph graph that paused on interrupt()?"
# A plausible answer per screener topic, so the demo grade reflects a real attempt.
ANSWERS = {
    "langchain": "I built a retrieve-then-generate chain in LCEL: prompt | model | parser, with "
    "with_structured_output for a Pydantic schema, so invoke, batch and stream all worked.",
    "langgraph": "I used interrupt() in a review node to pause the graph and resumed it with "
    "Command(resume=...) on the same thread id; a SQLite checkpointer kept the state.",
    "pydantic-ai": "I wrote a typed PydanticAI agent with deps_type for the retriever, a tool "
    "for search, and an output validator that raised ModelRetry when citations were missing.",
    "adk": "I built an ADK agent with a function tool and guardrails in before_model_callback "
    "and after_model_callback, and ran it inside a graph Workflow.",
    "rag": "I split docs by markdown headers, embedded them into Qdrant, and fused dense and "
    "BM25 results with reciprocal rank fusion, then measured hit rate and recall at k.",
    "evals": "I kept a golden dataset of questions with expected sources and key points, scored "
    "retrieval with hit rate, recall at k and MRR, and used an LLM judge with a rubric that I "
    "calibrated against a few hand labels.",
    "structured-output": "Every model output was a Pydantic model; validation errors were fed "
    "back for a bounded retry, and citations were checked against the retrieved chunks.",
    "guardrails": "I scanned input for prompt injection and PII, treated retrieved text as "
    "untrusted inside delimiters, and checked output for citation grounding and a canary token.",
    "tracing": "I wrapped engine runs, retrieval and guard checks in OpenTelemetry spans with the "
    "engine and model as attributes, exported them to Phoenix, and read the waterfall to find the "
    "slow retrieval step.",
    "vram": "I kept the chat and embedding models inside a 5 GB budget by pinning num_ctx in a "
    "Modelfile, keeping every layer on the GPU, and checking size_vram in /api/ps after each load.",
    "agent-memory": "Short-term state lived in the LangGraph checkpointer per thread id; facts "
    "worth keeping across sessions went into a store namespaced by user.",
    "production": "Every model call had a timeout and a bounded retry with backoff, errors were "
    "translated into clear messages, and token usage was logged per run for cost.",
}


# An invented history for the Experiments screen: (days ago, engine, dataset, cases, name,
# note, headline means). Intervals are the usual binomial width for that many cases.
DEMO_HISTORY = [
    (
        12,
        "chain",
        "golden",
        40,
        "lab01-stock",
        "default chunking, top-k 5",
        {"coverage": 0.57, "faithfulness": 0.73, "citations_valid": 0.71, "hit@5": 0.73},
    ),
    (
        10,
        "chain",
        "golden",
        40,
        "lab01-chunk-800",
        "chunk_size 800, overlap 100",
        {"coverage": 0.61, "faithfulness": 0.75, "citations_valid": 0.74, "hit@5": 0.80},
    ),
    (
        9,
        "chain",
        "golden",
        40,
        "lab01-chunk-500",
        "chunk_size 500: headings split from bodies",
        {"coverage": 0.52, "faithfulness": 0.70, "citations_valid": 0.66, "hit@5": 0.70},
    ),
    (
        7,
        "chain",
        "golden",
        40,
        "lab02-rerank",
        "cross-encoder over the top 20",
        {"coverage": 0.66, "faithfulness": 0.79, "citations_valid": 0.78, "hit@5": 0.85},
    ),
    (
        5,
        "chain",
        "golden",
        40,
        "lab02-rerank-top8",
        "rerank, then keep 8 chunks",
        {"coverage": 0.68, "faithfulness": 0.77, "citations_valid": 0.73, "hit@5": 0.88},
    ),
    (
        2,
        "chain",
        "golden",
        40,
        "lab04-judge-v2",
        "judge prompt with a calibrated rubric",
        {"coverage": 0.64, "faithfulness": 0.81, "citations_valid": 0.78, "hit@5": 0.85},
    ),
    (
        11,
        "langgraph",
        "golden",
        40,
        "lab01-stock",
        "default chunking, top-k 5",
        {"coverage": 0.54, "faithfulness": 0.76, "citations_valid": 0.77, "hit@5": 0.73},
    ),
    (
        6,
        "langgraph",
        "golden",
        40,
        "lab02-rerank",
        "cross-encoder over the top 20",
        {"coverage": 0.62, "faithfulness": 0.80, "citations_valid": 0.80, "hit@5": 0.85},
    ),
    (
        3,
        "langgraph",
        "golden",
        40,
        "lab02-rewrite-once",
        "at most one query rewrite",
        {"coverage": 0.60, "faithfulness": 0.79, "citations_valid": 0.82, "hit@5": 0.83},
    ),
]


def seed_experiments(runs_dir: Path) -> None:
    now = datetime.now(UTC).replace(microsecond=0)
    for n, (days, engine, dataset, cases, name, note, means) in enumerate(DEMO_HISTORY):
        created = (now - timedelta(days=days, hours=n)).isoformat()
        intervals = {}
        for key, m in means.items():
            half = 1.96 * math.sqrt(m * (1 - m) / cases)
            intervals[key] = [round(max(0.0, m - half), 4), round(min(1.0, m + half), 4)]
        stamp = created[:19].replace("-", "").replace(":", "").replace("T", "-")
        run = runs_dir / f"{stamp}-{engine}-{dataset}"
        run.mkdir(parents=True, exist_ok=True)
        record = {
            "name": name,
            "note": note,
            "created": created,
            "git": {"commit": f"{0x3F9C2A1B7D + n * 7919:010x}" + "0" * 30, "dirty": False},
            "settings": {},
            "datasets": [{"name": dataset, "sha": None, "cases": cases}],
        }
        report = {
            "engine": engine,
            "label": engine,
            "dataset": dataset,
            "kind": "golden",
            "created": created,
            "chat_model": "ollama:slop-qwen3-4b-instruct",
            "judge_model": "ollama:slop-qwen3-4b-instruct",
            "embed_model": "slop-nomic-embed-text",
            "top_k": 5,
            "summary": {"cases": cases, "errored": 0, **means, "intervals": intervals},
            "cases": [],
            "experiment": record,
        }
        (run / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (run / "experiment.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(env: dict[str, str], *args: str) -> None:
    proc = subprocess.run(
        [SLOP, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900
    )
    if proc.returncode != 0:
        sys.exit(f"slop {' '.join(args)} failed: {proc.stderr.strip()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # A scratch dir under the checkout, so the System screen shows it as `./data-screenshots`.
    data = ROOT / "data-screenshots"
    if data.exists():
        sys.exit(f"{data} exists; remove it (a scratch dir this script creates and deletes)")
    data.mkdir()
    env = {
        **os.environ,
        "SLOP_DATA_DIR": str(data),
        "SLOP_CORPUS_MANIFEST": str(ROOT / "tests" / "fixtures" / "corpus" / "sources.yaml"),
        "SLOP_TOP_K": "4",
    }
    run(env, "ingest")
    # Relative to the checkout (the cwd of every `slop` call here), as a reader would type it.
    fixture_eval = "tests/fixtures/evals/fixture-golden.yaml"
    run(
        env,
        "eval",
        "run",
        "-d",
        fixture_eval,
        "-n",
        "2",
        "-x",
        "lab01-baseline",
        "--note",
        "two fixture questions through the chain engine, before changing chunking",
    )

    seed_experiments(data / "runs")

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [SLOP, "serve", "--port", str(port)], cwd=ROOT, env=env, stdout=subprocess.DEVNULL
    )
    try:
        for _ in range(100):
            try:
                httpx.get(f"{base}/api/status", timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.3)
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except PlaywrightError as exc:
                sys.exit(f"headless Chromium is not installed (`make browser` installs it): {exc}")
            page = browser.new_page(viewport={"width": 1280, "height": 800}, color_scheme="dark")

            def shot(name: str) -> None:
                page.wait_for_load_state("networkidle")
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=str(args.out / f"{name}.png"), full_page=True)
                print(f"wrote {args.out / f'{name}.png'}")

            page.goto(base)
            for _ in range(3):
                page.fill("#question", QUESTION)
                page.keyboard.press("Enter")
                page.wait_for_selector("#result article[data-status]", timeout=LONG)
                if page.get_attribute("#result article", "data-status") == "answered":
                    break
            page.locator("button.cite").first.click()
            page.click('[data-tab="trace"]')
            shot("study")

            page.goto(f"{base}/compare")
            for engine in ("pydantic-ai", "lc-agent"):
                page.uncheck(f'input[name="engines"][value="{engine}"]')
            page.fill("#question", QUESTION)
            page.keyboard.press("Enter")
            page.wait_for_selector(".legend", timeout=LONG)
            shot("compare")

            page.goto(f"{base}/screener")
            page.click("#start-form button[type=submit]")
            page.wait_for_selector("#answer-form:not([hidden])", timeout=LONG)
            topic = page.locator(".qcard .tag").first.inner_text().strip()
            page.fill("#answer", ANSWERS.get(topic, ANSWERS["rag"]))
            page.keyboard.press("Control+Enter")
            page.wait_for_selector("[data-feedback]", timeout=LONG)
            page.wait_for_selector("#answer-form:not([hidden]), [data-summary]", timeout=LONG)
            chips = page.locator("[data-feedback] .pts button.cite")
            if chips.count():
                chips.first.click()  # show one rubric point's source, as a reader would
            shot("screener")

            page.goto(f"{base}/progress")
            shot("progress")
            for lab, status in ((1, "attempted"), (2, "done"), (4, "done")):
                httpx.put(f"{base}/api/curriculum/labs/{lab}", json={"status": status})
            page.goto(f"{base}/curriculum")
            page.locator("#lab-01 details.experiments summary").click()
            shot("curriculum")
            page.goto(f"{base}/evals")
            page.locator("tbody a").first.click()
            page.locator("details.case summary").first.click()
            shot("evals")
            page.goto(f"{base}/experiments")
            group = page.locator(".xgroup").first
            page.locator(".xgroup").nth(1).locator(".xruns").evaluate("d => d.open = false")
            group.locator('.pt[data-i="3"]').first.hover()
            shot("experiments")
            page.goto(f"{base}/system")
            page.wait_for_selector("#vram table, #vram .callout", timeout=30_000)
            shot("system")
            browser.close()
    finally:
        server.terminate()
        server.wait(10)
        shutil.rmtree(data, ignore_errors=True)
        if shutil.which("ollama"):
            from slop_academy.config import Settings

            s = Settings()
            for tag in (s.ollama_tag(s.chat.name), s.ollama_tag(s.embed_model)):
                subprocess.run(["ollama", "stop", tag], capture_output=True)


if __name__ == "__main__":
    main()
