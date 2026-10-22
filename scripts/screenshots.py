"""Capture the README screenshots from the running web app.

Starts `slop serve` on a free port with the small fixture corpus in a temporary data dir, runs
a few real questions, a two-case eval and one screener round against the configured Ollama
models, marks a few labs on the curriculum, and saves full-page PNGs with headless Chromium.
Your own data dir is never touched.

    uv run python scripts/screenshots.py --out docs/assets
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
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

    data = Path(tempfile.mkdtemp(prefix="slop-shots-"))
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

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [SLOP, "serve", "--port", str(port)], env=env, stdout=subprocess.DEVNULL
    )
    try:
        for _ in range(100):
            try:
                httpx.get(f"{base}/api/status", timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.3)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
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
