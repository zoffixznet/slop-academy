"""Browser tests: headless Chromium against a real `slop serve`, the fixture corpus in a
temporary data dir, and a real Ollama server. Run with `make e2e`; they skip with the reason
when Ollama, the models or the browser are missing. The accessibility audit
(test_a11y_e2e.py) is the exception: it fakes the models and needs only the browser."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import httpx
import pytest

from slop_academy.config import Settings

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_MANIFEST = ROOT / "tests" / "fixtures" / "corpus" / "sources.yaml"


def pytest_collection_modifyitems(items):
    here = Path(__file__).parent
    for item in items:
        if here in Path(item.fspath).parents:
            item.add_marker(pytest.mark.e2e)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def e2e_env(tmp_path_factory) -> dict[str, str]:
    settings = Settings()
    try:
        tags = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5).json()["models"]
    except Exception as exc:
        pytest.skip(f"Ollama is not reachable at {settings.ollama_base_url}: {exc}")
    names = {m["name"] for m in tags} | {m["name"].removesuffix(":latest") for m in tags}
    needed = [settings.ollama_tag(settings.chat.name), settings.ollama_tag(settings.embed_model)]
    missing = [m for m in needed if m not in names]
    if missing:
        pytest.skip(f"models not available: {', '.join(missing)} (run `make models`)")
    data = tmp_path_factory.mktemp("e2e-data")
    return {
        **os.environ,
        "SLOP_DATA_DIR": str(data),
        "SLOP_CORPUS_MANIFEST": str(FIXTURE_MANIFEST),
        "SLOP_TOP_K": "4",
    }


@pytest.fixture(scope="session")
def server(e2e_env):
    proc = subprocess.run(
        [str(ROOT / "slop"), "ingest"], env=e2e_env, capture_output=True, text=True, timeout=600
    )
    assert proc.returncode == 0, proc.stderr
    port = _free_port()
    srv = subprocess.Popen(
        [str(ROOT / "slop"), "serve", "--port", str(port)],
        env=e2e_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/api/status", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.3)
    else:
        srv.kill()
        pytest.fail(f"server did not start: {srv.stderr.read() if srv.stderr else ''}")
    yield {"url": base, "data": Path(e2e_env["SLOP_DATA_DIR"]), "env": e2e_env}
    srv.terminate()
    srv.wait(10)
    settings = Settings()
    if shutil.which("ollama"):
        for tag in (
            settings.ollama_tag(settings.chat.name),
            settings.ollama_tag(settings.embed_model),
        ):
            subprocess.run(["ollama", "stop", tag], capture_output=True, timeout=30)


@pytest.fixture(scope="session")
def browser():
    from playwright.sync_api import Error, sync_playwright

    with sync_playwright() as p:
        try:
            b = p.chromium.launch(headless=True)
        except Error as exc:
            pytest.skip(
                f"headless Chromium is not installed (`uv run playwright install chromium`): {exc}"
            )
        yield b
        b.close()


@pytest.fixture
def page(browser):
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, color_scheme="dark")
    pg = ctx.new_page()
    yield pg
    ctx.close()


# Every visible text node's colour against the first opaque background behind it.
CONTRAST_JS = """
() => {
  const parse = (c) => { const m = c.match(/rgba?\\(([^)]+)\\)/); if (!m) return null;
    const p = m[1].split(',').map(Number); return {r:p[0], g:p[1], b:p[2], a: p.length > 3 ? p[3] : 1}; };
  const lum = ({r,g,b}) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v/12.92 : ((v+0.055)/1.055) ** 2.4; };
    return 0.2126*f(r) + 0.7152*f(g) + 0.0722*f(b); };
  const bg = (el) => { for (let e = el; e; e = e.parentElement) { const c = parse(getComputedStyle(e).backgroundColor);
    if (c && c.a > 0.9) return c; } return {r:255,g:255,b:255,a:1}; };
  const bad = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode; const el = node.parentElement;
    if (!node.textContent.trim() || !el || el.closest('svg,template,[hidden]')) continue;
    const r = el.getBoundingClientRect(); const cs = getComputedStyle(el);
    if (!r.width || !r.height || cs.visibility === 'hidden' || cs.display === 'none') continue;
    const fg = parse(cs.color); const b = bg(el);
    const [hi, lo] = [lum(fg), lum(b)].sort((x, y) => y - x);
    const ratio = (hi + 0.05) / (lo + 0.05);
    if (ratio < 7) bad.push(`${ratio.toFixed(2)} "${node.textContent.trim().slice(0, 40)}"`);
  }
  return bad;
}
"""
