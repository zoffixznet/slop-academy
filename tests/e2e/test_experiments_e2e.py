"""The Experiments screen in a real browser over the eval runs already recorded in your data
dir. Nothing is run against a model: the recorded reports are copied into a temporary data dir
and served from there, so your own data is only read. Skips when fewer than two named runs
share an engine and dataset (nothing to chart yet)."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import httpx
import pytest

from slop_academy.config import Settings
from slop_academy.evals.experiments import read_record

from .conftest import CONTRAST_JS, ROOT, _free_port

REPORTS = ("report.json", "compare.json", "experiment.json")

# Every chart text and mark colour against the card behind it.
SVG_CONTRAST_JS = """
() => {
  const rgb = (c) => c.match(/\\d+(\\.\\d+)?/g).slice(0, 3).map(Number);
  const lum = ([r, g, b]) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v/12.92 : ((v+0.055)/1.055) ** 2.4; };
    return 0.2126*f(r) + 0.7152*f(g) + 0.0722*f(b); };
  const ratio = (a, b) => { const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };
  const card = rgb(getComputedStyle(document.querySelector('.xgroup')).backgroundColor);
  return [...document.querySelectorAll('.xchart text')].map((t) => ratio(rgb(getComputedStyle(t).fill), card))
    .filter((r) => r < 7).map((r) => r.toFixed(2));
}
"""


def _named(run: Path) -> str | None:
    rec = read_record(run)
    if rec is None and (run / "report.json").exists():
        import json

        rec = json.loads((run / "report.json").read_text(encoding="utf-8")).get("experiment")
    return (rec or {}).get("name")


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    source = Settings().runs_dir
    runs = [p for p in sorted(source.iterdir()) if p.is_dir()] if source.is_dir() else []
    named = [p for p in runs if any((p / f).exists() for f in REPORTS[:2]) and _named(p)]
    if len(named) < 2:
        pytest.skip(f"fewer than two named eval runs under {source}")
    data = tmp_path_factory.mktemp("experiments-data")
    for run in named:
        dest = data / "runs" / run.name
        dest.mkdir(parents=True)
        for f in REPORTS:
            if (run / f).exists():
                shutil.copy2(run / f, dest / f)
    env = {**os.environ, "SLOP_DATA_DIR": str(data)}
    port = _free_port()
    srv = subprocess.Popen(
        [str(ROOT / "slop"), "serve", "--port", str(port)],
        env=env,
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
    history = httpx.get(f"{base}/api/experiments", timeout=30).json()
    if not any(len(g["points"]) >= 2 for g in history["groups"]):
        srv.terminate()
        pytest.skip("no engine and dataset has two named runs yet")
    yield {"url": base, "history": history}
    srv.terminate()
    srv.wait(10)


def test_experiments_chart_filter_and_drill_down(recorded, page):
    base, history = recorded["url"], recorded["history"]
    page.goto(f"{base}/experiments")
    charted = [g for g in history["groups"] if len(g["points"]) >= 2]
    assert page.locator(".xgroup").count() == len(charted)
    assert page.locator(".xgroup .xchart svg").count() >= len(charted)

    # Filter to the lab with the most named runs from its chip.
    prefixes = Counter(
        p
        for g in history["groups"]
        for pt in g["points"]
        for p in history["prefixes"]
        if pt["experiment"].lower().startswith(p)
    )
    if prefixes:
        prefix = prefixes.most_common(1)[0][0]
        page.click(f'.xchips a:text-is("{prefix}")')
        page.wait_for_url(f"**/experiments?prefix={prefix}")
        # textContent, not innerText: a group with more than eight runs starts collapsed, and
        # Chromium reports an empty innerText for content inside a closed <details>.
        names = [
            n.strip()
            for n in page.locator(".xtable tbody tr td:nth-child(2) a").all_text_contents()
        ]
        assert names and all(n.lower().startswith(prefix) for n in names)
        assert page.get_attribute(f'.xchips a:text-is("{prefix}")', "aria-current") == "true"
        if not page.locator(".xgroup").count():
            page.goto(f"{base}/experiments")

    # Hover a point: the same run lights up in the table, with a tooltip; click opens the run.
    group = page.locator(".xgroup").first
    point = group.locator(".pt").last
    i = point.get_attribute("data-i")
    point.hover()
    assert page.locator(".xtip").is_visible()
    assert point.get_attribute("data-name") in page.inner_text(".xtip")
    assert group.locator(f'tbody tr[data-i="{i}"].on').count() == 1
    href = point.get_attribute("href")
    point.click()
    page.wait_for_url(f"**{href}")
    run = href.split("/evals/")[1].split("#")[0]
    assert page.inner_text("h1") == run


@pytest.mark.parametrize("size", [(420, 900), (1280, 800), (1280, 1600)])
def test_experiments_contrast_and_layout(recorded, browser, size):
    ctx = browser.new_context(viewport={"width": size[0], "height": size[1]}, color_scheme="dark")
    page = ctx.new_page()
    try:
        page.goto(recorded["url"] + "/experiments")
        page.wait_for_load_state("networkidle")
        page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
        low = page.evaluate(CONTRAST_JS)
        assert not low, f"text under 7:1 contrast at {size}: {low[:5]}"
        low_svg = page.evaluate(SVG_CONTRAST_JS)
        assert not low_svg, f"chart text under 7:1 contrast at {size}: {low_svg[:5]}"
        overflow = page.evaluate("document.scrollingElement.scrollWidth - window.innerWidth")
        assert overflow <= 1, f"/experiments at {size} scrolls sideways by {overflow}px"
    finally:
        ctx.close()
