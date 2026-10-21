"""The Curriculum screen in a real browser: mark a lab from the list without a reload, see an
experiment named after it, open the lab page, mark it done there, and check contrast and
layout of both pages."""

from __future__ import annotations

import json

import pytest

from .conftest import CONTRAST_JS

LAB_PAGE = "/docs/labs/01-tune-chunking-and-recall.md"


def test_curriculum_tracks_status_and_experiments(server, page):
    run = server["data"] / "runs" / "20260110-000000-chain-golden"
    run.mkdir(parents=True, exist_ok=True)
    report = {
        "engine": "chain",
        "label": "chain",
        "dataset": "golden",
        "kind": "golden",
        "created": "2026-01-10T00:00:00+00:00",
        "chat_model": "ollama:example",
        "summary": {"cases": 2, "faithfulness": 0.5, "errored": 0},
        "cases": [],
        "experiment": {"name": "lab01-chunk-800", "note": "smaller chunks"},
    }
    (run / "report.json").write_text(json.dumps(report))

    page.goto(f"{server['url']}/curriculum")
    row = page.locator("#lab-01")
    assert row.get_attribute("data-status") == "not-started"
    row.locator("details.experiments summary").click()
    assert "lab01-chunk-800" in row.inner_text()

    url_before = page.url
    page.click("#lab-01-attempted")
    page.wait_for_selector('#lab-01[data-status="attempted"]')
    assert page.url == url_before  # swapped in place, no navigation
    assert page.get_attribute("#lab-01-attempted", "aria-pressed") == "true"
    assert "Carry on with" in page.inner_text(".next-up")
    page.reload()
    assert page.get_attribute("#lab-01", "data-status") == "attempted"

    page.click("#lab-01 h3 a")
    page.wait_for_url(f"**{LAB_PAGE}")
    assert page.locator("article.prose h2#goal").count() == 1
    page.click("#lab-01-done")
    page.wait_for_url(f"**{LAB_PAGE}")
    assert page.get_attribute("#lab-01-done", "aria-pressed") == "true"
    page.click("text=Curriculum >> nth=0")
    assert page.get_attribute("#lab-01", "data-status") == "done"
    assert page.locator('#lab-01 a[href^="/docs/labs/solutions/"]').count() == 1


@pytest.mark.parametrize("size", [(420, 900), (1280, 800), (1280, 1600)])
def test_curriculum_contrast_and_layout(server, browser, size):
    ctx = browser.new_context(viewport={"width": size[0], "height": size[1]}, color_scheme="dark")
    page = ctx.new_page()
    try:
        for path in ("/curriculum", LAB_PAGE, "/docs/field-guide/evals.md"):
            page.goto(server["url"] + path)
            page.wait_for_load_state("networkidle")
            page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
            low = page.evaluate(CONTRAST_JS)
            assert not low, f"{path} at {size}: text under 7:1 contrast: {low[:5]}"
            overflow = page.evaluate("document.scrollingElement.scrollWidth - window.innerWidth")
            assert overflow <= 1, f"{path} at {size} scrolls sideways by {overflow}px"
    finally:
        ctx.close()
