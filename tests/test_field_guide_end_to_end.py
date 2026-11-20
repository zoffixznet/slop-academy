"""The end-to-end projects page of the field guide keeps the sections a field-guide page
promises, points at code that exists, and states the interval arithmetic it teaches correctly.

Every `path:Symbol` pointer must exist; every `SLOP_*` variable must be a setting; every lab it
sends the reader to must exist; the questions at the end come with answers. The half-widths it
quotes for a rate near 0.7 and the paired example are recomputed here, so an edit that changes
a figure has to change the arithmetic with it."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from slop_academy.config import Settings
from test_field_guide_whole import environment_names
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
PAGE = GUIDE / "end-to-end-projects.md"
CITE_RE = re.compile(r"`((?:src|tests|evals|docs|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`")
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]
SUBSECTIONS = [
    "### Scope: one user, one task, one number",
    "### How big the eval set has to be",
    "### What goes into the set",
    "### Drafted cases and what they miss",
    "### Error analysis before the change",
    "### The write-up",
]


@pytest.fixture(scope="module")
def text() -> str:
    return PAGE.read_text(encoding="utf-8")


def test_sections_in_order(text):
    assert [line for line in text.splitlines() if line.startswith("## ")] == SECTIONS
    concept = text.partition("## The concept")[2].partition("\n## ")[0]
    assert [line for line in concept.splitlines() if line.startswith("### ")] == SUBSECTIONS


def test_questions_have_answers(text):
    part = text.partition("## Questions you should be able to answer")[2]
    bullets = re.split(r"\n(?=- )", part.strip())
    assert len(bullets) >= 10
    for bullet in bullets:
        flat = " ".join(bullet.split())
        assert re.fullmatch(r"- \*\*[^*]+\?\*\* \S.{40,}", flat), flat[:80]


def test_pointers_resolve(text):
    cites = CITE_RE.findall(text)
    assert sum(1 for _, symbol in cites if symbol) >= 10
    missing = []
    for rel, symbol in cites:
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
        elif symbol and path.suffix == ".py" and not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, missing


def test_settings_named_exist(text):
    fields = {name.upper() for name in Settings.model_fields} | environment_names()
    named = set(re.findall(r"\bSLOP_([A-Z0-9_]+)\b", text))
    assert {"TOPIC_SCOPE", "CORPUS_MANIFEST", "DATA_DIR", "ANSWER_PROMPT"} <= named
    assert named <= fields, sorted(named - fields)


def test_labs_named_exist(text):
    labs = set(re.findall(r"\b[Ll]abs? (\d{2})\b", text))
    assert "68" in labs
    for n in labs:
        assert list((ROOT / "docs" / "labs").glob(f"{n}-*.md")), n


def test_metrics_named_are_the_reports(text):
    from slop_academy.evals.report import GOLDEN_COLUMNS, REDTEAM_COLUMNS

    known = {key for key, _, _ in GOLDEN_COLUMNS + REDTEAM_COLUMNS}
    for name in ("coverage", "hit@5", "refusal_correct", "citations_valid", "not_blocked"):
        assert name in known and f"`{name}`" in text, name
    assert "`verdict_match`" in text


def half_width(p: float, n: int) -> float:
    return 1.96 * math.sqrt(p * (1 - p) / n)


def test_the_half_widths_quoted_are_the_normal_approximation(text):
    concept = " ".join(text.partition("### How big the eval set has to be")[2].split())
    for n, quoted in ((40, "0.14"), (60, "0.12"), (100, "0.09"), (160, "0.07")):
        assert f"{half_width(0.7, n):.2f}" == quoted, n
        assert f"±{quoted} on {n}" in concept or f"±{quoted}\non {n}" in concept, n


def test_the_paired_example_is_what_the_bootstrap_gives():
    from slop_academy.evals.stats import paired_bootstrap

    before = {f"c{i}": 1.0 if i >= 6 and i < 8 else 0.0 for i in range(40)}
    after = {k: v for k, v in before.items()}
    for i in range(6):
        after[f"c{i}"] = 1.0  # six fail -> pass
    for i in (6, 7):
        after[f"c{i}"] = 0.0  # two pass -> fail
    delta = paired_bootstrap(before, after, resamples=4000, seed=1)
    assert round(delta.mean, 2) == 0.10
    assert 0.11 <= (delta.hi - delta.lo) / 2 <= 0.15  # "still about ±0.13"


def test_the_one_in_ten_flip_example_needs_about_150_cases():
    up, down = 0.075, 0.025  # one case in ten flips, three the right way for each wrong one
    mean = up - down
    var = (up + down) - mean**2
    assert math.isclose(mean, 0.05)
    assert 140 <= (1.96 / 0.05) ** 2 * var <= 160


def test_the_lab_and_the_neighbouring_pages_link_here():
    for page in (GUIDE / "evals.md", GUIDE / "guardrails-and-safety.md"):
        assert "](end-to-end-projects.md" in page.read_text(encoding="utf-8"), page.name
    lab = ROOT / "docs" / "labs" / "68-capstone.md"
    assert "](../field-guide/end-to-end-projects.md)" in lab.read_text(encoding="utf-8")
