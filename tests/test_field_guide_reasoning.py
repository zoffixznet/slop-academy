"""The reasoning-models page of the field guide keeps the sections a field-guide page
promises, points at code that exists, and still describes the code the way it behaves.

Every `path` or `path:Symbol` pointer must exist; every `SLOP_*` variable must be a setting;
every lab it sends the reader to must exist; the mode table must match what
`ollama_think()` and `openai_reasoning_effort()` return; and the pages the guide routes
readers through (cost and routing, and the three framework pages that build the models) must
link to it. The questions at the end come with answers, at least ten of them."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from slop_academy import llm
from slop_academy.config import Reasoning, Settings
from test_field_guide_whole import environment_names
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
PAGE = GUIDE / "reasoning-models.md"
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]


@pytest.fixture(scope="module")
def text() -> str:
    return PAGE.read_text(encoding="utf-8")


def test_sections_in_order(text):
    found = [line for line in text.splitlines() if line.startswith("## ")]
    assert found == SECTIONS


def test_questions_have_answers(text):
    part = text.partition("## Questions you should be able to answer")[2]
    bullets = re.split(r"\n(?=- )", part.strip())
    assert len(bullets) >= 10
    for bullet in bullets:
        flat = " ".join(bullet.split())
        assert re.fullmatch(r"- \*\*[^*]+\?\*\* \S.{40,}", flat), flat[:80]


def test_pointers_resolve(text):
    missing = []
    for rel, symbol in CITE_RE.findall(text):
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
        elif symbol and path.suffix == ".py" and not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, missing


def test_settings_named_exist(text):
    fields = {name.upper() for name in Settings.model_fields} | environment_names()
    named = set(re.findall(r"\bSLOP_([A-Z0-9_]+)\b", text))
    assert named and named <= fields, sorted(named - fields)


def test_labs_named_exist(text):
    numbers = set(re.findall(r"\b[Ll]abs? (\d{2})\b|\[(\d{2})\]\(\.\./labs/", text))
    labs = {a or b for a, b in numbers}
    assert "61" in labs
    for n in labs:
        assert list((ROOT / "docs" / "labs").glob(f"{n}-*.md")), n


def test_the_mode_table_matches_the_code(text):
    rows = {
        m.group(1): (m.group(2), m.group(3), m.group(4))
        for m in re.finditer(r"^\| `(\w+)` \| ([^|]+) \| ([^|]+) \| ([^|]+) \|$", text, re.M)
    }
    shown = {"False": "`false`", "True": "`true`", "None": "not sent"}
    for mode in ("off", "on", "unset"):
        think, effort, adk = (cell.strip() for cell in rows[mode])
        assert think == adk == shown[str(llm.ollama_think(mode))], mode
        want = llm.openai_reasoning_effort(mode)
        assert (effort == "not sent") if want is None else effort.startswith(f'`"{want}"`')
    levels = [m for m in Reasoning.__args__ if m not in ("off", "on", "unset")]
    assert levels == ["low", "medium", "high"]
    assert all(llm.ollama_think(m) == llm.openai_reasoning_effort(m) == m for m in levels)


@pytest.mark.parametrize(
    "page", ["cost-and-routing.md", "langchain.md", "pydantic-ai.md", "google-adk.md"]
)
def test_the_pages_that_build_or_price_models_link_here(page):
    assert "](reasoning-models.md" in (GUIDE / page).read_text(encoding="utf-8")
