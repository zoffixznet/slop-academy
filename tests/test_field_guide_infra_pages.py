"""The VRAM budget, tracing and serving-layer pages of the field guide point at code that
exists and keep the sections a second-edition page promises.

A pointer is `path` or `path:Symbol` (dotted for methods and nested functions); every path
must exist and every symbol must be defined at that place in that file. Every `SLOP_*`
variable the pages name must be a setting, every `make` target a Makefile target (the
command parsing itself is `tests/test_docs_commands.py`), and each page must carry the
sections readers are told to expect, with at least ten questions at the end.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from slop_academy.config import Settings
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
PAGES = [GUIDE / "vram-budget.md", GUIDE / "tracing.md", GUIDE / "serving-layer.md"]
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)
SETTING_RE = re.compile(r"`SLOP_([A-Z0-9_]+)(?:=[^`]*)?`")
TARGET_RE = re.compile(r"^([a-zA-Z0-9_-]+):", re.M)
# Read by `slop_home()` before `Settings` exists, so it is not a field.
ENV_ONLY = {"HOME"}
REQUIRED_SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## In production",
    "## Common mistakes",
    "## How to debug it",
    "## Questions you should be able to answer",
]
# The serving-layer page opens with the app's shape rather than a concept section.
SECTIONS = {
    "serving-layer.md": [s for s in REQUIRED_SECTIONS if "concept" not in s and "repo" not in s]
}


def text(page: Path) -> str:
    return page.read_text(encoding="utf-8")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_cited_paths_and_symbols_exist(page: Path):
    cites = CITE_RE.findall(text(page))
    assert sum(1 for _, sym in cites if sym) >= 5, f"{page.name} cites too few symbols"
    missing = []
    for rel, symbol in cites:
        path = ROOT / rel.rstrip(".,:")
        if not path.exists():
            missing.append(f"{rel} (no such file)")
        elif symbol and not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, f"{page.name} points at what does not exist:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_named_settings_exist(page: Path):
    fields = {name.upper() for name in Settings.model_fields} | ENV_ONLY
    named = set(SETTING_RE.findall(text(page)))
    assert named, f"{page.name} names no SLOP_ setting"
    unknown = sorted(n for n in named if n not in fields)
    assert not unknown, f"{page.name} names settings that do not exist: {unknown}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_make_targets_exist(page: Path):
    targets = set(TARGET_RE.findall((ROOT / "Makefile").read_text(encoding="utf-8")))
    named = set(re.findall(r"`make ([a-zA-Z0-9_-]+)", text(page)))
    assert named <= targets, f"{page.name}: {sorted(named - targets)}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_second_edition_sections_in_order(page: Path):
    body = text(page)
    wanted = SECTIONS.get(page.name, REQUIRED_SECTIONS)
    positions = [body.find(f"\n{heading}\n") for heading in wanted]
    assert all(p >= 0 for p in positions), f"{page.name} is missing {wanted[positions.index(-1)]}"
    assert positions == sorted(positions), f"{page.name}: sections out of order"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_at_least_ten_answered_questions(page: Path):
    questions = text(page).split("\n## Questions you should be able to answer\n")[1]
    items = re.findall(r"^- \*\*(.+?)\*\*\s+(.+?)(?=^- \*\*|\Z)", questions, re.M | re.S)
    assert len(items) >= 10, f"{page.name} has {len(items)} questions"
    for question, answer in items:
        assert question.rstrip().endswith("?"), question
        assert len(answer.split()) >= 15, f"answer too short: {question}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_relative_links_resolve(page: Path):
    broken = [
        target
        for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", text(page))
        if not (page.parent / target).exists()
    ]
    assert not broken, f"{page.name}: {broken}"
