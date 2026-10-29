"""The streaming, context-engineering, cost-and-routing and judge-statistics pages of the
field guide point at code that exists and keep the sections a second-edition page promises.

A pointer is `path` or `path:Symbol` (dotted for methods and nested functions); every path
must exist and every symbol must be defined at that place in that file. Every `SLOP_*`
variable the pages name must be a setting, every `make` target a Makefile target (the
command parsing itself is `tests/test_docs_commands.py`), every lab a page sends the reader
to must exist, and each page must carry the sections readers are told to expect, in order,
with at least ten answered questions at the end.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from slop_academy.config import Settings
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
LABS = ROOT / "docs" / "labs"
PAGES = [
    GUIDE / f"{name}.md"
    for name in ("streaming", "context-engineering", "cost-and-routing", "judge-statistics")
]
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)
SETTING_RE = re.compile(r"`SLOP_([A-Z0-9_]+)(?:=[^`]*)?`")
TARGET_RE = re.compile(r"^([a-zA-Z0-9_-]+):", re.M)
LAB_RE = re.compile(r"\b[Ll]abs? (\d{2})\b|\[(\d{2})\]\(\.\./labs/")
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]


# The labs each page was written for.
SERVED = {
    "streaming": ["09-", "16-"],
    "context-engineering": ["35-"],
    "cost-and-routing": ["27-", "32-", "34-"],
    "judge-statistics": ["19-", "22-"],
}


def text(page: Path) -> str:
    return page.read_text(encoding="utf-8")


def before_you_start(lab: Path) -> str | None:
    """The lab's "Before you start" section, or None when the lab has none."""
    body = lab.read_text(encoding="utf-8")
    if "## Before you start" not in body:
        return None
    return body.split("## Before you start", 1)[1].split("\n## ", 1)[0]


def curriculum_guides() -> dict[int, list[str]]:
    plan = yaml.safe_load((LABS / "curriculum.yaml").read_text(encoding="utf-8"))
    return {e["lab"]: e.get("guide", []) for s in plan["levels"] for e in s.get("labs", [])}


def assert_served_labs_point_back(page: Path, prefixes: list[str]) -> None:
    guides = curriculum_guides()
    for prefix in prefixes:
        (lab,) = LABS.glob(f"{prefix}*.md")
        assert page.name in guides[int(prefix.rstrip("-"))], (
            f"curriculum lab {prefix} lacks {page.name}"
        )
        section = before_you_start(lab)
        if section is not None:
            assert f"../field-guide/{page.name}" in section, f"{lab.name} does not list {page.name}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_served_labs_point_back_at_the_page(page: Path):
    """Each lab the page serves lists it in the curriculum and, when the lab has a reading
    list, under "Before you start"."""
    assert_served_labs_point_back(page, SERVED[page.stem])


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_cited_paths_and_symbols_exist(page: Path):
    cites = CITE_RE.findall(text(page))
    assert sum(1 for _, sym in cites if sym) >= 10, f"{page.name} cites too few symbols"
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
    fields = {name.upper() for name in Settings.model_fields}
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
def test_labs_sent_to_exist(page: Path):
    numbers = {a or b for a, b in LAB_RE.findall(text(page))}
    assert numbers, f"{page.name} sends the reader to no lab"
    missing = sorted(n for n in numbers if not list(LABS.glob(f"{n}-*.md")))
    assert not missing, f"{page.name} names labs that do not exist: {missing}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_second_edition_sections_in_order(page: Path):
    body = text(page)
    positions = [body.find(f"\n{heading}\n") for heading in SECTIONS]
    missing = [h for h, p in zip(SECTIONS, positions, strict=True) if p < 0]
    assert not missing, f"{page.name} is missing {missing}"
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
