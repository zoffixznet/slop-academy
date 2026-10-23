"""The PydanticAI, Google ADK, evals and guardrails field-guide pages keep their structure,
point at code that exists, and answer at least ten questions each.

Every `path.py:Symbol` pointer must name a symbol defined in that file (nested names resolve
the way tests/test_walkthroughs.py resolves them), every `SLOP_*` setting named must be a
`Settings` field, and every lab or exercise a page sends the reader to must exist.
"""

import re
from pathlib import Path

import pytest

from slop_academy.config import Settings
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
PAGES = [
    GUIDE / f"{name}.md" for name in ("pydantic-ai", "google-adk", "evals", "guardrails-and-safety")
]
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Design trade-offs and alternatives",
    "## Gotchas actually hit in this codebase",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]
SYMBOL_RE = re.compile(r"`((?:src|tests)/[\w./-]+\.py):([A-Za-z_][\w.]*)`")
SETTING_RE = re.compile(r"\bSLOP_([A-Z0-9_]+)\b")
LAB_RE = re.compile(r"\b[Ll]abs? (\d{2})\b")
EXERCISE_RE = re.compile(r"\b([Rr]eview )?[Ee]xercises? (\d{2})\b")
QUESTION_RE = re.compile(r"^- \*\*([^*]+)\*\*(.*)$", re.M)


def text(page: Path) -> str:
    return page.read_text(encoding="utf-8")


def questions(page: Path) -> str:
    return text(page).partition("## Questions you should be able to answer\n")[2]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_sections_are_present_in_order(page: Path):
    body = text(page)
    positions = [body.find(f"\n{heading}\n") for heading in SECTIONS]
    missing = [h for h, p in zip(SECTIONS, positions, strict=True) if p < 0]
    assert not missing, f"{page.name}: missing {missing}"
    assert positions == sorted(positions), f"{page.name}: sections out of order"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_at_least_ten_questions_each_with_an_answer(page: Path):
    found = QUESTION_RE.findall(questions(page))
    assert len(found) >= 10, f"{page.name}: {len(found)} questions"
    unanswered = [q for q, rest in found if not rest.strip() and q.strip().endswith("?")]
    # A question may wrap onto the next line; only a bullet that ends at the bold text with
    # nothing after it on that line and no continuation line is unanswered.
    body = questions(page)
    for q in unanswered:
        after = body.partition(f"**{q}**")[2].split("\n", 2)
        assert len(after) > 1 and after[1].startswith("  "), f"{page.name}: no answer for {q!r}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_mistakes_debugging_and_production_sections_have_substance(page: Path):
    body = text(page)
    for heading in ("## Common mistakes", "## How to debug it", "## In production"):
        section = body.partition(f"\n{heading}\n")[2].partition("\n## ")[0]
        bullets = re.findall(r"^- \*\*", section, re.M)
        assert len(bullets) >= 5, f"{page.name}: {heading} has {len(bullets)} points"


def test_every_symbol_pointer_resolves():
    missing = []
    for page in PAGES:
        for rel, symbol in SYMBOL_RE.findall(text(page)):
            path = ROOT / rel
            if not path.is_file():
                missing.append(f"{page.name}: {rel} (no such file)")
            elif not symbol_exists(path, symbol):
                missing.append(f"{page.name}: {rel}:{symbol}")
    assert not missing, "\n".join(missing)


def test_every_pointer_section_has_symbol_pointers():
    for page in PAGES:
        body = text(page)
        section = body.partition("\n## Common mistakes\n")[2].partition("\n## ")[0]
        assert len(SYMBOL_RE.findall(section)) >= 2, f"{page.name}: too few pointers"


def test_every_setting_named_is_a_settings_field():
    fields = set(Settings.model_fields)
    unknown = sorted(
        {
            f"{page.name}: SLOP_{name}"
            for page in PAGES
            for name in SETTING_RE.findall(text(page))
            if name.lower() not in fields
        }
    )
    assert not unknown, "\n".join(unknown)


def test_every_lab_and_exercise_mentioned_exists():
    missing = []
    for page in PAGES:
        body = text(page)
        for number in LAB_RE.findall(body):
            if not list((ROOT / "docs" / "labs").glob(f"{number}-*.md")):
                missing.append(f"{page.name}: lab {number}")
        for review, number in EXERCISE_RE.findall(body):
            folder = ROOT / "docs" / "exercises" / ("review" if review else "")
            if not list(folder.glob(f"{number}-*.md")):
                missing.append(f"{page.name}: {'review ' if review else ''}exercise {number}")
    assert not missing, "\n".join(missing)
