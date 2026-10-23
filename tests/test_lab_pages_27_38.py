"""Labs 27 to 38 keep the section layout of the earlier labs, and the pointers in their
reading lists resolve: every linked page exists, every `#anchor` is a heading of the page it
points at, every "quoted phrase" in a reading-list bullet appears verbatim in a page the
bullet links to (so a renamed section is caught), every reading-guide item or question number
a lab cites exists in that guide, and every backticked `name()` call form is defined in this
repository or is one of the library calls listed below."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LABS = sorted(
    p for p in (ROOT / "docs" / "labs").glob("[0-9][0-9]-*.md") if 27 <= int(p.name[:2]) <= 38
)
SECTIONS = [
    "Goal",
    "Before you start",
    "Background",
    "Where to work",
    "Hints",
    "Eval command",
    "Stretch goal",
    "Checkpoint questions",
]
LINK_RE = re.compile(r"\]\((?!https?:)([^)#]+)(?:#([^)]+))?\)")
QUOTED_RE = re.compile(r'"([^"\n]+)"')
CODE_RE = re.compile(r"`[^`\n]*`")
GUIDE_LINK_RE = re.compile(r"\]\(\.\./field-guide/reading-the-source/([\w-]+)\.md\)")
NUMBERS_RE = re.compile(r"\b(items?|questions?)\s+(\d+(?:(?:,\s*|\s+and\s+)\d+)*)")
GUIDES = ROOT / "docs" / "field-guide" / "reading-the-source"
CALL_RE = re.compile(r"`(?:[\w.]+\.)?(\w+)\(\)`|`\w+(?:\.\w+)*\.(\w+)\(")
# Calls into installed libraries that a lab names in call form.
LIBRARY_CALLS = {"interrupt", "replace"}  # langgraph.types.interrupt, dataclasses.replace


def github_anchor(heading: str) -> str:
    return re.sub(r"[^\w\s-]", "", heading.strip().lower()).replace(" ", "-")


def anchors(page: Path) -> set[str]:
    text = page.read_text(encoding="utf-8")
    return {github_anchor(h) for h in re.findall(r"^#{1,6} (.+)$", text, re.M)}


def section(text: str, name: str) -> str:
    m = re.search(rf"^## {re.escape(name)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert m, name
    return m.group(1)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def flat(text: str) -> str:
    """Code spans dropped (line by line, so a stray backtick cannot swallow a paragraph), then
    whitespace collapsed: a quoted heading that wraps in a bullet, or contains a code span,
    compares the same way as the page's own heading."""
    return " ".join(CODE_RE.sub("", text).split())


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_sections_in_order(lab: Path):
    found = re.findall(r"^## (.+)$", read(lab), re.M)
    assert [s for s in found if s in SECTIONS] == SECTIONS


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_links_and_anchors_resolve(lab: Path):
    broken = []
    for target, anchor in LINK_RE.findall(read(lab)):
        page = (lab.parent / target).resolve()
        if not page.exists():
            broken.append(target)
        elif anchor and anchor not in anchors(page):
            broken.append(f"{target}#{anchor}")
    assert not broken, broken


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_reading_list_quotes_name_real_sections(lab: Path):
    missing = []
    bullets = re.split(r"\n(?=- )", section(read(lab), "Before you start").strip())
    for bullet in bullets:
        pages = [(lab.parent / t).resolve() for t, _ in LINK_RE.findall(bullet)]
        texts = [flat(read(p)) for p in pages if p.is_file()]
        for phrase in QUOTED_RE.findall(flat(bullet)):
            if not any(phrase in t for t in texts):
                missing.append(f"{bullet[:50]!r}: {phrase!r}")
    assert not missing, "\n".join(missing)


def guide_count(guide: str, kind: str) -> int:
    heading = "## Reading order" if kind.startswith("item") else "## Questions to answer"
    part = read(GUIDES / f"{guide}.md").partition(heading)[2].partition("\n## ")[0]
    return len(re.findall(r"^\d+\. ", part, re.M))


def test_reading_guide_item_numbers_exist():
    """`[Ollama](...ollama.md), items 1 and 2 ... and question 3` names entries of that guide's
    numbered lists; a renumbered guide would otherwise send the reader to the wrong file."""
    refs, bad = 0, []
    for lab in LABS:
        text = read(lab)
        links = list(GUIDE_LINK_RE.finditer(text))
        for i, link in enumerate(links):
            end = links[i + 1].start() if i + 1 < len(links) else len(text)
            segment = text[link.end() : end].split("\n- ")[0]
            for kind, numbers in NUMBERS_RE.findall(segment):
                for n in re.findall(r"\d+", numbers):
                    refs += 1
                    if int(n) > guide_count(link.group(1), kind):
                        bad.append(f"{lab.name}: {link.group(1)} {kind} {n}")
    assert refs >= 10 and not bad, bad


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_checkpoint_questions_are_numbered(lab: Path):
    numbers = re.findall(r"^(\d+)\. ", section(read(lab), "Checkpoint questions"), re.M)
    assert 2 <= len(numbers) <= 3 and numbers == [str(i) for i in range(1, len(numbers) + 1)]


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_eval_commands_name_the_lab(lab: Path):
    """Named experiments carry the lab's number, so `slop eval history -p labNN-` and the
    Curriculum screen find them."""
    block = section(read(lab), "Eval command")
    names = re.findall(r"-x (\S+)", block)
    assert names == [] or all(n.startswith(f"lab{lab.name[:2]}-") for n in names), names


def test_call_forms_are_defined():
    source = "\n".join(
        read(p) for d in ("src", "tests", "scripts") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = {
        m.group(1) or m.group(2)
        for m in re.finditer(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M)
    }
    defined |= set(re.findall(r"self\.(\w+)\s*[:=]", source))
    missing = []
    for lab in LABS:
        names = {a or b for a, b in CALL_RE.findall(read(lab))}
        missing += [f"{lab.name}: {n}()" for n in sorted(names - defined - LIBRARY_CALLS)]
    assert not missing, "\n".join(missing)
