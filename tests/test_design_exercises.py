"""The system-design exercises keep their shape and point at code that exists.

Each exercise page carries a constrained prompt, what a good answer must cover, the
trade-offs a strong candidate names, and how this repository's design relates, with
`path.py:Symbol` pointers into the code. Each solution note carries one worked design, the
alternatives, and the questions an interviewer would push on. Every pointer must resolve, so
a refactor that moves something fails here instead of leaving a page wrong.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "exercises" / "design"
EXERCISES = [
    ("01", "rag-service-for-a-team", "A RAG service for a 50-person team"),
    ("02", "evals-as-a-ci-gate", "Evals as a CI gate"),
    ("03", "guardrails-for-a-customer-agent", "A guardrail layer for a customer-facing agent"),
    ("04", "multi-tenant-vector-storage", "Multi-tenant vector storage"),
    ("05", "agent-platform-choice", "An agent platform choice across four frameworks"),
    ("06", "serving-on-a-fixed-gpu", "Cost-bounded serving on a fixed GPU"),
]
EXERCISE_SECTIONS = [
    "## The prompt",
    "## What a good answer must cover",
    "## Trade-offs a strong candidate names",
    "## How this repository's design relates",
]
SOLUTION_SECTIONS = [
    "## One worked design",
    "## Alternatives",
    "## Interviewer follow-ups",
]
SYMBOL_RE = re.compile(r"`((?:src|tests)/[\w./-]+\.py):([A-Za-z_][\w.]*)`")
PATH_RE = re.compile(r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+)`")
# A bold heading at the start of a paragraph; the text may wrap across lines.
BOLD_HEAD_RE = re.compile(r"^\*\*[^*]+?\*\*", re.MULTILINE)


def _name(entry: tuple[str, str, str]) -> str:
    return f"{entry[0]}-{entry[1]}"


def _section(text: str, heading: str) -> str:
    """The body of a `## ` section up to the next one."""
    start = text.index(heading) + len(heading)
    rest = text[start:]
    end = rest.find("\n## ")
    return rest if end < 0 else rest[:end]


def _pages() -> list[Path]:
    return [DOCS / f"{_name(e)}.md" for e in EXERCISES] + [
        DOCS / "solutions" / f"{_name(e)}.md" for e in EXERCISES
    ]


def test_index_lists_every_exercise_and_solution():
    index = (DOCS / "README.md").read_text(encoding="utf-8")
    for entry in EXERCISES:
        name = _name(entry)
        assert f"({name}.md)" in index, f"{name} is not linked from the design index"
        assert f"(solutions/{name}.md)" in index, f"{name} solution is not linked from the index"
    listed = sorted(p.stem for p in DOCS.glob("[0-9][0-9]-*.md"))
    assert listed == [_name(e) for e in EXERCISES], "pages on disk do not match the list"
    solutions = sorted(p.stem for p in (DOCS / "solutions").glob("[0-9][0-9]-*.md"))
    assert solutions == [_name(e) for e in EXERCISES]


@pytest.mark.parametrize("entry", EXERCISES, ids=_name)
def test_exercise_page_has_the_parts_in_order(entry):
    ident, _, title = entry
    text = (DOCS / f"{_name(entry)}.md").read_text(encoding="utf-8")
    assert text.splitlines()[0] == f"# Design {ident}: {title}"
    positions = [text.find(h + "\n") for h in EXERCISE_SECTIONS]
    missing = [h for h, p in zip(EXERCISE_SECTIONS, positions, strict=True) if p < 0]
    assert not missing, f"{_name(entry)}: missing {missing}"
    assert positions == sorted(positions), f"{_name(entry)}: sections out of order"
    prompt = _section(text, "## The prompt")
    assert "**Constraints.**" in prompt or "Constraints:" in prompt
    constraints = [line for line in prompt.splitlines() if line.startswith("- ")]
    assert len(constraints) >= 4, f"{_name(entry)}: fewer than four explicit constraints"
    for heading in EXERCISE_SECTIONS[1:3]:
        bullets = [line for line in _section(text, heading).splitlines() if line.startswith("- ")]
        assert len(bullets) >= 5, f"{_name(entry)}: {heading} needs at least five points"
    relates = _section(text, "## How this repository's design relates")
    assert len(SYMBOL_RE.findall(relates)) >= 6, f"{_name(entry)}: too few path:Symbol pointers"
    assert f"(solutions/{_name(entry)}.md)" in text, f"{_name(entry)}: no link to its solution"


@pytest.mark.parametrize("entry", EXERCISES, ids=_name)
def test_solution_note_has_the_parts_in_order(entry):
    ident, _, title = entry
    text = (DOCS / "solutions" / f"{_name(entry)}.md").read_text(encoding="utf-8")
    assert text.splitlines()[0] == f"# Design {ident} solution: {title}"
    positions = [text.find(h + "\n") for h in SOLUTION_SECTIONS]
    missing = [h for h, p in zip(SOLUTION_SECTIONS, positions, strict=True) if p < 0]
    assert not missing, f"{_name(entry)}: missing {missing}"
    assert positions == sorted(positions), f"{_name(entry)}: sections out of order"
    alternatives = _section(text, "## Alternatives")
    assert len(BOLD_HEAD_RE.findall(alternatives)) >= 3, (
        f"{_name(entry)}: name at least three alternatives"
    )
    follow_ups = BOLD_HEAD_RE.findall(_section(text, "## Interviewer follow-ups"))
    assert len(follow_ups) >= 5, f"{_name(entry)}: fewer than five follow-up questions"
    assert f"(../{_name(entry)}.md)" in text, f"{_name(entry)}: solution does not link back"


def test_every_symbol_pointer_resolves():
    missing = []
    total = 0
    for page in _pages():
        for rel, symbol in SYMBOL_RE.findall(page.read_text(encoding="utf-8")):
            total += 1
            path = ROOT / rel
            if not path.is_file():
                missing.append(f"{page.relative_to(ROOT)}: {rel} (no such file)")
            elif not symbol_exists(path, symbol):
                missing.append(f"{page.relative_to(ROOT)}: {rel}:{symbol}")
    assert total >= 6 * len(EXERCISES)
    assert not missing, "design exercises point at what does not exist:\n" + "\n".join(missing)


def test_every_path_pointer_exists():
    missing = []
    for page in [DOCS / "README.md", *_pages()]:
        for path in PATH_RE.findall(page.read_text(encoding="utf-8")):
            if not (ROOT / path.rstrip(".,:")).exists():
                missing.append(f"{page.relative_to(ROOT)}: {path}")
    assert not missing, "design exercises name missing files:\n" + "\n".join(missing)


def test_relative_links_resolve():
    broken = []
    for page in [DOCS / "README.md", *_pages()]:
        for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", page.read_text(encoding="utf-8")):
            if not (page.parent / target).exists():
                broken.append(f"{page.relative_to(ROOT)} -> {target}")
    assert not broken, "\n".join(broken)
