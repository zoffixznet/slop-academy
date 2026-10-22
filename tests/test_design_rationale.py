"""The design rationale covers every major choice and points at code that exists.

Each section names the problem, the choice, the alternatives, the trade-off and where the code
shows it. Every `path.py:Symbol` pointer must name a symbol defined in that file, and every
plain path must exist, so a refactor that moves something fails here instead of leaving the
page wrong.
"""

import re
from pathlib import Path

import pytest

from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "design-rationale.md"
CHOICES = [
    "The shared Engine interface",
    "One retriever for every framework",
    "Qdrant embedded versus server",
    "Hybrid retrieval with fusion",
    "Validated outputs with bounded retries",
    "Mechanically checked citations",
    "The guardrail layer and each framework's hook points",
    "pydantic-evals with intervals and paired diffs",
    "Named experiments",
    "The VRAM budget and derived model tags",
    "Tracing",
    "The job queue in the web app",
    "The repository as its own corpus",
    "Labs left unsolved",
]
PARTS = [
    "Problem.",
    "Choice.",
    "Alternatives considered.",
    "Trade-off accepted.",
    "Where the code shows it.",
]
SYMBOL_RE = re.compile(r"`((?:src|tests)/[\w./-]+\.py):([A-Za-z_][\w.]*)`")
PATH_RE = re.compile(r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+)`")


def sections() -> dict[str, str]:
    text = PAGE.read_text(encoding="utf-8")
    out = {}
    for block in text.split("\n## ")[1:]:
        title, _, body = block.partition("\n")
        out[title.strip()] = body
    return out


def where(body: str) -> str:
    return body.partition("**Where the code shows it.**")[2]


def test_every_choice_has_a_section_in_order():
    titles = [t for t in sections() if t in CHOICES]
    assert titles == CHOICES


@pytest.mark.parametrize("choice", CHOICES)
def test_every_section_has_all_five_parts_in_order(choice: str):
    body = sections()[choice]
    positions = [body.find(f"**{part}**") for part in PARTS]
    assert all(p >= 0 for p in positions), f"{choice}: missing {PARTS[positions.index(-1)]}"
    assert positions == sorted(positions), f"{choice}: parts out of order"


@pytest.mark.parametrize("choice", CHOICES)
def test_every_section_points_at_code(choice: str):
    pointers = SYMBOL_RE.findall(where(sections()[choice]))
    assert len(pointers) >= 2, f"{choice}: needs at least two path:Symbol pointers"


def test_every_symbol_pointer_resolves():
    text = PAGE.read_text(encoding="utf-8")
    pointers = SYMBOL_RE.findall(text)
    assert len(pointers) >= 2 * len(CHOICES)
    missing = []
    for rel, symbol in pointers:
        path = ROOT / rel
        if not path.is_file():
            missing.append(f"{rel} (no such file)")
        elif not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, "design-rationale.md points at what does not exist:\n" + "\n".join(missing)


def test_every_path_pointer_exists():
    text = PAGE.read_text(encoding="utf-8")
    missing = [p for p in PATH_RE.findall(text) if not (ROOT / p.rstrip(".,:")).exists()]
    assert not missing, "design-rationale.md names missing files:\n" + "\n".join(missing)


def test_contents_links_resolve():
    text = PAGE.read_text(encoding="utf-8")
    anchors = {re.sub(r"[^\w\s-]", "", title.lower()).replace(" ", "-") for title in sections()}
    links = re.findall(r"\]\(#([^)]+)\)", text)
    assert len(links) >= len(CHOICES)
    assert not [link for link in links if link not in anchors]
