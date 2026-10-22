"""The failure-modes catalogue covers the modes it promises and points at code that exists.

Each mode is a numbered `##` section with a real example, a frequency, what pushes back and
where to work on it. Code is cited as `path` (`symbol`, `symbol`); every symbol must be
defined somewhere in that file, so a rename that would leave the page pointing at nothing
fails here. In-page anchors in the summary table must resolve.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "field-guide" / "failure-modes.md"
TEXT = PAGE.read_text(encoding="utf-8")
SECTIONS = dict(re.findall(r"^## \d+\. ([^\n]+)\n(.*?)(?=^## |\Z)", TEXT, re.MULTILINE | re.DOTALL))
REQUIRED = [
    "unfounded citations",
    "paraphrased quotes",
    "refusal when an answer existed",
    "answering when it should refuse",
    "tool not called",
    "malformed structured output",
    "judge optimism",
    "prompt-injection misses",
    "over-blocking",
    "multi-hop",
    "latency outliers",
]
POINTER_RE = re.compile(r"`(src/[\w/.-]+\.py)`\s*\(((?:`\w+`(?:,\s*)?)+)\)")


def github_anchor(heading: str) -> str:
    return re.sub(r"[^\w\s-]", "", heading.strip().lower()).replace(" ", "-")


def defined_names(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def test_every_required_mode_has_a_section():
    titles = [t.lower() for t in SECTIONS]
    missing = [m for m in REQUIRED if not any(m in t for t in titles)]
    assert not missing, missing


def test_every_section_has_example_frequency_and_pointer_to_practice():
    for title, body in SECTIONS.items():
        for part in (
            "**Real example",
            "**How often.**",
            "**What pushes back.**",
            "**Work on it.**",
        ):
            assert part in body, f"{title}: no {part}"
        assert re.search(r"\]\(\.\./(labs|exercises)/", body), f"{title}: no lab or exercise link"


def test_summary_anchors_resolve():
    anchors = {github_anchor(h) for h in re.findall(r"^#{2,4} (.+)$", TEXT, re.MULTILINE)}
    links = re.findall(r"\]\(#([^)]+)\)", TEXT)
    assert links
    assert [link for link in links if link not in anchors] == []


def test_code_pointers_name_symbols_that_exist():
    pointers = POINTER_RE.findall(TEXT.replace("\n", " "))
    assert len(pointers) >= 10
    missing = []
    for path, symbols in pointers:
        names = defined_names(ROOT / path)
        missing += [f"{path}: {s}" for s in re.findall(r"`(\w+)`", symbols) if s not in names]
    assert not missing, missing
