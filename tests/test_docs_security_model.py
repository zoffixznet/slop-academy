"""docs/security-model.md stays true to the code: every boundary has its attacks, an example,
mitigations with real `path:Symbol` pointers, residual risk, what changes with more users and
the tests that prove it; every pointer, red-team case and test it names exists; and every test
in tests/test_security_model.py is named by the page."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from slop_academy.evals.datasets import load_dataset
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "security-model.md"
TEXT = PAGE.read_text(encoding="utf-8")

BOUNDARIES = [
    "User input",
    "Retrieved documents",
    "Model output",
    "The question bank and other YAML files",
    "Exercise patches and diffs",
    "Ollama and cloud providers",
    "The browser",
]
LABELS = [
    "Attacks.",
    "Example.",
    "Mitigation.",
    "Residual risk.",
    "With more users or in public.",
    "Tested by.",
]
ASSETS = [
    "The index",
    "Progress and curriculum data",
    "Experiment records and eval reports",
    "Traces and logs",
    "API keys",
]

CITE_RE = re.compile(r"`((?:src|tests|evals|docs|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`")
TEST_RE = re.compile(r"`(tests/[\w/]+\.py)::(\w+)`")
CASE_RE = re.compile(r"`(redteam(?:-v2)?):([a-z]+-\d+)`")


def _sections(text: str, level: str) -> dict[str, str]:
    parts = re.split(rf"^{level} (.+)$", text, flags=re.M)
    return {parts[i].strip(): parts[i + 1] for i in range(1, len(parts), 2)}


def boundaries() -> dict[str, str]:
    body = _sections(TEXT, "##")["Trust boundaries"]
    return {re.sub(r"^\d+\. ", "", k): v for k, v in _sections(body, "###").items()}


def label_text(section: str, label: str) -> str:
    """The paragraph or list that follows a bold label, up to the next label."""
    after = section.split(f"**{label}**", 1)[1]
    return re.split(r"^\*\*[A-Z][^*]+\.\*\*", after, maxsplit=1, flags=re.M)[0]


def _test_functions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        n.name
        for n in tree.body
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name.startswith("test_")
    }


def test_the_page_covers_every_boundary_in_order():
    assert list(boundaries()) == BOUNDARIES


def test_the_asset_table_names_every_asset():
    rows = [
        line.split("|")[1].strip()
        for line in _sections(TEXT, "##")["Assets"].splitlines()
        if line.startswith("| ") and not line.startswith("| Asset")
    ]
    for asset in ASSETS:
        assert asset in rows, asset


@pytest.mark.parametrize("name", BOUNDARIES)
def test_each_boundary_has_every_part_in_order(name):
    section = boundaries()[name]
    positions = [section.find(f"**{label}**") for label in LABELS]
    assert all(p >= 0 for p in positions), dict(zip(LABELS, positions, strict=True))
    assert positions == sorted(positions), f"{name}: labels out of order"
    for label in LABELS:
        assert label_text(section, label).strip(), f"{name}: {label} is empty"


@pytest.mark.parametrize("name", BOUNDARIES)
def test_each_mitigation_points_at_code(name):
    mitigation = label_text(boundaries()[name], "Mitigation.")
    pointers = [m for m in CITE_RE.finditer(mitigation) if m.group(2)]
    assert pointers, f"{name}: no `path:Symbol` pointer in the mitigation"


@pytest.mark.parametrize("name", BOUNDARIES)
def test_each_example_is_a_real_case_or_exercise(name):
    example = label_text(boundaries()[name], "Example.")
    assert CASE_RE.search(example) or "exercises/review/" in example or "labs/" in example, name


def test_every_cited_path_and_symbol_exists():
    missing = []
    for m in CITE_RE.finditer(TEXT):
        path, symbol = ROOT / m.group(1), m.group(2)
        if not path.exists():
            missing.append(m.group(1))
        elif symbol and not symbol_exists(path, symbol):
            missing.append(f"{m.group(1)}:{symbol}")
    assert not missing, missing


def test_every_redteam_case_named_exists():
    named = CASE_RE.findall(TEXT)
    assert len(named) >= 10
    ids = {ds: {c.id for c in load_dataset(ds).cases} for ds in {d for d, _ in named}}
    missing = [f"{d}:{i}" for d, i in named if i not in ids[d]]
    assert not missing, missing


def test_every_named_test_exists():
    missing = []
    for file, name in TEST_RE.findall(TEXT):
        path = ROOT / file
        if not path.is_file() or name not in _test_functions(path):
            missing.append(f"{file}::{name}")
    assert not missing, missing


def test_every_security_model_test_is_named_by_a_boundary():
    named = set()
    for section in boundaries().values():
        named |= {
            name
            for file, name in TEST_RE.findall(label_text(section, "Tested by."))
            if file == "tests/test_security_model.py"
        }
    defined = _test_functions(ROOT / "tests" / "test_security_model.py")
    assert defined == named, {"not on the page": defined - named, "not defined": named - defined}
