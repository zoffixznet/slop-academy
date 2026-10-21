"""The framework comparison points at code that exists.

Every cell of the matrix names at least one `path:Symbol`. A path under `src/` or `tests/`
is this repository; any other path is a file inside an installed package. Each one must
exist and define the symbol, and the package versions the page says it was read against
must be the installed ones, so a refactor or a dependency bump that moves something fails
here instead of leaving the page wrong.
"""

import re
import sysconfig
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "field-guide" / "framework-comparison.md"
SITE = Path(sysconfig.get_paths()["purelib"])
REPO_DIRS = {"src", "tests", "evals", "docs", "ollama", "scripts"}
FRAMEWORKS = ["LangChain", "LangGraph", "PydanticAI", "Google ADK"]
FEATURES = [
    "State and sessions",
    "Human-in-the-loop",
    "Streaming",
    "Structured output modes",
    "Tool definition and validation",
    "Retries",
    "Memory",
    "Tracing hooks",
    "Eval support",
    "Testing with fakes",
    "Deployment story",
    "Guardrail hook points",
    "When the model misbehaves",
]
POINTER_RE = re.compile(r"`([\w./-]+\.py):([A-Za-z_][\w.]*)`")
PIN_RE = re.compile(r"`([A-Za-z0-9_.-]+)==([0-9][\w.]*)`")


def _text() -> str:
    return PAGE.read_text(encoding="utf-8")


def matrix() -> list[list[str]]:
    _, _, rest = _text().partition("## The matrix")
    table = rest.split("\n## ", 1)[0]
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in table.splitlines()
        if line.startswith("|")
    ]
    return [rows[0], *rows[2:]]  # drop the |---| separator


def resolve(path: str) -> Path:
    base = ROOT if path.split("/")[0] in REPO_DIRS else SITE
    return base / path


def test_matrix_has_every_framework_and_feature():
    header, *rows = matrix()
    assert header == ["Feature", *FRAMEWORKS]
    assert [r[0] for r in rows] == FEATURES
    assert all(len(r) == len(header) for r in rows)


@pytest.mark.parametrize("feature", FEATURES)
def test_every_cell_points_at_a_symbol(feature: str):
    _, *rows = matrix()
    row = next(r for r in rows if r[0] == feature)
    empty = [
        fw for fw, cell in zip(FRAMEWORKS, row[1:], strict=True) if not POINTER_RE.search(cell)
    ]
    assert not empty, f"{feature}: no path:Symbol pointer for {', '.join(empty)}"


@pytest.mark.parametrize("feature", FEATURES)
def test_every_feature_is_explained(feature: str):
    assert f"\n### {feature}\n" in _text()


def test_every_pointer_resolves():
    pointers = POINTER_RE.findall(_text())
    assert len(pointers) >= 4 * len(FEATURES)
    missing = []
    for rel, symbol in pointers:
        path = resolve(rel)
        if not path.is_file():
            missing.append(f"{rel} (no such file)")
        elif not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, "framework-comparison.md points at what does not exist:\n" + "\n".join(
        missing
    )


def test_pointers_cover_repo_and_packages():
    roots = {rel.split("/")[0] for rel, _ in POINTER_RE.findall(_text())}
    assert {"src", "tests"} <= roots
    assert {"langchain", "langchain_core", "langgraph", "pydantic_ai", "google"} <= roots


def test_versions_match_installed():
    pins = PIN_RE.findall(_text())
    assert {name for name, _ in pins} >= {
        "langchain",
        "langgraph",
        "pydantic-ai-slim",
        "google-adk",
    }
    stale = []
    for name, pinned in pins:
        try:
            installed = version(name)
        except PackageNotFoundError:
            stale.append(f"{name}: not installed")
            continue
        if installed != pinned:
            stale.append(f"{name}: page says {pinned}, installed {installed}")
    assert not stale, "re-check framework-comparison.md against the new versions:\n" + "\n".join(
        stale
    )
