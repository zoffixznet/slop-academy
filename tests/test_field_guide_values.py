"""Numbers and names the field guide quotes from the code are the code's.

`tests/test_field_guide_whole.py` checks that what a page points at exists. This file checks
what a page says about it, wherever in the guide it is said:

- a setting quoted with its default (`SLOP_TOP_K` (default 5), `Settings.vram_budget_mb`
  (default 5000)) has that default in `Settings`;
- a module constant of this repository quoted with its value (`RECURSION_LIMIT = 25`,
  `RRF_K` (60), `src/slop_academy/evals/report.py:PER_CASE_SCORE_DELTA` (0.25)) still has
  that value;
- a name placed in a file (`rrf_fuse` in `src/slop_academy/store/retriever.py`) is in that
  file, not only somewhere else in the repository.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from slop_academy.config import Settings

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
PAGES = sorted(GUIDE.rglob("*.md"))
NUMBER = r"([0-9][0-9_,]*(?:\.[0-9]+)?)"

SETTING_DEFAULT_RE = re.compile(
    r"`(?:SLOP_([A-Z0-9_]+)|Settings\.([a-z0-9_]+))`[^`.;]{0,25}?(?:\(|, )"
    r"(?:default |defaults to )?" + NUMBER + r"\b"
)
CONSTANT_RE = re.compile(
    r"`(?:[\w/.-]+\.py:)?([A-Z][A-Z0-9_]{2,})(?: = " + NUMBER + r")?`"
    r"(?:,? \(?(?:default |is |of )?" + NUMBER + r"\b)?"
)
NAME_IN_FILE_RE = re.compile(
    r"`([A-Za-z_][\w.]*)(?:\(\))?` in `((?:src|tests|scripts)/[\w/.-]+\.py)`"
)


def ids(page: Path) -> str:
    return str(page.relative_to(GUIDE))


def prose(page: Path) -> str:
    """The page with line breaks folded, so a phrase wrapped over two lines still matches."""
    return re.sub(r"\s*\n\s*", " ", page.read_text(encoding="utf-8"))


def number(text: str) -> float:
    return float(text.replace(",", "").replace("_", ""))


def module_constants() -> dict[str, set[float]]:
    """Every numeric module-level UPPER_CASE constant under src/, by name."""
    found: dict[str, set[float]] = {}
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            if not isinstance(value, ast.Constant) or isinstance(value.value, bool):
                continue
            if not isinstance(value.value, int | float):
                continue
            for target in targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    found.setdefault(target.id, set()).add(float(value.value))
    return found


CONSTANTS = module_constants()


def setting_default_problems(text: str) -> list[str]:
    problems = []
    for env, attr, quoted in SETTING_DEFAULT_RE.findall(text):
        name = (env or attr).lower()
        field = Settings.model_fields.get(name)
        if field is None:
            continue  # an unknown name is test_field_guide_whole.py's to report
        default = field.default
        if isinstance(default, bool) or not isinstance(default, int | float):
            continue  # a default that is not a number cannot be quoted as one
        if number(quoted) != float(default):
            label = f"SLOP_{env}" if env else f"Settings.{attr}"
            problems.append(f"{label}: says {quoted}, is {default}")
    return problems


def constant_problems(text: str) -> list[str]:
    problems = []
    for name, assigned, after in CONSTANT_RE.findall(text):
        quoted = assigned or after
        if not quoted or name not in CONSTANTS:
            continue
        if number(quoted.rstrip(".")) not in CONSTANTS[name]:
            problems.append(f"{name}: says {quoted}, is {sorted(CONSTANTS[name])}")
    return problems


def name_in_file_problems(text: str) -> list[str]:
    problems = []
    for name, rel in NAME_IN_FILE_RE.findall(text):
        path = ROOT / rel
        if not path.is_file():
            problems.append(f"{rel} (no such file)")
            continue
        last = name.rsplit(".", 1)[-1]
        if not re.search(rf"\b{re.escape(last)}\b", path.read_text(encoding="utf-8")):
            problems.append(f"`{name}` is not in {rel}")
    return problems


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_quoted_setting_defaults_are_the_settings_defaults(page: Path):
    problems = setting_default_problems(prose(page))
    assert not problems, f"{ids(page)} quotes defaults the settings do not have:\n" + "\n".join(
        problems
    )


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_quoted_constants_have_their_values(page: Path):
    problems = constant_problems(prose(page))
    assert not problems, f"{ids(page)} quotes constants at values they no longer have:\n" + (
        "\n".join(problems)
    )


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_names_placed_in_a_file_are_in_that_file(page: Path):
    problems = name_in_file_problems(prose(page))
    assert not problems, f"{ids(page)} places names in files that lack them:\n" + "\n".join(
        problems
    )


def test_the_checks_find_what_they_check():
    """Each pattern matches enough of the guide that a reworded page cannot silently opt out."""
    text = " ".join(prose(page) for page in PAGES)
    assert len(SETTING_DEFAULT_RE.findall(text)) >= 10
    assert len([m for m in CONSTANT_RE.findall(text) if m[0] in CONSTANTS and (m[1] or m[2])]) >= 8
    assert len(NAME_IN_FILE_RE.findall(text)) >= 40


def test_the_checks_catch_a_stale_quote():
    assert setting_default_problems("`SLOP_TOP_K` (default 5)") == []
    assert setting_default_problems("`SLOP_TOP_K` (default 8)")
    assert setting_default_problems("`Settings.vram_budget_mb` (default 4000)")
    assert constant_problems("`RECURSION_LIMIT = 25`") == []
    assert constant_problems("`RECURSION_LIMIT = 40`")
    assert constant_problems("`src/slop_academy/store/retriever.py:RRF_K` (61)")
    assert name_in_file_problems("`rrf_fuse` in `src/slop_academy/store/retriever.py`") == []
    assert name_in_file_problems("`rrf_fuse` in `src/slop_academy/store/qdrant.py`")
