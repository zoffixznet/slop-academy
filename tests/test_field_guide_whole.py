"""Every page under docs/field-guide/ holds to the same pointer rules, not just the pages a
per-page test was written for.

The per-page tests (answer path, depth, infra, runtime, agent pages, walkthroughs, reading
guides, verdicts) each check their own pages. This file runs the shared checks over the whole
guide, including the index, the concepts map, the failure-modes catalogue, the framework
comparison and the reading-guide and walkthrough indexes:

- a `path:Symbol` into this repository names a file that exists and a symbol defined there;
- a `package/file.py:Symbol` into an installed package resolves in site-packages;
- every `SLOP_*` variable is a `Settings` field or one the code reads from the environment;
- every lab and exercise number is a real one;
- every guard verdict quoted (`output/citations:warn`) names a check the code records;
- every link with a `#fragment` lands on a heading of the page it points at;
- every test named on its own (`test_blocked_input_is_visible_on_the_spans`) is a test
  function under `tests/`;
- a ```python block that quotes this repository's code (at least one of its lines is a line of
  `src/` or `tests/`) quotes every line as it is, `...` marking what it leaves out, so an
  excerpt cannot keep showing code the file no longer has;
- every package version quoted (`langchain==1.4.1`, or `` `langchain` (1.4.1 ``) is the
  installed one, so a dependency bump sends the reader back to the page.
"""

from __future__ import annotations

import re
import sysconfig
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

from slop_academy.config import Settings
from test_field_guide_sweep import check_names
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
SITE = Path(sysconfig.get_paths()["purelib"])
GUIDE = ROOT / "docs" / "field-guide"
PAGES = sorted(GUIDE.rglob("*.md"))
REPO_DIRS = {"src", "tests", "evals", "docs", "ollama", "scripts"}
REPO_CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?\.py):([A-Za-z_][\w.]*)`"
)
PACKAGE_CITE_RE = re.compile(r"`([a-z_][\w]*/[\w./-]+\.py):([A-Za-z_][\w.]*)`")
SETTING_RE = re.compile(r"\bSLOP_([A-Z0-9_]+)\b")
LAB_RE = re.compile(r"\b[Ll]abs? (\d{2})\b")
EXERCISE_RE = re.compile(r"\b([Rr]eview )?[Ee]xercises? (\d{2})\b")
VERDICT_RE = re.compile(
    r"(?<![\w/.-])(?:(?:input|context|output|tool)/)?([a-z_]+):(?:pass|warn|block)\b"
)
LINK_RE = re.compile(r"\]\((?!https?:)([^)\s#]*)#([^)\s]+)\)")
PIN_RES = [
    re.compile(r"`([A-Za-z0-9_.-]+)==([0-9][\w.]*)`"),
    re.compile(r"`([a-z][a-z0-9_-]+)` \(([0-9]+\.[0-9]+\.[0-9]+)\b"),
]
FENCED_RE = re.compile(r"^(`{3,})[^\n]*\n.*?^\1[ \t]*$", re.M | re.S)


def ids(page: Path) -> str:
    return str(page.relative_to(GUIDE))


def text(page: Path) -> str:
    return page.read_text(encoding="utf-8")


def anchors(page: Path) -> set[str]:
    """The GitHub anchors of a page's headings, with the -1, -2 suffixes repeats get."""
    seen: dict[str, int] = {}
    out: set[str] = set()
    for heading in re.findall(r"^#{1,6} (.+)$", FENCED_RE.sub("", text(page)), re.M):
        slug = re.sub(r"[^\w\s-]", "", heading.strip().lower()).replace(" ", "-")
        n = seen.get(slug, 0)
        out.add(slug if n == 0 else f"{slug}-{n}")
        seen[slug] = n + 1
    return out


def environment_names() -> set[str]:
    """`SLOP_*` variables read straight from the environment rather than through `Settings`
    (`SLOP_HOME` decides where the settings file lives, so it cannot be one)."""
    found: set[str] = set()
    for path in (ROOT / "src").rglob("*.py"):
        found.update(re.findall(r'environ(?:\.get\(|\[)"SLOP_([A-Z0-9_]+)"', path.read_text()))
    return found


def test_the_guide_has_its_pages():
    assert len(PAGES) >= 40


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_repo_symbol_pointers_resolve(page: Path):
    missing = []
    for rel, symbol in REPO_CITE_RE.findall(text(page)):
        path = ROOT / rel
        if not path.is_file():
            missing.append(f"{rel} (no such file)")
        elif not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, f"{ids(page)} points at what does not exist:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_installed_package_pointers_resolve(page: Path):
    missing = []
    for rel, symbol in PACKAGE_CITE_RE.findall(text(page)):
        if rel.split("/")[0] in REPO_DIRS:
            continue
        path = SITE / rel
        if not path.is_file():
            missing.append(f"{rel} (not installed)")
        elif not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, f"{ids(page)} points at what is not installed:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_named_settings_exist(page: Path):
    fields = {name.upper() for name in Settings.model_fields} | environment_names()
    unknown = sorted({n for n in SETTING_RE.findall(text(page)) if n not in fields})
    assert not unknown, f"{ids(page)} names settings that do not exist: {unknown}"


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_every_lab_and_exercise_mentioned_exists(page: Path):
    body = text(page)
    missing = [
        f"lab {n}" for n in LAB_RE.findall(body) if not list((ROOT / "docs/labs").glob(f"{n}-*.md"))
    ]
    for review, number in EXERCISE_RE.findall(body):
        folder = ROOT / "docs" / "exercises" / ("review" if review else "")
        if not list(folder.glob(f"{number}-*.md")):
            missing.append(f"{'review ' if review else ''}exercise {number}")
    assert not missing, f"{ids(page)}: {missing}"


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_quoted_verdicts_name_real_checks(page: Path):
    known = check_names()
    unknown = sorted({m for m in VERDICT_RE.findall(text(page)) if m not in known})
    assert not unknown, f"{ids(page)} quotes verdicts for checks that do not exist: {unknown}"


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_fragment_links_land_on_headings(page: Path):
    broken = []
    for target, fragment in LINK_RE.findall(FENCED_RE.sub("", text(page))):
        dest = (page.parent / target).resolve() if target else page
        if dest.suffix != ".md" or not dest.is_file():
            continue  # a missing file is tests/test_docs.py's to report
        if fragment not in anchors(dest):
            broken.append(f"{target}#{fragment}")
    assert not broken, f"{ids(page)} links to headings that do not exist: {broken}"


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_quoted_package_versions_are_installed(page: Path):
    wrong = []
    for pattern in PIN_RES:
        for package, pinned in pattern.findall(text(page)):
            try:
                installed = version(package)
            except PackageNotFoundError:
                wrong.append(f"{package} (not installed)")
                continue
            if installed != pinned:
                wrong.append(f"{package}: page says {pinned}, installed {installed}")
    assert not wrong, f"{ids(page)} quotes versions that are not installed: {wrong}"


PYTHON_BLOCK_RE = re.compile(r"^```python\n(.*?)^```", re.M | re.S)


def _code_line(line: str) -> str:
    """A line as compared: no indentation, no trailing comment, no closing docstring quotes
    (a page quotes a docstring's first line on its own)."""
    line = re.sub(r"\s+#\s.*$", "", line.strip())
    return line.removesuffix('"""').rstrip()


def repo_code_lines() -> set[str]:
    lines: set[str] = set()
    for folder in ("src", "tests"):
        for path in (ROOT / folder).rglob("*.py"):
            lines.update(_code_line(line) for line in path.read_text(encoding="utf-8").splitlines())
    return lines


@pytest.fixture(scope="module")
def code_lines() -> set[str]:
    return repo_code_lines()


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_quoted_repo_code_is_current(page: Path, code_lines: set[str]):
    stale = []
    for block in PYTHON_BLOCK_RE.findall(text(page)):
        lines = [
            _code_line(raw)
            for raw in block.splitlines()
            if raw.strip() and "..." not in raw and not raw.strip().startswith("#")
        ]
        if not any(len(line) > 15 and line in code_lines for line in lines):
            continue  # not an excerpt of this repository (a snippet to try, a package's code)
        stale += [line for line in lines if line not in code_lines]
    assert not stale, f"{ids(page)} quotes code the repository no longer has:\n" + "\n".join(stale)


def test_the_excerpt_check_catches_a_changed_line(code_lines: set[str]):
    assert _code_line("    return bool(q) and q in normalise_text(chunk_text)") in code_lines
    assert _code_line("    return not q or q in normalise_text(chunk_text)") not in code_lines
    assert (
        _code_line(
            '    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank(d)), rank from 1."""'
        )
        in code_lines
    )


TEST_NAME_RE = re.compile(r"(?<![\w/.:])`(test_\w+)`")


def defined_test_names() -> set[str]:
    names: set[str] = set()
    for path in (ROOT / "tests").rglob("*.py"):
        names.update(
            re.findall(r"^\s*(?:async )?def (test_\w+)", path.read_text(encoding="utf-8"), re.M)
        )
    return names


@pytest.mark.parametrize("page", PAGES, ids=ids)
def test_named_tests_exist(page: Path):
    known = defined_test_names()
    missing = sorted({n for n in TEST_NAME_RE.findall(text(page)) if n not in known})
    assert not missing, f"{ids(page)} names tests that do not exist: {missing}"
