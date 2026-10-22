"""The source reading guides point at files that exist in the installed packages, at the
versions they say they were read against."""

import re
import sysconfig
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDES = sorted(
    p
    for p in (ROOT / "docs" / "field-guide" / "reading-the-source").glob("*.md")
    if p.name != "README.md"
)
SITE = Path(sysconfig.get_paths()["purelib"])
REPO_DIRS = {"src", "tests", "evals", "docs", "ollama", "scripts"}
PIN_RE = re.compile(r"`([A-Za-z0-9_.-]+)==([0-9][\w.]*)`")
PKG_PATH_RE = re.compile(r"`([a-z_][\w]*/[\w./-]+\.py)`")


def test_there_are_guides():
    assert len(GUIDES) >= 10


@pytest.mark.parametrize("guide", GUIDES, ids=lambda p: p.stem)
def test_versions_match_installed(guide: Path):
    pins = PIN_RE.findall(guide.read_text(encoding="utf-8"))
    assert pins, f"{guide.name} names no package==version it was read against"
    stale = []
    for name, pinned in pins:
        try:
            installed = version(name)
        except PackageNotFoundError:
            stale.append(f"{name}: not installed")
            continue
        if installed != pinned:
            stale.append(f"{name}: guide says {pinned}, installed {installed}")
    assert not stale, f"{guide.name} needs re-reading against the new versions:\n" + "\n".join(
        stale
    )


def _in_repo(path: str) -> bool:
    return path.split("/")[0] in REPO_DIRS and (ROOT / path).is_file()


@pytest.mark.parametrize("guide", GUIDES, ids=lambda p: p.stem)
def test_package_paths_exist(guide: Path):
    # A path can start with a repository directory name and still be a package path
    # (`ollama/_client.py` is the ollama package, `ollama/*.Modelfile` is this repo), so
    # every cited path must exist in one place or the other.
    cited = PKG_PATH_RE.findall(guide.read_text(encoding="utf-8"))
    package = [p for p in cited if (SITE / p).is_file() or p.split("/")[0] not in REPO_DIRS]
    assert package, f"{guide.name} cites no package files"
    missing = [p for p in cited if not (SITE / p).is_file() and not _in_repo(p)]
    assert not missing, f"{guide.name}: not in site-packages or the repository:\n" + "\n".join(
        missing
    )


@pytest.mark.parametrize("guide", GUIDES, ids=lambda p: p.stem)
def test_guide_ends_with_questions(guide: Path):
    text = guide.read_text(encoding="utf-8")
    assert "## Reading order" in text
    _, _, questions = text.partition("## Questions to answer after reading")
    assert 3 <= len(re.findall(r"^\d+\. ", questions, re.MULTILINE)) <= 5
