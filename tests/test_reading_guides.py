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
    assert len(GUIDES) >= 7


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


@pytest.mark.parametrize("guide", GUIDES, ids=lambda p: p.stem)
def test_package_paths_exist(guide: Path):
    paths = [
        p
        for p in PKG_PATH_RE.findall(guide.read_text(encoding="utf-8"))
        if p.split("/")[0] not in REPO_DIRS
    ]
    assert paths, f"{guide.name} cites no package files"
    missing = [p for p in paths if not (SITE / p).is_file()]
    assert not missing, f"{guide.name}: not in site-packages:\n" + "\n".join(missing)


@pytest.mark.parametrize("guide", GUIDES, ids=lambda p: p.stem)
def test_guide_ends_with_questions(guide: Path):
    text = guide.read_text(encoding="utf-8")
    assert "## Reading order" in text
    _, _, questions = text.partition("## Questions to answer after reading")
    assert 3 <= len(re.findall(r"^\d+\. ", questions, re.MULTILINE)) <= 5
