"""The release check (scripts/release_check.py) finds what it says it finds, and the committed
docs pass it: no wording about the computer they were written on, no em-dashes, and every
relative link and `#anchor` resolves."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "release_check", ROOT / "scripts" / "release_check.py"
)
release_check = importlib.util.module_from_spec(_spec)
sys.modules["release_check"] = release_check  # dataclasses look the module up
_spec.loader.exec_module(release_check)


def problems(text: str) -> list[str]:
    return [f.problem for f in release_check.wording_findings(text, "page.md")]


def test_the_committed_docs_are_clean():
    findings = release_check.docs_findings()
    assert not findings, "\n".join(map(str, findings))


def test_the_docs_include_the_root_docs_and_evals():
    names = {p.relative_to(ROOT).as_posix() for p in release_check.doc_files()}
    assert {"README.md", "docs/first-hour.md", "evals/judge_rubric.md"} <= names


@pytest.mark.parametrize(
    "text",
    [
        "It works fine on this machine.",
        "Untested here, but it should work.",
        "The numbers were verified during the build.",
        "Verified at build time.",
        "Set SLOP_DATA_DIR=/home/someone/slop-data first.",
        "Point it at /tmp/slop-run and go.",
        "It fits on an RTX 3060 with room to spare.",
        "It fits on my GPU.",
    ],
)
def test_local_wording_is_found(text):
    assert problems(text), text


@pytest.mark.parametrize(
    "text",
    [
        "The machine running Ollama needs the models pulled.",
        "A box plot of the latencies.",
        "Run it with SLOP_DATA_DIR=$(mktemp -d).",
        "See src/slop_academy/web/security.py.",
        "Cards with 12 GB of VRAM fit the default budget.",
        "The case is verified against the docs.",
    ],
)
def test_ordinary_wording_passes(text):
    assert problems(text) == [], text


def test_em_dashes_are_found_with_their_line():
    findings = release_check.wording_findings("one\ntwo \u2014 three\n", "page.md")
    assert [(f.line, f.problem) for f in findings] == [(2, "em-dash")]


def test_github_slugs_and_repeated_headings():
    text = (
        "# Title\n## Make `slop` work: a guide\n## Notes\n### Notes\n```\n## not a heading\n```\n"
    )
    assert release_check.anchors(text) == {"title", "make-slop-work-a-guide", "notes", "notes-1"}


def test_broken_links_and_anchors_are_found(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "other.md").write_text("# Other\n## Real section\n", encoding="utf-8")
    page = tmp_path / "docs" / "page.md"
    page.write_text(
        "# Page\n"
        "[ok](other.md) [ok](other.md#real-section) [ok](#page) [web](https://example.com/x#y)\n"
        "[gone](missing.md)\n"
        "[bad anchor](other.md#no-such-section)\n"
        "[bad local](#nowhere)\n"
        "```\n[in a code block](ignored.md)\n```\n",
        encoding="utf-8",
    )
    findings = release_check.link_findings(page, tmp_path)
    assert [(f.line, f.problem) for f in findings] == [
        (3, "broken link: missing.md"),
        (4, "no heading for anchor: other.md#no-such-section"),
        (5, "no heading for anchor: #nowhere"),
    ]


def test_commit_messages_with_em_dashes_are_found():
    log = "a1b2c3d\x00Add a page\n\x1e\ne4f5a6b\x00Fix the page\n\nIt broke \u2014 again.\n\x1e\n"
    findings = release_check.log_findings(log)
    assert [str(f) for f in findings] == ["commit e4f5a6b:3: em-dash in the message"]
