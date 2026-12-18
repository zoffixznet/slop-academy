"""AGENTS.md, the instruction file coding assistants load into every session, stays short and
true: every command it gives parses against the current CLI or names a Makefile target, every
path it cites exists, and every link resolves.

An instruction file that has drifted is worse than none: an agent follows it without checking,
so a renamed target or a moved file turns into confident wrong work. The docs tests cover
README.md and docs/; this file covers the one page they do not scan.
"""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import pytest

from test_docs import PATH_RE
from test_docs_commands import TARGET_RE, Unsupported, commands, parse_slop

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "AGENTS.md"
LINK_RE = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
# Loaded into the context of every session, before the task: a budget, not a style choice.
MAX_LINES = 80
MAX_WORDS = 900


def text() -> str:
    return PAGE.read_text(encoding="utf-8")


def test_it_fits_its_budget():
    body = text()
    assert body.startswith("# ")
    assert len(body.splitlines()) <= MAX_LINES
    assert len(body.split()) <= MAX_WORDS


@pytest.mark.parametrize("inline", [False, True], ids=["shell blocks", "inline mentions"])
def test_every_slop_command_parses(inline):
    found = [c for c in commands(text(), inline) if c[0] == "slop"]
    assert found, "AGENTS.md should show the eval commands a change needs"
    bad = []
    for cmd in found:
        try:
            parse_slop(cmd[1:], strict=not inline)
        except Unsupported as exc:
            bad.append(f"{shlex.join(cmd)}: {exc}")
    assert not bad, "\n".join(bad)


def test_every_make_target_exists():
    targets = set(TARGET_RE.findall((ROOT / "Makefile").read_text(encoding="utf-8")))
    named = {
        t
        for cmd in commands(text()) + commands(text(), inline=True)
        if cmd[0] == "make"
        for t in cmd[1:]
        if "=" not in t and not t.startswith("-")
    }
    assert {"lint", "test"} <= named, "the checks a change must pass"
    assert named <= targets, sorted(named - targets)


def test_every_cited_path_and_link_exists():
    cited = [p.rstrip(".,:") for p in PATH_RE.findall(text())]
    cited += LINK_RE.findall(text())
    assert cited
    missing = [p for p in cited if not (ROOT / p).exists()]
    assert not missing, missing


def test_the_checker_catches_drift(monkeypatch, tmp_path):
    """A renamed target and a removed option are caught, so the tests above can fail."""
    page = tmp_path / "AGENTS.md"
    page.write_text("Run `make tests`, then `slop eval run --no-such-flag`.\n", encoding="utf-8")
    monkeypatch.setattr(__import__(__name__), "PAGE", page)
    with pytest.raises(AssertionError):
        test_every_make_target_exists()
    with pytest.raises(AssertionError):
        test_every_slop_command_parses(inline=True)


def test_docs_check_runs_these_tests():
    """AGENTS.md sends a docs-only change to `make docs-check`, and AGENTS.md is a doc."""
    out = subprocess.run(
        ["make", "-n", "docs-check"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    assert f"tests/{Path(__file__).name}" in out
