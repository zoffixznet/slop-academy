"""The code-review exercises stay usable: every diff under scripts/exercises/review/ applies
cleanly to this checkout and is not already part of it, the tests its author would point to pass
with it applied, reverting it leaves the tree clean, and each solution note covers the planted
problems with line references that point into its diff.

The diffs run in a throwaway git worktree, never in the checkout itself. The worktree is built
from the current commit plus uncommitted changes to tracked files (`git stash create`), so editing
a diff and re-running this file works before committing; brand-new untracked files are not
included until they are added.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIFFS = ROOT / "scripts" / "exercises" / "review"
DOCS = ROOT / "docs" / "exercises" / "review"
MANIFEST = tomllib.loads((DIFFS / "review.toml").read_text(encoding="utf-8"))["review"]
KINDS = {
    "silent behaviour change",
    "missing test",
    "security",
    "performance",
    "wrong error mapping",
    "docs claim the code does not keep",
}
LINE_REF = re.compile(r"diff lines? (\d+)(?:-(\d+))?")


def _name(entry: dict) -> str:
    return f"{entry['id']}-{entry['slug']}"


def _git(*args: str, cwd: Path = ROOT, check: bool = True) -> subprocess.CompletedProcess[str]:
    out = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False, timeout=120
    )
    if check and out.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed:\n{out.stdout}{out.stderr}")
    return out


def _problems(entry: dict) -> list[str]:
    """The sections under "## Planted problems" in the solution note, one per problem."""
    text = (DOCS / "solutions" / f"{_name(entry)}.md").read_text(encoding="utf-8")
    section = text.split("## Planted problems", 1)[1].split("\n## ", 1)[0]
    return [part for part in section.split("\n### ")[1:]]


def test_manifest_matches_the_diffs_and_the_docs():
    ids = [e["id"] for e in MANIFEST]
    assert ids == [f"{i:02d}" for i in range(1, len(ids) + 1)], "ids must run 01, 02, ..."
    assert {f"{_name(e)}.diff" for e in MANIFEST} == {p.name for p in DIFFS.glob("*.diff")}
    index = (DOCS / "README.md").read_text(encoding="utf-8")
    for entry in MANIFEST:
        name = _name(entry)
        assert entry["ci"] and entry["problems"] in (2, 3), name
        page = DOCS / f"{name}.md"
        assert page.is_file(), f"missing docs/exercises/review/{name}.md"
        first = page.read_text(encoding="utf-8").splitlines()[0]
        assert first == f"# Review {entry['id']}: {entry['title']}", name
        assert (DOCS / "solutions" / f"{name}.md").is_file(), f"missing solution for {name}"
        assert f"({name}.md)" in index, f"{name} is not linked from the review index"
        for node in entry["ci"]:
            path = node.split("::")[0]
            in_diff = f"+++ b/{path}" in (DIFFS / f"{name}.diff").read_text(encoding="utf-8")
            assert (ROOT / path).is_file() or in_diff, f"{name}: {node}"


# What a pull request may touch: code, tests, the container and CI files, and the docs that
# describe them. Never the exercises themselves.
CHANGEABLE = (
    "src/",
    "tests/",
    "docs/",
    ".github/",
    "Dockerfile",
    "docker-compose",
    ".dockerignore",
    "Makefile",
)


@pytest.mark.parametrize("entry", MANIFEST, ids=_name)
def test_diff_touches_only_code_tests_and_their_docs(entry):
    out = _git("apply", "--numstat", str(DIFFS / f"{_name(entry)}.diff")).stdout
    touched = [line.split("\t")[-1] for line in out.splitlines() if line]
    assert touched, entry["id"]
    for path in touched:
        assert path.startswith(CHANGEABLE) and not path.startswith("docs/exercises/"), path


@pytest.mark.parametrize("entry", MANIFEST, ids=_name)
def test_solution_covers_every_planted_problem(entry):
    name = _name(entry)
    diff = (DIFFS / f"{name}.diff").read_text(encoding="utf-8").splitlines()
    problems = _problems(entry)
    assert len(problems) == entry["problems"], f"{name}: {len(problems)} problem sections"
    for problem in problems:
        title = problem.splitlines()[0]
        kind = re.search(r"^Kind: (.+)\.$", problem, re.M)
        assert kind and kind.group(1) in KINDS, f"{name}: {title}: no valid Kind line"
        changed = False
        refs = LINE_REF.findall(problem)
        assert refs, f"{name}: {title}: no diff line reference"
        for lo, hi in refs:
            lo_i, hi_i = int(lo), int(hi or lo)
            assert 1 <= lo_i <= hi_i <= len(diff), f"{name}: {title}: diff line {lo}-{hi}"
            for line in diff[lo_i - 1 : hi_i]:
                if line[:1] in "+-" and not line.startswith(("+++ ", "--- ")):
                    changed = True
        assert changed, f"{name}: {title}: no reference to a changed line"


def test_the_set_covers_every_kind_of_problem():
    kinds = {re.search(r"^Kind: (.+)\.$", p, re.M).group(1) for e in MANIFEST for p in _problems(e)}
    assert kinds == KINDS


@pytest.fixture(scope="module")
def tree(tmp_path_factory, checkout_snapshot):
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs git and a git checkout")
    path = tmp_path_factory.mktemp("review") / "tree"
    _git("worktree", "add", "--detach", str(path), checkout_snapshot)
    try:
        yield path
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(path)], cwd=ROOT, check=False)
        subprocess.run(["git", "worktree", "prune"], cwd=ROOT, check=False)


@pytest.mark.slow
@pytest.mark.parametrize("entry", MANIFEST, ids=_name)
def test_diff_applies_its_ci_passes_and_it_reverts(tree, entry):
    diff = DIFFS / f"{_name(entry)}.diff"
    _git("apply", "--check", str(diff), cwd=tree)
    assert _git("apply", "--check", "-R", str(diff), cwd=tree, check=False).returncode != 0, (
        "the change is already in the code"
    )
    _git("apply", str(diff), cwd=tree)
    try:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SLOP_", "PYTEST_"))}
        env["PYTHONPATH"] = str(tree / "src")
        out = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *entry["ci"]],
            cwd=tree,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
    finally:
        _git("apply", "-R", str(diff), cwd=tree)
        # Files the diff created are gone after the reverse apply; caches are not tracked.
    assert _git("status", "--porcelain", cwd=tree).stdout == "", "reverting left changes behind"
    assert out.returncode == 0, (
        f"the pull request's own tests fail with it applied (exit {out.returncode}):\n"
        f"{out.stdout[-3000:]}{out.stderr[-2000:]}"
    )
