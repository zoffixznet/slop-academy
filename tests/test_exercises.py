"""The debugging exercises stay usable: every patch under scripts/exercises/ applies cleanly to
this checkout, its named check passes without the patch and fails with it, and reverting the
patch leaves the tree clean.

The patches run in a throwaway git worktree, never in the checkout itself. The worktree is
built from the current commit plus uncommitted changes to tracked files (`git stash create`),
so editing a patch or a check and re-running this file works before committing; brand-new
untracked files are not included until they are added.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXERCISES = ROOT / "scripts" / "exercises"
DOCS = ROOT / "docs" / "exercises"
MANIFEST = tomllib.loads((EXERCISES / "exercises.toml").read_text(encoding="utf-8"))["exercise"]


def _name(entry: dict) -> str:
    return f"{entry['id']}-{entry['slug']}"


def _git(*args: str, cwd: Path = ROOT) -> str:
    out = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False, timeout=120
    )
    if out.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed:\n{out.stdout}{out.stderr}")
    return out.stdout


def _pytest(tree: Path, nodes: list[str]) -> subprocess.CompletedProcess[str]:
    """Run the given test ids inside `tree`, importing the package from the tree's own src."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLOP_", "PYTEST_"))}
    env["PYTHONPATH"] = str(tree / "src")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *nodes],
        cwd=tree,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )


def test_manifest_matches_the_patches_and_the_docs():
    ids = [e["id"] for e in MANIFEST]
    assert ids == [f"{i:02d}" for i in range(1, len(ids) + 1)], "ids must run 01, 02, ..."
    listed = {f"{_name(e)}.patch" for e in MANIFEST}
    on_disk = {p.name for p in EXERCISES.glob("*.patch")}
    assert listed == on_disk
    for entry in MANIFEST:
        name = _name(entry)
        assert entry["title"] and entry["exposure"], name
        assert (DOCS / f"{name}.md").is_file(), f"missing docs/exercises/{name}.md"
        assert (DOCS / "solutions" / f"{name}.md").is_file(), f"missing solution for {name}"
        for node in entry["exposure"]:
            assert (ROOT / node.split("::")[0]).is_file(), f"{name}: {node}"
        index = (DOCS / "README.md").read_text(encoding="utf-8")
        assert f"({name}.md)" in index, f"{name} is not linked from docs/exercises/README.md"


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs git and a git checkout")
    path = tmp_path_factory.mktemp("exercises") / "tree"
    snapshot = _git("stash", "create").strip() or "HEAD"
    _git("worktree", "add", "--detach", str(path), snapshot)
    try:
        yield path
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(path)], cwd=ROOT, check=False)
        subprocess.run(["git", "worktree", "prune"], cwd=ROOT, check=False)


def test_every_check_passes_without_its_patch(tree):
    nodes = [node for entry in MANIFEST for node in entry["exposure"]]
    out = _pytest(tree, nodes)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.parametrize("entry", MANIFEST, ids=_name)
def test_patch_applies_and_its_check_fails(tree, entry):
    patch = EXERCISES / f"{_name(entry)}.patch"
    touched = [line.split("\t")[-1] for line in _git("apply", "--numstat", str(patch)).split("\n")]
    assert not [p for p in touched if p.startswith("tests/")], "a patch must not edit the tests"
    _git("apply", "--check", str(patch), cwd=tree)
    _git("apply", str(patch), cwd=tree)
    try:
        out = _pytest(tree, entry["exposure"])
    finally:
        _git("apply", "-R", str(patch), cwd=tree)
    assert _git("status", "--porcelain", cwd=tree) == "", "reverting left changes behind"
    # 1 is "tests ran and some failed"; 2 to 5 mean the check never ran (collection error,
    # bad node id, nothing collected), which would make the exercise unverifiable.
    assert out.returncode == 1, (
        f"expected {entry['exposure']} to fail with the patch applied "
        f"(exit {out.returncode}):\n{out.stdout[-3000:]}{out.stderr[-2000:]}"
    )
