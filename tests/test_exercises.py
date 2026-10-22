"""The debugging exercises stay usable: every patch under scripts/exercises/ applies cleanly to
this checkout, its named check passes without the patch and fails with it, every other
exercise's check still passes with it (a patch plants one defect, not two), and reverting the
patch leaves the tree clean.

The patches run in throwaway git worktrees (one per patch, checked side by side), never in the
checkout itself. The worktrees are built from the current commit plus uncommitted changes to
tracked files (`git stash create`), so editing a patch or a check and re-running this file
works before committing; brand-new untracked files are not included until they are added.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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


@dataclass
class PatchedRun:
    """What happened to one patch in its own worktree."""

    applied: str | None = None  # why `git apply` refused, or None when it applied cleanly
    out: subprocess.CompletedProcess[str] | None = None
    left_behind: str = ""  # `git status --porcelain` after reverting


def _worktree(path: Path, snapshot: str) -> Path:
    _git("worktree", "add", "--detach", str(path), snapshot)
    return path


def _patched_run(tree: Path, entry: dict) -> PatchedRun:
    """Apply the entry's patch in `tree`, run every exercise's check there, revert."""
    patch = EXERCISES / f"{_name(entry)}.patch"
    run = PatchedRun()
    try:
        _git("apply", "--check", str(patch), cwd=tree)
        _git("apply", str(patch), cwd=tree)
    except AssertionError as exc:
        run.applied = str(exc)
        return run
    try:
        run.out = _pytest(tree, ["-rfE", *_all_checks(first=entry)])
    finally:
        _git("apply", "-R", str(patch), cwd=tree)
    run.left_behind = _git("status", "--porcelain", cwd=tree)
    return run


def _all_checks(first: dict | None = None) -> list[str]:
    entries = ([first] if first else []) + [e for e in MANIFEST if e is not first]
    return list(dict.fromkeys(node for e in entries for node in e["exposure"]))


@pytest.fixture(scope="module")
def runs(tmp_path_factory, checkout_snapshot) -> Iterator[dict[str, PatchedRun]]:
    """Every patch applied in a worktree of its own, all of them checked at once: one pytest
    process per patch, most of it import time, so running them side by side keeps this file
    about as fast as a single check. The extra worktree, never patched, is the control."""
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs git and a git checkout")
    base = tmp_path_factory.mktemp("exercises")
    snapshot = checkout_snapshot
    trees: list[Path] = []
    try:
        clean = _worktree(base / "clean", snapshot)
        trees.append(clean)
        for entry in MANIFEST:
            trees.append(_worktree(base / _name(entry), snapshot))
        workers = max(1, min(len(trees), (os.cpu_count() or 2) // 2, 8))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            control = pool.submit(lambda: PatchedRun(out=_pytest(clean, _all_checks())))
            futures = {
                _name(e): pool.submit(_patched_run, t, e)
                for e, t in zip(MANIFEST, trees[1:], strict=True)
            }
            yield {"": control.result(), **{name: f.result() for name, f in futures.items()}}
    finally:
        for path in trees:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(path)], cwd=ROOT, check=False
            )
        subprocess.run(["git", "worktree", "prune"], cwd=ROOT, check=False)


@pytest.mark.slow
def test_every_check_passes_without_its_patch(runs):
    out = runs[""].out
    assert out is not None and out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]


@pytest.mark.slow
@pytest.mark.parametrize("entry", MANIFEST, ids=_name)
def test_patch_applies_and_its_check_fails(runs, entry):
    patch = EXERCISES / f"{_name(entry)}.patch"
    touched = [line.split("\t")[-1] for line in _git("apply", "--numstat", str(patch)).split("\n")]
    assert not [p for p in touched if p.startswith("tests/")], "a patch must not edit the tests"
    run = runs[_name(entry)]
    assert run.applied is None, f"the patch no longer applies:\n{run.applied}"
    assert run.left_behind == "", "reverting left changes behind"
    out = run.out
    assert out is not None
    own = entry["exposure"]
    log = f"(exit {out.returncode}):\n{out.stdout[-3000:]}{out.stderr[-2000:]}"
    # 1 is "tests ran and some failed"; 2 to 5 mean the check never ran (collection error,
    # bad node id, nothing collected), which would make the exercise unverifiable.
    assert out.returncode == 1, f"expected {own} to fail with the patch applied {log}"
    failed = {
        line.split(" ", 1)[1].split(" - ", 1)[0]
        for line in out.stdout.splitlines()
        if line.startswith(("FAILED ", "ERROR "))
    }
    assert failed, f"no failures reported {log}"
    # A patch plants one defect: every other exercise's check still passes with it applied.
    # A check may name a parametrized test without its parameters.
    stray = sorted(f for f in failed if f not in own and f.split("[")[0] not in own)
    assert not stray, f"the patch also breaks {stray} {log}"
