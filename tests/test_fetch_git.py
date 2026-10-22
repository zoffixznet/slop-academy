"""Corpus fetch against a real local git repository (a file path as the remote, so no
network): sparse checkout of only the listed paths, the up-to-date short cut, --force, a
bad ref failing that one source, and the git error mapping."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

import slop_academy.corpus.fetch as fetch_mod
from slop_academy.corpus.fetch import _git, current_ref, fetch_all, fetch_source
from slop_academy.corpus.manifest import Manifest, Source
from slop_academy.errors import CorpusError

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def run(cwd: Path, *args: str) -> str:
    env_args = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    env_args += ["-c", "commit.gpgsign=false", "-c", "init.defaultBranch=master"]
    return subprocess.run(
        ["git", *env_args, *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def upstream(tmp_path) -> tuple[Path, str]:
    repo = tmp_path / "upstream"
    (repo / "docs").mkdir(parents=True)
    (repo / "src").mkdir()
    (repo / "docs" / "page.md").write_text("# Page\n\nSome docs.\n")
    (repo / "src" / "code.py").write_text("x = 1\n")
    run(repo, "init", "-q")
    run(repo, "add", ".")
    run(repo, "commit", "-q", "-m", "docs")
    # Serving a pinned commit by id, as hosted remotes do.
    run(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    run(repo, "config", "uploadpack.allowFilter", "true")
    return repo, run(repo, "rev-parse", "HEAD")


def source(repo: Path, ref: str, name: str = "docs-src") -> Source:
    return Source(name=name, kind="git", repo=str(repo), ref=ref, paths=["docs"])


def test_fetch_checks_out_only_the_listed_paths_then_short_cuts(upstream, tmp_path):
    repo, sha = upstream
    corpus = tmp_path / "corpus"
    first = fetch_all(Manifest(sources=[source(repo, sha)]), corpus)
    assert [(r.status, r.detail) for r in first] == [("fetched", sha[:12])]
    dest = corpus / "docs-src"
    assert (dest / "docs" / "page.md").exists()
    assert not (dest / "src").exists()
    assert not (corpus / "docs-src.partial").exists()
    assert current_ref(dest) == sha

    assert fetch_source(source(repo, sha), corpus).status == "up-to-date"
    assert fetch_source(source(repo, sha), corpus, force=True).status == "fetched"


def test_unknown_ref_fails_that_source_and_keeps_the_old_checkout(upstream, tmp_path):
    repo, sha = upstream
    corpus = tmp_path / "corpus"
    fetch_source(source(repo, sha), corpus)
    bad = fetch_source(source(repo, "0" * 40), corpus)
    assert bad.status == "failed" and bad.detail.startswith("git fetch failed")
    assert (corpus / "docs-src" / "docs" / "page.md").exists()
    assert not (corpus / "docs-src.partial").exists()


def test_only_filter_and_local_sources(upstream, tmp_path):
    repo, sha = upstream
    local = Source(name="guide", kind="local", path="guide")
    manifest = Manifest(sources=[source(repo, sha, "a"), source(repo, sha, "b"), local])
    results = fetch_all(manifest, tmp_path / "corpus", only=["b", "guide"])
    assert [(r.source, r.status) for r in results] == [("b", "fetched"), ("guide", "skipped")]


def test_current_ref_of_a_directory_that_is_not_a_checkout(tmp_path):
    assert current_ref(tmp_path) is None
    (tmp_path / ".git").mkdir()  # looks like a checkout but git cannot read it
    assert current_ref(tmp_path) is None


def test_git_failure_message_is_the_last_stderr_line(tmp_path):
    with pytest.raises(CorpusError, match=r"^git rev-parse failed: "):
        _git(["rev-parse", "--verify", "no-such-ref"], tmp_path)


def test_git_missing_and_git_timeout(monkeypatch, tmp_path):
    def missing(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(fetch_mod.subprocess, "run", missing)
    with pytest.raises(CorpusError, match="git is not installed") as exc:
        _git(["status"], tmp_path)
    assert "make deps" in str(exc.value) and exc.value.exit_code == 5

    def slow(*a, **k):
        raise subprocess.TimeoutExpired(cmd="git", timeout=1)

    monkeypatch.setattr(fetch_mod.subprocess, "run", slow)
    with pytest.raises(CorpusError, match="git fetch timed out after"):
        _git(["fetch"], tmp_path)


def test_git_failure_without_output(monkeypatch, tmp_path):
    monkeypatch.setattr(
        fetch_mod.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 1, stdout="", stderr=""),
    )
    with pytest.raises(CorpusError, match="unknown error"):
        _git(["init"], tmp_path)
