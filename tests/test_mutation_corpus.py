"""The corpus manifest, fetch, loading and ingest, written against the mutants `make mutate`
found alive in `corpus/manifest.py`, `corpus/fetch.py`, `corpus/load.py` and
`store/ingest.py`. Local files, a fake `git` and fake encoders only."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import pytest

import slop_academy.corpus.fetch as fetch_mod
from slop_academy.config import checkout_root
from slop_academy.corpus.fetch import FetchResult, fetch_all, fetch_source
from slop_academy.corpus.manifest import (
    DEFAULT_MANIFEST,
    Manifest,
    Source,
    load_manifest,
    local_source_dir,
    manifest_path,
)
from slop_academy.errors import ConfigError, CorpusError
from test_fetch_git import run, source

# --- manifest ------------------------------------------------------------------------------


def _docs(**kw) -> Source:
    return Source(name="docs", kind="local", path="docs", **kw)


@pytest.mark.parametrize(
    ("rel", "url"),
    [
        ("site/how-to/v1.2.md", "https://d.example/API-X/how-to/v1.2"),
        ("site/index.md", "https://d.example/API-X/"),
        ("site/guide/index.md", "https://d.example/API-X/guide"),
        ("other/page.md", "https://d.example/API-X/other/page"),
    ],
)
def test_urls_drop_the_root_the_extension_and_index_pages(rel, url):
    src = _docs(url_base="https://d.example/API-X/", url_root="site/")
    assert src.url_for(rel) == url


def test_urls_without_a_root_or_base():
    assert _docs(url_base="https://d.example/x").url_for("a/b.md") == "https://d.example/x/a/b"
    assert _docs(url_root="site").url_for("site/a.md") is None
    trailing = _docs(url_base="https://d.example/x/", url_trailing_slash=True)
    assert trailing.url_for("a.md") == "https://d.example/x/a/"
    assert trailing.url_for("index.md") == "https://d.example/x/"


def test_an_unknown_source_name_is_a_config_error():
    m = Manifest(sources=[_docs()])
    assert m.get("docs").name == "docs"
    with pytest.raises(ConfigError) as err:
        m.get("nope")
    assert err.value.message == "no corpus source named 'nope'"


def test_the_shipped_manifest_is_the_default(monkeypatch):
    monkeypatch.delenv("SLOP_CORPUS_MANIFEST", raising=False)
    assert manifest_path() == DEFAULT_MANIFEST
    monkeypatch.setenv("SLOP_CORPUS_MANIFEST", "/elsewhere/sources.yaml")
    assert str(manifest_path()) == "/elsewhere/sources.yaml"


def test_a_missing_or_broken_manifest_is_a_config_error(tmp_path):
    missing = tmp_path / "none.yaml"
    with pytest.raises(ConfigError) as err:
        load_manifest(missing)
    assert err.value.message == f"corpus manifest not found: {missing}"
    broken = tmp_path / "broken.yaml"
    broken.write_text("sources: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError) as err:
        load_manifest(broken)
    assert err.value.message.startswith(f"corpus manifest {broken} is not valid YAML: ")


@pytest.mark.parametrize("path", [".", "./"])
def test_a_dot_source_is_the_checkout_itself(tmp_path, path):
    m = Manifest(sources=[], base_dir=tmp_path)
    src = Source(name="repo", kind="local", path=path)
    assert local_source_dir(m, src) == checkout_root()


# --- fetch ---------------------------------------------------------------------------------


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@pytest.fixture
def upstream_repo(tmp_path) -> tuple[Path, str]:
    """A local repository serving one commit with a docs/ page, as the fetch tests use."""
    repo = tmp_path / "upstream"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "page.md").write_text("# Page\n\nSome docs.\n")
    run(repo, "init", "-q")
    run(repo, "add", ".")
    run(repo, "commit", "-q", "-m", "docs")
    run(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    run(repo, "config", "uploadpack.allowFilter", "true")
    return repo, run(repo, "rev-parse", "HEAD")


def _fetch_events(caplog) -> list[dict]:
    return [r.slop for r in caplog.records if getattr(r, "slop", {}).get("event") == "corpus.fetch"]


def _completed(returncode=0, stdout="", stderr=""):
    return lambda args, **kw: subprocess.CompletedProcess(args, returncode, stdout, stderr)


def test_git_runs_with_a_timeout_and_reports_stdout_when_stderr_is_empty(monkeypatch, tmp_path):
    seen = {}

    def run(args, **kw):
        seen.update(kw, args=args)
        return subprocess.CompletedProcess(args, 0, " abc \n", "")

    monkeypatch.setattr(fetch_mod.subprocess, "run", run)
    assert fetch_mod._git(["rev-parse", "HEAD"], tmp_path) == "abc"
    assert seen["args"] == ["git", "rev-parse", "HEAD"] and seen["cwd"] == tmp_path
    assert seen["timeout"] == fetch_mod.GIT_TIMEOUT_S == 300
    assert seen["capture_output"] is True and seen["text"] is True

    monkeypatch.setattr(fetch_mod.subprocess, "run", _completed(1, "hint\nfatal: bad ref\n"))
    with pytest.raises(CorpusError) as err:
        fetch_mod._git(["fetch"], tmp_path)
    assert err.value.message == "git fetch failed: fatal: bad ref"

    monkeypatch.setattr(fetch_mod.subprocess, "run", _completed(1))
    with pytest.raises(CorpusError) as err:
        fetch_mod._git(["init"], tmp_path)
    assert err.value.message == "git init failed: unknown error"


def test_git_missing_names_the_fix(monkeypatch, tmp_path):
    def missing(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(fetch_mod.subprocess, "run", missing)
    with pytest.raises(CorpusError) as err:
        fetch_mod._git(["status"], tmp_path)
    assert (err.value.message, err.value.hint) == ("git is not installed", "run `make deps`")


def test_local_sources_are_skipped_with_a_reason(tmp_path):
    local = Source(name="guide", kind="local", path="guide")
    assert fetch_source(local, tmp_path) == FetchResult(
        "guide", "skipped", "local source, nothing to fetch"
    )


def test_a_git_source_needs_a_repo_and_a_ref(tmp_path):
    with pytest.raises(AssertionError):
        fetch_source(Source(name="x", kind="git", repo="https://example.com/x.git"), tmp_path)


@needs_git
def test_fetch_results_and_log_events(upstream_repo, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    repo, sha = upstream_repo
    corpus = tmp_path / "corpus"
    assert fetch_source(source(repo, sha), corpus) == FetchResult("docs-src", "fetched", sha[:12])
    assert fetch_source(source(repo, sha), corpus) == FetchResult(
        "docs-src", "up-to-date", sha[:12]
    )
    bad = fetch_source(source(repo, "0" * 40), corpus)
    assert bad.source == "docs-src" and bad.status == "failed"
    fetched, failed = _fetch_events(caplog)
    assert {k: fetched[k] for k in ("source", "status", "ref")} == {
        "source": "docs-src",
        "status": "fetched",
        "ref": sha,
    }
    assert {k: failed[k] for k in ("source", "status", "error")} == {
        "source": "docs-src",
        "status": "failed",
        "error": bad.detail,
    }


@needs_git
def test_a_leftover_partial_checkout_is_cleared_first(upstream_repo, tmp_path):
    repo, sha = upstream_repo
    partial = tmp_path / "corpus" / "docs-src.partial"
    partial.mkdir(parents=True)
    (partial / "junk").write_text("from an interrupted fetch")
    assert fetch_source(source(repo, sha), tmp_path / "corpus").status == "fetched"
    assert not partial.exists()


def test_the_checkout_is_built_next_to_the_destination_with_sparse_paths(monkeypatch, tmp_path):
    calls: list[tuple[list[str], str]] = []

    def git(args, cwd):
        calls.append((args, cwd.name))
        if args[0] == "fetch":
            raise CorpusError("git fetch failed: offline")
        return ""

    monkeypatch.setattr(fetch_mod, "_git", git)
    src = Source(name="d", kind="git", repo="r", ref="abc", paths=["/Xtra/", "docs"])
    result = fetch_source(src, tmp_path)
    assert result == FetchResult("d", "failed", "git fetch failed: offline")
    assert {cwd for _, cwd in calls} == {"d.partial"}
    assert calls[2][0] == ["sparse-checkout", "set", "--no-cone", "/Xtra/", "/docs/"]


def test_fetch_all_creates_the_corpus_dir_and_passes_force(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(
        fetch_mod, "fetch_source", lambda s, d, force: seen.append((s.name, d, force)) or s.name
    )
    m = Manifest(sources=[Source(name="a", kind="local", path="a")])
    corpus = tmp_path / "x" / "corpus"
    assert fetch_all(m, corpus) == ["a"]
    assert fetch_all(m, corpus, force=True) == ["a"]
    assert seen == [("a", corpus, False), ("a", corpus, True)]
