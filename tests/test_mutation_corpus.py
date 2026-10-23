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
import slop_academy.corpus.load as load_mod
from slop_academy.config import checkout_root
from slop_academy.corpus.fetch import FetchResult, fetch_all, fetch_source
from slop_academy.corpus.load import (
    Document,
    _glob_re,
    _matches,
    _title,
    clean_mintlify,
    clean_mkdocs,
    file_format,
    git_listed_files,
    iter_source_files,
    load_document,
    load_source,
    normalise,
    source_root,
    split_frontmatter,
)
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


# --- loading -------------------------------------------------------------------------------

MINTLIFY = """\
import { Tabs } from 'x'
export const a = 1
<Tabs>
:::python
Python text
:::
:::js
JS text
:::
```py
<Tag>
:::js
import os
```
<Note title="n">
after
</Tabs>"""


def test_mintlify_keeps_python_blocks_and_code_and_drops_js_and_jsx():
    assert clean_mintlify(MINTLIFY) == "Python text\n```py\n<Tag>\n:::js\nimport os\n```\nafter"


def test_a_js_block_is_skipped_until_its_closing_marker():
    assert clean_mintlify(":::js\nnot python\n:::\nkept\n:::js\nalso not") == "kept"


MKDOCS = """\
Intro
=== "Python"

    py line
        nested

=== "TypeScript"

    ts line
!!! note "Heads up"
    adm body
??? tip
    tip body
???+ warning
    warn body
--8<-- "snippet.md"
<br/>
end
    === "Go"
        go
=== "python"
    tail"""


def test_mkdocs_keeps_python_tabs_unwraps_admonitions_and_drops_snippets():
    assert clean_mkdocs(MKDOCS) == (
        "Intro\n\npy line\n    nested\nHeads up:\nadm body\nTip:\ntip body\nWarning:\n"
        "warn body\nend\ntail"
    )


def test_normalise_strips_frontmatter_and_collapses_blank_runs():
    assert normalise("---\ntitle: T\n---\n\n\n\nbody\n\n\n\nmore", "markdown") == (
        {"title": "T"},
        "body\n\nmore\n",
    )
    assert normalise(":::js\nx\n:::\nkept", "mintlify")[1] == "kept\n"
    assert normalise('=== "Go"\n    go\nkept', "mkdocs")[1] == "kept\n"


@pytest.mark.parametrize(
    "front", ["---\n- a list\n---\nbody", "---\n: [\n---\nbody", "---\n\n---\nbody"]
)
def test_frontmatter_that_is_not_a_mapping_is_ignored(front):
    assert split_frontmatter(front) == ({}, "body")


def test_titles_come_from_the_frontmatter_the_first_heading_or_the_file_name():
    assert _title({"title": "T"}, "# Head", Path("a.md")) == "T"
    assert _title({"title": 3}, "text\n# Head \n", Path("a.md")) == "Head"
    assert _title({}, "no heading", Path("x/my-page.md")) == "My Page"


@pytest.mark.parametrize(
    ("pattern", "regex"),
    [
        ("**/*.md", r"(?:.*/)?[^/]*\.md\Z"),
        ("docs/*.md", r"docs/[^/]*\.md\Z"),
        ("a?c", r"a[^/]c\Z"),
        ("docs/**", r"docs/.*\Z"),
    ],
)
def test_globs_become_whole_path_regexes(pattern, regex):
    assert _glob_re(pattern).pattern == regex


def test_glob_matching_keeps_single_stars_inside_one_directory():
    assert _matches("a.md", ["**/*.md"]) and _matches("x/y/a.md", ["**/*.md"])
    assert not _matches("docs/x/a.md", ["docs/*.md"]) and _matches("docs/a.md", ["docs/*.md"])
    assert not _matches("a.mdx", ["*.md"]) and not _matches("ab/c", ["a?c"])
    assert _matches("docs/x/y", ["nope", "docs/**"])


def test_file_formats_by_extension_for_auto_sources():
    auto = Source(name="r", kind="local", path=".", format="auto")
    assert [file_format(auto, p) for p in ("a.md", "b.MDX", "c.markdown", "d.py", "e")] == [
        "markdown",
        "markdown",
        "markdown",
        "text",
        "text",
    ]
    assert file_format(_docs(format="mkdocs"), "d.py") == "mkdocs"


def _tree(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


LONG = "# Title\n\n" + "words " * 10 + "\n"


def test_without_git_files_come_from_the_include_globs_in_order(tmp_path):
    _tree(tmp_path, {"b.md": LONG, "a.md": LONG, "sub/c.md": LONG, "sub/skip.md": LONG})
    (tmp_path / "dir.md").mkdir()
    src = _docs(include=["*.md", "**/*.md"], exclude=["sub/skip.md"])
    got = [rel for _, rel in iter_source_files(tmp_path, src)]
    assert got == ["a.md", "b.md", "sub/c.md"]


@needs_git
def test_in_a_checkout_files_come_from_git_without_ignored_ones(tmp_path):
    _tree(
        tmp_path,
        {".gitignore": "ignored.md\n", "b.md": LONG, "a.md": LONG, "ignored.md": LONG, "x.py": ""},
    )
    run(tmp_path, "init", "-q")
    run(tmp_path, "add", "b.md")  # tracked; a.md stays untracked and still counts
    assert sorted(git_listed_files(tmp_path)) == [".gitignore", "a.md", "b.md", "x.py"]
    src = _docs(include=["**/*.md"], exclude=["b.md"])
    assert [(p, rel) for p, rel in iter_source_files(tmp_path, src)] == [
        (tmp_path / "a.md", "a.md")
    ]


def test_git_listing_falls_back_when_git_fails(tmp_path, monkeypatch):
    assert git_listed_files(tmp_path) is None  # not a checkout
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(
        load_mod.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 128, b"", b"")
    )
    assert git_listed_files(tmp_path) is None

    def boom(*a, **k):
        raise OSError("no git")

    monkeypatch.setattr(load_mod.subprocess, "run", boom)
    assert git_listed_files(tmp_path) is None
    monkeypatch.setattr(
        load_mod.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, b"a.md\0caf\xe9.md\0", b""),
    )
    assert git_listed_files(tmp_path) == ["a.md", "caf�.md"]


def test_documents_shorter_than_forty_characters_are_skipped(tmp_path):
    _tree(tmp_path, {"short.md": "x" * 39, "edge.md": "y" * 40, "code.py": "z = 1\n" * 8})
    src = Source(
        name="s", kind="local", path=".", format="auto", include=["*"], url_base="https://e.x/"
    )
    docs = {
        d.path: d
        for d in (
            load_mod._read_document(src, tmp_path / p, p)
            for p in ("short.md", "edge.md", "code.py")
        )
        if d
    }
    assert set(docs) == {"edge.md", "code.py"}
    assert docs["edge.md"] == Document("s", "edge.md", "Edge", "https://e.x/edge", "y" * 40 + "\n")
    code = docs["code.py"]
    assert (code.title, code.text) == ("code.py", "z = 1\n" * 8)  # source text kept as written


def test_load_source_logs_missing_and_loaded_sources(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    _tree(tmp_path / "docs", {"a.md": LONG, "tiny.md": "x"})
    m = Manifest(sources=[], base_dir=tmp_path)
    assert load_source(m, Source(name="gone", kind="local", path="nowhere"), tmp_path) == []
    docs = load_source(m, _docs(), tmp_path)
    assert [d.path for d in docs] == ["a.md"]
    events = [
        r.slop for r in caplog.records if getattr(r, "slop", {}).get("event") == "corpus.load"
    ]
    assert [(e["source"], e["status"], e.get("documents")) for e in events] == [
        ("gone", "missing", None),
        ("docs", "ok", 1),
    ]


def test_git_sources_live_under_the_corpus_dir(tmp_path):
    m = Manifest(sources=[])
    git = Source(name="g", kind="git", repo="r", ref="x")
    assert source_root(m, git, tmp_path) is None
    (tmp_path / "g").mkdir()
    assert source_root(m, git, tmp_path) == tmp_path / "g"


def test_load_document_only_returns_included_existing_files(tmp_path):
    _tree(tmp_path / "docs", {"a.md": LONG, "b.md": LONG, "c.txt": LONG})
    m = Manifest(sources=[_docs(exclude=["b.md"])], base_dir=tmp_path)
    assert load_document(m, "docs", "a.md", tmp_path).title == "Title"
    assert load_document(m, "nope", "a.md", tmp_path) is None
    assert load_document(m, "docs", "b.md", tmp_path) is None  # excluded
    assert load_document(m, "docs", "c.txt", tmp_path) is None  # not included
    assert load_document(m, "docs", "zz.md", tmp_path) is None  # missing
    gone = Manifest(sources=[Source(name="docs", kind="local", path="nowhere")], base_dir=tmp_path)
    assert load_document(gone, "docs", "a.md", tmp_path) is None


def test_a_fetched_source_loads_from_the_corpus_dir_in_its_own_format(tmp_path):
    corpus = tmp_path / "corpus"
    page = (
        "# Guide\n\n!!! note\n    Checkpoints keep the state of every thread.\n\nMore words here.\n"
    )
    _tree(corpus / "g", {"guide.md": page})
    # a byte that is not UTF-8 is replaced, not fatal
    (corpus / "g" / "latin.md").write_bytes(
        b"# Latin\n\ncaf\xe9 au lait, with enough words to keep.\n"
    )
    src = Source(name="g", kind="git", repo="r", ref="x", format="mkdocs", include=["*.md"])
    m = Manifest(sources=[src], base_dir=tmp_path)
    docs = {d.path: d for d in load_source(m, src, corpus)}
    assert set(docs) == {"guide.md", "latin.md"}
    assert "!!!" not in docs["guide.md"].text
    assert "Checkpoints keep the state of every thread." in docs["guide.md"].text
    assert "caf� au lait" in docs["latin.md"].text
    assert load_document(m, "g", "guide.md", corpus) == docs["guide.md"]
