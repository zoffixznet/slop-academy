import itertools
from pathlib import Path

from slop_academy.corpus.chunk import chunk_document, chunk_id
from slop_academy.corpus.load import Document, clean_mintlify, clean_mkdocs, normalise
from slop_academy.corpus.manifest import Source, load_manifest


def test_packaged_manifest_is_valid_and_pinned():
    import slop_academy.corpus.manifest as m

    manifest = load_manifest(m.DEFAULT_MANIFEST)
    git = [s for s in manifest.sources if s.kind == "git"]
    assert {s.name for s in git} >= {"langchain", "pydantic-ai", "adk"}
    for s in git:
        assert s.ref and len(s.ref) == 40, f"{s.name} must be pinned to a full commit sha"
        assert s.paths


def test_url_derivation():
    s = Source(
        name="x",
        kind="git",
        url_root="docs",
        url_base="https://ai.example.dev/",
        url_trailing_slash=True,
    )
    assert s.url_for("docs/agents/tools.md") == "https://ai.example.dev/agents/tools/"
    assert s.url_for("docs/graphs/index.md") == "https://ai.example.dev/graphs/"
    assert s.url_for("docs/index.md") == "https://ai.example.dev/"
    lc = Source(
        name="lc", kind="git", url_root="src/oss", url_base="https://docs.example.com/oss/python/"
    )
    assert (
        lc.url_for("src/oss/langgraph/interrupts.mdx")
        == "https://docs.example.com/oss/python/langgraph/interrupts"
    )


def test_mintlify_keeps_python_drops_js_and_jsx():
    body = "\n".join(
        [
            "import Foo from '/snippets/foo.mdx';",
            "Intro text.",
            "<Note>",
            "Inside note.",
            "</Note>",
            ":::python",
            "```python",
            "print('py')",
            "```",
            ":::",
            ":::js",
            "```typescript",
            "console.log('js')",
            "```",
            ":::",
        ]
    )
    out = clean_mintlify(body)
    assert "print('py')" in out and "console.log" not in out
    assert "<Note>" not in out and "Inside note." in out and "import Foo" not in out


def test_mkdocs_tabs_and_admonitions():
    body = "\n".join(
        [
            '=== "Python"',
            "",
            "    ```python",
            "    agent = Agent()",
            "    ```",
            "",
            '=== "Go"',
            "",
            '    --8<-- "examples/go/main.go"',
            "    go code here",
            "",
            '!!! warning "Careful"',
            "    Deprecated in 2.0.",
            "After.",
        ]
    )
    out = clean_mkdocs(body)
    assert "agent = Agent()" in out
    assert "go code here" not in out and "--8<--" not in out
    assert "Careful:" in out and "Deprecated in 2.0." in out and "After." in out


def test_frontmatter_title():
    meta, body = normalise("---\ntitle: Agents\n---\n# Heading\ntext\n", "mintlify")
    assert meta["title"] == "Agents" and body.startswith("# Heading")


def test_chunking_keeps_heading_path_and_stable_ids():
    text = "# Top\n\nintro paragraph that is long enough to keep around.\n\n## Sub\n\n" + (
        " ".join(f"Sentence {i} about retrieval and chunking." for i in range(80))
    )
    doc = Document(source="s", path="a.md", title="Top", url=None, text=text)
    chunks = chunk_document(doc, chunk_size=400, chunk_overlap=50)
    assert len(chunks) > 3
    assert any(c.heading == "Top > Sub" for c in chunks)
    assert all(len(c.text) <= 400 for c in chunks)
    again = chunk_document(doc, chunk_size=400, chunk_overlap=50)
    assert [c.id for c in chunks] == [c.id for c in again]
    assert chunk_id("s", "a.md", "h", "t") != chunk_id("s", "b.md", "h", "t")


def test_fixture_corpus_loads(fixture_docs):
    sources = {d.source for d in fixture_docs}
    assert sources == {"langchain", "langgraph", "pydantic-ai", "adk", "guide", "code"}
    pai = next(d for d in fixture_docs if d.source == "pydantic-ai")
    assert "Output modes:" in pai.text  # admonition unwrapped
    assert all(d.url or d.source in ("guide", "code") for d in fixture_docs)
    code = next(d for d in fixture_docs if d.source == "code")
    assert code.title == "ranking.py" and code.text.startswith('"""Reciprocal rank fusion')
    assert Path(__file__).exists()


SAMPLE = '''"""Module docstring: a small module used to check definition-aware chunking."""

import os

LIMIT = 3


def alpha(x):
    """First function: adds one to its argument and returns the result."""
    return x + 1


@staticmethod
def beta(y):
    """Second function, decorated, so its chunk starts on the decorator line."""
    return y * 2


class Small:
    """A short class that stays whole because it is under the chunk size."""

    def one(self):
        return 1


TAIL = os.getcwd()
'''


def _doc(text, path="pkg/mod.py", source="code"):
    return Document(source=source, path=path, title=path, url=None, text=text)


def test_python_chunks_follow_definitions_with_line_ranges():
    chunks = chunk_document(_doc(SAMPLE))
    by_heading = {c.heading: c for c in chunks}
    assert list(by_heading) == ["module", "alpha", "beta", "Small"]
    mod = by_heading["module"]
    assert mod.line_start == 1 and "import os" in mod.text and "LIMIT = 3" in mod.text
    assert by_heading["alpha"].line_start == 8 and by_heading["alpha"].line_end == 10
    assert by_heading["beta"].line_start == 13  # the decorator line, not the def
    assert by_heading["beta"].text.startswith("@staticmethod")
    assert by_heading["Small"].locator == "pkg/mod.py:L19-L23"
    assert all(c.title == "pkg/mod.py" for c in chunks)
    # The trailing assignment is too short for a chunk of its own and is dropped, not lost
    # into a neighbour: every chunk's text is exactly its own line range.
    lines = SAMPLE.splitlines()
    for c in chunks:
        assert c.text == "\n".join(lines[c.line_start - 1 : c.line_end]).strip("\n")
    assert chunk_document(_doc(SAMPLE)) == chunks  # ids and ranges are stable


def test_long_class_is_split_into_header_and_methods():
    methods = "\n\n".join(
        f'    def m{i}(self):\n        """Method {i} does a thing {"x" * 80}."""\n        return {i}'
        for i in range(8)
    )
    text = (
        'class Big:\n    """A long class whose header, docstring and attributes make one chunk '
        'and whose methods make one chunk each."""\n\n    limit = 5\n\n'
        f"{methods}\n"
    )
    chunks = chunk_document(_doc(text), chunk_size=300)
    headings = [c.heading for c in chunks]
    assert headings[0] == "Big" and chunks[0].text.startswith("class Big:")
    assert "limit = 5" in chunks[0].text and chunks[0].line_start == 1
    assert headings[1:] == [f"Big.m{i}" for i in range(8)]
    assert (
        chunks[1].text.lstrip().startswith("def m0") and chunks[1].line_end < chunks[2].line_start
    )
    # A chunk-size change does not alter line ranges, only how a big piece is cut.
    whole = chunk_document(_doc(text), chunk_size=5000)
    assert [c.heading for c in whole] == ["Big"] and whole[0].line_end == len(text.splitlines())


def test_unparseable_python_and_plain_text_fall_back_to_line_windows():
    from slop_academy.corpus.chunk import _line_windows

    broken = "def nope(:\n" + "x = 1\n" * 40
    chunks = chunk_document(_doc(broken), chunk_size=120)
    assert chunks and all(c.heading == "" and c.line_start for c in chunks)
    assert chunks[0].line_start == 1 and len(chunks) >= 2
    starts = [c.line_start for c in chunks]
    assert starts == sorted(starts)
    assert all(a.line_end < b.line_start for a, b in itertools.pairwise(chunks))
    windows = list(_line_windows(["a" * 50, "", "b" * 50, "c" * 50, "", "d" * 10], 10, 110))
    assert windows[0][:2] == (10, 11) and windows[0][2] == "a" * 50  # cut after the blank
    assert windows[-1][1] == 15
    makefile = chunk_document(
        _doc("target: ## help\n\tcmd\n" * 30, path="Makefile"), chunk_size=200
    )
    assert (
        makefile and makefile[0].heading == "" and makefile[0].locator.startswith("Makefile:L1-L")
    )


def test_glob_matcher_and_git_listing(tmp_path):
    import subprocess

    from slop_academy.corpus.load import _matches, git_listed_files, iter_source_files

    assert _matches("src/a/b/c.py", ["src/**/*.py"]) and _matches("src/x.py", ["src/**/*.py"])
    assert _matches("README.md", ["README.md"]) and not _matches("docs/README.md", ["README.md"])
    assert _matches("docs/labs/01.md", ["docs/**/*.md"]) and _matches("docs/x.md", ["docs/**/*.md"])
    assert not _matches("docs/field-guide/rag.md", ["docs/**/*.md"]) or _matches(
        "docs/field-guide/rag.md", ["docs/field-guide/**"]
    )
    assert _matches("a/changelog-js.mdx", ["**/changelog-js.mdx"])
    assert not _matches("src/a/b.pyc", ["src/**/*.py"])

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "data").mkdir()
    (repo / "src" / "keep.py").write_text("x = 1\n")
    (repo / "data" / "secret.py").write_text("y = 2\n")
    (repo / ".gitignore").write_text("/data/\n*.sqlite\n")
    (repo / "untracked.py").write_text("z = 3\n")
    (repo / "notes.sqlite").write_text("")
    assert git_listed_files(repo) is None  # not a checkout yet: the glob path is used
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "src/keep.py", ".gitignore"], cwd=repo, check=True)
    listed = set(git_listed_files(repo))
    assert listed == {"src/keep.py", ".gitignore", "untracked.py"}  # ignored files are out
    src = Source(name="repo", kind="local", path=".", format="auto", include=["**/*.py"])
    assert [rel for _, rel in iter_source_files(repo, src)] == ["src/keep.py", "untracked.py"]


def test_repo_source_resolves_to_the_checkout_root():
    import slop_academy.corpus.manifest as m
    from slop_academy.config import checkout_root
    from slop_academy.corpus.manifest import local_source_dir

    manifest = load_manifest(m.DEFAULT_MANIFEST)
    repo = manifest.get("repo")
    assert repo.kind == "local" and repo.format == "auto" and repo.path == "."
    assert local_source_dir(manifest, repo) == checkout_root()


def test_code_chunks_are_retrievable_and_cited_by_line(runtime):
    from fakes import FakeStructuredChat, ai, answer_json
    from slop_academy.engines.base import build_engine

    hits = runtime.retriever.search(
        "reciprocal rank fusion of dense and sparse rankings", source="code"
    )
    assert hits and hits[0].chunk.path == "ranking.py"
    fn = next(h.chunk for h in hits if h.chunk.heading == "rrf_fuse")
    assert fn.line_start and fn.locator == f"ranking.py:L{fn.line_start}-L{fn.line_end}"
    assert fn.text.startswith("def rrf_fuse")
    q = "How does rrf_fuse combine the dense and sparse rankings?"
    engine = build_engine(
        "chain", runtime, model=FakeStructuredChat(responses=[ai(answer_json(fn))])
    )
    result = engine.answer(q)
    assert result.status == "answered"
    cited = next(r.chunk for r in result.retrieved if r.chunk.id == fn.id)
    assert cited.locator.endswith(f"L{fn.line_end}")


def test_repo_source_never_indexes_solution_notes():
    import slop_academy.corpus.manifest as m
    from slop_academy.corpus.load import iter_source_files
    from slop_academy.corpus.manifest import local_source_dir

    manifest = load_manifest(m.DEFAULT_MANIFEST)
    repo = manifest.get("repo")
    paths = [rel for _, rel in iter_source_files(local_source_dir(manifest, repo), repo)]
    assert any(p.startswith("docs/labs/") for p in paths)
    assert not [p for p in paths if "/solutions/" in p]


def test_repo_source_leaves_out_the_first_hour_guide():
    """The guide prints sample answers to its own example questions; indexed, it would be
    the top hit for them and the first answer a newcomer sees would quote the sample."""
    import slop_academy.corpus.manifest as m
    from slop_academy.corpus.load import iter_source_files
    from slop_academy.corpus.manifest import local_source_dir

    manifest = load_manifest(m.DEFAULT_MANIFEST)
    repo = manifest.get("repo")
    paths = {rel for _, rel in iter_source_files(local_source_dir(manifest, repo), repo)}
    assert "docs/learning-path.md" in paths
    assert "docs/first-hour.md" not in paths


def test_the_field_guide_names_every_path_the_repo_source_leaves_out():
    """The field guide section on indexing the `repo` source spells out the exclude list, so a
    pattern added to the manifest is added to the page too."""
    from slop_academy.corpus.manifest import DEFAULT_MANIFEST

    root = Path(__file__).resolve().parents[1]
    page = (root / "docs" / "field-guide" / "rag-and-vector-databases.md").read_text()
    section = page.split("### Indexing source code: the `repo` source", 1)[1].split("\n#", 1)[0]
    repo = load_manifest(DEFAULT_MANIFEST).get("repo")
    assert repo.exclude and not [p for p in repo.exclude if f"`{p}`" not in section]


def test_field_guide_source_covers_its_subdirectories_and_the_repo_source_leaves_them():
    """The walkthroughs and reading-the-source guides are field-guide pages: one source
    indexes them, and the repo source (which excludes the whole directory) does not."""
    import slop_academy.corpus.manifest as m
    from slop_academy.config import checkout_root
    from slop_academy.corpus.load import iter_source_files
    from slop_academy.corpus.manifest import local_source_dir

    manifest = load_manifest(m.DEFAULT_MANIFEST)
    guide, repo = manifest.get("field-guide"), manifest.get("repo")
    guide_paths = {rel for _, rel in iter_source_files(checkout_root() / guide.path, guide)}
    assert "walkthroughs/adk.md" in guide_paths
    assert "reading-the-source/langgraph.md" in guide_paths
    assert "README.md" in guide_paths
    repo_paths = {rel for _, rel in iter_source_files(local_source_dir(manifest, repo), repo)}
    assert not {p for p in repo_paths if p.startswith("docs/field-guide/")}
