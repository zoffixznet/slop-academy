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
    assert sources == {"langchain", "langgraph", "pydantic-ai", "adk", "guide"}
    pai = next(d for d in fixture_docs if d.source == "pydantic-ai")
    assert "Output modes:" in pai.text  # admonition unwrapped
    assert all(d.url or d.source == "guide" for d in fixture_docs)
    assert Path(__file__).exists()
