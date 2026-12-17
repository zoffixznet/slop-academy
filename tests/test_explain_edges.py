"""`slop explain` edges: files that do not parse, non-Python targets, files added after the
index was built, a source with no files, the context budget, citations outside the context,
and the runtime-owning entry point."""

from __future__ import annotations

from pathlib import Path

import pytest

import test_explain
from fakes import FakeStructuredChat
from slop_academy import explain as ex
from slop_academy.config import Settings
from slop_academy.corpus.load import Document
from slop_academy.corpus.manifest import load_manifest
from slop_academy.errors import CorpusError
from slop_academy.schemas import Answer, Chunk, Citation, EngineResult

project = test_explain.project
code_rt = test_explain.code_rt
RANKER, FUSE_LINE = test_explain.RANKER, test_explain.FUSE_LINE
chunk_named, reply, run = test_explain.chunk_named, test_explain.reply, test_explain.run

BROKEN = "def ok():\n    return 1\n\ndef broken(:\n    pass\n"


def chunk(heading: str, text: str, path: str = "Makefile", line_start=None) -> Chunk:
    return Chunk(
        id=heading, source="repo", path=path, heading=heading, text=text, line_start=line_start
    )


# --- lookup ---------------------------------------------------------------------------------


def test_a_file_that_does_not_parse_has_no_definitions():
    assert list(ex.python_definitions(BROKEN)) == []
    doc = Document(source="repo", path="pkg/broken.py", title="", url=None, text=BROKEN)
    with pytest.raises(CorpusError, match="no 'ok'") as info:
        ex.find_symbol(doc, "ok")
    assert info.value.hint is None  # nothing to suggest instead


def test_names_in_code_that_does_not_parse_come_from_its_calls():
    refs = ex.referenced_names("    x = fuse(rankings)\n  print(len(x)) +\n")
    assert refs == [ex.Reference("fuse")]  # builtins (print, len) are left out


def test_non_python_targets_match_a_heading_then_a_line_start():
    doc = Document(source="repo", path="Makefile", title="Makefile", url=None, text="")
    chunks = [
        chunk("Targets", "help:\n\t@grep\nlint:\n\truff check\n"),
        chunk("Testing", "test:\n\tpytest -q\n"),
    ]
    picked, focus = ex.select_target(doc, chunks, ex.Target("Makefile", symbol="lint"))
    assert [c.heading for c in picked] == ["Targets"] and focus is None
    picked, _ = ex.select_target(doc, chunks, ex.Target("Makefile", symbol="testing"))
    assert [c.heading for c in picked] == ["Testing"]  # heading match, any case
    with pytest.raises(CorpusError, match="no 'deploy' in Makefile"):
        ex.select_target(doc, chunks, ex.Target("Makefile", symbol="deploy"))


def test_a_line_range_needs_line_numbers():
    doc = Document(source="repo", path="README.md", title="", url=None, text="")
    with pytest.raises(CorpusError, match="no line numbers") as info:
        ex.select_target(
            doc, [chunk("Intro", "text", "README.md")], ex.Target("README.md", lines=(1, 3))
        )
    assert "path:'Heading text'" in info.value.hint


def test_definitions_ignore_calls_on_expressions_and_empty_targets():
    target = chunk("run", "def run():\n    make().fuse(x)\n", "pkg/a.py", line_start=1)
    pool = [chunk("Ranker.fuse", "def fuse(self): ...", "pkg/r.py", line_start=1)]
    assert ex.find_definitions([target], pool, set()) == []  # receiver type unknown
    assert ex.find_definitions([], pool, set()) == []
    assert not ex._overlaps(chunk("m", "x", "README.md"), 1, 10)


def test_a_quote_that_is_only_punctuation_has_no_lines():
    c = chunk("f", "X = 1", "m.py", line_start=1)
    assert ex.quote_lines(c, '"."', ["X = 1"]) is None
    assert ex.quote_lines(c, "   ", ["X = 1"]) is None


# --- the run --------------------------------------------------------------------------------


def test_a_file_added_after_the_index_was_built_is_stale(code_rt, project):
    root, manifest = project
    (root / "pkg" / "extra.py").write_text(
        RANKER.replace("def fuse(", "def fuse_more(").replace("fuse(rankings", "fuse_more(rankings")
    )
    target = chunk_named(manifest, "pkg/extra.py", "fuse_more")
    exp = run(code_rt, manifest, "pkg/extra.py:fuse_more", reply(target, FUSE_LINE))
    assert exp.stale and exp.result.status == "answered"


def test_a_source_without_files_says_how_to_fetch_it(code_rt, tmp_path):
    manifest_file = tmp_path / "empty-manifest.yaml"
    manifest_file.write_text(
        "sources:\n  - name: repo\n    kind: local\n    path: nowhere\n"
        '    format: auto\n    include: ["**/*.py"]\n'
    )
    with pytest.raises(CorpusError, match="has no files") as info:
        run(code_rt, load_manifest(manifest_file), "pkg/ranker.py:fuse")
    assert "./slop corpus fetch" in info.value.hint


def test_related_code_over_the_context_budget_is_left_out(code_rt, project, monkeypatch):
    _, manifest = project
    target = chunk_named(manifest, "pkg/ranker.py", "fuse")
    monkeypatch.setattr(ex, "CONTEXT_CHARS", len(target.text) + 1)
    exp = run(code_rt, manifest, "pkg/ranker.py:fuse", reply(target, FUSE_LINE))
    assert exp.result.status == "answered"
    assert [e.role for e in exp.context] == ["target"]


def test_citations_of_chunks_outside_the_context_are_not_listed(project):
    _, manifest = project
    target = chunk_named(manifest, "pkg/ranker.py", "fuse")
    result = EngineResult(
        engine="explain",
        question="q",
        status="answered",
        answer=Answer(
            answer="a",
            citations=[
                Citation(chunk_id="not-in-context", quote="x"),
                Citation(chunk_id=target.id, quote=FUSE_LINE),
            ],
            refused=False,
        ),
    )
    roles = {target.id: ex.Excerpt(target, "target", "the code")}
    cites = ex._citations(result, roles, manifest, "repo", Settings(corpus_dir=Path("/x")))
    assert [c.chunk_id for c in cites] == [target.id]
    refused = result.model_copy(update={"answer": None, "status": "refused"})
    assert ex._citations(refused, roles, manifest, "repo", Settings()) == []


def test_explain_code_opens_and_closes_its_own_runtime(code_rt, project, monkeypatch):
    root, manifest = project
    monkeypatch.setenv("SLOP_CORPUS_MANIFEST", str(root.parent / "manifest.yaml"))
    target = chunk_named(manifest, "pkg/ranker.py", "fuse")
    model = FakeStructuredChat(responses=[reply(target, FUSE_LINE)])
    opened = []

    class Owned:
        def __enter__(self):
            opened.append("enter")
            return code_rt

        def __exit__(self, *exc):
            opened.append("exit")
            return False

    monkeypatch.setattr("slop_academy.runtime.build_runtime", lambda s: Owned())
    monkeypatch.setattr("slop_academy.llm.langchain_chat_model", lambda spec, s: model)
    exp = ex.explain_code(code_rt.settings, "pkg/ranker.py:fuse", question=None)
    assert exp.result.status == "answered" and exp.target == "pkg/ranker.py:fuse"
    assert opened == ["enter", "exit"]
