"""The hooks lab 69 builds agentic search on, and the lab page itself.

`CorpusFiles` (src/slop_academy/corpus/files.py) opens the corpus as files: exactly the files
ingest reads, addressed as `<source>/<path>`, read as they are on disk now, and refused with a
reason for anything else. `excerpt()` turns a line range into a chunk the citation check
accepts. `LCAgentEngine.search_index` turns off `search_docs`, its limit and the engine's
fallback search, and `final_step_hint()` ends the system prompt. None of it is a file tool:
the tools, their caps, the engines that offer them and the measurement are the lab's work."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, SystemMessage

from conftest import FIXTURE_MANIFEST
from slop_academy.citations import citation_problems
from slop_academy.config import Settings
from slop_academy.corpus.files import CorpusFiles
from slop_academy.corpus.load import load_source
from slop_academy.corpus.manifest import load_manifest
from slop_academy.engines.base import REGISTRY
from slop_academy.engines.common import format_context
from slop_academy.engines.lc_agent import FINAL_STEP_HINT, LCAgentEngine
from slop_academy.errors import CorpusError
from slop_academy.schemas import Answer, Citation, RetrievedChunk
from test_engine_lc_agent import FakeToolCallingChat, answer_call

ROOT = Path(__file__).resolve().parents[1]
Q = "How does interrupt and Command resume work in LangGraph?"


# --- the corpus as files ------------------------------------------------------------------------


def _corpus(tmp_path: Path) -> CorpusFiles:
    """A one-source corpus with an excluded file, a file no glob includes, a binary file and
    a link that leads out of the source."""
    root = tmp_path / "docs"
    (root / "guide").mkdir(parents=True)
    (root / "guide" / "intro.md").write_text("# Intro\n\nfirst line\nsecond line\nthird line\n")
    (root / "guide" / "draft.md").write_text("# Draft\n\nnot published\n")
    (root / "notes.txt").write_text("not included\n")
    (root / "diagram.png").write_bytes(b"\x89PNG\r\n")
    (tmp_path / "secret.md").write_text("# Secret\n\noutside the corpus\n")
    os.symlink(tmp_path / "secret.md", root / "guide" / "escape.md")
    manifest = tmp_path / "sources.yaml"
    manifest.write_text(
        "sources:\n"
        "  - {name: docs, kind: local, path: docs, format: markdown,\n"
        "     include: ['**/*.md', '*.png'], exclude: ['**/draft.md'],\n"
        "     url_base: 'https://example.com/docs/'}\n"
    )
    return CorpusFiles(load_manifest(manifest), tmp_path / "corpus")


def test_the_files_are_the_ones_ingest_reads():
    manifest = load_manifest(FIXTURE_MANIFEST)
    files = CorpusFiles(manifest, Path("/nonexistent"))
    ingested = sorted(
        f"{d.source}/{d.path}"
        for s in manifest.sources
        for d in load_source(manifest, s, Path("/nonexistent"))
    )
    assert files.addresses() == ingested
    assert files.sources == [s.name for s in manifest.sources]


def test_from_settings_reads_the_manifest_in_use_and_can_narrow_the_sources():
    files = CorpusFiles.from_settings(Settings(), sources=["code"])
    assert files.addresses() == ["code/ranking.py"]
    with pytest.raises(CorpusError, match="no corpus source named 'nope'"):
        CorpusFiles.from_settings(Settings(), sources=["nope"])


@pytest.mark.parametrize(
    "address, reason",
    [
        ("", "empty file address"),
        ("/etc/passwd", "outside the corpus"),
        ("docs/../secret.md", "outside the corpus"),
        ("docs/guide/../../secret.md", "outside the corpus"),
        ("docs/guide/draft.md", "not a file in the corpus"),
        ("docs/notes.txt", "not a file in the corpus"),
        ("docs/diagram.png", "not a file in the corpus"),
        ("other/guide/intro.md", "not a file in the corpus"),
        ("docs/guide/escape.md", "links outside its source"),
    ],
)
def test_anything_outside_the_corpus_is_refused_with_a_reason(tmp_path, address, reason):
    files = _corpus(tmp_path)
    with pytest.raises(CorpusError, match=re.escape(reason)):
        files.read_text(address)


def test_addresses_are_normalised_before_the_lookup(tmp_path):
    files = _corpus(tmp_path)
    assert files.resolve(" ./docs/guide/intro.md ").address == "docs/guide/intro.md"
    assert files.resolve("docs\\guide\\intro.md").path == "guide/intro.md"


def test_reads_see_the_file_as_it_is_now_and_refresh_sees_new_files(tmp_path):
    files = _corpus(tmp_path)
    before = files.excerpt("docs/guide/intro.md", 3, 3)
    (tmp_path / "docs" / "guide" / "intro.md").write_text("# Intro\n\nedited line\n")
    after = files.excerpt("docs/guide/intro.md", 3, 3)
    assert (before.text, after.text) == ("first line", "edited line")
    assert before.id != after.id
    (tmp_path / "docs" / "guide" / "new.md").write_text("# New\n")
    assert "docs/guide/new.md" not in files.addresses()
    files.refresh()
    assert "docs/guide/new.md" in files.addresses()
    (tmp_path / "docs" / "guide" / "new.md").unlink()
    with pytest.raises(CorpusError, match="no longer exists"):
        files.read_text("docs/guide/new.md")


def test_an_excerpt_is_a_citable_chunk_with_its_line_range(tmp_path):
    files = _corpus(tmp_path)
    assert files.lines("docs/guide/intro.md")[2] == "first line"  # line 3
    chunk = files.excerpt("docs/guide/intro.md", 3, 99)  # clipped to the file
    assert (chunk.source, chunk.path, chunk.title) == (
        "docs",
        "guide/intro.md",
        "docs/guide/intro.md",
    )
    assert chunk.locator == "guide/intro.md:L3-L5"
    assert chunk.text == "first line\nsecond line\nthird line"
    assert chunk.url == "https://example.com/docs/guide/intro"
    hit = RetrievedChunk(chunk=chunk, score=0.0, rank=1)
    good = Answer(
        answer="a", citations=[Citation(chunk_id=chunk.id, quote="second line")], refused=False
    )
    bad = Answer(
        answer="a", citations=[Citation(chunk_id=chunk.id, quote="# Intro")], refused=False
    )
    assert citation_problems(good, [hit]) == []
    assert citation_problems(bad, [hit])  # line 1 was not read
    assert f'id="{chunk.id}"' in format_context([hit])
    with pytest.raises(CorpusError, match="has 5 lines; lines 7 to 9 are empty"):
        files.excerpt("docs/guide/intro.md", 7, 9)


# --- the lc-agent switch ------------------------------------------------------------------------


def test_lc_agent_searches_the_index_by_default(runtime):
    eng = LCAgentEngine(runtime, model=FakeToolCallingChat(responses=[]))
    assert eng.search_index is True
    assert eng.final_step_hint() == FINAL_STEP_HINT
    assert eng._system_prompt.endswith(FINAL_STEP_HINT)


HINT = "\n\nRead with the peek tool, then call the Answer tool."


class _FilesOnly(LCAgentEngine):
    """A toy file tool, enough to show the wiring: the lab's tools search and read."""

    search_index = False

    def final_step_hint(self) -> str:
        return HINT

    def extra_tools(self, run):
        files = CorpusFiles.from_settings(self.settings)

        def peek() -> str:
            """Read the first lines of the LangGraph page."""
            run.usage.tool_calls += 1
            chunk = files.excerpt("langgraph/graphs.md", 1, 12)
            run.set_retrieved([RetrievedChunk(chunk=chunk, score=0.0, rank=1)])
            # An excerpt has no similarity score for the output guard's grounding floor; a
            # file opened by name meets it the way explain.py's lookups do.
            run.top_dense = 1.0
            run.record_tool_call("peek", {})
            return format_context(run.retrieved)

        return [peek]


def _peek_call() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "peek", "args": {}, "id": "call_peek", "type": "tool_call"}],
    )


def test_with_the_index_off_the_agent_answers_from_its_own_tools(runtime):
    chunk = CorpusFiles.from_settings(runtime.settings).excerpt("langgraph/graphs.md", 1, 12)
    model = FakeToolCallingChat(responses=[_peek_call(), answer_call(chunk)])
    result = _FilesOnly(runtime, model=model).answer(Q)
    assert result.status == "answered"
    assert [t.tool for t in result.tool_log] == ["peek"]
    assert result.answer.citations[0].chunk_id == chunk.id
    system = model.seen[0][0]
    assert isinstance(system, SystemMessage) and system.content.endswith(HINT)
    assert "search_docs" not in system.content


def test_with_the_index_off_nothing_searches_it_on_the_models_behalf(runtime):
    model = FakeToolCallingChat(responses=[AIMessage(content="It resumes with Command.")])
    result = _FilesOnly(runtime, model=model).answer(Q)
    assert "fallback_search" not in result.trace
    assert result.retrieved == [] and result.tool_log == []
    assert result.status != "answered"


def test_an_excerpt_alone_does_not_meet_the_grounding_floor(runtime):
    """set_retrieved takes the floor from dense scores, which a file read does not have."""

    class NoFloor(_FilesOnly):
        def extra_tools(self, run):
            (peek,) = super().extra_tools(run)

            def peek_only() -> str:
                """Read the first lines of the LangGraph page."""
                text = peek()
                run.top_dense = 0.0
                return text

            return [peek_only]

    chunk = CorpusFiles.from_settings(runtime.settings).excerpt("langgraph/graphs.md", 1, 12)
    call = _peek_call()
    call.tool_calls[0]["name"] = "peek_only"
    result = NoFloor(
        runtime, model=FakeToolCallingChat(responses=[call, answer_call(chunk)])
    ).answer(Q)
    assert result.status == "refused"
    assert any(v.check == "grounding" and v.status == "block" for v in result.verdicts)


# --- the lab stays a lab ------------------------------------------------------------------------


def test_no_file_tool_or_file_search_engine_ships():
    assert not [
        n for n in REGISTRY if n not in {"chain", "langgraph", "pydantic-ai", "adk", "lc-agent"}
    ]
    source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py"))
    assert not re.search(r"def (grep|glob|read_file|glob_files|grep_files)\b", source)
    assert "FilesystemFileSearchMiddleware(" not in source
