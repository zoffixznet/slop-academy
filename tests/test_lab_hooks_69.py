"""The hooks lab 69 builds agentic search on, and the lab page itself.

`CorpusFiles` (src/slop_academy/corpus/files.py) opens the corpus as files: exactly the files
ingest reads, addressed as `<source>/<path>`, read as they are on disk now, and refused with a
reason for anything else. `excerpt()` turns a line range into a chunk the citation check
accepts. `LCAgentEngine.search_index` turns off `search_docs`, its limit and the engine's
fallback search, and `final_step_hint()` ends the system prompt. None of it is a file tool:
the tools, their caps, the engines that offer them and the measurement are the lab's work."""

from __future__ import annotations

import inspect
import os
import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, SystemMessage

import test_field_guide_gap_sections as gap
import test_lab_pages_27_38 as base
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


# --- the lab page -------------------------------------------------------------------------------

LAB = ROOT / "docs" / "labs" / "69-agentic-search.md"


def test_lab_layout_and_pointers():
    base.test_sections_in_order(LAB)
    base.test_links_and_anchors_resolve(LAB)
    base.test_reading_list_quotes_name_real_sections(LAB)
    base.test_checkpoint_questions_are_numbered(LAB)
    base.test_eval_commands_name_the_lab(LAB)


def test_lab_states_time_and_requirements():
    part = base.section(base.read(LAB), "Time and requirements")
    assert re.search(r"About \d+ hours hands-on", part)
    assert "GPU" in part and "Dependenc" in part


def test_call_forms_in_the_lab_are_defined():
    source = "\n".join(
        base.read(p) for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = {
        a or b
        for a, b in re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M)
    }
    names = {a or b for a, b in base.CALL_RE.findall(base.read(LAB))}
    assert names, "the lab names the functions it builds on"
    assert not names - defined, sorted(names - defined)


@pytest.mark.parametrize(
    "path, symbols",
    [
        ("src/slop_academy/corpus/files.py", ["CorpusFiles", "excerpt", "from_settings"]),
        (
            "src/slop_academy/engines/lc_agent.py",
            ["search_index", "final_step_hint", "FINAL_STEP_HINT"],
        ),
        ("src/slop_academy/engines/common.py", ["set_retrieved", "record_tool_call"]),
        ("src/slop_academy/guardrails/checks.py", ["check_support"]),
        ("src/slop_academy/evals/runner.py", ["peak_input_tokens", "tool_log"]),
        ("src/slop_academy/engines/base.py", ["REGISTRY"]),
        ("src/slop_academy/web/app.py", ["ENGINE_NOTES"]),
        ("src/slop_academy/explain.py", ["top_dense"]),
    ],
)
def test_files_and_symbols_the_lab_points_at_exist(path: str, symbols: list[str]):
    assert f"`{path}`" in base.read(LAB), path
    text = (ROOT / path).read_text(encoding="utf-8")
    assert all(s in text for s in symbols), path


def test_the_numbers_the_lab_quotes_are_the_repositorys():
    """Golden-hard's size and its code-only cases, the search limit and the model-call limit
    the hints and the time estimate lean on."""
    from slop_academy.engines import lc_agent
    from slop_academy.evals.datasets import load_dataset

    hard = load_dataset("golden-hard").cases
    page = " ".join(base.read(LAB).split())
    assert f"Golden-hard has {len(hard)} cases" in page
    assert f"{sum(c.id.startswith('hr-') for c in hard)} `hr-` cases" in page
    assert lc_agent._TOOL_CALLS_LIMIT == 6 and "limit of 6" in page
    assert lc_agent._REQUEST_LIMIT == 12 and "up to 12 model calls" in page
    assert Settings().min_dense_score > 0  # the grounding floor the hints warn about


def test_the_hints_cover_what_a_model_written_search_can_do_wrong():
    """A file tool's risks are part of the lab: a pattern that never finishes, a listing that
    skips the injection scan, and a made-up score that opens the grounding floor."""
    from slop_academy.guardrails.policy import Guardrails

    hints = " ".join(base.read(LAB).split("## Hints")[1].split("## Eval command")[0].split())
    assert "`re` has no timeout" in hints and "time budget per call" in hints
    # the pattern the page names is one the standard library cannot be told to give up on
    assert "(a|aa)+b" in hints and "timeout" not in inspect.signature(re.compile).parameters
    assert "`Guardrails.check_context()`" in hints and hasattr(Guardrails, "check_context")
    assert "clears it for the whole answer" in hints
    requirements = base.read(LAB).split("## Time and requirements")[1].split("## Before")[0]
    assert "`re` for the search" not in " ".join(requirements.split())


def test_the_langchain_file_search_is_as_the_lab_describes():
    from langchain.agents.middleware.file_search import FilesystemFileSearchMiddleware

    tools = {t.name for t in FilesystemFileSearchMiddleware(root_path=str(ROOT)).tools}
    assert tools == {"glob_search", "grep_search"}  # no read tool


# --- the field-guide section --------------------------------------------------------------------

SECTION = (
    "rag-and-vector-databases",
    "Agentic search: file tools instead of an index",
    700,
    6,
    2,
    [r"agentic search beat an index", r"file tool"],
)


def test_the_field_guide_section_sits_has_substance_and_is_asked_about():
    gap.test_section_sits_between_the_repo_section_and_the_mistakes(SECTION)
    gap.test_section_has_substance_and_pointers(SECTION)
    gap.test_page_asks_about_the_section(SECTION)
