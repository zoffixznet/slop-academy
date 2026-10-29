"""The document-processing and agent-tools-and-sandboxing pages of the field guide point at
code that exists, keep the sections a second-edition page promises, and still describe the
code and the installed packages the way they behave.

A pointer is `path` or `path:Symbol` (dotted for methods and nested functions); every path
must exist and every symbol must be defined at that place in that file. Pointers into
installed packages are `tests/test_field_guide_whole.py`'s to resolve. Every `SLOP_*`
variable the pages name must be a setting or one the code reads from the environment, every
`make` target a Makefile target, every lab a page sends the reader to must exist, and each
page must carry the sections readers are told to expect, in order, with at least ten answered
questions at the end.

The behaviour checks pin what the pages state as fact about code that is not this
repository's: what Google ADK's code executors do with the environment, the network and the
timeout. A dependency bump that changes one of them fails here and sends the reader back to
the page.
"""

from __future__ import annotations

import ast
import inspect
import re
import typing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from slop_academy.config import Settings
from slop_academy.corpus import chunk, load
from slop_academy.corpus.manifest import Source
from slop_academy.web.security import OriginCheck
from test_field_guide_whole import environment_names
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
LABS = ROOT / "docs" / "labs"
DOCS_PAGE = GUIDE / "document-processing.md"
TOOLS_PAGE = GUIDE / "agent-tools-and-sandboxing.md"
PAGES = [DOCS_PAGE, TOOLS_PAGE]
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)
SETTING_RE = re.compile(r"`SLOP_([A-Z0-9_]+)(?:=[^`]*)?`")
TARGET_RE = re.compile(r"^([a-zA-Z0-9_-]+):", re.M)
LAB_RE = re.compile(r"\b[Ll]abs? (\d{2})\b|\[(\d{2})\]\(\.\./labs/")
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]


def text(page: Path) -> str:
    return page.read_text(encoding="utf-8")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_cited_paths_and_symbols_exist(page: Path):
    cites = CITE_RE.findall(text(page))
    assert sum(1 for _, sym in cites if sym) >= 10, f"{page.name} cites too few symbols"
    missing = []
    for rel, symbol in cites:
        path = ROOT / rel.rstrip(".,:")
        if not path.exists():
            missing.append(f"{rel} (no such file)")
        elif symbol and not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, f"{page.name} points at what does not exist:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_named_settings_exist(page: Path):
    fields = {name.upper() for name in Settings.model_fields} | environment_names()
    named = set(SETTING_RE.findall(text(page)))
    assert named, f"{page.name} names no SLOP_ setting"
    unknown = sorted(n for n in named if n not in fields)
    assert not unknown, f"{page.name} names settings that do not exist: {unknown}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_make_targets_exist(page: Path):
    targets = set(TARGET_RE.findall((ROOT / "Makefile").read_text(encoding="utf-8")))
    named = set(re.findall(r"`make ([a-zA-Z0-9_-]+)", text(page)))
    assert named <= targets, f"{page.name}: {sorted(named - targets)}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_labs_sent_to_exist(page: Path):
    numbers = {a or b for a, b in LAB_RE.findall(text(page))}
    assert numbers, f"{page.name} sends the reader to no lab"
    missing = sorted(n for n in numbers if not list(LABS.glob(f"{n}-*.md")))
    assert not missing, f"{page.name} names labs that do not exist: {missing}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_second_edition_sections_in_order(page: Path):
    body = text(page)
    positions = [body.find(f"\n{heading}\n") for heading in SECTIONS]
    missing = [h for h, p in zip(SECTIONS, positions, strict=True) if p < 0]
    assert not missing, f"{page.name} is missing {missing}"
    assert positions == sorted(positions), f"{page.name}: sections out of order"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_at_least_ten_answered_questions(page: Path):
    questions = text(page).split("\n## Questions you should be able to answer\n")[1]
    items = re.findall(r"^- \*\*(.+?)\*\*\s+(.+?)(?=^- \*\*|\Z)", questions, re.M | re.S)
    assert len(items) >= 10, f"{page.name} has {len(items)} questions"
    for question, answer in items:
        assert question.rstrip().endswith("?"), question
        assert len(answer.split()) >= 15, f"answer too short: {question}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_relative_links_resolve(page: Path):
    broken = [
        target
        for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", text(page))
        if not (page.parent / target).exists()
    ]
    assert not broken, f"{page.name}: {broken}"


def test_the_pages_link_to_each_other():
    assert "(agent-tools-and-sandboxing.md)" in text(DOCS_PAGE)
    assert "(document-processing.md)" in text(TOOLS_PAGE)


# -- document-processing.md: the page keeps up with the pipeline ------------------------------


def _functions(module) -> set[str]:
    tree = ast.parse(inspect.getsource(module))
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


def test_every_chunker_and_cleaner_is_on_the_page():
    """A new chunker or a new markup cleaner is a new extraction path the page must explain."""
    body = text(DOCS_PAGE)
    chunkers = {f for f in _functions(chunk) if f.startswith("chunk_") and f != "chunk_id"}
    cleaners = {f for f in _functions(load) if f.startswith("clean_")}
    assert chunkers >= {"chunk_markdown", "chunk_python", "chunk_text"}
    assert cleaners >= {"clean_mintlify", "clean_mkdocs"}
    missing = sorted(f for f in chunkers | cleaners if f"py:{f}`" not in body)
    assert not missing, f"document-processing.md does not cover {missing}"


def test_every_source_format_is_named_on_the_page():
    body = text(DOCS_PAGE)
    formats = typing.get_args(Source.model_fields["format"].annotation)
    assert formats
    missing = [f for f in formats if f"`{f}`" not in body]
    assert not missing, f"document-processing.md does not name the formats {missing}"


def test_the_numbers_the_page_states_are_the_code_s():
    body = text(DOCS_PAGE)
    assert chunk.MIN_CHUNK_CHARS == 60 and "(60 characters)" in body
    assert Settings.model_fields["chunk_size"].default == 1200 and "(1200 characters)" in body
    assert (
        Settings.model_fields["chunk_overlap"].default == 150
        and "`SLOP_CHUNK_OVERLAP` (150)" in body
    )
    assert "len(body.strip()) < 40" in inspect.getsource(load._read_document)
    assert "under 40 characters" in body
    assert 'errors="replace"' in inspect.getsource(load._read_document)


def test_unparseable_python_still_lands_in_the_index():
    """The fallback the page holds up as the pattern for bad extraction."""
    broken = "def ok():\n    return 1\n\ndef broken(:\n" + "    x = 'filler text line'\n" * 40
    doc = load.Document(source="s", path="bad.py", title="bad.py", url=None, text=broken)
    chunks = chunk.chunk_document(doc, chunk_size=300)
    assert chunks and all(c.line_start is not None for c in chunks)
    assert {c.heading for c in chunks} == {""}


# -- agent-tools-and-sandboxing.md: what the page says the frameworks do ----------------------


def test_adk_unsafe_local_executor_hands_the_child_the_whole_environment():
    from google.adk.code_executors import unsafe_local_code_executor as unsafe
    from google.adk.code_executors.base_code_executor import BaseCodeExecutor

    source = inspect.getsource(unsafe.UnsafeLocalCodeExecutor.execute_code)
    assert "dict(os.environ)" in source
    assert "start_new_session=True" in source
    assert BaseCodeExecutor.model_fields["timeout_seconds"].default is None
    assert "defaults to none" in text(TOOLS_PAGE)


def test_adk_container_executor_hardening_matches_the_page():
    from google.adk.code_executors import base_code_executor

    source = (
        Path(base_code_executor.__file__)
        .with_name("container_code_executor.py")
        .read_text(encoding="utf-8")
    )
    assert "network_enabled: bool = False" in source
    assert "cap_drop=['ALL']" in source
    assert "security_opt=['no-new-privileges']" in source
    assert "timeout_seconds: int = Field(default=300" in source
    # No memory or process-count limit is passed when the container starts.
    started = source.split("containers.run(", 1)[1].split("\n    )", 1)[0]
    assert "network_disabled" in started
    assert "mem_limit" not in started and "pids_limit" not in started
    body = text(TOOLS_PAGE)
    assert "300 seconds by default" in body and "no memory or process-count limit" in body


def test_origin_check_lets_requests_without_origin_through():
    """The page's point about server-side fetch tools: no Origin and no Referer is a script,
    and the check lets it through; a foreign Origin is refused."""

    async def ok(request):
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/x", ok, methods=["POST"])])
    app.add_middleware(OriginCheck)
    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        assert client.post("/x").status_code == 200
        foreign = client.post("/x", headers={"Origin": "https://evil.example"})
        assert foreign.status_code == 403


def test_the_web_job_timeout_is_cooperative():
    """`_time_out` sets the cancel flag and finishes the job record; it stops no thread."""
    from slop_academy.web.jobs import JobManager

    source = inspect.getsource(JobManager._time_out)
    assert "_cancel.set()" in source
    assert "kill" not in source and "terminate" not in source
    assert "cooperative" in text(TOOLS_PAGE)
