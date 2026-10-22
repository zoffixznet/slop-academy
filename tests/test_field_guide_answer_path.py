"""The field-guide pages along the answer path (RAG, LangChain, LangGraph, structured output)
keep their structure, point at code that exists and quote the numbers the code uses.

Every `path.py:Symbol` pointer must name a symbol defined in that file, every constant or
setting the pages quote must match the code, the LangGraph diagram must be the one the engine
draws, and each page must carry the common-mistakes, debugging and production sections plus
at least ten answered questions.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
PAGES = ["rag-and-vector-databases", "langchain", "langgraph", "structured-output"]
SECTIONS = [
    "The concept",
    "Where this repo uses it",
    "Design trade-offs and alternatives",
    "Gotchas actually hit in this codebase",
    "Common mistakes",
    "How to debug it",
    "In production",
    "Questions you should be able to answer",
]
SYMBOL_RE = re.compile(r"`((?:src|tests)/[\w./-]+\.py):([A-Za-z_][\w.]*)`")
QUESTION_RE = re.compile(r"^- \*\*(?P<q>[^*]+)\*\*(?P<a>.*?)(?=^- \*\*|\Z)", re.M | re.S)


def page_text(page: str) -> str:
    return (GUIDE / f"{page}.md").read_text(encoding="utf-8")


def sections(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for block in text.split("\n## ")[1:]:
        title, _, body = block.partition("\n")
        out[title.strip()] = body
    return out


def github_anchor(heading: str) -> str:
    return re.sub(r"[^\w\s-]", "", heading.strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("page", PAGES)
def test_sections_present_and_in_order(page: str):
    titles = [t for t in sections(page_text(page)) if t in SECTIONS]
    assert titles == SECTIONS, f"{page}: {titles}"


@pytest.mark.parametrize("page", PAGES)
def test_at_least_ten_questions_each_with_an_answer(page: str):
    body = sections(page_text(page))["Questions you should be able to answer"]
    questions = QUESTION_RE.findall(body)
    assert len(questions) >= 10, f"{page}: {len(questions)} questions"
    for q, a in questions:
        assert q.rstrip().endswith(("?", ".")), f"{page}: {q!r}"
        assert len(a.split()) >= 10, f"{page}: no answer after {q!r}"


@pytest.mark.parametrize("page", PAGES)
def test_every_symbol_pointer_resolves(page: str):
    pointers = SYMBOL_RE.findall(page_text(page))
    assert pointers, f"{page}: expected path:Symbol pointers"
    missing = []
    for rel, symbol in pointers:
        path = ROOT / rel
        if not path.is_file():
            missing.append(f"{rel} (no such file)")
        elif not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, f"{page}.md points at what does not exist:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES)
def test_failure_mode_links_point_at_real_sections(page: str):
    catalogue = (GUIDE / "failure-modes.md").read_text(encoding="utf-8")
    anchors = {github_anchor(h) for h in re.findall(r"^#{2,4} (.+)$", catalogue, re.M)}
    links = re.findall(r"\]\(failure-modes\.md#([^)]+)\)", page_text(page))
    assert links, f"{page}: expected links into the failure-modes catalogue"
    assert [link for link in links if link not in anchors] == []


def quoted_numbers() -> list[tuple[str, str]]:
    """(page, phrase) pairs: each phrase is built from the value the code holds now."""
    from slop_academy.config import Settings
    from slop_academy.corpus.chunk import MIN_CHUNK_CHARS
    from slop_academy.engines import langgraph_rag, lc_agent, pydantic_ai
    from slop_academy.store.embeddings import OllamaEncoder
    from slop_academy.store.retriever import RRF_K

    defaults = {name: f.default for name, f in Settings.model_fields.items()}
    batch = inspect.signature(OllamaEncoder).parameters["batch_size"].default
    llm_src = (ROOT / "src" / "slop_academy" / "llm.py").read_text(encoding="utf-8")
    num_predict = re.search(r"num_predict=(\d+)", llm_src).group(1)
    screener_src = (ROOT / "src" / "slop_academy" / "screener" / "graph.py").read_text()
    nodes = len(re.findall(r"graph\.add_node\(", screener_src))
    words = {9: "nine"}
    return [
        ("rag-and-vector-databases", f"`RRF_K` is {RRF_K}"),
        ("rag-and-vector-databases", f"`MIN_CHUNK_CHARS` ({MIN_CHUNK_CHARS})"),
        (
            "rag-and-vector-databases",
            f"default {defaults['chunk_size']}/{defaults['chunk_overlap']} characters",
        ),
        ("rag-and-vector-databases", f"(defaults {defaults['top_k']} and {defaults['fetch_k']})"),
        ("rag-and-vector-databases", f"(default {defaults['min_dense_score']})"),
        ("rag-and-vector-databases", f"in batches of {batch}"),
        (
            "langchain",
            f'`ToolCallLimitMiddleware(tool_name="search_docs", run_limit={lc_agent._TOOL_CALLS_LIMIT})`',
        ),
        (
            "langchain",
            f'`ModelCallLimitMiddleware(run_limit={lc_agent._REQUEST_LIMIT}, exit_behavior="error")`',
        ),
        ("langchain", f"`num_predict={num_predict}`"),
        ("langchain", f"({defaults['llm_timeout_s']:.0f} s per call)"),
        ("langgraph", f"`MAX_REWRITES = {langgraph_rag.MAX_REWRITES}`"),
        ("langgraph", f"`RECURSION_LIMIT = {langgraph_rag.RECURSION_LIMIT}`"),
        ("langgraph", f"a {words[nodes]}-node `StateGraph`"),
        ("structured-output", f"(default {defaults['output_retries']})"),
        (
            "structured-output",
            f"({pydantic_ai._REQUEST_LIMIT} requests, {pydantic_ai._TOOL_CALLS_LIMIT} tool calls)",
        ),
        ("structured-output", f"`llm_calls × {num_predict}`"),
    ]


def test_quoted_numbers_match_the_code():
    stale = [
        f"{page}: {phrase}" for page, phrase in quoted_numbers() if phrase not in page_text(page)
    ]
    assert not stale, "pages quote values the code no longer has:\n" + "\n".join(stale)


def test_langgraph_diagram_is_the_one_the_engine_draws():
    from slop_academy.engines.langgraph_rag import mermaid

    text = page_text("langgraph")
    block = re.search(r"```mermaid\n(.*?)```", text, re.S).group(1)
    tidy = lambda s: [line.strip() for line in s.strip().splitlines()]  # noqa: E731
    assert tidy(block) == tidy(mermaid())
