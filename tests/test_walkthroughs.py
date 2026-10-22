"""The engine walkthroughs cite real files and real symbols.

A walkthrough names code as `path` or `path:Symbol` (dotted for methods and nested
functions, e.g. `src/slop_academy/engines/chain.py:ChainEngine.answer`). Every path must exist
and every symbol must be defined at that place in that file, so a rename that would leave a
walkthrough pointing at nothing fails here.
"""

import ast
import re
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WALKS = ROOT / "docs" / "field-guide" / "walkthroughs"
PAGES = sorted(p for p in WALKS.glob("*.md") if p.name != "README.md")
EXPECTED = {"chain", "langgraph", "pydantic-ai", "adk", "lc-agent", "screener"}
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)


def _defined(body: list[ast.stmt], name: str) -> ast.AST | None:
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return node
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return node
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
        ):
            return node
    return None


@cache
def _parse(path: Path, mtime_ns: int) -> ast.Module:
    """A file's syntax tree, parsed once per version of the file; many pages cite the same
    files, and the trees are only read."""
    return ast.parse(path.read_text(encoding="utf-8"))


def symbol_exists(path: Path, symbol: str) -> bool:
    """Whether a dotted name is defined in a Python file: module-level names, then class
    attributes, methods and functions nested inside functions."""
    node: ast.AST = _parse(path, path.stat().st_mtime_ns)
    for part in symbol.split("."):
        found = _defined(getattr(node, "body", []), part)
        if found is None:
            return False
        node = found
    return True


MEMBER_RE = re.compile(r"`([A-Z]\w+)\.(\w+)`")


@cache
def repo_classes() -> dict[str, list[ast.ClassDef]]:
    """Every class defined under src/, by name. Parsed once per run; callers only read it."""
    classes: dict[str, list[ast.ClassDef]] = {}
    for path in (ROOT / "src" / "slop_academy").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                classes.setdefault(node.name, []).append(node)
    return classes


def citations(page: Path) -> list[tuple[str, str]]:
    return CITE_RE.findall(page.read_text(encoding="utf-8"))


def test_every_engine_and_the_screener_has_a_walkthrough():
    assert {p.stem for p in PAGES} == EXPECTED
    index = (WALKS / "README.md").read_text(encoding="utf-8")
    for page in PAGES:
        assert f"({page.name})" in index, f"README.md does not link {page.name}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_cited_paths_and_symbols_exist(page: Path):
    cites = citations(page)
    assert any(sym for _, sym in cites), f"{page.name} cites no symbols"
    missing = []
    for rel, symbol in cites:
        path = ROOT / rel.rstrip(".,")
        if not path.exists():
            missing.append(rel)
        elif symbol and not (path.suffix == ".py" and symbol_exists(path, symbol)):
            missing.append(f"{rel}:{symbol}")
    assert not missing, f"{page.name} cites what does not exist:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_bare_class_members_exist(page: Path):
    """`Class.member` without a path: when the class is one of this repository's, the member
    must be defined on it. Framework classes (`Runner.run_async`) and pydantic's inherited
    `model_*` methods are not checked."""
    classes = repo_classes()
    missing = [
        f"{cls}.{member}"
        for cls, member in MEMBER_RE.findall(page.read_text(encoding="utf-8"))
        if cls in classes
        and not member.startswith("model_")
        and not any(_defined(c.body, member) for c in classes[cls])
    ]
    assert not missing, f"{page.name} names members that do not exist:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_walkthrough_covers_the_trace_and_the_knobs(page: Path):
    text = page.read_text(encoding="utf-8")
    for heading in ("## The trace", "## Where the time went", "## Changing the behaviour"):
        assert heading in text, f"{page.name} has no '{heading}' section"


def test_symbol_resolution():
    here = Path(__file__)
    assert symbol_exists(here, "symbol_exists")
    assert symbol_exists(ROOT / "src/slop_academy/engines/chain.py", "ChainEngine.answer")
    assert symbol_exists(
        ROOT / "src/slop_academy/engines/adk/agent.py", "build_agent.before_model_callback"
    )
    assert not symbol_exists(ROOT / "src/slop_academy/engines/chain.py", "ChainEngine.nope")


def test_capture_script_renders_the_span_tree():
    import importlib.util

    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from slop_academy import tracing
    from slop_academy.config import Settings

    spec = importlib.util.spec_from_file_location(
        "capture_trace", ROOT / "scripts/capture_trace.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    exp = InMemorySpanExporter()
    tracing.configure_tracing(Settings(), exporter=exp)
    try:
        with tracing.span("engine.answer", engine="chain") as outer:
            with tracing.span("retrieval", k=5):
                pass
            tracing.set_attributes(outer, status="answered", llm_calls=1)
        records = mod.span_records(list(exp.get_finished_spans()))
    finally:
        tracing.shutdown_tracing()
    assert [r["name"] for r in records] == ["engine.answer", "retrieval"]
    assert records[1]["parent"] == records[0]["id"]
    lines = mod.render_tree(records).splitlines()
    assert lines[0].startswith("engine.answer ") and "status=answered" in lines[0]
    assert lines[1].startswith("  retrieval ") and "k=5" in lines[1]


INDEX_ROW_RE = re.compile(
    r"^\| `([\w-]+)` \| (\d+) \| (\d+) \| (\d+) / (\d+) \| ([\d.]+) s \|", re.M
)
ANSWER_SPAN_RE = re.compile(r"^engine\.answer\s+\d+ms\s+(\d+)ms\s+(.*)$", re.M)
TOKENS_RE = re.compile(r"prompt=(\d+) completion=(\d+) tokens")


def trace_block(page: Path) -> str:
    text = page.read_text(encoding="utf-8").partition("## The trace")[2]
    return text.partition("```text")[2].partition("```")[0]


def test_index_table_matches_the_pages():
    """The summary table in README.md (calls, tool calls, tokens, total time) is what each
    engine page's trace shows, so the two never drift apart."""
    rows = INDEX_ROW_RE.findall((WALKS / "README.md").read_text(encoding="utf-8"))
    assert {r[0] for r in rows} == EXPECTED - {"screener"}
    for engine, calls, tools, prompt, completion, seconds in rows:
        trace = trace_block(WALKS / f"{engine}.md")
        total_ms, attrs = ANSWER_SPAN_RE.search(trace).groups()
        attributes = dict(a.split("=") for a in attrs.split() if "=" in a)
        assert attributes["llm_calls"] == calls, engine
        assert attributes.get("tool_calls", "0") == tools, engine
        tokens = TOKENS_RE.findall(trace)
        assert len(tokens) == int(calls), f"{engine}: one token line per model call"
        assert sum(int(p) for p, _ in tokens) == int(prompt), engine
        assert sum(int(c) for _, c in tokens) == int(completion), engine
        assert round(int(total_ms) / 1000, 1) == float(seconds), engine
