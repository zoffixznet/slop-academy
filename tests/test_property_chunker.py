"""Property tests for the chunker: no text lost, no chunk over the limit, headings kept,
line ranges that point at the right lines, and ids that only change when the content does."""

from __future__ import annotations

import ast
import re

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from slop_academy.corpus.chunk import (
    MIN_CHUNK_CHARS,
    _line_windows,
    chunk_document,
    chunk_id,
    chunk_markdown,
    chunk_python,
    chunk_text,
    source_lines,
)
from slop_academy.corpus.load import Document

SETTINGS = settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

word = st.from_regex(r"[a-z]{1,9}", fullmatch=True)
# Any line content, including characters str.splitlines() treats as line breaks (form feed,
# vertical tab, file/group separators, NEL, LS, PS) but never "\n" or "\r".
line_text = st.text(
    alphabet=st.characters(blacklist_characters="\n\r", blacklist_categories=("Cs",)),
    max_size=120,
)


def _doc(path: str, text: str, source: str = "src") -> Document:
    return Document(source=source, path=path, title=path, url=None, text=text)


def _python_lines(text: str) -> list[str]:
    """Lines as the Python tokenizer (and every editor) counts them: \\n, \\r\\n or \\r."""
    return re.split(r"\r\n|\r|\n", text)


# --- line windows -----------------------------------------------------------------------------


@SETTINGS
@given(lines=st.lists(line_text, max_size=60), chunk_size=st.integers(1, 400))
def test_line_windows_partition_the_lines(lines, chunk_size):
    windows = list(_line_windows(lines, 1, chunk_size))
    # Contiguous, non-overlapping, covering every line exactly once.
    expected_start = 1
    for start, end, text in windows:
        assert start == expected_start
        assert end >= start
        assert text == "\n".join(lines[start - 1 : end]).strip("\n")
        expected_start = end + 1
    assert expected_start == len(lines) + 1


@SETTINGS
@given(lines=st.lists(line_text, max_size=60), chunk_size=st.integers(1, 400))
def test_line_windows_respect_the_size_unless_one_line_is_longer(lines, chunk_size):
    for start, end, _ in _line_windows(lines, 1, chunk_size):
        size = sum(len(line) + 1 for line in lines[start - 1 : end])
        assert size <= chunk_size or start == end


# --- markdown ---------------------------------------------------------------------------------


@st.composite
def markdown_docs(draw):
    """A markdown document of headed sections whose body words are unique and say which
    section they belong to, plus the heading path each section should carry."""
    n_sections = draw(st.integers(1, 6))
    stack: list[str | None] = [None, None, None]
    sections: list[tuple[str, list[str]]] = []
    parts: list[str] = []
    for si in range(n_sections):
        level = draw(st.integers(1, 3))
        title = " ".join(draw(st.lists(word, min_size=1, max_size=3))).title() + f" S{si}"
        stack[level - 1] = title
        for deeper in range(level, 3):
            stack[deeper] = None
        heading = " > ".join(h for h in stack if h)
        n_words = draw(st.integers(12, 120))
        lengths = draw(st.lists(st.integers(1, 9), min_size=n_words, max_size=n_words))
        tokens = [f"q{si}x{wi}" + "z" * ln for wi, ln in enumerate(lengths)]
        breaks = draw(st.lists(st.sampled_from([" ", " ", " ", "\n", "\n\n"]), min_size=n_words))
        body = "".join(t + (breaks[i] if i < len(breaks) else " ") for i, t in enumerate(tokens))
        parts.append("#" * level + " " + title + "\n\n" + body.strip() + "\n")
        sections.append((heading, tokens))
    return "\n".join(parts), sections


def _lost_runs(tokens: list[str], kept: set[str]) -> list[list[str]]:
    """Maximal runs of consecutive tokens that made it into no chunk."""
    runs: list[list[str]] = []
    current: list[str] = []
    for t in tokens:
        if t in kept:
            if current:
                runs.append(current)
            current = []
        else:
            current.append(t)
    if current:
        runs.append(current)
    return runs


@SETTINGS
@given(
    doc=markdown_docs(),
    chunk_size=st.integers(120, 700),
    overlap_frac=st.floats(0.0, 0.3),
)
def test_markdown_chunks_fit_and_lose_only_short_pieces(doc, chunk_size, overlap_frac):
    text, sections = doc
    chunks = chunk_markdown(_doc("guide.md", text), chunk_size, int(chunk_size * overlap_frac))
    for c in chunks:
        assert len(c.text) <= chunk_size
        assert c.line_start is None and c.line_end is None
    for heading, tokens in sections:
        kept = set(" ".join(c.text for c in chunks if c.heading == heading).split())
        # The only text that may go missing is a size-split piece shorter than the minimum
        # chunk length (see the known-defect test below). Two such pieces can sit next to each
        # other (the tail of a paragraph cut by words, then a short paragraph), never more.
        for run in _lost_runs(tokens, kept):
            assert len(" ".join(run)) < 2 * MIN_CHUNK_CHARS, (heading, run)


@pytest.mark.xfail(
    strict=True,
    reason="known defect: a size-split piece under MIN_CHUNK_CHARS is dropped with its text",
)
def test_markdown_keeps_the_short_tail_of_a_long_section():
    body = "First paragraph " + "x" * 1180 + ".\n\nSee the API reference for details."
    chunks = chunk_markdown(_doc("guide.md", "# Topic\n\n" + body + "\n"), 1200, 150)
    assert any("API reference" in c.text for c in chunks)


@SETTINGS
@given(doc=markdown_docs(), chunk_size=st.integers(120, 700))
def test_markdown_chunks_carry_the_heading_of_their_words(doc, chunk_size):
    text, sections = doc
    owner = {t: heading for heading, tokens in sections for t in tokens}
    for c in chunk_markdown(_doc("guide.md", text), chunk_size, 0):
        for token in c.text.split():
            assert owner[token] == c.heading


# --- python -----------------------------------------------------------------------------------

# Characters that end a line for str.splitlines() but are ordinary characters (in a comment or
# a string) to Python.
_ODD_BREAKS = ["\x0c", "\x0b", "\x1c", "\x1d", "\x1e", "\x85", " ", " "]
comment_text = st.lists(st.one_of(word, st.sampled_from(_ODD_BREAKS)), min_size=1, max_size=8).map(
    " ".join
)


@st.composite
def python_modules(draw):
    """Source for a module of top-level functions and classes with comments and statements of
    varied length, and the names it defines."""
    out = ['"""Generated module."""', "", "import os", ""]
    names: list[str] = []
    for i in range(draw(st.integers(1, 6))):
        if draw(st.booleans()):
            out.append(f"# {draw(comment_text)}")
        kind = draw(st.sampled_from(["def", "class"]))
        if kind == "def":
            if draw(st.booleans()):
                out.append("@staticmethod")
            out.append(f"def func_{i}(arg):")
            for j in range(draw(st.integers(1, 30))):
                pad = "v" * draw(st.integers(0, 60))
                out.append(f"    value_{j} = {pad!r}  # {draw(comment_text)}")
            out.append("    return arg")
            names.append(f"func_{i}")
        else:
            out.append(f"class Thing_{i}:")
            out.append(f'    """Thing number {i}."""')
            for m in range(draw(st.integers(0, 5))):
                out.append("")
                out.append(f"    def method_{m}(self):")
                for j in range(draw(st.integers(1, 12))):
                    pad = "w" * draw(st.integers(0, 60))
                    out.append(f"        item_{j} = {pad!r}")
                out.append("        return self")
            names.append(f"Thing_{i}")
        out.append("")
        out.append(f"CONSTANT_{i} = {i}")
        out.append("")
    return "\n".join(out) + "\n", names


@SETTINGS
@given(module=python_modules(), chunk_size=st.integers(150, 900))
def test_python_line_ranges_point_at_the_chunk_text(module, chunk_size):
    source, _ = module
    lines = _python_lines(source)
    for c in chunk_python(_doc("pkg/mod.py", source), chunk_size):
        assert c.line_start is not None and c.line_end is not None
        assert 1 <= c.line_start <= c.line_end <= len(lines)
        assert c.text == "\n".join(lines[c.line_start - 1 : c.line_end]).strip("\n")


@SETTINGS
@given(module=python_modules(), chunk_size=st.integers(150, 900))
def test_python_chunks_are_named_after_the_definition_they_sit_in(module, chunk_size):
    source, names = module
    tree = ast.parse(source)
    spans = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            first = min([node.lineno, *[d.lineno for d in node.decorator_list]])
            spans[node.name] = (first, node.end_lineno)
    chunks = chunk_python(_doc("pkg/mod.py", source), chunk_size)
    for c in chunks:
        top = c.heading.split(".")[0]
        if top in spans:
            first, last = spans[top]
            assert first <= c.line_start <= c.line_end <= last, (c.heading, c.locator)
    # Every function long enough to keep is in the output under its own name. (A class split
    # into methods can vanish when every piece is short: see the known-defect test below.)
    for name in names:
        first, last = spans[name]
        if name.startswith("func_") and len(source_text(source, first, last)) >= MIN_CHUNK_CHARS:
            assert any(c.heading == name for c in chunks), name


def source_text(source: str, first: int, last: int) -> str:
    return "\n".join(_python_lines(source)[first - 1 : last])


@pytest.mark.xfail(
    strict=True,
    reason="known defect: a long class of short methods leaves no chunk at all",
)
def test_python_keeps_a_long_class_of_short_methods():
    methods = "\n\n".join(f"    def m{i}(self):\n        return {i}" for i in range(40))
    source = f"class Registry:\n{methods}\n"
    chunks = chunk_python(_doc("pkg/registry.py", source), 1200)
    assert any(c.heading.startswith("Registry") for c in chunks)


@SETTINGS
@given(module=python_modules(), chunk_size=st.integers(150, 900))
def test_python_chunks_stay_bounded(module, chunk_size):
    source, _ = module
    for c in chunk_python(_doc("pkg/mod.py", source), chunk_size):
        # Whole definitions up to twice the size; anything cut into windows fits the size,
        # except a single line that is longer on its own.
        assert len(c.text) <= 2 * chunk_size or c.line_start == c.line_end


# --- plain text and ids -----------------------------------------------------------------------


@SETTINGS
@given(lines=st.lists(line_text, max_size=50), chunk_size=st.integers(60, 400))
def test_text_chunks_keep_every_substantial_line(lines, chunk_size):
    text = "\n".join(lines)
    chunks = chunk_text(_doc("Makefile", text), chunk_size)
    covered = set()
    for c in chunks:
        covered.update(range(c.line_start, c.line_end + 1))
    for start, end, window in _line_windows(source_lines(text), 1, chunk_size):
        if len(window.strip()) >= MIN_CHUNK_CHARS:
            assert set(range(start, end + 1)) <= covered


documents = st.one_of(
    markdown_docs().map(lambda d: _doc("docs/page.md", d[0])),
    python_modules().map(lambda m: _doc("pkg/mod.py", m[0])),
    st.lists(line_text, max_size=40).map(lambda ls: _doc("config.yaml", "\n".join(ls))),
)


@SETTINGS
@given(doc=documents)
def test_chunk_ids_are_stable_unique_and_content_derived(doc):
    first = chunk_document(doc)
    again = chunk_document(Document(doc.source, doc.path, doc.title, doc.url, doc.text))
    assert [c.id for c in first] == [c.id for c in again]
    assert len({c.id for c in first}) == len(first)
    for c in first:
        assert c.id == chunk_id(doc.source, doc.path, c.heading, c.text)
        assert re.fullmatch(r"[0-9a-f]{12}", c.id)
    moved = chunk_document(Document(doc.source, "elsewhere/" + doc.path, doc.title, None, doc.text))
    assert not {c.id for c in first} & {c.id for c in moved}


@SETTINGS
@given(
    parts=st.lists(st.text(max_size=20), min_size=4, max_size=4),
    other=st.lists(st.text(max_size=20), min_size=4, max_size=4),
)
def test_chunk_id_is_a_function_of_its_fields(parts, other):
    assert chunk_id(*parts) == chunk_id(*parts)
    if parts != other and not any("\x00" in p for p in parts + other):
        assert chunk_id(*parts) != chunk_id(*other)


@SETTINGS
@given(text=st.text(alphabet=st.sampled_from(["a", "\n", "\r", "\x0c", " ", "\x85"])))
def test_source_lines_break_only_where_python_does(text):
    # The lines io's universal newlines give, which is how Python reads a source file, without
    # the empty string after a final newline (as str.splitlines leaves it out).
    expected = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if expected[-1] == "":
        expected.pop()
    assert source_lines(text) == expected
