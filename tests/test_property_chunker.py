"""Property tests for the chunker: no text lost, no chunk over the limit, headings kept,
line ranges that point at the right lines, and ids that only change when the content does."""

from __future__ import annotations

import re

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from slop_academy.corpus.chunk import (
    chunk_python,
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
@given(text=st.text(alphabet=st.sampled_from(["a", "\n", "\r", "\x0c", " ", "\x85"])))
def test_source_lines_break_only_where_python_does(text):
    # The lines io's universal newlines give, which is how Python reads a source file, without
    # the empty string after a final newline (as str.splitlines leaves it out).
    expected = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if expected[-1] == "":
        expected.pop()
    assert source_lines(text) == expected
