"""The glossary defines each term briefly and points at something that exists.

Every entry is a bullet `- **Term**: definition. See pointers.` under the heading for its
first letter, in alphabetical order. The definition is one or two sentences. Each entry has at
least one pointer: a link to a page (with its anchor, when given, matching a heading there) or
a `path:Symbol` into this repository whose symbol is defined in that file, so a rename or a
moved section fails here instead of leaving the glossary pointing at nothing.
"""

import re
from pathlib import Path

import pytest

from test_docs import github_anchor
from test_walkthroughs import CITE_RE, symbol_exists

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "glossary.md"
ENTRY_RE = re.compile(r"^- \*\*(.+?)\*\*: (.+?)(?=^- \*\*|^## |\Z)", re.M | re.S)
LINK_RE = re.compile(r"\]\((?!https?:)([^)#\s]*)(?:#([^)\s]+))?\)")
SENTENCE_END_RE = re.compile(r"[.!?](?=\s+[A-Z`(\"])")


def sections() -> list[tuple[str, list[tuple[str, str]]]]:
    text = PAGE.read_text(encoding="utf-8")
    out = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        letter, _, body = block.partition("\n")
        entries = [(t, " ".join(d.split())) for t, d in ENTRY_RE.findall(body)]
        out.append((letter.strip(), entries))
    return out


def entries() -> list[tuple[str, str]]:
    return [e for _, items in sections() for e in items]


def sort_key(term: str) -> str:
    """Case, punctuation and any parenthetical expansion do not count for the order."""
    term = re.sub(r"\(.*?\)", "", term.lower()).replace("-", " ")
    return " ".join(re.sub(r"[^a-z0-9 ]", "", term).split())


def split_entry(body: str) -> tuple[str, str]:
    definition, sep, pointers = body.rpartition(" See ")
    assert sep, f"no 'See ...' pointers in: {body[:60]}"
    return definition, pointers


def test_about_a_hundred_and_fifty_unique_terms():
    terms = [sort_key(t) for t, _ in entries()]
    assert len(terms) >= 140
    assert len(terms) == len(set(terms)), "a term is defined twice"


def test_terms_are_alphabetical_under_their_letter():
    for letter, items in sections():
        assert len(letter) == 1 and items, f"section {letter!r} is not a letter with entries"
        keys = [sort_key(t) for t, _ in items]
        assert all(k[0].upper() == letter for k in keys), (
            f"a term is under the wrong letter {letter}"
        )
        assert keys == sorted(keys), f"terms under {letter} are not in order"
    letters = [letter for letter, _ in sections()]
    assert letters == sorted(letters)


def test_definitions_are_one_or_two_sentences():
    long = []
    for term, body in entries():
        definition, _ = split_entry(body)
        sentences = len(SENTENCE_END_RE.findall(definition)) + 1
        if sentences > 2 or len(definition.split()) > 60:
            long.append(term)
    assert not long, f"definitions longer than two short sentences: {long}"


def test_every_entry_has_a_pointer():
    bare = []
    for term, body in entries():
        pointers = split_entry(body)[1]
        if not (LINK_RE.search(pointers) or CITE_RE.search(pointers)):
            bare.append(term)
    assert not bare, f"entries with nothing to point at: {bare}"


@pytest.mark.parametrize("letter", [letter for letter, _ in sections()])
def test_code_pointers_exist(letter: str):
    missing = []
    for term, body in dict(sections())[letter]:
        for rel, symbol in CITE_RE.findall(body):
            path = ROOT / rel
            if not path.exists():
                missing.append(f"{term}: {rel}")
            elif symbol and not symbol_exists(path, symbol):
                missing.append(f"{term}: {rel}:{symbol}")
    assert not missing, "\n".join(missing)


def test_links_and_anchors_resolve():
    broken = []
    for term, body in entries():
        for target, anchor in LINK_RE.findall(body):
            page = PAGE if not target else PAGE.parent / target
            if not page.exists():
                broken.append(f"{term}: {target}")
                continue
            if anchor:
                text = page.read_text(encoding="utf-8")
                anchors = {github_anchor(h) for h in re.findall(r"^#{1,4} (.+)$", text, re.M)}
                if anchor not in anchors:
                    broken.append(f"{term}: {target}#{anchor}")
    assert not broken, "\n".join(broken)


def test_the_study_plan_links_the_glossary():
    assert "](glossary.md)" in (ROOT / "docs" / "study-plan.md").read_text(encoding="utf-8")
