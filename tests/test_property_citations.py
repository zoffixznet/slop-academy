"""Property tests for citation verification: a quote copied from a chunk is found whatever the
model did to its surface (case, spacing, typographic quotes, a trailing period), and a quote
that is not in the chunk is never accepted."""

from __future__ import annotations

from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from slop_academy.citations import (
    citation_issues,
    normalise_quote,
    normalise_text,
    quote_in_chunk,
)
from slop_academy.guardrails.checks import check_citations
from slop_academy.schemas import Answer, Chunk, Citation, RetrievedChunk

SETTINGS = settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

# Content characters: anything a document might say, minus the markdown syntax the normaliser
# deliberately strips (emphasis, code ticks, link brackets) and whitespace.
content_char = st.characters(
    blacklist_categories=("Cs", "Cc", "Zs", "Zl", "Zp"),
    blacklist_characters="[]`*_@() ",
)
word = st.text(alphabet=content_char, min_size=1, max_size=12)
ascii_word = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9,;:'-]{0,10}", fullmatch=True)
spacing = st.sampled_from([" ", "  ", "\n", " \n  ", "\t"])


def _join(words: list[str], gaps: list[str]) -> str:
    out = words[0]
    for i, w in enumerate(words[1:]):
        out += gaps[i % len(gaps)] + w
    return out


@st.composite
def chunk_and_quote(draw, words=word):
    """A chunk text and a span of whole words copied out of it."""
    ws = draw(st.lists(words, min_size=1, max_size=40))
    gaps = draw(st.lists(spacing, min_size=1, max_size=5))
    i = draw(st.integers(0, len(ws) - 1))
    j = draw(st.integers(i + 1, len(ws)))
    return _join(ws, gaps), ws[i:j]


def _retrieved(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(id=chunk_id, source="docs", path="a.md", text=text), score=1.0, rank=1
    )


@SETTINGS
@given(text=st.text())
def test_normalise_is_idempotent(text):
    once = normalise_text(text)
    assert normalise_text(once) == once


@SETTINGS
@given(data=chunk_and_quote(), gaps=st.lists(spacing, min_size=1, max_size=3))
def test_a_span_copied_from_the_chunk_is_found(data, gaps):
    text, span = data
    quote = _join(span, gaps)
    # A span with nothing left after normalisation ("." or a lone quotation mark) verifies
    # nothing and is rejected on purpose.
    assume(normalise_quote(quote))
    assert quote_in_chunk(quote, text)


@SETTINGS
@given(
    data=chunk_and_quote(words=ascii_word),
    case=st.sampled_from([str.upper, str.lower, str.title, str.swapcase]),
    wrap=st.sampled_from(['"{}"', "'{}'", "“{}”", "{}.", '"{}."', "  {}  ", "{}"]),
)
def test_surface_changes_to_a_copied_span_are_tolerated(data, case, wrap):
    text, span = data
    quote = wrap.format(case(" ".join(span)).replace("'", "’"))
    assert quote_in_chunk(quote, text)


@SETTINGS
@given(
    chunk_words=st.lists(st.from_regex(r"[a-m]{1,8}", fullmatch=True), min_size=1, max_size=30),
    quote_words=st.lists(st.from_regex(r"[a-m]{0,4}[n-z][a-z]{0,4}", fullmatch=True), min_size=1),
    decoration=st.sampled_from(["{}", "**{}**", "`{}`", "[{}](https://example.com)", '"{}".']),
)
def test_a_quote_with_words_the_chunk_lacks_is_rejected(chunk_words, quote_words, decoration):
    text = " ".join(chunk_words)
    quote = decoration.format(" ".join(quote_words))
    assert not quote_in_chunk(quote, text)


@SETTINGS
@given(
    data=chunk_and_quote(words=ascii_word),
    replacement=st.from_regex(r"Q[0-9]{1,4}Z", fullmatch=True),
)
def test_changing_one_word_of_a_copied_span_is_rejected(data, replacement):
    text, span = data
    assume(replacement.casefold() not in normalise_text(text))
    edited = [*span[:-1], replacement]
    assert not quote_in_chunk(" ".join(edited), text)


@SETTINGS
@given(text=st.text(), quote=st.text())
def test_an_accepted_quote_is_a_substring_after_normalising(text, quote):
    if quote_in_chunk(quote, text):
        q = normalise_quote(quote)
        assert not q or q in normalise_text(text)


# --- the output guard ------------------------------------------------------------------------


@st.composite
def answers(draw):
    """Chunks, and an answer citing some of them (and possibly unknown ids) with quotes that
    are either copied from the cited chunk or made up."""
    n = draw(st.integers(1, 4))
    retrieved = []
    for i in range(n):
        text, _ = draw(chunk_and_quote(words=ascii_word))
        retrieved.append(_retrieved(f"{i:012x}", text))
    citations = []
    for _ in range(draw(st.integers(0, 5))):
        if draw(st.integers(0, 9)) == 0:
            citations.append(Citation(chunk_id="ffffffffffff", quote="anything"))
            continue
        target = draw(st.sampled_from(retrieved))
        if draw(st.booleans()):
            words = target.chunk.text.split()
            i = draw(st.integers(0, len(words) - 1))
            quote = " ".join(words[i : i + draw(st.integers(1, 6))])
        else:
            quote = draw(st.from_regex(r"ZZ[0-9]{3} made up", fullmatch=True))
        citations.append(Citation(chunk_id=target.chunk.id, quote=quote))
    answer = Answer(answer="text", citations=citations, refused=draw(st.booleans()))
    return answer, retrieved


@SETTINGS
@given(case=answers())
def test_citation_guard_verdicts(case):
    answer, retrieved = case
    cleaned, verdict = check_citations(answer, retrieved)
    known = {r.chunk.id for r in retrieved}
    if answer.refused:
        assert verdict.status == "pass"
    elif not answer.citations or any(c.chunk_id not in known for c in answer.citations):
        assert verdict.status == "block"
    else:
        assert verdict.status in ("pass", "warn")
        # A second look changes nothing and never blocks: the guard is idempotent. The only
        # issues left are the blanked quotes, which verify nothing.
        again, second = check_citations(cleaned, retrieved)
        assert again == cleaned and second.status in ("pass", "warn")
        assert all(i.kind == "bad_quote" for i in citation_issues(cleaned, retrieved))
        assert all(c.quote for c in cleaned.citations) == (second.status == "pass")


@SETTINGS
@given(case=answers())
def test_citation_guard_never_blanks_a_good_quote(case):
    answer, retrieved = case
    cleaned, verdict = check_citations(answer, retrieved)
    if answer.refused or verdict.status == "block":
        return
    by_id = {r.chunk.id: r.chunk.text for r in retrieved}
    for before, after in zip(answer.citations, cleaned.citations, strict=True):
        assert after.chunk_id == before.chunk_id
        if quote_in_chunk(before.quote, by_id[before.chunk_id]):
            assert after.quote == before.quote
        else:
            assert after.quote == ""
