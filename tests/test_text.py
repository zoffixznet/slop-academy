"""The shared clean-up for model-written prose: code fences, chunk ids, short verdicts."""

import pytest

from slop_academy.text import (
    chunk_ids_in,
    first_sentences,
    json_string_prefix,
    scrub_chunk_ids,
    split_notes,
    tidy_fences,
)

BLOCK = "Install it:\n```bash\npip install x\n```\nThen run it."


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        # the stray fence a small model leaves at the end of an answer
        ("It sums reciprocal rank from 1.```", "It sums reciprocal rank from 1."),
        ("It sums reciprocal rank from 1. ```  \n", "It sums reciprocal rank from 1."),
        ("Done.\n```", "Done."),
        ("Done.\n```\n\n", "Done."),
        (BLOCK + "\n```", BLOCK),
        # an unclosed block gets closed
        ("Like this:\n```python\nprint(1)", "Like this:\n```python\nprint(1)\n```"),
        ("Like this:\n~~~\nprint(1)", "Like this:\n~~~\nprint(1)\n~~~"),
        ("````md\n```\ninner\n```", "````md\n```\ninner\n```\n````"),
    ],
)
def test_tidy_fences_repairs_broken_fences(raw, clean):
    assert tidy_fences(raw) == clean


@pytest.mark.parametrize(
    "text",
    [
        BLOCK,
        "Ends with a block:\n```python\nx = 1\n```",
        "Inline ```code``` is fine.",
        "Use `interrupt()` then `Command(resume=...)`.",
        "No code here.",
        "",
    ],
)
def test_tidy_fences_leaves_good_text_alone(text):
    assert tidy_fences(text) == text


def test_tidy_fences_is_idempotent():
    for raw in ("rank from 1.```", "x:\n```py\ny", BLOCK):
        once = tidy_fences(raw)
        assert tidy_fences(once) == once


def test_scrub_chunk_ids_removes_ids_from_prose():
    text = (
        "Covers deps (chunk_id: 3aa3915d4286) and validators [chunk 9099b7db9a10, "
        "b60a4f35ff10]. See chunk_id: d6472adcd995 too, and (3aa3915d4286)."
    )
    assert scrub_chunk_ids(text) == "Covers deps and validators. See too, and."
    assert scrub_chunk_ids("as 3aa3915d4286 says", {"3aa3915d4286"}) == "as says"
    # hex-looking words are not ids unless labelled, bracketed or known
    assert scrub_chunk_ids("the deadbeefcafe hash") == "the deadbeefcafe hash"


def test_chunk_ids_in_finds_ids_in_order():
    assert chunk_ids_in("a (chunk_id: 9099b7db9a10) b [3aa3915d4286]") == [
        "9099b7db9a10",
        "3aa3915d4286",
    ]


def test_first_sentences():
    assert first_sentences("One. Two! Three? Four.") == "One. Two!"
    assert first_sentences("e.g. this stays whole. Next one.", 1) == "e.g. this stays whole."
    long = "word " * 200
    assert len(first_sentences(long)) <= 324 and first_sentences(long).endswith("...")
    assert first_sentences("") == ""


def test_split_notes_drops_the_follow_up_copy_and_recovers_a_folded_reply():
    notes, reply = split_notes(
        "Good answer (chunk_id: 3aa3915d4286). Follow-up question: How did you test it?",
        follow_up="How did you test it?",
    )
    assert notes == "Good answer." and reply is None
    notes, reply = split_notes(
        "Good answer.\n\nFollow-up: How?\nCandidate: With TestModel.", follow_up="How?"
    )
    assert notes == "Good answer." and reply == "With TestModel."
    # without a follow-up question on the grade, the notes keep what the grader wrote
    assert split_notes("Follow-up: none needed.")[0] == "Follow-up: none needed."


@pytest.mark.parametrize(
    ("buffer", "text", "complete"),
    [
        (r'{"ans', "", False),
        (r'{"answer": "', "", False),
        (r'{"answer": "Use Comm', "Use Comm", False),
        (r'{"answer": "Use \"Command\" and\n more', 'Use "Command" and\n more', False),
        ('{"answer": "cut \\', "cut ", False),  # a backslash cut off by the chunk boundary
        (r'{"answer": "cut \u00', "cut ", False),  # a partial \u escape
        (r'{"answer": "café", "citations": [', "café", True),
        (
            r'{"answer": "done.", "citations": [{"chunk_id": "x", "quote": "q"}], "refused": false}',
            "done.",
            True,
        ),
    ],
)
def test_json_string_prefix_follows_a_streamed_answer(buffer, text, complete):
    assert json_string_prefix(buffer, "answer") == (text, complete)


def test_json_string_prefix_grows_monotonically_over_chunks():
    full = r'{"answer": "Resume with \"Command(resume=...)\".\nThen été.", "citations": []}'
    seen = ""
    for i in range(len(full) + 1):
        text, complete = json_string_prefix(full[:i], "answer")
        assert text.startswith(seen)  # a prefix never changes once shown
        seen = text
    assert (seen, complete) == ('Resume with "Command(resume=...)".\nThen été.', True)
