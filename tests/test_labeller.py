"""The error-analysis model labeller: one yes-or-no call per row and category, the reader's
notes never in the prompt, and a labelled copy that read_sheet() accepts."""

from __future__ import annotations

import pytest

from fakes import FakeStructuredChat, ai
from slop_academy.errors import EvalError
from slop_academy.evals.annotations import AnnotationSheet, SheetRow, read_sheet, write_sheet
from slop_academy.evals.labeller import (
    Category,
    build_prompt,
    label_sheet,
    load_taxonomy,
    render_row,
)

TAXONOMY = {
    "missed-point": Category(
        definition="The answer leaves out a key point the question asks for.",
        example="Asked for two parameters, names one.",
    ),
    "wrong-refusal": Category(definition="Refuses although the docs cover the question."),
}


def _sheet() -> AnnotationSheet:
    return AnnotationSheet(
        run="r1",
        categories={k: c.definition for k, c in TAXONOMY.items()},
        rows=[
            SheetRow(
                id="a-01",
                question="What does top_k do?",
                status="answered",
                answer="It sets how many chunks come back.",
                quotes=[{"chunk_id": "c1", "where": "repo:docs/x.md", "quote": "top_k chunks"}],
                retrieved=["repo:docs/x.md"],
                expected={"key_points": ["number of chunks", "default 5"]},
                judgement="fail",
                note="SECRET NOTE: forgot the default",
                labels=["missed-point"],
            ),
            SheetRow(
                id="a-02",
                question="What is the capital of France?",
                status="refused",
                expected={"should_refuse": True},
                judgement="pass",
                note="fine",
            ),
        ],
    )


def _verdict(applies: bool, reason: str = "because") -> object:
    return ai({"reason": reason, "failure": "present" if applies else "absent"})


def test_the_prompt_carries_the_row_and_category_but_never_the_reader_notes():
    row = _sheet().rows[0]
    prompt = build_prompt(row, "missed-point", TAXONOMY["missed-point"])
    assert "What does top_k do?" in prompt
    assert "number of chunks; default 5" in prompt
    assert '[repo:docs/x.md] "top_k chunks"' in prompt
    assert "Asked for two parameters, names one." in prompt
    assert "SECRET NOTE" not in prompt
    assert "missed-point" in prompt and "wrong-refusal" not in prompt
    refusal = render_row(_sheet().rows[1])
    assert "Expected: a refusal" in refusal and "Answer: (none)" in refusal


def test_one_call_per_row_and_category_and_labels_set_from_yes_answers(tmp_path):
    llm = FakeStructuredChat(
        responses=[_verdict(True), _verdict(False), _verdict(False), _verdict(False)]
    )
    labelled, stats = label_sheet(_sheet(), TAXONOMY, llm)
    assert stats.calls == 4 and stats.parse_failures == 0 and stats.unanswered == []
    first, second = labelled.rows
    assert first.labels == ["missed-point"] and first.judgement == "fail" and first.note == ""
    assert second.labels == [] and second.judgement == "pass"
    assert stats.reasons["a-01"]["missed-point"] == "because"
    path = write_sheet(labelled, tmp_path / "model.yaml")
    assert read_sheet(path).rows[0].labels == ["missed-point"]


def test_a_reply_that_never_parses_counts_as_no_and_is_listed():
    llm = FakeStructuredChat(responses=[ai("not json"), ai("still not json"), _verdict(True)])
    labelled, stats = label_sheet(
        _sheet(), {"missed-point": TAXONOMY["missed-point"]}, llm, ids=["a-01", "a-02"]
    )
    assert stats.calls == 3 and stats.parse_failures == 2
    assert stats.unanswered == [("a-01", "missed-point")]
    assert labelled.rows[0].labels == [] and labelled.rows[1].labels == ["missed-point"]


def test_ids_pick_the_rows_and_unknown_ids_are_refused():
    llm = FakeStructuredChat(responses=[_verdict(False), _verdict(False)])
    labelled, stats = label_sheet(_sheet(), TAXONOMY, llm, ids=["a-02"])
    assert [r.id for r in labelled.rows] == ["a-02"] and stats.calls == 2
    with pytest.raises(EvalError, match="a-99"):
        label_sheet(_sheet(), TAXONOMY, llm, ids=["a-99"])


def test_load_taxonomy_takes_definitions_with_or_without_examples(tmp_path):
    path = tmp_path / "taxonomy.yaml"
    path.write_text(
        "missed-point:\n  definition: Leaves out a key point.\n  example: names one of two.\n"
        "wrong-refusal: Refuses although the docs cover it.\n",
        encoding="utf-8",
    )
    tax = load_taxonomy(path)
    assert tax["missed-point"].example == "names one of two."
    assert tax["wrong-refusal"].definition.startswith("Refuses")
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(EvalError):
        load_taxonomy(path)


def test_the_verdict_is_a_named_choice_not_a_bool():
    prompt = build_prompt(_sheet().rows[0], "missed-point", TAXONOMY["missed-point"])
    assert '"present"' in prompt and '"absent"' in prompt
    llm = FakeStructuredChat(
        responses=[ai({"reason": "r", "applies": True}), ai({"reason": "r", "applies": True})]
        + [_verdict(False)] * 3
    )
    labelled, stats = label_sheet(_sheet(), TAXONOMY, llm)
    # A reply in the old true/false shape does not parse: it is retried, then counted as "no".
    assert stats.parse_failures == 2 and stats.unanswered == [("a-01", "missed-point")]
    assert labelled.rows[0].labels == []


def test_the_answer_text_is_delimited_from_the_quotes_under_it():
    shown = render_row(_sheet().rows[0])
    answer_at, quotes_at = shown.index("<<<"), shown.index("Quotes cited")
    assert answer_at < shown.index(">>>") < quotes_at
    assert "not part of its text" in shown[quotes_at:]
