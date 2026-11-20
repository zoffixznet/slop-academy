"""The hooks lab 02's graded-relevance part builds on: a golden case can carry graded labels
(`relevance`, 0 to 3, matched like expected sources) and `grade_of()` looks a retrieved chunk
up, telling judged 0 from unjudged; a retrieval-only run records how long each search took, a
reranker's pass included. nDCG, the pooling of candidates to label and the reranker
comparison are the lab's to write, so the built-in metrics must not read the labels. Fakes
only."""

from __future__ import annotations

import time

import pytest
from pydantic import ValidationError

from slop_academy.errors import EvalError
from slop_academy.evals.datasets import GoldenCase, RelevanceLabel, load_dataset
from slop_academy.evals.runner import run_eval
from test_evals import Q1, golden, write


def _case(*labels: dict, **extra) -> GoldenCase:
    return GoldenCase(
        id="c1",
        question="How do I resume an interrupted graph?",
        topic="langgraph",
        relevance=list(labels),
        **extra,
    )


def test_a_section_label_overrides_its_files_label_and_unjudged_is_none():
    case = _case(
        {"source": "langgraph", "path": "graphs.md", "grade": 1},
        {"source": "langgraph", "path": "graphs.md", "heading": "Interrupts", "grade": 2},
        {"source": "langgraph", "path": "graphs.md", "heading": "Interrupts > Old API", "grade": 0},
    )
    assert case.grade_of("langgraph", "graphs.md", "Interrupts > Resuming") == 2
    assert case.grade_of("langgraph", "graphs.md", "interrupts > old api > notes") == 0
    assert case.grade_of("langgraph", "graphs.md", "Streaming") == 1
    # Judged 0 and unjudged are different answers: an unlabelled chunk is None, not 0.
    assert case.grade_of("langgraph", "state.md", "Interrupts") is None
    assert case.grade_of("adk", "graphs.md", "Interrupts") is None
    assert _case().grade_of("langgraph", "graphs.md", "Interrupts") is None


@pytest.mark.parametrize("grade", [-1, 4])
def test_a_grade_outside_zero_to_three_is_rejected(grade):
    with pytest.raises(ValidationError):
        RelevanceLabel(source="langgraph", path="graphs.md", grade=grade)


def test_two_labels_for_the_same_chunk_are_rejected_whatever_the_case_of_the_heading():
    with pytest.raises(ValidationError, match="more than one relevance label"):
        _case(
            {"source": "langgraph", "path": "graphs.md", "heading": "Interrupts", "grade": 2},
            {"source": "langgraph", "path": "graphs.md", "heading": "interrupts", "grade": 1},
        )
    # The same file with and without a heading is two targets, not a duplicate.
    _case(
        {"source": "langgraph", "path": "graphs.md", "grade": 1},
        {"source": "langgraph", "path": "graphs.md", "heading": "Interrupts", "grade": 2},
    )


def test_a_dataset_file_with_labels_loads_and_a_bad_grade_names_where(tmp_path):
    case = {
        "id": "g-01",
        "question": Q1,
        "topic": "langgraph",
        "expected_sources": [{"source": "langgraph", "path": "graphs.md"}],
        "relevance": [
            {"source": "langgraph", "path": "graphs.md", "heading": "Interrupts", "grade": 2},
            {"source": "langgraph", "path": "state.md", "grade": 0},
        ],
    }
    ds = load_dataset(write(tmp_path, "graded", {"name": "graded", "cases": [case]}))
    (loaded,) = ds.cases
    assert [label.grade for label in loaded.relevance] == [2, 0]
    case["relevance"][1]["grade"] = 5
    with pytest.raises(EvalError, match=r"cases\.0\.relevance\.1\.grade"):
        load_dataset(write(tmp_path, "bad", {"name": "bad", "cases": [case]}))


def test_the_built_in_retrieval_metrics_ignore_the_labels(runtime, tmp_path):
    plain = run_eval(runtime, "chain", golden(tmp_path), retrieval_only=True)
    graded_file = write(
        tmp_path,
        "graded",
        {
            "name": "mini",
            "cases": [
                {
                    "id": "lg-01",
                    "question": Q1,
                    "topic": "langgraph",
                    "expected_sources": [{"source": "langgraph", "path": "graphs.md"}],
                    "relevance": [{"source": "langgraph", "path": "graphs.md", "grade": 2}],
                }
            ],
        },
    )
    graded = run_eval(runtime, "chain", graded_file, retrieval_only=True)
    # The solution adds nDCG from the labels; the built-in metrics still read expected_sources.
    built_in = {
        k: v for k, v in graded["cases"][0]["scores"].items() if k in plain["cases"][0]["scores"]
    }
    assert built_in == plain["cases"][0]["scores"]
    assert "ndcg@5" in graded["summary"]


def test_a_retrieval_only_row_records_the_searchs_time_with_the_reranker_in_it(runtime, tmp_path):
    class SlowReranker:
        def rerank(self, query, candidates):
            time.sleep(0.05)
            return candidates

    runtime.retriever.reranker = SlowReranker()
    result = run_eval(runtime, "chain", golden(tmp_path), retrieval_only=True)
    (row,) = result["cases"]
    assert row["latency_s"] >= 0.05 and row["llm_calls"] == 0
    assert result["summary"]["mean_latency_s"] >= 0.05
