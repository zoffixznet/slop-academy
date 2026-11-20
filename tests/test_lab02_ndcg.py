"""Lab 02 solution: nDCG over graded labels, the pooling sheet, and the cross-encoder reranker
behind the `reranker` setting. Hand-built rankings and fakes only; no model is loaded."""

from __future__ import annotations

import math

import pytest

from slop_academy.config import Settings
from slop_academy.errors import EvalError
from slop_academy.evals.datasets import GoldenCase
from slop_academy.evals.evaluators import GradedRelevance, graded_gains, ndcg_at_k
from slop_academy.evals.experiments import SETTING_DEFAULTS, SETTING_KEYS
from slop_academy.evals.pooling import labels, parse_target, pool
from slop_academy.evals.runner import run_eval
from slop_academy.runtime import build_runtime
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.rerank import CrossEncoderReranker
from test_evals import Q1, write


def _case(*grades: tuple[str, int], expected: str = "a") -> GoldenCase:
    """Labels on sections of one file, `doc.md > <name>`."""
    return GoldenCase(
        id="c1",
        question="q",
        topic="t",
        expected_sources=[{"source": "s", "path": "doc.md", "heading": expected}],
        relevance=[{"source": "s", "path": "doc.md", "heading": h, "grade": g} for h, g in grades],
    )


def _ranked(*headings: str) -> list[tuple[str, str, str]]:
    return [("s", "doc.md", h) for h in headings]


# The field guide's worked example: labels 2, 2, 2, 1 and a run whose top 5 grade 0 2 1 0 2.
GUIDE = _case(("a", 2), ("b", 2), ("c", 2), ("d", 1), ("z", 0), ("y", 0))
GUIDE_RUN = _ranked("z", "a", "d", "y", "b")


def test_the_field_guides_example_scores_against_every_label_not_the_run():
    gains = graded_gains(GUIDE_RUN, GUIDE)
    assert gains == [0, 2, 1, 0, 2]
    assert ndcg_at_k(gains, [lb.grade for lb in GUIDE.relevance], 5) == pytest.approx(
        0.540, abs=1e-3
    )
    # The mistake the lab warns about: the ideal taken from the retrieved list itself.
    assert ndcg_at_k(gains, [g for g in gains if g], 5) == pytest.approx(0.674, abs=1e-3)


def test_the_ideal_ranking_scores_one_and_unjudged_chunks_gain_nothing():
    case = _case(("a", 2), ("b", 1))
    grades = [lb.grade for lb in case.relevance]
    assert ndcg_at_k(graded_gains(_ranked("a", "b"), case), grades, 5) == 1.0
    unjudged = graded_gains(_ranked("x", "w"), case)
    assert unjudged == [None, None]
    assert ndcg_at_k(unjudged, grades, 5) == 0.0


def test_a_case_whose_labels_are_all_zero_has_no_ndcg():
    case = _case(("a", 0), ("b", 0))
    assert ndcg_at_k(graded_gains(_ranked("a", "b"), case), [0, 0], 5) is None


def test_a_relevant_chunk_below_k_counts_only_at_the_deeper_cut():
    case = _case(("a", 2))
    gains = graded_gains(_ranked("p", "q", "r", "s", "t", "a"), case)
    assert ndcg_at_k(gains, [2], 5) == 0.0
    assert ndcg_at_k(gains, [2], 10) == pytest.approx(1 / math.log2(7))


def test_a_second_chunk_of_a_credited_section_gains_nothing_and_subsections_inherit():
    case = _case(("a", 2), ("a > deep", 1))
    # "a > deep" has its own label; "a > other" is graded by its parent's label, once.
    assert graded_gains(_ranked("a", "a", "a > deep", "a > other"), case) == [2, 0, 1, 0]


def test_the_evaluator_reports_ndcg_judged_fraction_and_hit_at_5_for_a_deeper_run(
    runtime, tmp_path
):
    graded = write(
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
                },
                {
                    "id": "lg-02",
                    "question": Q1,
                    "topic": "langgraph",
                    "expected_sources": [{"source": "langgraph", "path": "graphs.md"}],
                },
            ],
        },
    )
    result = run_eval(runtime, "chain", graded, retrieval_only=True)
    labelled, plain = result["cases"]
    assert {"ndcg@5", "ndcg@10", "judged@10"} <= set(labelled["scores"])
    assert labelled["scores"]["ndcg@5"] == 1.0
    assert not [k for k in plain["scores"] if k.startswith(("ndcg", "judged"))]
    assert "ndcg@5" in result["summary"]

    runtime.retriever.top_k = 10
    runtime.settings.top_k = 10
    deeper = run_eval(runtime, "chain", graded, retrieval_only=True)
    assert {"hit@10", "hit@5"} <= set(deeper["cases"][0]["scores"])


def test_the_evaluator_ignores_a_case_without_labels():
    class Ctx:
        metadata = GoldenCase(id="c", question="q", topic="t")
        output = None

    assert GradedRelevance().evaluate(Ctx()) == {}


def test_pooling_takes_the_union_sorted_and_labels_round_trip():
    runs = [
        {"cases": [{"id": "c1", "question": "q", "top": ["s:b.md > B", "s:a.md > A > x"]}]},
        {"cases": [{"id": "c1", "question": "q", "top": ["s:a.md > A > x", "s:c.md > "]}]},
    ]
    (sheet,) = pool(runs)
    targets = [c["target"] for c in sheet["candidates"]]
    assert targets == ["s:a.md > A > x", "s:b.md > B", "s:c.md > "]
    assert all(c["grade"] is None for c in sheet["candidates"])
    with pytest.raises(EvalError, match="no grade"):
        labels([sheet])
    for cand, grade in zip(sheet["candidates"], [2, 0, 1], strict=True):
        cand["grade"] = grade
    out = labels([sheet])["c1"]
    assert out[0] == {"source": "s", "path": "a.md", "heading": "A > x", "grade": 2}
    assert out[2] == {"source": "s", "path": "c.md", "grade": 1}
    GoldenCase(id="c1", question="q", topic="t", relevance=out)  # loads as labels


def test_a_target_without_a_source_is_rejected():
    with pytest.raises(EvalError):
        parse_target("doc.md > A")


class WordScorer(CrossEncoderReranker):
    """Scores a passage by how often the query's last word appears in it."""

    def scores(self, query, texts):
        word = query.split()[-1].lower()
        return [float(t.lower().count(word)) for t in texts]


def test_a_reranker_reorders_sets_its_score_and_renumbers_the_ranks(runtime):
    runtime.retriever.reranker = WordScorer()
    hits = runtime.retriever.search("how do checkpoints work interrupt")
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == float(hits[0].chunk.text.lower().count("interrupt"))


def test_the_setting_wires_a_reranker_and_the_default_leaves_rrf(tmp_path):
    def rt(**kw):
        from qdrant_client import QdrantClient

        return build_runtime(
            Settings(data_dir=tmp_path / "data", **kw),
            client=QdrantClient(":memory:"),
            dense=HashEmbedder(),
            sparse=HashingBM25(),
        )

    assert rt().retriever.reranker is None
    reranker = rt(reranker="BAAI/bge-reranker-v2-m3").retriever.reranker
    assert isinstance(reranker, CrossEncoderReranker)
    assert reranker.model_name == "BAAI/bge-reranker-v2-m3" and reranker._model is None
    assert "reranker" in SETTING_KEYS and SETTING_DEFAULTS["reranker"] == ""
