"""Property tests for the retrieval metrics (hit@k, recall@k, MRR) against brute-force
definitions, and for reciprocal rank fusion's order and tie behaviour."""

from __future__ import annotations

import itertools

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from slop_academy.evals.datasets import ExpectedSource, GoldenCase
from slop_academy.evals.evaluators import (
    RetrievalMetrics,
    first_relevant_rank,
    ranked_sources,
    recall_at_k,
)
from slop_academy.schemas import Chunk, EngineResult, RetrievedChunk
from slop_academy.store.retriever import RRF_K, rrf_fuse

SETTINGS = settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

# Small alphabets so expected sources and retrieved chunks collide often.
sources = st.sampled_from(["docs", "repo"])
paths = st.sampled_from(["a.md", "b.md", "c.py"])
headings = st.sampled_from(["", "Intro", "Intro > Setup", "Tools", "Tools > Errors", "Toolset"])
locations = st.tuples(sources, paths, headings)
expected = st.builds(
    ExpectedSource,
    source=sources,
    path=paths,
    heading=st.one_of(st.none(), st.sampled_from(["intro", "Tools", "Intro > Setup", "Errors"])),
)


def golden(expected_sources: list[ExpectedSource]) -> GoldenCase:
    return GoldenCase(id="c", question="q", topic="t", expected_sources=expected_sources)


def matches(e: ExpectedSource, loc: tuple[str, str, str]) -> bool:
    """The definition, written out: same source and path, and the heading starts with the
    expected heading (case-insensitive) when one is given."""
    source, path, heading = loc
    if (source, path) != (e.source, e.path):
        return False
    return e.heading is None or heading.casefold().startswith(e.heading.casefold())


@SETTINGS
@given(ranked=st.lists(locations, max_size=12), exp=st.lists(expected, max_size=4))
def test_first_relevant_rank_is_the_first_match(ranked, exp):
    brute = next(
        (i for i, loc in enumerate(ranked, start=1) if any(matches(e, loc) for e in exp)), None
    )
    assert first_relevant_rank(ranked, golden(exp)) == brute


@SETTINGS
@given(
    ranked=st.lists(locations, max_size=12),
    exp=st.lists(expected, max_size=4),
    k=st.integers(0, 15),
)
def test_recall_at_k_is_the_share_of_expected_sources_found(ranked, exp, k):
    if not exp:
        assert recall_at_k(ranked, golden(exp), k) == 0.0
        return
    found = [e for e in exp if any(matches(e, loc) for loc in ranked[:k])]
    assert recall_at_k(ranked, golden(exp), k) == len(found) / len(exp)


@SETTINGS
@given(ranked=st.lists(locations, max_size=12), exp=st.lists(expected, min_size=1, max_size=4))
def test_recall_grows_with_k(ranked, exp):
    case = golden(exp)
    values = [recall_at_k(ranked, case, k) for k in range(len(ranked) + 2)]
    assert values == sorted(values)
    assert all(0.0 <= v <= 1.0 for v in values)


def _result(ranked: list[tuple[str, str, str]], shuffled: list[int]) -> EngineResult:
    """An engine result whose first retrieval holds `ranked`, stored out of order."""
    hits = [
        RetrievedChunk(
            chunk=Chunk(id=f"{i:012x}", source=s, path=p, heading=h, text="x"),
            score=1.0 / (i + 1),
            rank=i + 1,
        )
        for i, (s, p, h) in enumerate(ranked)
    ]
    return EngineResult(
        engine="e", question="q", status="answered", first_retrieval=[hits[i] for i in shuffled]
    )


class _Ctx:
    def __init__(self, output, metadata):
        self.output = output
        self.metadata = metadata


@SETTINGS
@given(
    ranked=st.lists(locations, max_size=10),
    exp=st.lists(expected, min_size=1, max_size=3),
    k=st.integers(1, 8),
    data=st.data(),
)
def test_retrieval_metrics_match_brute_force(ranked, exp, k, data):
    order = data.draw(st.permutations(range(len(ranked))))
    result = _result(ranked, list(order))
    assert ranked_sources(result) == ranked  # sorted back by rank, whatever the stored order
    scores = RetrievalMetrics(k=k).evaluate(_Ctx(result, golden(exp)))
    top = ranked[:k]
    ranks = [i for i, loc in enumerate(top, start=1) if any(matches(e, loc) for e in exp)]
    assert scores[f"hit@{k}"] == (1.0 if ranks else 0.0)
    assert scores["mrr"] == (1.0 / ranks[0] if ranks else 0.0)
    assert scores[f"recall@{k}"] == sum(any(matches(e, t) for t in top) for e in exp) / len(exp)
    # Consistency between the three.
    assert (scores[f"hit@{k}"] == 1.0) == (scores[f"recall@{k}"] > 0)
    assert scores["mrr"] <= scores[f"hit@{k}"]
    assert scores["mrr"] == 0.0 or scores["mrr"] >= 1.0 / k


# --- reciprocal rank fusion -------------------------------------------------------------------

doc_ids = st.sampled_from([f"d{i}" for i in range(12)])
# Each ranking lists a document at most once, as every retriever ranking does.
rankings = st.dictionaries(
    st.sampled_from(["dense", "sparse", "q1", "q2", "graph"]),
    st.lists(doc_ids, unique=True, max_size=10),
    max_size=4,
)


def brute_rrf(rs: dict[str, list[str]], k: int) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rs.values():
        for doc in set(ranking):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + ranking.index(doc) + 1)
    return scores


@SETTINGS
@given(rs=rankings, k=st.integers(1, 100))
def test_rrf_scores_match_the_formula(rs, k):
    fused = rrf_fuse(rs, k=k)
    expected_scores = brute_rrf(rs, k)
    assert {d for d, _ in fused} == set(expected_scores)
    assert len(fused) == len(expected_scores)
    for doc, score in fused:
        assert abs(score - expected_scores[doc]) < 1e-12


@SETTINGS
@given(rs=rankings, k=st.integers(1, 100))
def test_rrf_orders_by_score_then_id(rs, k):
    fused = rrf_fuse(rs, k=k)
    keys = [(-score, doc) for doc, score in fused]
    assert keys == sorted(keys)


@SETTINGS
@given(rs=rankings, data=st.data())
def test_rrf_ignores_the_order_of_the_rankings(rs, data):
    names = list(rs)
    shuffled = data.draw(st.permutations(names))
    assert rrf_fuse({n: rs[n] for n in shuffled}) == rrf_fuse(rs)


@SETTINGS
@given(ranking=st.lists(doc_ids, unique=True, max_size=12), k=st.integers(1, 100))
def test_rrf_of_one_ranking_keeps_its_order(ranking, k):
    assert [d for d, _ in rrf_fuse({"only": ranking}, k=k)] == ranking


@SETTINGS
@given(ranking=st.lists(doc_ids, unique=True, min_size=1, max_size=12), copies=st.integers(2, 4))
def test_rrf_of_identical_rankings_keeps_their_order(ranking, copies):
    fused = rrf_fuse({f"r{i}": ranking for i in range(copies)})
    assert [d for d, _ in fused] == ranking


@SETTINGS
@given(rs=rankings, doc=doc_ids)
def test_rrf_a_document_first_everywhere_wins(rs, doc):
    rs = {name: [doc, *[d for d in r if d != doc]] for name, r in rs.items()}
    fused = rrf_fuse(rs)
    if fused:
        assert fused[0][0] == doc


@SETTINGS
@given(rs=rankings, extra=st.lists(doc_ids, unique=True, max_size=10))
def test_rrf_another_ranking_never_lowers_a_score(rs, extra):
    before = dict(rrf_fuse(rs))
    after = dict(rrf_fuse({**rs, "extra": extra}))
    for doc, score in before.items():
        assert after[doc] >= score


@SETTINGS
@given(a=st.lists(doc_ids, unique=True, min_size=2, max_size=8))
def test_rrf_mirror_rankings_tie_and_ties_break_by_id(a):
    # A document's rank in one list mirrored in the other gives every document the same
    # pair of ranks, so the scores tie in pairs and the order falls back to the id.
    fused = rrf_fuse({"x": a, "y": list(reversed(a))})
    for (d1, s1), (d2, s2) in itertools.pairwise(fused):
        if abs(s1 - s2) < 1e-15:
            assert d1 < d2 or s1 > s2


def test_rrf_default_constant():
    assert RRF_K == 60
    assert rrf_fuse({"a": ["x"]}) == [("x", 1.0 / 61)]


@SETTINGS
@given(rs=rankings)
def test_rrf_documents_with_the_same_ranks_tie_exactly(rs):
    # Two documents ranked at the same positions, in whichever lists, have the same score to
    # the last bit, so the documented id tie-break decides their order rather than the order
    # the floating-point terms happened to be added in.
    ranks: dict[str, list[int]] = {}
    for ranking in rs.values():
        for i, doc in enumerate(ranking, start=1):
            ranks.setdefault(doc, []).append(i)
    scores = dict(rrf_fuse(rs))
    for a, b in itertools.combinations(ranks, 2):
        if sorted(ranks[a]) == sorted(ranks[b]):
            assert scores[a] == scores[b]
