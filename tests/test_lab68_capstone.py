"""scripts/lab68_capstone.py: the dataset check, the drafted-against-hand-written overlap
measure, the rejected-quote probe and the per-split paired diff behind the lab 68 capstone."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from slop_academy.evals.datasets import ExpectedSource, GoldenCase
from slop_academy.schemas import Answer, Chunk, Citation, RetrievedChunk

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lab68_capstone", ROOT / "scripts/lab68_capstone.py")
cap = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cap
_spec.loader.exec_module(cap)


def chunk(cid: str, text: str, path: str = "docs/a.md", heading: str = "Timeouts") -> Chunk:
    return Chunk(id=cid, source="httpx", path=path, heading=heading, text=text)


def case(cid: str, question: str, **kw) -> GoldenCase:
    kw.setdefault("expected_sources", [ExpectedSource(source="httpx", path="docs/a.md")])
    kw.setdefault("key_points", ["a point"])
    return GoldenCase(id=cid, question=question, topic="t", **kw)


def row(cid: str, **scores) -> dict:
    return {"id": cid, "status": "answered", "scores": scores, "assertions": {}}


def run(*rows: dict) -> dict:
    summary = {"coverage": 0.0, "hit@5": 0.0}  # the metric names a diff pairs on
    return {"label": "chain", "dataset": "golden", "summary": summary, "cases": list(rows)}


# --- the overlap measure ---------------------------------------------------------------------


def test_content_words_drop_stop_words_and_split_identifiers():
    words = cap.content_words("How do I set follow_redirects=True on the Client?")
    assert words == {"set", "follow", "redirects", "true", "client"}


def test_overlap_is_the_share_of_question_words_found_in_the_chunk():
    assert cap.overlap("default timeout client", "The default timeout of a Client") == 1.0
    assert cap.overlap("default timeout proxy socks", "the default timeout") == 0.5
    assert cap.overlap("how do I", "anything") is None  # nothing left to compare


def test_a_draft_is_measured_against_the_chunk_its_provenance_names():
    chunks = [chunk("c1", "timeouts default five seconds"), chunk("c2", "proxy socks")]
    draft = case("syn-01", "proxy socks?", provenance={"origin": "synth", "chunk": "c2"})
    assert cap.source_chunk(draft, chunks).id == "c2"


def test_a_hand_written_case_gets_the_best_chunk_of_its_first_source_only():
    chunks = [
        chunk("c1", "timeouts default five seconds"),
        chunk("c2", "pool timeout limits connections"),
        chunk("c3", "pool connections limits", path="docs/b.md"),
    ]
    hand = case(
        "hw-01",
        "pool connections limits",
        expected_sources=[
            ExpectedSource(source="httpx", path="docs/a.md"),
            ExpectedSource(source="httpx", path="docs/b.md"),
        ],
        provenance={"origin": "hand"},
    )
    # c3 overlaps fully but belongs to the second source; c2 is the best of the first.
    assert cap.source_chunk(hand, chunks).id == "c2"


def test_overlap_table_groups_by_origin_and_skips_refusal_cases():
    chunks = [chunk("c1", "alpha beta gamma"), chunk("c2", "delta epsilon")]
    cases = [
        case("syn-01", "alpha beta", provenance={"origin": "synth", "chunk": "c1"}),
        case("syn-02", "alpha zeta", provenance={"origin": "synth", "chunk": "c1"}),
        case("hw-01", "delta omega", provenance={"origin": "hand"}),
        case("un-01", "nothing", expected_sources=[], key_points=[], should_refuse=True),
    ]
    rep = run(
        row("syn-01", **{"hit@5": 1.0}),
        row("syn-02", **{"hit@5": 1.0}),
        row("hw-01", **{"hit@5": 0.0}),
    )
    table = cap.overlap_table(cases, chunks, rep)
    assert set(table["groups"]) == {"synth", "hand"}
    assert table["groups"]["synth"]["overlap"]["interval"].mean == pytest.approx(0.75)
    assert table["groups"]["hand"]["overlap"]["interval"].mean == pytest.approx(0.5)
    assert table["difference"]["hit@5"].mean == pytest.approx(1.0)  # synth minus hand
    assert [c["id"] for c in table["cases"]] == ["syn-01", "syn-02", "hw-01"]


# --- the split diff ------------------------------------------------------------------------


def test_split_diffs_pair_each_split_on_its_own_cases():
    cases = [
        case("hw-01", "q", provenance={"origin": "hand", "split": "dev"}),
        case("hw-02", "q", provenance={"origin": "hand", "split": "dev"}),
        case("hw-04", "q", provenance={"origin": "hand", "split": "holdout"}),
    ]
    a = run(row("hw-01", coverage=0.0), row("hw-02", coverage=0.0), row("hw-04", coverage=1.0))
    b = run(row("hw-01", coverage=1.0), row("hw-02", coverage=1.0), row("hw-04", coverage=1.0))
    diffs = cap.split_diffs(cases, a, b)
    assert set(diffs) == {"dev", "holdout", "all"}

    def delta(name):
        return next(m for m in diffs[name]["metrics"] if m["metric"] == "coverage")

    assert delta("dev")["delta"] == pytest.approx(1.0) and delta("dev")["n"] == 2
    assert delta("holdout")["delta"] == pytest.approx(0.0) and delta("holdout")["n"] == 1
    assert delta("all")["n"] == 3


def test_costs_average_the_first_trial_of_each_case():
    rep = run(
        {"id": "a", "latency_s": 2.0, "llm_calls": 1, "input_tokens": 100, "output_tokens": 10},
        {"id": "a", "latency_s": 9.0, "llm_calls": 9, "input_tokens": 900, "output_tokens": 90},
        {"id": "b", "latency_s": 4.0, "llm_calls": 3, "input_tokens": None, "output_tokens": 30},
    )
    out = cap.costs(rep)
    assert out["latency_s"].mean == pytest.approx(3.0)
    assert out["llm_calls"].mean == pytest.approx(2.0)
    assert out["input_tokens"].mean == pytest.approx(100.0)  # a missing count is left out


# --- the dataset check ---------------------------------------------------------------------


def test_check_reports_each_kind_of_problem(tmp_path, monkeypatch, capsys):
    chunks = [chunk("c1", "text", heading="Timeouts > Fine tuning")]
    monkeypatch.setattr(cap, "corpus_chunks", lambda: chunks)
    path = tmp_path / "golden.yaml"
    path.write_text(
        """kind: golden
name: g
description: d
cases:
- {id: hw-01, topic: t, question: q, key_points: [k], provenance: {origin: hand, split: dev},
   expected_sources: [{source: httpx, path: docs/a.md, heading: Timeouts > Fine}]}
- {id: hw-02, topic: t, question: q, key_points: [k],
   expected_sources: [{source: httpx, path: docs/a.md, heading: Proxies}]}
- {id: syn-01, topic: t, question: q, key_points: [k], provenance: {origin: synth, chunk: gone},
   expected_sources: [{source: httpx, path: docs/a.md}]}
- {id: un-01, topic: t, question: q, should_refuse: true, key_points: [k], provenance: {origin: hand}}
""",
        encoding="utf-8",
    )
    problems = cap.check(str(path))
    assert problems == [
        "hw-02: no provenance",
        "hw-02: no chunk matches httpx:docs/a.md 'Proxies'",
        "syn-01: provenance chunk gone is not in the corpus",
        "un-01: a refusal case lists sources or key points",
    ]
    out = capsys.readouterr().out
    assert "4 cases, 1 chunks in the corpus" in out
    assert "hw-    2  (dev 1, none 1)" in out


# --- the rejected-quote probe -----------------------------------------------------------------

FENCED = "Use the `params` keyword:\n\n```pycon\n>>> r = httpx.get(url, params=params)\n```"


def retrieved(*chunks: Chunk) -> list[RetrievedChunk]:
    return [RetrievedChunk(chunk=c, score=1.0, rank=i) for i, c in enumerate(chunks, 1)]


def answer(*quotes: tuple[str, str], refused: bool = False) -> Answer:
    cites = [Citation(chunk_id=cid, quote=q) for cid, q in quotes]
    return Answer(answer="an answer", citations=cites, refused=refused)


def test_quote_break_shows_where_a_quote_leaves_its_chunk():
    # A prose sentence joined to the code under it, the fence's language tag skipped.
    b = cap.quote_break("Use the params keyword: >>> r = httpx.get", FENCED)
    assert b["matched"] == len("use the params keyword: ")
    assert b["quote_next"].startswith(">>> r = httpx.get")
    assert b["chunk_next"].startswith("pycon >>> r = httpx.get")
    whole = cap.quote_break("the params keyword", FENCED)
    assert whole["matched"] == whole["length"] and whole["quote_next"] == ""
    nothing = cap.quote_break("zero", FENCED)  # no z anywhere in the chunk
    assert nothing["matched"] == 0 and nothing["chunk_next"] == ""


def test_rejected_quotes_are_the_quotes_missing_from_their_retrieved_chunk():
    got = retrieved(chunk("c1", FENCED))
    a = answer(("c1", "the params keyword"), ("c1", "keyword: >>> r"), ("zz", "an unknown id"))
    rejected = cap.rejected_quotes(a, got)
    # The unknown id is the check's other kind of problem (it blocks), not a rejected quote.
    assert [r["quote"] for r in rejected] == ["keyword: >>> r"]
    assert rejected[0]["chunk_id"] == "c1"
    assert cap.rejected_quotes(answer(("c1", "keyword: >>> r"), refused=True), got) == []


def test_the_quote_log_sees_the_retry_check_and_the_output_guard_then_unwraps():
    from slop_academy import citations
    from slop_academy.guardrails import checks

    got = retrieved(chunk("c1", FENCED))
    a = answer(("c1", "keyword: >>> r"))
    original = citations.citation_issues
    seen: list[dict] = []
    undo = cap.log_rejected_quotes(seen)
    try:
        assert citations.citation_problems(a, got)  # an engine's retry check
        cleaned, verdict = checks.check_citations(a, got)  # the output guard
    finally:
        undo()
    assert verdict.status == "warn" and cleaned.citations[0].quote == ""
    assert [s["quote"] for s in seen] == ["keyword: >>> r", "keyword: >>> r"]
    assert citations.citation_issues is original and checks.citation_issues is original
    citations.citation_problems(a, got)
    assert len(seen) == 2
