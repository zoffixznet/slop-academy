"""Exact-behaviour tests for the question-bank loader, written against the mutants `make mutate`
found alive: error descriptions, the bank cache, how sources are matched and grounded, and the
answer counts read back from the progress database. Fakes only."""

from __future__ import annotations

import os
import random
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from slop_academy.schemas import Chunk, RetrievedChunk
from slop_academy.screener import bank as bank_mod
from slop_academy.screener.bank import (
    REFERENCE_SOURCE,
    BankQuestion,
    BankSource,
    QuestionBank,
    QuestionBankError,
    _describe,
    _named_chunks,
    asked_counts,
    cached_bank,
    choose_question,
    ground,
    reference_chunk,
)


def _question(**overrides) -> dict:
    q = {
        "id": "rag-technical-01",
        "topic": "rag",
        "style": "technical",
        "difficulty": "basic",
        "prompt": "How does hybrid search combine dense and sparse results?",
        "sources": [{"source": "guide", "path": "g.md", "heading": "Retrieval"}],
        "rubric": [
            {"point": "runs dense and sparse searches", "source": 1},
            {"point": "fuses the rankings with RRF", "source": 1},
            {"point": "no learned weights", "source": 1},
        ],
        "model_answer": "Both searches run and their rankings are fused with RRF.",
    }
    q.update(overrides)
    return q


def _bq(**overrides) -> BankQuestion:
    return BankQuestion.model_validate(_question(**overrides))


def _errors(raw: dict) -> ValidationError:
    with pytest.raises(ValidationError) as exc:
        QuestionBank.model_validate(raw)
    return exc.value


# -- describing validation errors ---------------------------------------------------------------


def test_describe_names_the_question_and_the_dotted_field_path():
    raw = {"questions": [_question(rubric=[{"point": "ab", "source": 1}] * 3)]}
    text = _describe(_errors(raw), raw)
    assert text.startswith("rag-technical-01.rubric.0.point: ")
    assert "; rag-technical-01.rubric.1.point: " in text
    assert text.endswith(
        "rag-technical-01.rubric.2.point: String should have at least 3 characters"
    )


def test_describe_falls_back_to_the_position_and_to_bank_level_locations():
    # Not a dict: there is no id to name it by.
    raw = {"questions": ["not a question"]}
    assert _describe(_errors(raw), raw).startswith("question #1: ")
    # `questions` is not a list: still reported, by position.
    raw = {"questions": "nope"}
    assert _describe(_errors(raw), raw).startswith("questions: ")
    # A bank-level validator error has no location at all.
    raw = {"questions": [_question(), _question()]}
    assert _describe(_errors(raw), raw).startswith("bank: ")


def test_describe_lists_ten_problems_and_counts_the_rest():
    many = [_question(id=f"q-{i}", difficulty="expert") for i in range(12)]
    raw = {"questions": many}
    text = _describe(_errors(raw), raw)
    assert text.count("; ") == 10  # ten problems joined, then "; and 2 more"
    assert text.endswith("; and 2 more")
    assert "q-9.difficulty" in text
    assert "q-10.difficulty" not in text
    exactly_ten = {"questions": many[:10]}
    exc = _errors(exactly_ten)
    msg = exc.errors()[0]["msg"]
    assert _describe(exc, exactly_ten) == "; ".join(f"q-{i}.difficulty: {msg}" for i in range(10))
    eleven = {"questions": many[:11]}
    assert _describe(_errors(eleven), eleven).endswith("; and 1 more")


# -- the cache ----------------------------------------------------------------------------------


def test_cached_bank_rereads_a_changed_file_and_reuses_an_unchanged_one(tmp_path):
    path = tmp_path / "bank.yaml"
    path.write_text(yaml.safe_dump({"questions": [_question()]}), encoding="utf-8")
    os.utime(path, (1_000_000, 1_000_000))
    first = cached_bank(path)
    assert cached_bank(path) is first
    path.write_text(
        yaml.safe_dump({"questions": [_question(id="rag-technical-02")]}), encoding="utf-8"
    )
    os.utime(path, (2_000_000, 2_000_000))
    assert [q.id for q in cached_bank(path).questions] == ["rag-technical-02"]


def test_cached_bank_names_a_missing_file(tmp_path):
    with pytest.raises(QuestionBankError, match=r"question bank not found: .*nope\.yaml"):
        cached_bank(tmp_path / "nope.yaml")


# -- matching and lookup ------------------------------------------------------------------------


def test_a_method_source_never_matches_a_class_in_another_source_or_file():
    src = BankSource(source="code", path="ranking.py", heading="Reranker.rerank")
    assert not src.matches("other", "ranking.py", "Reranker")
    assert not src.matches("code", "other.py", "Reranker")
    assert not BankSource(source="code", path="ranking.py").matches("other", "ranking.py", "")


def test_get_and_matching():
    bank = QuestionBank(
        questions=[
            _bq(id="a"),
            _bq(id="b", style="debugging", prompt="Why does the fused ranking drop a result?"),
            _bq(id="c", topic="langgraph"),
        ]
    )
    assert bank.get("b").id == "b"
    with pytest.raises(KeyError) as exc:
        bank.get("zzz")
    assert exc.value.args == ("zzz",)
    assert [q.id for q in bank.matching(styles=["debugging"])] == ["b"]
    assert [q.id for q in bank.matching(topics=["langgraph"])] == ["c"]
    assert [q.id for q in bank.matching()] == ["a", "b", "c"]


def test_choice_without_a_known_difficulty_aims_for_the_middle_level():
    pool = [
        _bq(id="a", difficulty="basic"),
        _bq(id="m", difficulty="intermediate"),
        _bq(id="z", difficulty="advanced"),
    ]
    assert choose_question(pool, "expert", random.Random(0)).id == "m"
    assert choose_question(pool, "", random.Random(0)).id == "m"
    with pytest.raises(QuestionBankError) as exc:
        choose_question([], "basic", random.Random(0))
    assert str(exc.value) == "no bank question matches this topic and style"


# -- the progress database ----------------------------------------------------------------------


def test_asked_counts_reads_answers_and_never_creates_a_database(tmp_path):
    missing = tmp_path / "missing.sqlite"
    assert asked_counts(missing) == {}
    assert not missing.exists()

    db = tmp_path / "progress.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE answers (question TEXT)")
    conn.executemany("INSERT INTO answers VALUES (?)", [("q1",), ("q1",), ("q2",)])
    conn.commit()
    conn.close()
    assert asked_counts(db) == {"q1": 2, "q2": 1}

    empty = tmp_path / "empty.sqlite"
    sqlite3.connect(empty).close()
    assert asked_counts(empty) == {}


# -- grounding ----------------------------------------------------------------------------------


def _chunk(cid: str, source="guide", path="g.md", heading="Retrieval", line_start=None) -> Chunk:
    return Chunk(
        id=cid, source=source, path=path, heading=heading, text=f"text {cid}", line_start=line_start
    )


class _Store:
    def __init__(self, chunks):
        self.chunks = chunks
        self.filters = []

    def all_chunks(self, flt=None):
        self.filters.append(flt)
        return list(self.chunks)


def _runtime(chunks, search=(), top_k=4):
    store = _Store(chunks)
    retriever = SimpleNamespace(
        top_k=top_k,
        search=lambda q: [RetrievedChunk(chunk=c, score=0.5, rank=i) for i, c in enumerate(search)],
    )
    guardrails = SimpleNamespace(check_context=lambda r: (list(r), None))
    return SimpleNamespace(store=store, retriever=retriever, guardrails=guardrails)


def test_named_chunks_filter_by_source_and_path_and_sort_by_line_then_heading():
    chunks = [
        _chunk("late", heading="Retrieval > B", line_start=9),
        _chunk("early", heading="Retrieval > C", line_start=2),
        _chunk("none", heading="Retrieval > Z"),
    ]
    rt = _runtime(chunks)
    want = BankSource(source="guide", path="g.md", heading="Retrieval")
    assert [c.id for c in _named_chunks(rt, want)] == ["none", "early"]
    (flt,) = rt.store.filters
    conditions = {(c.key, c.match.value) for c in flt.must}
    assert conditions == {("source", "guide"), ("path", "g.md")}

    rt = _runtime(
        [
            _chunk("one", heading="Retrieval > B", line_start=1),
            _chunk("none", heading="Retrieval > Z"),
        ]
    )
    # a chunk without a line range sorts before line 1, whatever its heading
    assert [c.id for c in _named_chunks(rt, want)] == ["none", "one"]


def test_ground_counts_every_missing_source_and_tops_up_with_new_search_hits():
    q = _bq(
        sources=[
            {"source": "guide", "path": "g.md", "heading": "Retrieval"},
            {"source": "guide", "path": "gone.md"},
            {"source": "guide", "path": "also-gone.md"},
        ]
    )
    have = _chunk("have")
    extra = [have, _chunk("s1", path="x.md"), _chunk("s2", path="y.md"), _chunk("s3", path="z.md")]
    rt = _runtime([have], search=extra, top_k=3)
    got, missing = ground(rt, q)
    assert missing == 2
    assert [(r.chunk.id, r.score, r.rank) for r in got] == [
        ("have", 1.0, 1),
        ("s1", 0.5, 1),
        ("s2", 0.5, 2),
        (bank_mod.reference_chunk_id(q.id), 1.0, 4),
    ]


def test_ground_adds_one_search_hit_even_when_the_named_chunks_fill_top_k():
    q = _bq(sources=[{"source": "guide", "path": "g.md"}, {"source": "guide", "path": "gone.md"}])
    rt = _runtime(
        [_chunk("a"), _chunk("b")],
        search=[_chunk("s1", path="x.md"), _chunk("s2", path="y.md")],
        top_k=2,
    )
    got, missing = ground(rt, q)
    assert missing == 1
    assert [r.chunk.id for r in got] == ["a", "b", "s1", "bank-rag-technical-01"]


def test_ground_without_missing_sources_does_not_search():
    q = _bq()

    def no_search(_):
        raise AssertionError("searched although every source was found")

    rt = _runtime([_chunk("a")])
    rt.retriever.search = no_search
    got, missing = ground(rt, q)
    assert missing == 0
    assert [(r.chunk.id, r.rank) for r in got] == [("a", 1), ("bank-rag-technical-01", 2)]


def test_the_reference_chunk_carries_the_model_answer_under_the_bank_file():
    q = _bq(model_answer="  Both searches run and their rankings are fused with RRF.  ")
    ref = reference_chunk(q)
    assert ref.model_dump(include={"id", "source", "path", "title", "heading", "text"}) == {
        "id": "bank-rag-technical-01",
        "source": REFERENCE_SOURCE,
        "path": "evals/screener/question-bank.yaml",
        "title": "Question bank",
        "heading": "rag-technical-01 > Model answer",
        "text": "Both searches run and their rankings are fused with RRF.",
    }
    assert Path(bank_mod.BANK_PATH).as_posix().endswith(ref.path)
