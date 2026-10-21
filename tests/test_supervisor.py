"""The pieces the orchestrating engines share: decomposition parsing and the fan-in pool."""

from slop_academy.engines.supervisor import (
    MAX_WORKERS,
    POOL_LIMIT,
    clean_sub_questions,
    parse_sub_questions,
    pool_chunks,
)
from slop_academy.schemas import Chunk, RetrievedChunk


def hit(cid: str, rank: int, dense: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(id=cid, source="s", path="p.md", text=f"text of {cid}"),
        score=1.0 / rank,
        rank=rank,
        dense_score=dense,
    )


def test_clean_sub_questions_trims_dedupes_and_caps():
    raw = ["  what is  X ", "", "What is x", "y?", "z?", "w?"]
    assert clean_sub_questions(raw) == ["what is X", "y?", "z?"]
    assert len(clean_sub_questions([f"q{i}" for i in range(10)])) == MAX_WORKERS
    assert clean_sub_questions(None) == []


def test_parse_sub_questions_accepts_object_list_and_fences():
    assert parse_sub_questions('{"questions": ["a", "b"]}') == ["a", "b"]
    assert parse_sub_questions('["a", 3, "b"]') == ["a", "b"]
    assert parse_sub_questions('```json\n{"questions": ["a"]}\n```') == ["a"]
    assert parse_sub_questions("Sure! Here are the questions: a, b") == []
    assert parse_sub_questions('{"questions": "not a list"}') == []


def test_pool_interleaves_by_rank_dedupes_and_renumbers():
    base = [hit("a", 1), hit("b", 2), hit("c", 3)]
    w1 = [hit("b", 1), hit("d", 2)]
    w2 = [hit("e", 1), hit("a", 2), hit("f", 3)]
    pool = pool_chunks([base, w1, w2])
    assert [r.chunk.id for r in pool] == ["a", "b", "e", "d", "c", "f"]
    assert [r.rank for r in pool] == [1, 2, 3, 4, 5, 6]


def test_pool_is_cut_at_the_limit_with_every_search_represented():
    groups = [[hit(f"g{g}-{i}", i) for i in range(1, 6)] for g in range(4)]
    pool = pool_chunks(groups)
    assert len(pool) == POOL_LIMIT
    assert [r.chunk.id for r in pool[:4]] == ["g0-1", "g1-1", "g2-1", "g3-1"]
    assert pool_chunks([]) == [] and pool_chunks([[]]) == []
