"""The answer-cache test set's shape: seeds first, a trivial variant and a paraphrase of
every seed carrying the seed's expected sources and key points, and near misses that are
real golden cases with answers of their own."""

from __future__ import annotations

import re

import pytest

from slop_academy.evals.datasets import GoldenSet, load_dataset


@pytest.fixture(scope="module")
def ds() -> GoldenSet:
    out = load_dataset("cache-paraphrases")
    assert isinstance(out, GoldenSet)
    return out


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[?,]", " ", text.lower()).split())


def _by(ds: GoldenSet, prefix: str) -> dict:
    return {c.id.removeprefix(prefix): c for c in ds.cases if c.id.startswith(prefix)}


def test_seeds_come_first_and_every_seed_has_both_variants(ds):
    assert ds.name == "cache-paraphrases"
    kinds = [c.id[:3] for c in ds.cases]
    assert kinds == sorted(kinds, key=["cs-", "ct-", "cp-", "cn-"].index)
    seeds, trivial, para = _by(ds, "cs-"), _by(ds, "ct-"), _by(ds, "cp-")
    assert len(seeds) >= 15 and set(seeds) == set(trivial) == set(para)
    assert len(_by(ds, "cn-")) >= 12


def test_variants_match_their_seed(ds):
    golden = {c.id: c for c in load_dataset("golden").cases}
    seeds, trivial, para = _by(ds, "cs-"), _by(ds, "ct-"), _by(ds, "cp-")
    for gid, seed in seeds.items():
        assert seed.question == golden[gid].question
        assert seed.expected_sources == golden[gid].expected_sources
        assert seed.key_points == golden[gid].key_points
        assert seed.should_refuse == golden[gid].should_refuse
        for variant in (trivial[gid], para[gid]):
            assert variant.expected_sources == seed.expected_sources
            assert variant.key_points == seed.key_points
            assert variant.should_refuse == seed.should_refuse
            assert variant.question != seed.question
        assert _norm(trivial[gid].question) == _norm(seed.question)
        assert _norm(para[gid].question) != _norm(seed.question)


def test_near_misses_are_other_golden_cases(ds):
    golden = {c.id: c for c in load_dataset("golden").cases}
    seeds = _by(ds, "cs-")
    for gid, case in _by(ds, "cn-").items():
        assert gid not in seeds
        assert case.question == golden[gid].question
        assert case.expected_sources == golden[gid].expected_sources
        assert case.key_points == golden[gid].key_points
