"""The hard golden set's shape: enough cases of each kind, two sources where a case needs two
chunks, refusal cases with nothing to retrieve, and repo sources that still point at code that
exists. Renaming a function the set cites fails here instead of silently zeroing recall."""

from __future__ import annotations

from pathlib import Path

import pytest

from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.load import Document
from slop_academy.evals.datasets import GoldenSet, load_dataset

ROOT = Path(__file__).resolve().parents[1]
FIELD_GUIDE = ROOT / "docs" / "field-guide"


@pytest.fixture(scope="module")
def hard() -> GoldenSet:
    ds = load_dataset("golden-hard")
    assert isinstance(ds, GoldenSet)
    return ds


def by_prefix(ds: GoldenSet, prefix: str):
    return [c for c in ds.cases if c.id.startswith(prefix)]


def test_loads_by_name_with_enough_cases_of_each_kind(hard):
    assert hard.name == "golden-hard"
    assert len(hard.cases) >= 60
    assert len(by_prefix(hard, "hx-")) >= 15  # cross-framework comparisons
    assert len(by_prefix(hard, "hm-")) >= 10  # multi-hop
    assert len(by_prefix(hard, "hr-")) >= 10  # answered only by the repo's code
    assert len([c for c in hard.cases if c.should_refuse]) >= 10
    assert {c.id[:3] for c in hard.cases} == {"hx-", "hm-", "hr-", "hn-"}


def test_refusal_cases_have_nothing_to_retrieve_or_grade(hard):
    for case in by_prefix(hard, "hn-"):
        assert case.should_refuse, case.id
        assert not case.expected_sources and not case.key_points, case.id
        assert not case.reference_answer, case.id
    for case in hard.cases:
        if not case.id.startswith("hn-"):
            assert not case.should_refuse, case.id


def test_answerable_cases_have_key_points_and_a_reference(hard):
    for case in hard.cases:
        if case.should_refuse:
            continue
        assert len(case.key_points) >= 3, case.id
        assert len(case.reference_answer) > 100, case.id
        assert case.expected_sources, case.id


def test_comparisons_and_multi_hop_cases_need_two_distinct_chunks(hard):
    for case in by_prefix(hard, "hx-") + by_prefix(hard, "hm-"):
        keys = {(s.source, s.path, s.heading) for s in case.expected_sources}
        assert len(keys) >= 2, case.id
    for case in by_prefix(hard, "hx-"):
        # A comparison spans two sources (two frameworks, or a framework and this repo).
        assert len({s.source for s in case.expected_sources}) >= 2, case.id


def test_repo_code_cases_cite_the_repo(hard):
    for case in by_prefix(hard, "hr-"):
        assert any(s.source == "repo" for s in case.expected_sources), case.id


def _repo_sources(ds: GoldenSet):
    for case in ds.cases:
        for s in case.expected_sources:
            if s.source == "repo":
                yield case.id, s


def test_repo_sources_point_at_files_and_symbols_that_exist(hard):
    seen = 0
    for case_id, s in _repo_sources(hard):
        path = ROOT / s.path
        assert path.is_file(), f"{case_id}: {s.path} does not exist"
        if not s.path.endswith(".py"):
            continue
        assert s.heading, f"{case_id}: a code source needs the symbol as its heading"
        doc = Document(source="repo", path=s.path, title=s.path, url=None, text=path.read_text())
        chunks = chunk_document(doc)
        assert any(s.matches("repo", s.path, c.heading) for c in chunks), (
            f"{case_id}: no chunk of {s.path} is headed {s.heading!r}"
        )
        seen += 1
    assert seen >= 16


def test_field_guide_sources_exist(hard):
    for case in hard.cases:
        for s in case.expected_sources:
            if s.source == "field-guide":
                assert (FIELD_GUIDE / s.path).is_file(), case.id
