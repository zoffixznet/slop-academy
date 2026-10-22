"""Every expected source in the golden-kind datasets that lives in this checkout (the field
guide and the repo) still resolves to at least one chunk. A renamed heading or function
otherwise zeroes hit@5, recall@5 and MRR for its case without any error."""

from __future__ import annotations

from pathlib import Path

import pytest

import slop_academy.corpus.manifest as manifest_module
from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.load import load_document
from slop_academy.corpus.manifest import load_manifest
from slop_academy.evals.datasets import DATASETS_DIR, GoldenSet, load_dataset

ROOT = Path(__file__).resolve().parents[1]
LOCAL_SOURCES = {"field-guide", "repo"}


def _golden_names() -> list[str]:
    names = []
    for path in sorted(DATASETS_DIR.glob("*.yaml")):
        if isinstance(load_dataset(path.stem), GoldenSet):
            names.append(path.stem)
    return names


@pytest.mark.parametrize("name", _golden_names())
def test_local_expected_sources_resolve_to_a_chunk(name, monkeypatch):
    monkeypatch.chdir(ROOT)  # the field-guide source path resolves against the working dir
    manifest = load_manifest(manifest_module.DEFAULT_MANIFEST)
    ds = load_dataset(name)
    chunks: dict[tuple[str, str], list] = {}
    missing = []
    for case in ds.cases:
        for s in case.expected_sources:
            if s.source not in LOCAL_SOURCES:
                continue
            key = (s.source, s.path)
            if key not in chunks:
                doc = load_document(manifest, s.source, s.path, Path("unused"))
                chunks[key] = chunk_document(doc) if doc is not None else []
            if not any(s.matches(c.source, c.path, c.heading) for c in chunks[key]):
                missing.append(f"{case.id}: {s.source}/{s.path} {s.heading!r}")
    assert not missing, "expected sources that match no chunk:\n" + "\n".join(missing)
