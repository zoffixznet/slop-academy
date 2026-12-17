"""The hooks lab 60 builds on, and the lab page itself.

`ingest_documents` takes a chunk transform (store/transform.py: `ChunkTransform`), an ingest
stage between chunking and embedding: it can write `Chunk.context` (embedded above the text,
never quoted), add synthetic nodes beside the leaves (`Chunk.kind`, `Chunk.children`) and
supply the dense vectors itself. SLOP_CHUNK_TRANSFORM selects one from `CHUNK_TRANSFORMS`, the
transform's name is one of the collection's build settings, and nothing is registered on
master, so no answer changes until a lab registers something."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

import test_lab_pages_27_38 as base
from slop_academy.config import Settings
from slop_academy.corpus.chunk import chunk_document, chunk_id
from slop_academy.corpus.load import Document, load_source
from slop_academy.corpus.manifest import DEFAULT_MANIFEST, load_manifest
from slop_academy.errors import ConfigError
from slop_academy.evals.datasets import ExpectedSource
from slop_academy.evals.experiments import SETTING_KEYS
from slop_academy.logs import LOGGER_NAME
from slop_academy.runtime import build_runtime, run_ingest
from slop_academy.schemas import Chunk
from slop_academy.store import transform as transform_mod
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import _embed_text, ingest_documents
from slop_academy.store.qdrant import BUILD_DEFAULTS, VectorStore, point_id
from slop_academy.store.transform import CHUNK_TRANSFORMS, ChunkTransform, chunk_transform

ROOT = Path(__file__).resolve().parents[1]
LABS = sorted((ROOT / "docs" / "labs").glob("60-*.md"))


def _doc(name: str, version: str = "one") -> Document:
    body = f"{name} explains retrieval and fusion, version {version}, with enough words here."
    return Document("a", f"{name}.md", name.title(), None, f"# {name.title()}\n\n{body}\n")


def _store() -> VectorStore:
    return VectorStore(QdrantClient(":memory:"), "t")


class RecordingEmbedder(HashEmbedder):
    """Keeps every text it was asked to embed on the document side."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.seen.extend(texts)
        return super().embed_documents(texts)


class WithContext(ChunkTransform):
    """One line of context per chunk, as contextual retrieval would write it."""

    name = "ctx-v1"

    def transform(self, doc: Document, chunks: list[Chunk]) -> list[Chunk]:
        self.calls += len(chunks)
        return [
            c.model_copy(update={"context": f"From {doc.title}, about {c.heading or 'the page'}."})
            for c in chunks
        ]


class WithSummary(ChunkTransform):
    """One synthetic node per document, standing for all of its chunks."""

    name = "summary-v1"

    def transform(self, doc: Document, chunks: list[Chunk]) -> list[Chunk]:
        self.calls += 1
        text = f"Summary of {doc.title}: retrieval and fusion explained."
        node = Chunk(
            id=chunk_id(doc.source, doc.path, "summary", text),
            source=doc.source,
            path=doc.path,
            title=doc.title,
            heading="",
            text=text,
            doc_hash=doc.hash,
            kind="summary",
            children=[c.id for c in chunks],
        )
        return [*chunks, node]


class OwnVectors(ChunkTransform):
    """Dense vectors made from the whole document, one per chunk, as late chunking does."""

    name = "late-v1"

    def __init__(self, dim: int = 256, broken: bool = False) -> None:
        self.dim = dim
        self.broken = broken

    def embed(self, doc: Document, chunks: list[Chunk], texts: list[str]) -> list[list[float]]:
        n = len(chunks) - 1 if self.broken else len(chunks)
        return [[1.0 if j == i else 0.0 for j in range(self.dim)] for i in range(n)]


# --- the chunk fields ----------------------------------------------------------------------


def test_chunks_stored_before_the_fields_existed_still_load():
    old = {"id": "x", "source": "s", "path": "p.md", "text": "Body"}
    chunk = Chunk.model_validate(old)
    assert (chunk.context, chunk.kind, chunk.children) == ("", "chunk", [])


def test_context_is_embedded_above_the_text_and_never_inside_it():
    chunk = Chunk(id="x", source="s", path="p.md", title="Guide", heading="Setup", text="Body")
    assert _embed_text(chunk) == "Guide > Setup\n\nBody"
    with_context = chunk.model_copy(update={"context": "The setup page of the guide."})
    assert _embed_text(with_context) == "Guide > Setup\n\nThe setup page of the guide.\n\nBody"
    assert with_context.text == "Body"


# --- no transform: nothing changes ----------------------------------------------------------


def test_without_a_transform_the_build_records_none_and_older_collections_still_match():
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    report = ingest_documents([_doc("one")], store, dense, sparse)
    assert (report.transform, report.transform_calls) == ("none", 0)
    assert "transform" not in report.timings
    assert store.meta()["transform"] == "none"
    assert ingest_documents([_doc("one")], store, dense, sparse).chunks_written == 0

    # A collection built before the setting existed has no key: it counts as "none".
    older = _store()
    older.ensure(256, dense.name, {"chunk_size": 1200, "chunk_overlap": 150})
    assert "transform" not in older.meta() and BUILD_DEFAULTS == {"transform": "none"}
    assert older.matches_build(
        dense.name, {"chunk_size": 1200, "chunk_overlap": 150, "transform": "none"}
    )
    assert not older.matches_build(dense.name, {"chunk_size": 1200, "transform": "ctx-v1"})


# --- context --------------------------------------------------------------------------------


def test_a_context_transform_changes_what_is_embedded_not_what_is_quoted(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    store, dense, sparse = _store(), RecordingEmbedder(), HashingBM25()
    docs = [_doc("one"), _doc("two")]
    plain = {c.id: c for d in docs for c in chunk_document(d)}
    report = ingest_documents(docs, store, dense, sparse, transform=WithContext())
    assert (report.transform, report.transform_calls) == ("ctx-v1", len(plain))
    assert list(report.timings) == ["compare", "transform", "embed", "write"]
    assert len(dense.seen) == len(plain)
    for text in dense.seen:  # heading path, then the context line, then the chunk
        head, context, body = text.split("\n\n", 2)
        assert head.startswith(("One", "Two")) and context.startswith("From ") and body
    stored = {c.id: c for c in store.all_chunks()}
    assert stored.keys() == plain.keys()  # ids come from the text, which did not change
    for cid, chunk in stored.items():
        assert chunk.text == plain[cid].text and chunk.context.startswith("From ")
    assert store.meta()["transform"] == "ctx-v1"
    [event] = [r.slop for r in caplog.records if getattr(r, "slop", {}).get("event") == "ingest"]
    assert (event["transform"], event["transform_calls"]) == ("ctx-v1", len(plain))


def test_changing_the_transform_rebuilds_the_index_in_both_directions():
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    ingest_documents([_doc("one")], store, dense, sparse)
    with_context = ingest_documents([_doc("one")], store, dense, sparse, transform=WithContext())
    assert with_context.rebuilt and with_context.added == 1
    assert store.all_chunks()[0].context
    same = ingest_documents([_doc("one")], store, dense, sparse, transform=WithContext())
    assert not same.rebuilt and same.unchanged == 1
    back = ingest_documents([_doc("one")], store, dense, sparse)
    assert back.rebuilt and store.meta()["transform"] == "none"
    assert not store.all_chunks()[0].context


# --- synthetic nodes ------------------------------------------------------------------------


def test_synthetic_nodes_are_indexed_beside_the_leaves_and_follow_their_document():
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    docs = [_doc("one"), _doc("two")]
    leaves = sum(len(chunk_document(d)) for d in docs)
    report = ingest_documents(docs, store, dense, sparse, transform=WithSummary())
    assert report.chunks_written == leaves + 2 and report.transform_calls == 2
    summaries = [c for c in store.all_chunks() if c.kind == "summary"]
    assert len(summaries) == 2 and all(s.children for s in summaries)
    assert {c.id for c in store.all_chunks() if c.kind == "chunk"} >= set(summaries[0].children)
    hits = store.dense_search(dense.embed_query("Summary of One"), 5)
    assert any(c.kind == "summary" and c.path == "one.md" for c, _ in hits)

    # The node carries the document's key, so a changed document replaces it ...
    changed = ingest_documents(
        [_doc("one", "two"), _doc("two")], store, dense, sparse, transform=WithSummary()
    )
    assert changed.updated == 1 and changed.chunks_deleted == len(chunk_document(docs[0])) + 1
    assert len([c for c in store.all_chunks() if c.kind == "summary"]) == 2
    # ... and a removed document takes it along.
    gone = ingest_documents([_doc("two")], store, dense, sparse, transform=WithSummary())
    assert gone.removed == 1
    assert {c.path for c in store.all_chunks()} == {"two.md"}


def test_a_summary_node_without_the_heading_does_not_count_as_the_expected_source():
    """What a retrieval metric sees: a node on the right page only matches a case whose
    expected heading it carries, so a summary hit needs its children to score."""
    expected = ExpectedSource(source="a", path="one.md", heading="One")
    assert expected.matches("a", "one.md", "One > Setup")
    assert not expected.matches("a", "one.md", "")
    assert ExpectedSource(source="a", path="one.md").matches("a", "one.md", "")


# --- vectors the transform supplies ---------------------------------------------------------


def test_supplied_vectors_are_stored_and_the_encoder_is_not_asked_for_them():
    store, dense, sparse = _store(), RecordingEmbedder(), HashingBM25()
    docs = [_doc("one")]
    report = ingest_documents(docs, store, dense, sparse, transform=OwnVectors())
    assert report.chunks_written == 1 and dense.seen == []
    [chunk] = store.all_chunks()
    [point] = store.client.retrieve("t", ids=[point_id(chunk.id)], with_vectors=True)
    assert point.vector["dense"][0] == 1.0 and sum(point.vector["dense"]) == 1.0
    # The sparse vector still comes from the text, so BM25 keeps working.
    assert store.sparse_search(sparse.encode_query("fusion"), 5)[0][0].id == chunk.id


def test_a_transform_that_supplies_the_wrong_number_of_vectors_is_an_error():
    store, dense, sparse = _store(), HashEmbedder(), HashingBM25()
    with pytest.raises(ValueError, match=r"returned 0 vectors for 1 chunks of a/one\.md"):
        ingest_documents([_doc("one")], store, dense, sparse, transform=OwnVectors(broken=True))


def test_the_base_transform_is_the_identity():
    doc = _doc("one")
    chunks = chunk_document(doc)
    base_transform = ChunkTransform()
    assert base_transform.transform(doc, chunks) == chunks
    assert base_transform.embed(doc, chunks, [_embed_text(c) for c in chunks]) is None
    assert (base_transform.name, base_transform.calls) == ("none", 0)


# --- the setting and the registry -----------------------------------------------------------


def test_the_setting_selects_a_registered_transform(monkeypatch):
    assert Settings().chunk_transform == "none" and chunk_transform(Settings()) is None
    assert CHUNK_TRANSFORMS == {}
    assert "chunk_transform" in SETTING_KEYS
    monkeypatch.setenv("SLOP_CHUNK_TRANSFORM", "ctx-v1")
    with pytest.raises(ConfigError) as exc:
        chunk_transform(Settings())
    assert exc.value.message == "unknown chunk transform 'ctx-v1'"
    assert exc.value.hint.endswith("(store/transform.py): nothing is registered yet")
    monkeypatch.setitem(transform_mod.CHUNK_TRANSFORMS, "ctx-v1", lambda settings: WithContext())
    assert isinstance(chunk_transform(Settings()), WithContext)
    monkeypatch.setenv("SLOP_CHUNK_TRANSFORM", "other")
    with pytest.raises(ConfigError, match=r"store/transform\.py\): ctx-v1"):
        chunk_transform(Settings())


def test_run_ingest_passes_the_configured_transform(tmp_path, monkeypatch):
    monkeypatch.setitem(transform_mod.CHUNK_TRANSFORMS, "ctx-v1", lambda settings: WithContext())
    settings = Settings(data_dir=tmp_path, chunk_transform="ctx-v1")
    rt = build_runtime(settings, create_store=True, dense=HashEmbedder(), sparse=HashingBM25())
    try:
        report, missing = run_ingest(rt)
        assert missing == [] and report.transform == "ctx-v1"
        assert report.transform_calls == report.chunks_written > 0
        assert list(report.timings) == ["load", "compare", "transform", "embed", "write"]
        assert rt.store.meta()["transform"] == "ctx-v1"
        hits = rt.retriever.search("interrupt resume", k=3)
        assert hits and all(h.chunk.context.startswith("From ") for h in hits)
    finally:
        rt.close()


def test_the_chunk_schema_refuses_a_non_list_of_children():
    with pytest.raises(ValidationError):
        Chunk(id="x", source="s", path="p.md", text="Body", children="c1")


# --- the lab page ---------------------------------------------------------------------------


def test_the_lab_exists():
    assert [p.name[:2] for p in LABS] == ["60"]


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_lab_layout_and_pointers(lab: Path):
    base.test_sections_in_order(lab)
    base.test_links_and_anchors_resolve(lab)
    base.test_reading_list_quotes_name_real_sections(lab)
    base.test_checkpoint_questions_are_numbered(lab)
    base.test_eval_commands_name_the_lab(lab)


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.name)
def test_lab_states_time_and_requirements(lab: Path):
    part = base.section(base.read(lab), "Time and requirements")
    assert re.search(r"About \d+ hours hands-on", part)
    assert "GPU" in part and "Dependenc" in part


def test_call_forms_in_the_lab_are_defined():
    source = "\n".join(
        base.read(p) for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = set(re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M))
    names = {a or b for a, b in defined}
    # Calls into installed libraries, checked against those packages by hand.
    library = {"encode", "find", "model_copy", "embed_query", "embed_documents"}
    missing = []
    for lab in LABS:
        for a, b in base.CALL_RE.findall(base.read(lab)):
            name = a or b
            if name not in names and name not in library:
                missing.append(f"{lab.name}: {name}()")
    assert not missing, "\n".join(missing)


@pytest.mark.parametrize(
    "path",
    [
        "src/slop_academy/store/transform.py",
        "src/slop_academy/store/ingest.py",
        "src/slop_academy/store/retriever.py",
        "src/slop_academy/store/embeddings.py",
        "src/slop_academy/corpus/chunk.py",
        "src/slop_academy/schemas.py",
        "src/slop_academy/config.py",
        "tests/test_lab_hooks_60.py",
    ],
)
def test_files_the_lab_points_at_exist(path: str):
    [page] = LABS
    assert f"`{path}`" in base.flat(base.read(page)) or path in base.read(page)
    assert (ROOT / path).is_file()


def test_the_field_guide_size_the_hints_quote_is_what_ingest_would_cut(tmp_path):
    """The hint scales one source's cost up to the corpus, so its document and chunk counts
    have to stay near what the loader and the default chunker make of `field-guide`."""
    [page] = LABS
    quoted = re.search(
        r"`\./slop ingest -s field-guide` into a fresh collection is (?:about )?(\d+) documents and "
        r"about ([\d,]+) chunks",
        " ".join(base.read(page).split()),
    )
    assert quoted, "the hint no longer quotes the field-guide size"
    manifest = load_manifest(DEFAULT_MANIFEST)
    source = next(s for s in manifest.sources if s.name == "field-guide")
    # The test runs from its own data dir, so point the source at the repository's pages.
    source = source.model_copy(update={"path": str(ROOT / "docs" / "field-guide")})
    docs = load_source(manifest, source, tmp_path)
    assert docs
    size, overlap = (Settings.model_fields[k].default for k in ("chunk_size", "chunk_overlap"))
    chunks = sum(len(chunk_document(doc, size, overlap)) for doc in docs)
    for said, counted in ((int(quoted[1]), len(docs)), (int(quoted[2].replace(",", "")), chunks)):
        assert abs(said - counted) <= 0.2 * counted, (said, counted)
