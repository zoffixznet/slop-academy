"""Idempotent ingest: only documents whose content hash changed are re-embedded."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..corpus.chunk import chunk_document
from ..corpus.load import Document
from ..errors import ConfigError
from ..logs import get_logger, log_event
from ..schemas import Chunk
from .embeddings import DenseEncoder, SparseEncoder
from .qdrant import VectorStore
from .transform import ChunkTransform

log = get_logger("ingest")


@dataclass
class IngestReport:
    documents: int = 0
    unchanged: int = 0
    added: int = 0
    updated: int = 0
    removed: int = 0
    chunks_written: int = 0
    chunks_deleted: int = 0
    rebuilt: bool = False  # dropped and rebuilt: the embedder, chunking or vector config changed
    per_source: dict[str, int] = field(default_factory=dict)
    # The chunk transform that ran ("none" without one) and the model calls it reported.
    transform: str = "none"
    transform_calls: int = 0
    # Wall-clock seconds per phase: "compare" (check the build settings, read the indexed
    # hashes, decide what changed and chunk it), "transform" (the chunk transform, when one
    # is set), "embed" (dense and sparse encoding), "embed:<leg>" for each extra leg of the
    # vector config, and "write" (deletes and upserts). `run_ingest` adds "load" (reading and
    # normalising the files).
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return round(sum(self.timings.values()), 3)


def ingest_documents(
    docs: list[Document],
    store: VectorStore,
    dense: DenseEncoder,
    sparse: SparseEncoder,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
    sources: set[str] | None = None,
    transform: ChunkTransform | None = None,
) -> IngestReport:
    """Bring the collection in line with `docs`.

    Documents are keyed by (source, path). Unchanged hashes are skipped, changed documents
    have their old chunks replaced, and documents that disappeared from a source listed in
    `sources` are removed. Sources that were not loaded at all are left alone. A `transform`
    sees each changed document's chunks before they are embedded (store/transform.py).
    """
    report = IngestReport(documents=len(docs))
    started = time.perf_counter()
    sources = sources if sources is not None else {d.source for d in docs}

    # Chunk ids depend on the chunking settings, and unchanged documents are skipped, so a
    # change of embedder, chunking, transform or vector config (the store's `vectors`) has
    # to rebuild the whole collection to take effect.
    report.transform = transform.name if transform is not None else "none"
    chunking = {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "transform": report.transform,
    }
    # The probe embedding catches a same-named embedder whose vector size changed.
    if store.exists() and not store.matches_build(
        dense.name, chunking, dim=len(dense.embed_query("dimension probe"))
    ):
        # A rebuild drops every source, so it must reload every source already indexed;
        # otherwise the ones not loaded this time would silently vanish from retrieval.
        indexed = {p["source"] for p in store.iter_payloads(["source"])}
        left_out = sorted(indexed - sources)
        if left_out:
            raise ConfigError(
                "the embedder or chunking settings changed, so the whole index must be rebuilt, "
                f"but these indexed sources are not being loaded: {', '.join(left_out)}",
                hint="run `./slop corpus fetch`, then `./slop ingest` without --source",
            )
        store.drop()
        report.rebuilt = True
    existing = store.document_hashes()
    # Only chunks are stored, so a document too small to give any (an `__init__.py` that
    # only imports) has no hash in the index and looks new on every run.
    incremental = bool(existing)
    new: set[tuple[str, str]] = set()

    to_delete: list[str] = []
    todo: list[Document] = []
    for d in docs:
        key = (d.source, d.path)
        report.per_source[d.source] = report.per_source.get(d.source, 0) + 1
        prev = existing.pop(key, None)
        if prev and prev[0] == d.hash:
            report.unchanged += 1
            continue
        if prev:
            report.updated += 1
            to_delete.extend(prev[1])
        else:
            report.added += 1
            new.add(key)
        todo.append(d)

    for (source, _path), (_h, ids) in existing.items():
        if source in sources:
            report.removed += 1
            to_delete.extend(ids)

    chunks: list[Chunk] = []
    supplied: dict[str, list[float]] = {}  # dense vectors the transform made itself
    transform_s = 0.0
    for d in todo:
        cut = chunk_document(d, chunk_size, chunk_overlap)
        if transform is not None:
            began = time.perf_counter()
            cut = transform.transform(d, cut)
            vectors = transform.embed(d, cut, [_embed_text(c) for c in cut])
            transform_s += time.perf_counter() - began
            if vectors is not None:
                if len(vectors) != len(cut):
                    raise ValueError(
                        f"chunk transform {transform.name!r} returned {len(vectors)} vectors "
                        f"for {len(cut)} chunks of {d.source}/{d.path}"
                    )
                supplied.update(zip((c.id for c in cut), vectors, strict=True))
        if not cut and incremental and (d.source, d.path) in new:
            report.added -= 1  # nothing to index, and nothing indexed for it before either
            report.unchanged += 1
        chunks.extend(cut)
    report.timings["compare"] = round(_since(started) - transform_s, 3)
    if transform is not None:
        report.timings["transform"] = round(transform_s, 3)
        report.transform_calls = transform.calls
    if chunks:
        started = time.perf_counter()
        texts = [_embed_text(c) for c in chunks]
        fresh = [t for c, t in zip(chunks, texts, strict=True) if c.id not in supplied]
        computed = iter(dense.embed_documents(fresh) if fresh else [])
        dense_vecs = [supplied[c.id] if c.id in supplied else next(computed) for c in chunks]
        sparse_vecs = sparse.encode_documents(texts)
        report.timings["embed"] = _since(started)
        # Each extra leg of the vector config sees the same text, and is timed on its own,
        # since a late-interaction or learned sparse model can cost more than the embedder.
        extra: dict[str, list] = {}
        for leg in store.vectors.legs:
            started = time.perf_counter()
            extra[leg.name] = leg.encode_documents(texts)
            report.timings[f"embed:{leg.name}"] = _since(started)
        started = time.perf_counter()
        store.ensure(len(dense_vecs[0]), dense.name, chunking)
        if to_delete:
            store.delete_chunks(to_delete)
        store.upsert(chunks, dense_vecs, sparse_vecs, extra)
        report.timings["write"] = _since(started)
    elif to_delete and store.exists():
        started = time.perf_counter()
        store.delete_chunks(to_delete)
        report.timings["write"] = _since(started)
    report.chunks_written = len(chunks)
    report.chunks_deleted = len(to_delete)
    ran = {}
    if transform is not None:
        ran = {"transform": report.transform, "transform_calls": report.transform_calls}
    log_event(
        log,
        "ingest",
        documents=report.documents,
        added=report.added,
        updated=report.updated,
        unchanged=report.unchanged,
        removed=report.removed,
        chunks_written=report.chunks_written,
        seconds=report.seconds,
        **ran,
    )
    return report


def _since(started: float) -> float:
    return round(time.perf_counter() - started, 3)


def _embed_text(chunk: Chunk) -> str:
    """What gets embedded: the heading path gives short chunks their context, and a context
    line a transform wrote goes above the text as well. The text itself is never changed."""
    head = f"{chunk.title} > {chunk.heading}" if chunk.heading else chunk.title
    if chunk.context:
        return f"{head}\n\n{chunk.context}\n\n{chunk.text}"
    return f"{head}\n\n{chunk.text}"
