"""Idempotent ingest: only documents whose content hash changed are re-embedded."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..corpus.chunk import chunk_document
from ..corpus.load import Document
from ..errors import ConfigError
from ..logs import get_logger, log_event
from .embeddings import DenseEncoder, SparseEncoder
from .qdrant import VectorStore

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
    rebuilt: bool = False  # dropped and rebuilt: the embedder or chunking settings changed
    per_source: dict[str, int] = field(default_factory=dict)


def ingest_documents(
    docs: list[Document],
    store: VectorStore,
    dense: DenseEncoder,
    sparse: SparseEncoder,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
    sources: set[str] | None = None,
) -> IngestReport:
    """Bring the collection in line with `docs`.

    Documents are keyed by (source, path). Unchanged hashes are skipped, changed documents
    have their old chunks replaced, and documents that disappeared from a source listed in
    `sources` are removed. Sources that were not loaded at all are left alone.
    """
    report = IngestReport(documents=len(docs))
    sources = sources if sources is not None else {d.source for d in docs}

    # Chunk ids depend on the chunking settings, and unchanged documents are skipped, so a
    # change of embedder or chunking has to rebuild the whole collection to take effect.
    chunking = {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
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
                hint="run `slop corpus fetch`, then `slop ingest` without --source",
            )
        store.drop()
        report.rebuilt = True
    existing: dict[tuple[str, str], tuple[str, list[str]]] = {}
    if store.exists():
        for p in store.iter_payloads(["id", "source", "path", "doc_hash"]):
            key = (p["source"], p["path"])
            h, ids = existing.get(key, (p["doc_hash"], []))
            ids.append(p["id"])
            existing[key] = (h, ids)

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
        todo.append(d)

    for (source, _path), (_h, ids) in existing.items():
        if source in sources:
            report.removed += 1
            to_delete.extend(ids)

    chunks = [c for d in todo for c in chunk_document(d, chunk_size, chunk_overlap)]
    if chunks:
        dense_vecs = dense.embed_documents([_embed_text(c) for c in chunks])
        store.ensure(len(dense_vecs[0]), dense.name, chunking)
        sparse_vecs = sparse.encode_documents([_embed_text(c) for c in chunks])
        if to_delete:
            store.delete_chunks(to_delete)
        store.upsert(chunks, dense_vecs, sparse_vecs)
    elif to_delete and store.exists():
        store.delete_chunks(to_delete)
    report.chunks_written = len(chunks)
    report.chunks_deleted = len(to_delete)
    log_event(
        log,
        "ingest",
        documents=report.documents,
        added=report.added,
        updated=report.updated,
        unchanged=report.unchanged,
        removed=report.removed,
        chunks_written=report.chunks_written,
    )
    return report


def _embed_text(chunk) -> str:
    """What gets embedded: the heading path gives short chunks their context."""
    head = f"{chunk.title} > {chunk.heading}" if chunk.heading else chunk.title
    return f"{head}\n\n{chunk.text}"
