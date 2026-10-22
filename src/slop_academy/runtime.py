"""Wires settings into the shared pieces (store, encoders, retriever, guardrails).

Tests build a Runtime directly with in-memory Qdrant and fake encoders.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from qdrant_client import QdrantClient

from .config import Settings
from .corpus.load import load_source
from .corpus.manifest import load_manifest
from .guardrails.policy import Guardrails
from .ollama_api import OllamaClient
from .store.embeddings import DenseEncoder, FastEmbedBM25, OllamaEncoder, SparseEncoder
from .store.graph import build_expander
from .store.ingest import IngestReport, ingest_documents
from .store.qdrant import VectorStore, open_client
from .store.retriever import Retriever

if TYPE_CHECKING:
    from .engines.base import AnswerCache


@dataclass
class Runtime:
    settings: Settings
    client: QdrantClient
    store: VectorStore
    dense: DenseEncoder
    sparse: SparseEncoder
    retriever: Retriever
    guardrails: Guardrails = field(default_factory=Guardrails)
    # A cache in front of every engine's answer() (engines/base.py `AnswerCache`); none by
    # default.
    answer_cache: AnswerCache | None = None

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> Runtime:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def build_runtime(
    settings: Settings,
    *,
    create_store: bool = False,
    client: QdrantClient | None = None,
    dense: DenseEncoder | None = None,
    sparse: SparseEncoder | None = None,
) -> Runtime:
    ollama = OllamaClient(settings.ollama_base_url, timeout=settings.embed_timeout_s)
    client = client or open_client(settings, create=create_store)
    store = VectorStore(client, settings.collection_name())
    dense = dense or OllamaEncoder(
        ollama, settings.ollama_tag(settings.embed_model), keep_alive=settings.ollama_keep_alive
    )
    sparse = sparse or FastEmbedBM25()
    expander = build_expander(
        settings.expander,
        settings.graph_path,
        store,
        dense,
        slots=settings.graph_slots,
        gap_only=settings.graph_gap_only,
    )
    retriever = Retriever(
        store, dense, sparse, top_k=settings.top_k, fetch_k=settings.fetch_k, expander=expander
    )
    guardrails = Guardrails.from_settings(settings)
    return Runtime(settings, client, store, dense, sparse, retriever, guardrails)


def run_ingest(rt: Runtime, only: list[str] | None = None) -> tuple[IngestReport, list[str]]:
    """Load every source in the manifest and sync the collection. Returns (report, missing)."""
    started = time.perf_counter()
    manifest = load_manifest()
    docs = []
    loaded: set[str] = set()
    missing: list[str] = []
    for source in manifest.sources:
        if only and source.name not in only:
            continue
        found = load_source(manifest, source, rt.settings.corpus_dir)
        if found:
            loaded.add(source.name)
            docs.extend(found)
        else:
            missing.append(source.name)
    load_s = round(time.perf_counter() - started, 3)
    report = ingest_documents(
        docs,
        rt.store,
        rt.dense,
        rt.sparse,
        chunk_size=rt.settings.chunk_size,
        chunk_overlap=rt.settings.chunk_overlap,
        sources=loaded,
    )
    report.timings = {"load": load_s, **report.timings}
    return report, missing
