"""Hybrid retrieval: dense + BM25-style sparse, fused with reciprocal rank fusion.

Every engine retrieves through `Retriever.search`, so engine comparisons measure
orchestration, not data access. Four optional hooks change what a search does without
touching any engine: a `SourceRouter` picks which sources to search, a `QueryTransform`
turns the question into one or more search queries (fused with RRF), a `Reranker`
reorders each query's candidates, and an `Expander` contributes one more ranked list (a
graph neighbourhood, a second index) that is fused with the hybrid results. None is set by
default. The store's vector config (`store/vectors.py`) can add legs inside the search
itself: each extra named vector is queried like the dense and sparse ones and its ranking
joins the fusion, and the config says which legs are fused at all.
"""

from __future__ import annotations

import fnmatch
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

from qdrant_client import models

from .. import tracing
from ..errors import StoreNotBuilt
from ..logs import get_logger, log_event
from ..schemas import Chunk, RetrievedChunk
from .embeddings import DenseEncoder, SparseEncoder
from .qdrant import VectorStore
from .vectors import DENSE, SPARSE

log = get_logger("retrieval")

RRF_K = 60


def rrf_fuse(rankings: dict[str, list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank(d)), rank from 1.

    Ties break by id. The sums are exact (`math.fsum`), so two documents at the same ranks tie
    whatever order the rankings come in; plain float addition could split them by one ulp."""
    terms: dict[str, list[float]] = {}
    for ranking in rankings.values():
        for rank, doc_id in enumerate(ranking, start=1):
            terms.setdefault(doc_id, []).append(1.0 / (k + rank))
    scores = {doc_id: math.fsum(t) for doc_id, t in terms.items()}
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Reranker(Protocol):
    """Extension point: reorder fused candidates (for example with a cross-encoder)."""

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class QueryTransform(Protocol):
    """Extension point: turn the question into the search queries actually run (a rewrite,
    a hypothetical answer for HyDE, several sub-queries). Returning one query replaces the
    question; returning several runs each and fuses their rankings with RRF."""

    def transform(self, query: str) -> list[str]: ...


class SourceRouter(Protocol):
    """Extension point: pick the corpus sources a question should be searched in. Return
    None (or an empty list) to search everything."""

    def route(self, query: str) -> list[str] | None: ...


class Expander(Protocol):
    """Extension point: one more ranked list of chunks for a query, fused with the hybrid
    results by RRF. It sees the hybrid hits, so it can start from them (the entities their
    chunks mention, their neighbours in a graph) as well as from the query. Return an empty
    list to leave the hits as they are. Chunks it adds without a dense score keep None, so
    they never lift the refusal floor on their own."""

    def expand(self, query: str, hits: list[RetrievedChunk], k: int) -> list[RetrievedChunk]: ...


Sources = str | list[str] | None


def source_filter(source: Sources) -> models.Filter | None:
    """A payload filter on the chunk's `source` field: one name, any of several, or none."""
    if not source:
        return None
    if isinstance(source, str):
        match: models.MatchValue | models.MatchAny = models.MatchValue(value=source)
    else:
        match = models.MatchAny(any=list(source))
    return models.Filter(must=[models.FieldCondition(key="source", match=match)])


def scope_filter(store: VectorStore, sources: list[str], include_paths: dict[str, list[str]]):
    """A payload filter for a retrieval scope: chunks from `sources`, and for a source with
    path globs only the chunks whose path matches one. Qdrant has no glob match, so the globs
    are expanded against the paths the store holds for that source."""
    whole = [s for s in sources if s not in include_paths]
    clauses: list[models.Condition] = []
    if whole:
        clauses.append(models.FieldCondition(key="source", match=models.MatchAny(any=whole)))
    for src, globs in include_paths.items():
        flt = models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=src))]
        )
        paths = sorted(
            {
                p["path"]
                for p in store.iter_payloads(["path"], flt)
                if any(fnmatch.fnmatchcase(p.get("path", ""), g) for g in globs)
            }
        )
        if paths:
            clauses.append(
                models.Filter(
                    must=[
                        models.FieldCondition(key="source", match=models.MatchValue(value=src)),
                        models.FieldCondition(key="path", match=models.MatchAny(any=paths)),
                    ]
                )
            )
    if not clauses:
        raise StoreNotBuilt(
            f"the retrieval scope ({', '.join(sources)}) matches no indexed chunk",
            hint="run `slop ingest` for those sources",
        )
    return models.Filter(should=clauses)


def _both(a: models.Filter | None, b: models.Filter | None) -> models.Filter | None:
    if a is None or b is None:
        return a or b
    return models.Filter(must=[a, b])


def fuse_results(rankings: list[list[RetrievedChunk]], k: int) -> list[RetrievedChunk]:
    """RRF over several ranked hit lists (one per query), top k, re-ranked from 1. A chunk
    keeps its best dense score across the lists, since the refusal floor reads it."""
    by_id: dict[str, RetrievedChunk] = {}
    for hits in rankings:
        for h in hits:
            seen = by_id.get(h.chunk.id)
            if seen is None or (h.dense_score or 0.0) > (seen.dense_score or 0.0):
                by_id[h.chunk.id] = h
    fused = rrf_fuse({str(i): [h.chunk.id for h in hits] for i, hits in enumerate(rankings)})
    out = []
    for rank, (cid, score) in enumerate(fused[:k], start=1):
        out.append(by_id[cid].model_copy(update={"score": score, "rank": rank}))
    return out


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        dense: DenseEncoder,
        sparse: SparseEncoder,
        top_k: int = 5,
        fetch_k: int = 20,
        reranker: Reranker | None = None,
        query_transform: QueryTransform | None = None,
        router: SourceRouter | None = None,
        expander: Expander | None = None,
    ) -> None:
        self.store = store
        self.dense = dense
        self.sparse = sparse
        self.top_k = top_k
        self.fetch_k = fetch_k
        self.reranker = reranker
        self.query_transform = query_transform
        self.router = router
        self.expander = expander
        self._checked = False
        self._dim_checked = False
        self._scope: models.Filter | None = None
        # The scope as given, (sources, include_paths), for tools that reach the corpus
        # without the index and must stay inside the same files.
        self.scope_spec: tuple[list[str], dict[str, list[str]]] | None = None

    @contextmanager
    def scoped(
        self, sources: list[str], include_paths: dict[str, list[str]] | None = None
    ) -> Iterator[None]:
        """Restrict every search inside the block to a retrieval scope (see `scope_filter`),
        on top of any `source` a caller or the router passes. The eval runner uses it for
        datasets whose card sets `retrieval:`."""
        previous, previous_spec = self._scope, self.scope_spec
        self._scope = scope_filter(self.store, sources, include_paths or {})
        self.scope_spec = (list(sources), dict(include_paths or {}))
        try:
            yield
        finally:
            self._scope, self.scope_spec = previous, previous_spec

    def search(
        self, query: str, k: int | None = None, source: Sources = None
    ) -> list[RetrievedChunk]:
        """Top-k chunks for `query`. `source` limits the search to one source or a list of
        them; without it, the router (when set) decides."""
        k = k or self.top_k
        if not source and self.router is not None:
            source = self.router.route(query) or None
        queries = [query]
        if self.query_transform is not None:
            queries = [q for q in self.query_transform.transform(query) if q.strip()] or [query]
        with tracing.span(
            "retrieval",
            query_chars=len(query),
            k=k,
            source=source if isinstance(source, str) or source is None else ",".join(source),
            queries=len(queries),
        ) as span:
            if len(queries) == 1:
                hits = self._search(queries[0], k, source)
            else:
                hits = fuse_results([self._search(q, k, source) for q in queries], k)
            extra = self.expander.expand(query, hits, k) if self.expander is not None else []
            if extra:
                hits = fuse_results([hits, extra], k)
            tracing.set_attributes(
                span,
                expanded=len(extra),
                hits=len(hits),
                chunk_ids=[h.chunk.id for h in hits],
                top_dense=max((h.dense_score or 0.0 for h in hits), default=0.0),
            )
            return hits

    def _search(self, query: str, k: int, source: Sources) -> list[RetrievedChunk]:
        if not self._checked:
            self.store.check_embedder(self.dense.name)
            self.store.check_vector_config()
            self._checked = True
        config = self.store.vectors
        started = time.perf_counter()
        flt = _both(source_filter(source), self._scope)
        # The dense leg always runs, fused or not: the refusal floor reads its best score.
        qvec = self.dense.embed_query(query)
        if not self._dim_checked:
            self.store.check_dim(len(qvec))
            self._dim_checked = True
        dense_hits = self.store.dense_search(qvec, self.fetch_k, flt)
        sparse_hits = (
            self.store.sparse_search(self.sparse.encode_query(query), self.fetch_k, flt)
            if config.fused(SPARSE)
            else []
        )
        leg_hits: dict[str, list[tuple[Chunk, float]]] = {}
        leg_ms: dict[str, int] = {}
        for leg in config.legs:
            leg_started = time.perf_counter()
            leg_hits[leg.name] = self.store.leg_search(
                leg.name, leg.encode_query(query), self.fetch_k, flt
            )
            leg_ms[leg.name] = round((time.perf_counter() - leg_started) * 1000)

        chunks: dict[str, Chunk] = {}
        dense_rank: dict[str, int] = {}
        dense_score: dict[str, float] = {}
        sparse_rank: dict[str, int] = {}
        leg_rank: dict[str, dict[str, int]] = {}
        for i, (c, s) in enumerate(dense_hits, start=1):
            chunks[c.id] = c
            dense_rank[c.id] = i
            dense_score[c.id] = s
        for i, (c, _) in enumerate(sparse_hits, start=1):
            chunks.setdefault(c.id, c)
            sparse_rank[c.id] = i
        for name, hits in leg_hits.items():
            ranks = leg_rank[name] = {}
            for i, (c, _) in enumerate(hits, start=1):
                chunks.setdefault(c.id, c)
                ranks[c.id] = i

        rankings = {DENSE: [c.id for c, _ in dense_hits], SPARSE: [c.id for c, _ in sparse_hits]}
        rankings.update({name: [c.id for c, _ in hits] for name, hits in leg_hits.items()})
        fused = rrf_fuse({name: ids for name, ids in rankings.items() if config.fused(name)})
        limit = self.fetch_k if self.reranker else k
        results = [
            RetrievedChunk(
                chunk=chunks[cid],
                score=score,
                rank=rank,
                dense_score=dense_score.get(cid),
                dense_rank=dense_rank.get(cid),
                sparse_rank=sparse_rank.get(cid),
                leg_ranks={n: ranks[cid] for n, ranks in leg_rank.items() if cid in ranks},
            )
            for rank, (cid, score) in enumerate(fused[:limit], start=1)
        ]
        if self.reranker:
            results = self.reranker.rerank(query, results)[:k]
            for i, r in enumerate(results, start=1):
                r.rank = i
        log_event(
            log,
            "retrieval",
            query=query,
            k=k,
            source=source,
            hits=len(results),
            top=[r.chunk.id for r in results],
            top_dense=max(dense_score.values(), default=0.0),
            ms=round((time.perf_counter() - started) * 1000),
            **({"leg_ms": leg_ms} if leg_ms else {}),
        )
        return results

    def max_dense_score(self, results: list[RetrievedChunk]) -> float:
        return max((r.dense_score or 0.0 for r in results), default=0.0)
