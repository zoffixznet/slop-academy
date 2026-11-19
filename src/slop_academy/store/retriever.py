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

Every search answers to who is asking (`access.py`). With a principal set, the access
condition (`access_filter()`) goes into every leg's query, so a chunk the principal may not
read is never ranked; whatever a hook adds (an expander's chunks) is checked against the same
rule before it is fused. With no principal, a search on an index that holds any chunk with an
access list is refused (`PrincipalRequired`); an index with none has nothing to protect and
searches as before. `access="post"` searches without the condition and drops what the
principal may not read afterwards, for measuring what that costs, and `access="off"` ignores
the principal altogether (the starting point of lab 70, kept for its before-and-after runs).
"""

from __future__ import annotations

import fnmatch
import hashlib
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, Protocol

from qdrant_client import models

from .. import tracing
from ..access import Principal, PrincipalRequired, current_principal
from ..errors import StoreNotBuilt
from ..logs import get_logger, log_event
from ..schemas import Chunk, RetrievedChunk
from .embeddings import DenseEncoder, SparseEncoder
from .qdrant import VectorStore
from .vectors import DENSE, SPARSE

log = get_logger("retrieval")

RRF_K = 60
ACCESS_FIELD = "allowed_groups"

# Where the access rule is applied: inside every leg's query, after the fused ranking, or not
# at all.
AccessMode = Literal["pre", "post", "off"]

# The search in progress: who it runs as and the question its caller passed. Set by
# `Retriever.search()` and read by `_search()`, which runs once per generated query and keeps
# the signature that hooks and tests wrap.
_SEARCH: ContextVar[tuple[Principal | None, str] | None] = ContextVar("slop_search", default=None)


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


def public_condition() -> models.IsEmptyCondition:
    """Chunks with no access list: an empty `allowed_groups`, or none at all (an index built
    before the field existed is public)."""
    return models.IsEmptyCondition(is_empty=models.PayloadField(key=ACCESS_FIELD))


def access_filter(principal: Principal) -> models.Filter:
    """A payload filter for the chunks `principal` may read: public ones, and those whose
    `allowed_groups` lists one of the principal's groups. The same rule as
    `Principal.can_read()`, in the form the store evaluates inside the search."""
    if not principal.groups:
        return models.Filter(must=[public_condition()])
    return models.Filter(
        should=[
            public_condition(),
            models.FieldCondition(
                key=ACCESS_FIELD, match=models.MatchAny(any=sorted(principal.groups))
            ),
        ]
    )


def has_access_lists(store: VectorStore) -> bool:
    """Whether any chunk in the collection carries an access list."""
    if not store.exists():
        return False
    flt = models.Filter(must_not=[public_condition()])
    return store.client.count(store.collection, count_filter=flt, exact=True).count > 0


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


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
        access: AccessMode = "pre",
        log_private_text: bool = False,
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
        self.access = access
        # Write generated queries (a transform's output) into the log as text even when the
        # search runs as a principal; off, they are logged as a length and a hash.
        self.log_private_text = log_private_text
        self._access_lists: bool | None = None
        self._checked = False
        self._dim_checked = False
        self._scope: models.Filter | None = None

    @contextmanager
    def scoped(
        self, sources: list[str], include_paths: dict[str, list[str]] | None = None
    ) -> Iterator[None]:
        """Restrict every search inside the block to a retrieval scope (see `scope_filter`),
        on top of any `source` a caller or the router passes. The eval runner uses it for
        datasets whose card sets `retrieval:`."""
        previous = self._scope
        self._scope = scope_filter(self.store, sources, include_paths or {})
        try:
            yield
        finally:
            self._scope = previous

    def principal(self) -> Principal | None:
        """Who this search runs as. Raises `PrincipalRequired` when no principal is set and the
        index holds chunks with an access list (checked once per retriever)."""
        principal = current_principal()
        if principal is None and self.access != "off":
            if self._access_lists is None:
                self._access_lists = has_access_lists(self.store)
            if self._access_lists:
                raise PrincipalRequired(
                    "this index holds documents with an access list, and the search has no "
                    "principal",
                    hint="set SLOP_PRINCIPAL (and SLOP_PRINCIPALS_FILE), or run the request "
                    "inside `acting_as(principal)`",
                )
        return principal if self.access != "off" else None

    def search(
        self, query: str, k: int | None = None, source: Sources = None
    ) -> list[RetrievedChunk]:
        """Top-k chunks for `query`, among those the current principal may read. `source`
        limits the search to one source or a list of them; without it, the router (when set)
        decides."""
        principal = self.principal()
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
            token = _SEARCH.set((principal, query))
            try:
                if len(queries) == 1:
                    hits = self._search(queries[0], k, source)
                else:
                    hits = fuse_results([self._search(q, k, source) for q in queries], k)
            finally:
                _SEARCH.reset(token)
            extra = self.expander.expand(query, hits, k) if self.expander is not None else []
            extra = self._readable(principal, extra, "expander")
            if extra:
                hits = fuse_results([hits, extra], k)
            tracing.set_attributes(
                span,
                expanded=len(extra),
                hits=len(hits),
                chunk_ids=[h.chunk.id for h in hits],
                top_dense=max((h.dense_score or 0.0 for h in hits), default=0.0),
                principal=principal.user if principal else None,
            )
            return hits

    def _readable(
        self, principal: Principal | None, hits: list[RetrievedChunk], where: str
    ) -> list[RetrievedChunk]:
        """The hits `principal` may read. A dropped hit from a hook means the hook read the
        store without the access condition: logged, since it is a bug to fix there."""
        if principal is None:
            return hits
        kept = [h for h in hits if principal.can_read(h.chunk.allowed_groups)]
        if len(kept) < len(hits):
            log_event(log, "access.dropped", where=where, dropped=len(hits) - len(kept))
        return kept

    def _search(self, query: str, k: int, source: Sources) -> list[RetrievedChunk]:
        current = _SEARCH.get()
        if current is None:  # called directly, not through search()
            current = (current_principal() if self.access != "off" else None, query)
        principal, asked = current
        if not self._checked:
            self.store.check_embedder(self.dense.name)
            self.store.check_vector_config()
            self._checked = True
        config = self.store.vectors
        started = time.perf_counter()
        flt = _both(source_filter(source), self._scope)
        if principal is not None and self.access == "pre":
            flt = _both(flt, access_filter(principal))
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
        if principal is not None and self.access == "post":
            # Post-filter: rank everything, then drop what the principal may not read. The
            # dense scores of dropped chunks must not reach the refusal floor or the log.
            readable = {c for c in chunks if principal.can_read(chunks[c].allowed_groups)}
            fused = [(cid, score) for cid, score in fused if cid in readable]
            dense_score = {cid: s for cid, s in dense_score.items() if cid in readable}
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
        # A generated query (a rewrite, an expansion) can carry text from the chunks it was
        # grounded on, which may be private, and the log is read by people who may not read
        # them. The question the caller passed is logged as is.
        private = query != asked and principal is not None
        shown = (
            {"query": query}
            if self.log_private_text or not private
            else {"query_chars": len(query), "query_sha": _sha(query)}
        )
        log_event(
            log,
            "retrieval",
            **shown,
            principal=principal.user if principal else None,
            access=self.access if principal else None,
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
