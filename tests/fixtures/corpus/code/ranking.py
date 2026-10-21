"""Reciprocal rank fusion for the fixture corpus.

Combines a dense ranking and a sparse ranking into one list, so a chunk that both searches
agree on ends up above a chunk that only one of them found.
"""

from __future__ import annotations

from dataclasses import dataclass

RRF_K = 60  # the constant that keeps early ranks from dominating the fused score


@dataclass
class Hit:
    chunk_id: str
    rank: int


def rrf_fuse(dense: list[Hit], sparse: list[Hit], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse two rankings with reciprocal rank fusion: each list contributes 1 / (k + rank)
    per chunk, and chunks are sorted by the sum. A chunk found by both lists scores higher
    than one found by only one of them."""
    scores: dict[str, float] = {}
    for hits in (dense, sparse):
        for h in hits:
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + 1.0 / (k + h.rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class Reranker:
    """Hook for a cross-encoder reranker. The default keeps the fused order; a lab replaces
    `score` with a real model and measures the change in recall."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name

    def score(self, query: str, text: str) -> float:
        """Relevance of `text` to `query`. The default returns zero for every pair, which
        leaves the fused order unchanged."""
        return 0.0

    def rerank(self, query: str, fused: list[tuple[str, float]], texts: dict[str, str]):
        """Re-sort the fused list by the reranker's score, falling back to the fused score
        when two chunks tie."""
        return sorted(fused, key=lambda kv: (-self.score(query, texts.get(kv[0], "")), -kv[1]))
