"""Cross-encoder rerankers behind the retriever's `Reranker` protocol.

fastembed runs each model as ONNX on the CPU, so the GPU budget stays with the chat and
embedding models. Any name in `TextCrossEncoder.list_supported_models()` works: the
MiniLM cross-encoder from part 1 of lab 02, or a current one such as `BAAI/bge-reranker-v2-m3`.
"""

from __future__ import annotations

import os

from ..errors import ConfigError
from ..schemas import RetrievedChunk
from .embeddings import default_model_cache


class CrossEncoderReranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=None):
        self.model_name = model_name
        self.cache = os.environ.get("FASTEMBED_CACHE_PATH") or str(
            cache_dir or default_model_cache()
        )
        self._model = None  # loaded on first use, so building a runtime stays cheap

    def _load(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            try:
                self._model = TextCrossEncoder(self.model_name, cache_dir=self.cache)
            except ValueError as exc:
                raise ConfigError(f"unknown reranker model {self.model_name!r}: {exc}") from exc
        return self._model

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._load().rerank(query, texts)]

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        scored = self.scores(query, [c.chunk.text for c in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scored[i])
        return [candidates[i].model_copy(update={"score": round(scored[i], 4)}) for i in order]
