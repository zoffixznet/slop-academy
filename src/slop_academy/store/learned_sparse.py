"""Learned sparse retrieval: a model chooses the term weights (SPLADE through fastembed).

A `SpladeLeg` is a `VectorLeg` (`store/vectors.py`) over fastembed's `SparseTextEmbedding`
with a SPLADE model. Where BM25 counts the tokens a text contains, SPLADE reads the text with
a BERT-sized encoder and emits a weight for every word piece in its vocabulary that should
count for retrieval, including pieces the text never contains (expansion). Only the nonzero
weights are stored, as a sparse vector like BM25's but without Qdrant's IDF modifier: the
weights already carry how much a piece matters, and IDF on top would count rarity twice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qdrant_client import models

from ..errors import ConfigError
from .embeddings import SparseVec, fastembed_cache

SPLADE_PP = "prithivida/Splade_PP_en_v1"


class SpladeLeg:
    """The `splade` leg: a learned sparse vector per chunk, dot product, no IDF.

    The model loads on first use, so a search under a config that leaves the leg out never
    loads it."""

    name = "splade"

    def __init__(
        self,
        model: str = SPLADE_PP,
        cache_dir: Path | None = None,
        batch_size: int = 16,
        threads: int | None = None,
    ) -> None:
        self.model = model
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.threads = threads
        self._model: Any = None

    def params(self) -> models.SparseVectorParams:
        return models.SparseVectorParams(modifier=models.Modifier.NONE)

    def load(self) -> Any:
        """The fastembed model, loaded on the first call (it downloads once)."""
        if self._model is None:
            from fastembed import SparseTextEmbedding

            try:
                self._model = SparseTextEmbedding(
                    self.model, cache_dir=fastembed_cache(self.cache_dir), threads=self.threads
                )
            except ValueError as exc:
                raise ConfigError(
                    f"could not load the {self.model} sparse model "
                    "(it downloads once from Hugging Face)",
                    hint="connect to the network once, or set FASTEMBED_CACHE_PATH to a copy",
                ) from exc
        return self._model

    def encode_documents(self, texts: list[str]) -> list[SparseVec]:
        model = self.load()
        return [
            SparseVec(e.indices.tolist(), e.values.tolist())
            for e in model.embed(texts, batch_size=self.batch_size)
        ]

    def encode_query(self, text: str) -> SparseVec:
        e = next(iter(self.load().query_embed(text)))
        return SparseVec(e.indices.tolist(), e.values.tolist())
