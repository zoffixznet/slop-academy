"""Late interaction: one vector per token, scored with MaxSim (ColBERT through fastembed).

A `ColbertLeg` is a `VectorLeg` (`store/vectors.py`) over fastembed's
`LateInteractionTextEmbedding`. A chunk becomes one unit vector per word piece (fastembed
drops punctuation and keeps up to 512 pieces), a query 32 of them (shorter ones are padded
with `[MASK]`, the ColBERT query augmentation; longer ones are kept), and Qdrant scores a pair
with MaxSim: the best match among the chunk's vectors for each query vector, summed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import models

from ..errors import ConfigError
from .embeddings import fastembed_cache

COLBERT_SMALL = "answerdotai/answerai-colbert-small-v1"


class ColbertLeg:
    """The `colbert` leg: a multivector per chunk, compared with MaxSim.

    Vectors are handed over as float32 arrays rather than lists: the corpus comes to over a
    hundred million floats, which as Python objects would be several gigabytes. The model
    loads on first use, so a search under a config that leaves the leg out never loads it,
    and `params()` reads the vector size from fastembed's model list without loading."""

    name = "colbert"

    def __init__(
        self,
        model: str = COLBERT_SMALL,
        cache_dir: Path | None = None,
        batch_size: int = 16,
        threads: int | None = None,
    ) -> None:
        self.model = model
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.threads = threads
        self._model: Any = None

    @property
    def dim(self) -> int:
        from fastembed import LateInteractionTextEmbedding

        for desc in LateInteractionTextEmbedding.list_supported_models():
            if desc["model"] == self.model:
                return int(desc["dim"])
        known = ", ".join(d["model"] for d in LateInteractionTextEmbedding.list_supported_models())
        raise ConfigError(
            f"{self.model} is not a late-interaction model fastembed ships",
            hint=f"one of: {known}",
        )

    def params(self) -> models.VectorParams:
        return models.VectorParams(
            size=self.dim,
            distance=models.Distance.COSINE,
            multivector_config=models.MultiVectorConfig(
                comparator=models.MultiVectorComparator.MAX_SIM
            ),
        )

    def load(self) -> Any:
        """The fastembed model, loaded on the first call (it downloads once)."""
        if self._model is None:
            from fastembed import LateInteractionTextEmbedding

            try:
                self._model = LateInteractionTextEmbedding(
                    self.model, cache_dir=fastembed_cache(self.cache_dir), threads=self.threads
                )
            except ValueError as exc:
                raise ConfigError(
                    f"could not load the {self.model} late-interaction model "
                    "(it downloads once from Hugging Face)",
                    hint="connect to the network once, or set FASTEMBED_CACHE_PATH to a copy",
                ) from exc
        return self._model

    def encode_documents(self, texts: list[str]) -> list[np.ndarray]:
        model = self.load()
        return [
            np.asarray(v, dtype=np.float32) for v in model.embed(texts, batch_size=self.batch_size)
        ]

    def encode_query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self.load().query_embed(text))), dtype=np.float32)
