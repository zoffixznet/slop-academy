"""Vector configs: what a collection stores per chunk beside the dense and sparse pair.

Every collection holds a `dense` vector (cosine, from the configured embedder) and a `sparse`
BM25 vector; `Retriever` fuses the two rankings with RRF. A vector config can add named
vectors of any kind Qdrant stores (a second dense vector, a learned sparse vector, a
multivector compared with MaxSim), each encoded by a `VectorLeg`, written at ingest and
searched as one more ranked list at query time. The config also says which legs the fusion
takes, so a leg can be stored but left out of a search, or searched on its own.

The default config, "hybrid", adds nothing. A config is registered by name in
`VECTOR_CONFIGS` and selected with `SLOP_VECTOR_CONFIG`; the collection records the config
and the legs it was built with. A search whose config needs a leg the collection lacks is
refused the way a changed embedder is, while a collection holding more legs than a config
queries serves it; an ingest rebuilds unless the legs match exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from qdrant_client import models

from ..errors import ConfigError
from .embeddings import SparseVec

if TYPE_CHECKING:
    from ..config import Settings

DENSE = "dense"
SPARSE = "sparse"
BASE_LEGS = (DENSE, SPARSE)

# What one leg produces per text: a dense vector, a multivector (one vector per token or
# span, compared with MaxSim) or a sparse vector. A dense vector or multivector may be a
# NumPy array: a corpus of token vectors as Python floats is several gigabytes, as float32
# rows a few hundred megabytes. `leg_query` turns it into what the client takes, per point.
LegVector = list[float] | list[list[float]] | SparseVec | np.ndarray


class VectorLeg(Protocol):
    """One extra named vector in the collection and the encoder that fills it.

    `params()` is the Qdrant configuration of the named vector: a `VectorParams` (with a
    `multivector_config` for a multivector) or a `SparseVectorParams`. The store puts it
    under `name` in the collection's `vectors_config` or `sparse_vectors_config` by its type.
    `encode_documents` sees the same text the dense embedder sees (title, heading path and
    chunk), `encode_query` the question as asked."""

    name: str

    def params(self) -> models.VectorParams | models.SparseVectorParams: ...
    def encode_documents(self, texts: list[str]) -> list[LegVector]: ...
    def encode_query(self, text: str) -> LegVector: ...


@dataclass(frozen=True)
class VectorConfig:
    """The legs a collection stores beyond the base pair, and which legs a search fuses.

    `fuse` names the legs whose rankings go into RRF, out of `dense`, `sparse` and the extra
    legs; None fuses all of them. The dense leg is always queried, fused or not, because the
    refusal floor reads the best dense score and the first query checks the vector size."""

    name: str
    legs: tuple[VectorLeg, ...] = ()
    fuse: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        names = [leg.name for leg in self.legs]
        clash = [n for n in names if n in BASE_LEGS or names.count(n) > 1]
        if clash:
            raise ConfigError(
                f"vector config {self.name!r} names a leg twice or after a base vector: "
                f"{', '.join(sorted(set(clash)))}",
                hint="give each extra leg a name other than dense or sparse",
            )
        unknown = [n for n in self.fuse or () if n not in (*BASE_LEGS, *names)]
        if unknown:
            raise ConfigError(
                f"vector config {self.name!r} fuses legs it does not have: {', '.join(unknown)}",
                hint=f"fuse names some of: {', '.join((*BASE_LEGS, *names))}",
            )
        if self.fuse is not None and not self.fuse:
            raise ConfigError(
                f"vector config {self.name!r} fuses nothing", hint="name at least one leg in fuse"
            )

    @property
    def leg_names(self) -> tuple[str, ...]:
        return tuple(leg.name for leg in self.legs)

    def fused(self, leg: str) -> bool:
        return self.fuse is None or leg in self.fuse

    def searchable_on(self, built_legs: Iterable[str]) -> bool:
        """Whether a collection that stores `built_legs` serves this config's searches: every
        leg the config queries must be there. A collection may hold legs the config leaves
        out, so one index with every leg serves the configs that fuse subsets of them."""
        return set(self.leg_names) <= set(built_legs)

    def describe(self) -> dict[str, object]:
        """What the collection records about the config it was built with."""
        return {"vector_config": self.name, "legs": list(self.leg_names)}


HYBRID = "hybrid"

# Vector configs by name, keyed by SLOP_VECTOR_CONFIG. Each factory builds the config's legs
# from the settings (a model cache dir, a device, a leg's own options). Only "hybrid" ships:
# a config with a late-interaction or learned sparse leg is one more entry here.
VectorConfigFactory = Callable[["Settings"], VectorConfig]

VECTOR_CONFIGS: dict[str, VectorConfigFactory] = {HYBRID: lambda settings: VectorConfig(HYBRID)}


def vector_config(settings: Settings) -> VectorConfig:
    """The vector config SLOP_VECTOR_CONFIG selects."""
    factory = VECTOR_CONFIGS.get(settings.vector_config)
    if factory is None:
        raise ConfigError(
            f"unknown vector config {settings.vector_config!r}",
            hint=f"SLOP_VECTOR_CONFIG is one of: {', '.join(sorted(VECTOR_CONFIGS))}",
        )
    config = factory(settings)
    if config.name != settings.vector_config:
        raise ConfigError(
            f"vector config {settings.vector_config!r} built a config named {config.name!r}",
            hint="register the config under the name it carries",
        )
    return config


def leg_query(vector: LegVector) -> list[float] | list[list[float]] | models.SparseVector:
    """A leg's vector in the form `query_points` and `PointStruct` take."""
    if isinstance(vector, SparseVec):
        return models.SparseVector(indices=vector.indices, values=vector.values)
    if isinstance(vector, np.ndarray):
        return vector.tolist()
    return vector


def leg_empty(vector: LegVector) -> bool:
    """An empty leg query (a sparse vector with no entries, a multivector with no rows)
    matches nothing, and Qdrant refuses it, so it is never sent."""
    return len(vector.indices if isinstance(vector, SparseVec) else vector) == 0
