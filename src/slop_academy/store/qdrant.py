"""Qdrant access: embedded on-disk by default, a server when SLOP_QDRANT_URL is set."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient, models

from ..config import Settings
from ..errors import StoreLocked, StoreMismatch, StoreNotBuilt
from ..schemas import Chunk
from .embeddings import SparseVec
from .vectors import DENSE, HYBRID, SPARSE, LegVector, VectorConfig, leg_empty, leg_query

_NS = uuid.UUID("5b0c0a1e-7c64-4c39-9a53-3f4a8f1f2d11")


def open_client(settings: Settings, create: bool = False) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)
    path = settings.qdrant_dir
    if not path.exists():
        if not create:
            raise StoreNotBuilt("the vector store has not been built", hint="run `./slop ingest`")
        path.mkdir(parents=True, exist_ok=True)
    try:
        return QdrantClient(path=str(path))
    except RuntimeError as exc:
        if "already accessed" in str(exc):
            raise StoreLocked(
                f"the vector store at {path} is in use by another slop process",
                hint="close it, or run a Qdrant server and set SLOP_QDRANT_URL",
            ) from exc
        raise


def rebuild_hint(built_with: str | None) -> str:
    """What to do when the configured embedder does not match the index. Rebuilding in place
    throws the old vectors away, so the first suggestion keeps both: one data dir per model."""
    options = [
        "to keep this index, build one per model in its own data dir "
        "(`SLOP_DATA_DIR=<dir> ./slop ingest`, with <dir>/corpus linked to this data dir's corpus)",
        "run `./slop ingest` to rebuild this index with the configured model",
    ]
    if built_with and built_with.startswith("ollama:"):
        options.append(f"set SLOP_EMBED_MODEL back to {built_with.removeprefix('ollama:')}")
    return "; ".join([*options[:-1], f"or {options[-1]}"])


# What a collection built before a chunking setting existed is taken to have been built with.
BUILD_DEFAULTS = {"transform": "none"}


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


@dataclass(frozen=True)
class IndexParams:
    """How a Qdrant server indexes and searches the dense vectors: the HNSW graph's `m` and
    `ef_construct` and the vector quantization, fixed when the collection is created, and the
    search-time `hnsw_ef` and `exact`. None and "none" leave Qdrant's defaults in place. The
    embedded store accepts all of it and searches exhaustively regardless."""

    hnsw_m: int | None = None
    hnsw_ef_construct: int | None = None
    quantization: Literal["none", "scalar", "binary"] = "none"
    hnsw_ef: int | None = None
    exact: bool = False

    @classmethod
    def from_settings(cls, settings: Settings) -> IndexParams:
        return cls(
            hnsw_m=settings.qdrant_hnsw_m,
            hnsw_ef_construct=settings.qdrant_hnsw_ef_construct,
            quantization=settings.qdrant_quantization,
            hnsw_ef=settings.qdrant_hnsw_ef,
            exact=settings.qdrant_exact,
        )

    def hnsw_config(self) -> models.HnswConfigDiff | None:
        if self.hnsw_m is None and self.hnsw_ef_construct is None:
            return None
        return models.HnswConfigDiff(m=self.hnsw_m, ef_construct=self.hnsw_ef_construct)

    def quantization_config(self) -> models.QuantizationConfig | None:
        if self.quantization == "scalar":
            return models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8)
            )
        if self.quantization == "binary":
            return models.BinaryQuantization(binary=models.BinaryQuantizationConfig())
        return None

    def search_params(self) -> models.SearchParams | None:
        if self.hnsw_ef is None and not self.exact:
            return None
        return models.SearchParams(hnsw_ef=self.hnsw_ef, exact=self.exact)


class VectorStore:
    """Collection management and raw dense/sparse queries. Knows nothing about embeddings.

    `vectors` is the vector config (`store/vectors.py`): the named vectors the collection
    holds beside `dense` and `sparse`, created in `ensure()`, written by `upsert()` and
    searched one at a time by `leg_search()`. The default adds none."""

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        index: IndexParams | None = None,
        vectors: VectorConfig | None = None,
    ) -> None:
        self.client = client
        self.collection = collection
        self.index = index or IndexParams()
        self.vectors = vectors or VectorConfig(HYBRID)

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def require(self) -> None:
        if not self.exists() or self.count() == 0:
            raise StoreNotBuilt(
                f"collection {self.collection} is empty or missing", hint="run `./slop ingest`"
            )

    def meta(self) -> dict:
        return dict(self.client.get_collection(self.collection).config.metadata or {})

    def matches_embedder(self, embedder: str) -> bool:
        return self.meta().get("embed_model") == embedder

    def matches_build(self, embedder: str, chunking: dict, dim: int | None = None) -> bool:
        """Same embedder (name and, when given, vector size), same chunking settings and the
        same extra legs as the collection was built with. A setting the collection predates
        counts as its default. An ingest writes every leg of its config and no other, so the
        legs must match exactly here, where a search only needs its own legs present
        (`check_vector_config`)."""
        meta = self.meta()
        if dim is not None and meta.get("dim") not in (None, dim):
            return False
        return (
            meta.get("embed_model") == embedder
            and all(meta.get(k, BUILD_DEFAULTS.get(k)) == v for k, v in chunking.items())
            and set(self.built_legs()) == set(self.vectors.leg_names)
        )

    def built_vectors(self) -> str:
        """The name of the vector config the collection was built with. A collection from
        before configs were recorded holds the base pair alone, which is the hybrid config."""
        return str(self.meta().get("vector_config") or HYBRID)

    def built_legs(self) -> list[str]:
        """The extra legs the collection stores, by name, as recorded when it was built."""
        return [str(name) for name in self.meta().get("legs") or []]

    def check_vector_config(self) -> None:
        """A search needs every leg its config queries in the collection, or it would ask for
        named vectors the points do not have: refuse, the way a changed embedder is refused.
        Legs the config leaves out may be there (one index built with every leg serves the
        configs that fuse subsets of them)."""
        built_legs = self.built_legs()
        if self.vectors.searchable_on(built_legs):
            return
        missing = [name for name in self.vectors.leg_names if name not in built_legs]
        raise StoreMismatch(
            f"the vector store was built with the {self.built_vectors()} vector config "
            f"({', '.join(built_legs) or 'no extra legs'}), but SLOP_VECTOR_CONFIG is "
            f"{self.vectors.name}, which needs the {', '.join(missing)} leg(s)",
            hint="build one index per vector config in its own data dir "
            "(`SLOP_DATA_DIR=<dir> ./slop ingest`), or run `./slop ingest` to rebuild this one",
        )

    def check_dim(self, dim: int) -> None:
        """A tag re-pointed at another model can keep its name and change its vector size."""
        meta = self.meta()
        built = meta.get("dim")
        if built is not None and built != dim:
            raise StoreMismatch(
                f"the vector store holds {built}-dimensional vectors from "
                f"{meta.get('embed_model') or 'an unknown embedder'}, but the configured "
                f"embedder returns {dim} dimensions; vectors of different sizes cannot be "
                "compared",
                hint=rebuild_hint(meta.get("embed_model")),
            )

    def check_embedder(self, embedder: str) -> None:
        """Vectors from different embedding models are not comparable: refuse to mix them."""
        meta = self.meta()
        built_with = meta.get("embed_model")
        if built_with != embedder:
            size = f" ({meta['dim']}-dimensional vectors)" if meta.get("dim") else ""
            raise StoreMismatch(
                f"the vector store was built with {built_with or 'an unknown embedder'}{size}, "
                f"but the configured embedder is {embedder}",
                hint=rebuild_hint(built_with),
            )

    def drop(self) -> None:
        if self.exists():
            self.client.delete_collection(self.collection)

    def ensure(self, dim: int, embedder: str, chunking: dict | None = None) -> None:
        if self.exists():
            return
        dense_config: dict[str, models.VectorParams] = {
            DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)
        }
        sparse_config = {SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)}
        for leg in self.vectors.legs:
            params = leg.params()
            if isinstance(params, models.SparseVectorParams):
                sparse_config[leg.name] = params
            else:
                dense_config[leg.name] = params
        self.client.create_collection(
            self.collection,
            vectors_config=dense_config,
            sparse_vectors_config=sparse_config,
            hnsw_config=self.index.hnsw_config(),
            quantization_config=self.index.quantization_config(),
            metadata={
                "embed_model": embedder,
                "dim": dim,
                **(chunking or {}),
                **self.vectors.describe(),
            },
        )
        if not self.embedded:
            self._index_payload()

    @property
    def embedded(self) -> bool:
        """The embedded (local, on-disk or in-memory) store rather than a Qdrant server."""
        return type(self.client._client).__name__ == "QdrantLocal"

    def _index_payload(self) -> None:
        # Payload indexes only matter on a Qdrant server; embedded mode scans anyway.
        for field in ("source", "path", "doc_hash", "allowed_groups"):
            self.client.create_payload_index(
                self.collection, field, field_schema=models.PayloadSchemaType.KEYWORD
            )

    def count(self) -> int:
        return self.client.count(self.collection).count

    def upsert(
        self,
        chunks: list[Chunk],
        dense: list[list[float]],
        sparse: list[SparseVec],
        extra: dict[str, list[LegVector]] | None = None,
    ) -> None:
        """Write the chunks with their dense and sparse vectors, plus one vector per extra leg
        of the vector config under the leg's name (`extra`, keyed by leg name). Points are
        built one batch at a time: a multivector leg's rows become Python floats in a
        `PointStruct`, and the whole corpus of them at once is gigabytes."""
        extra = extra or {}
        missing = [name for name in self.vectors.leg_names if name not in extra]
        if missing:
            raise ValueError(f"no vectors for the {', '.join(missing)} leg(s) of the config")
        legs = [(name, extra[name]) for name in self.vectors.leg_names]
        for name, vectors in legs:
            if len(vectors) != len(chunks):
                raise ValueError(f"{len(vectors)} {name} vectors for {len(chunks)} chunks")
        if len(dense) != len(chunks) or len(sparse) != len(chunks):
            raise ValueError(
                f"{len(dense)} dense and {len(sparse)} sparse vectors for {len(chunks)} chunks"
            )
        for start in range(0, len(chunks), 128):
            points = []
            for i in range(start, min(start + 128, len(chunks))):
                c, d, s = chunks[i], dense[i], sparse[i]
                vector: dict[str, object] = {
                    DENSE: d,
                    SPARSE: models.SparseVector(indices=s.indices, values=s.values),
                }
                for name, vectors in legs:
                    vector[name] = leg_query(vectors[i])
                points.append(
                    models.PointStruct(id=point_id(c.id), vector=vector, payload=c.model_dump())
                )
            self.client.upsert(self.collection, points=points, wait=True)

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        if chunk_ids:
            self.client.delete(
                self.collection,
                points_selector=models.PointIdsList(points=[point_id(c) for c in chunk_ids]),
                wait=True,
            )

    def iter_payloads(self, fields: list[str], flt: models.Filter | None = None) -> Iterator[dict]:
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=512,
                offset=offset,
                with_payload=fields,
                with_vectors=False,
                scroll_filter=flt,
            )
            for p in points:
                yield p.payload or {}
            if offset is None:
                break

    def document_hashes(self) -> dict[tuple[str, str], tuple[str, list[str]]]:
        """Every indexed document as `(source, path) -> (doc_hash, chunk ids)`: what ingest
        compares each loaded document's hash with. Empty when the collection does not exist."""
        out: dict[tuple[str, str], tuple[str, list[str]]] = {}
        if not self.exists():
            return out
        for p in self.iter_payloads(["id", "source", "path", "doc_hash"]):
            key = (p["source"], p["path"])
            h, ids = out.get(key, (p["doc_hash"], []))
            ids.append(p["id"])
            out[key] = (h, ids)
        return out

    def get_chunks(self, chunk_ids: list[str]) -> list[Chunk]:
        """The stored chunks with these ids, in the order given; ids not in the store are
        skipped (the corpus was re-ingested since they were recorded)."""
        if not chunk_ids:
            return []
        points = self.client.retrieve(
            self.collection, ids=[point_id(c) for c in chunk_ids], with_payload=True
        )
        by_id = {chunk.id: chunk for chunk in (Chunk.model_validate(p.payload) for p in points)}
        return [by_id[c] for c in chunk_ids if c in by_id]

    def all_chunks(self, flt: models.Filter | None = None) -> list[Chunk]:
        """Every stored chunk, or those matching a payload filter."""
        return [Chunk.model_validate(p) for p in self.iter_payloads(list(Chunk.model_fields), flt)]

    def dense_search(
        self, vector: list[float], limit: int, flt: models.Filter | None = None
    ) -> list[tuple[Chunk, float]]:
        res = self.client.query_points(
            self.collection,
            query=vector,
            using=DENSE,
            limit=limit,
            with_payload=True,
            query_filter=flt,
            # The embedded store searches exhaustively and warns on every query given these.
            search_params=None if self.embedded else self.index.search_params(),
        )
        return [(Chunk.model_validate(p.payload), p.score) for p in res.points]

    def sparse_search(
        self, vec: SparseVec, limit: int, flt: models.Filter | None = None
    ) -> list[tuple[Chunk, float]]:
        if not vec.indices:
            return []
        res = self.client.query_points(
            self.collection,
            query=models.SparseVector(indices=vec.indices, values=vec.values),
            using=SPARSE,
            limit=limit,
            with_payload=True,
            query_filter=flt,
        )
        return [(Chunk.model_validate(p.payload), p.score) for p in res.points]

    def leg_search(
        self, name: str, vector: LegVector, limit: int, flt: models.Filter | None = None
    ) -> list[tuple[Chunk, float]]:
        """The nearest chunks by one extra leg's vector: a dense vector by its distance, a
        multivector by MaxSim, a sparse vector by its dot product. An empty sparse query
        matches nothing."""
        if leg_empty(vector):
            return []
        res = self.client.query_points(
            self.collection,
            query=leg_query(vector),
            using=name,
            limit=limit,
            with_payload=True,
            query_filter=flt,
            search_params=None if self.embedded else self.index.search_params(),
        )
        return [(Chunk.model_validate(p.payload), p.score) for p in res.points]
