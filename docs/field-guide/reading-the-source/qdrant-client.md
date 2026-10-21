# Reading the source: the Qdrant client

Read against `qdrant-client==1.19.1`. Paths are relative to site-packages
(`uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`).

The client is two products in one package. Against a server it is a thin typed wrapper over
REST (or gRPC) and the interesting code lives in the Qdrant server, which is Rust and not
installed here. In *local mode* (`QdrantClient(path=...)` or `":memory:"`), which is this
repo's default, the client **is** the database: a pure-Python, NumPy brute-force
implementation of the same API. Reading local mode is the cheapest way to see exactly what
a vector query, a filter, sparse IDF scoring and rank fusion compute, without an ANN index in
the way.

## The model to hold while reading

`QdrantClient` picks a backend in its constructor (`QdrantLocal` for a path or `:memory:`,
`QdrantRemote` for a URL or host) and forwards every method to it. The public request and
response types are the pydantic models in `qdrant_client/http/models/models.py`, shared by
both backends; `qdrant_client.models` re-exports them. A local collection keeps all vectors
in NumPy arrays in memory and every point in a SQLite file for persistence; a search scores
every point against the query and sorts. The universal query API is `query_points`: a query
(a vector, a sparse vector, a fusion, a formula), optional `prefetch` sub-queries whose
results it re-ranks, a filter, and a limit.

## Reading order

1. `qdrant_client/qdrant_client.py`, `QdrantClient.__init__` and `query_points`.
   The dispatch: `location == ":memory:"` or `path=...` gives `QdrantLocal`, anything else
   `QdrantRemote`. Then follow `query_points` to see that the facade adds argument checks and
   embedding conveniences, then calls `self._client.query_points`. The same pattern repeats
   for every method, so one is enough. `qdrant_client/client_base.py` is the abstract
   interface both backends implement.
2. `qdrant_client/http/models/models.py`: `VectorParams`, `SparseVectorParams`, `Modifier`,
   `PointStruct`, `SparseVector`, `Filter`, `FieldCondition`, `MatchValue`, `Prefetch`,
   `FusionQuery`, `Fusion`, `RrfQuery`, `ScoredPoint`.
   Generated from the server's OpenAPI spec. Skim for these classes only; they are the
   vocabulary of everything below. Note `Modifier.IDF` on sparse vectors: the server (and
   local mode) computes IDF itself, so a client sends raw term frequencies.
3. `qdrant_client/local/qdrant_local.py`, `QdrantLocal.__init__`, `_load`, `_save`,
   `close`.
   On open, `_load` reads `meta.json`, builds a `LocalCollection` per collection, warns above
   `LARGE_DATA_THRESHOLD` (20,000 points), and takes an exclusive, non-blocking `portalocker`
   lock on `.lock` in the storage folder. A second process opening the same path gets
   `RuntimeError("... already accessed by another instance ...")`. That lock is the reason
   this repo serialises everything that opens the index.
4. `qdrant_client/local/local_collection.py`, `LocalCollection.__init__`, `load_vectors`,
   `upsert` / `_upsert_point`, `search`, `query_points`, `_prefetch`.
   The database. `load_vectors` streams every stored point into NumPy arrays at open time
   (startup cost grows with the collection). `search` computes the distance from the query
   to every vector (`calculate_distance`, or `calculate_distance_sparse` for sparse), applies
   the filter as a mask, and `np.argsort`s: exact nearest neighbours, no HNSW. In
   `query_points` and `_prefetch`, prefetches are evaluated first and their results are fused
   (`Fusion.RRF` through `reciprocal_rank_fusion`, `Fusion.DBSF` through
   `distribution_based_score_fusion`) or re-scored by the outer query.
   For sparse vectors with the IDF modifier, read `_compute_idf` (a BM25-style
   `log((n - df + 0.5) / (df + 0.5) + 1)`), `_update_idf_append` and `_rescore_idf`: the
   document frequencies are counted over the collection on every upsert and delete.
5. `qdrant_client/local/persistence.py`, `CollectionPersistence`.
   Each point is pickled into a row of `storage.sqlite`; `persist`, `delete` and `load` are
   the whole storage engine. There is no write-ahead log of its own and no compaction beyond
   SQLite's.
6. `qdrant_client/local/distances.py` and `qdrant_client/local/sparse_distances.py`.
   `calculate_distance` per metric, and `sparse_dot_product`, the only sparse similarity.
   For `Distance.COSINE`, stored vectors are normalised once at insert time (look for
   `np.linalg.norm` in `local_collection.py`), so the stored vector is not the one you sent.
7. `qdrant_client/hybrid/fusion.py`, `reciprocal_rank_fusion` and
   `distribution_based_score_fusion`.
   Thirty lines each. Check the default `DEFAULT_RANKING_CONSTANT_K` and the exact form of
   `compute_score` (positions start at 0, and weights divide the position).
8. `qdrant_client/local/payload_filters.py`, `check_filter`, `check_must`, `check_should`,
   `check_must_not`, `check_condition`.
   Filter semantics executed per point in Python, which makes `must`/`should`/`must_not`
   combinations and nested keys easy to verify. In local mode, `create_payload_index` only
   warns ("Payload indexes have no effect in the local Qdrant"): every filtered search
   scans.
9. `qdrant_client/qdrant_remote.py`, `QdrantRemote.__init__`, `query_points`, `upsert`.
   The server path: REST through the generated `openapi_client` by default, gRPC with
   `prefer_grpc=True` (converted by `qdrant_client/conversions/conversion.py`). Note what
   `wait=True` on `upsert` means (the call returns after the write is applied, not just
   accepted), and the timeout handling. `qdrant_client/http/api/points_api.py` shows the raw
   endpoints.

## How to read it

Open the repo's embedded index in a Python shell, run one `query_points` with a dense vector
and one with a sparse vector, and step into `LocalCollection.search` to watch the full scan.
Then reproduce `src/slop_academy/store/retriever.py`'s fusion by hand with
`reciprocal_rank_fusion` from item 7 and compare the rankings.

## Where this repo meets it

- `src/slop_academy/store/qdrant.py`: `QdrantClient(path=...)` by default and
  `QdrantClient(url=...)` when a server is configured; one collection with a named dense
  vector (cosine) and a named sparse vector with `Modifier.IDF`; batched `upsert(...,
  wait=True)`; separate dense and sparse `query_points` calls; keyword payload indexes that
  only matter on a server.
- `src/slop_academy/store/retriever.py`: reciprocal rank fusion done in the application
  (`rrf_fuse`, `RRF_K`) rather than with a `FusionQuery`, and a `Filter` on the `source`
  payload field.
- `src/slop_academy/store/embeddings.py`: the dense encoder and the BM25-style sparse
  encoders (`FastEmbedBM25`, `HashingBM25`) whose term weights the IDF modifier multiplies.
- The [RAG and vector databases page](../rag-and-vector-databases.md) covers the design.

## Questions to answer after reading

1. Two `slop` processes open the embedded index at the same time. Which line raises, what
   does the second process see, and why does a Qdrant server not have this problem?
2. The repo fuses with `k = 60`; `reciprocal_rank_fusion` defaults to a much smaller
   constant. For a chunk ranked 1st by dense and 20th by sparse versus one ranked 5th by
   both, compute both fused orders under each constant. Which retrieval behavior does each
   constant favour?
3. Rewrite the repo's two `query_points` calls plus `rrf_fuse` as one `query_points` with two
   `Prefetch`es and a `FusionQuery`. What do you gain on a server, and what changes in the
   numbers in local mode?
4. With `Modifier.IDF`, a term appears in 9 of 10 indexed chunks. What weight does IDF give
   it, and what happens to the scores of existing points when you ingest a new source
   heavy in that term?
5. The local collection reaches 200,000 chunks. Estimate the memory held by `load_vectors`
   for 768-dimensional float32 vectors, and the per-query cost of `search`. At what point
   would you switch to a server, and what would you lose in exactness?
