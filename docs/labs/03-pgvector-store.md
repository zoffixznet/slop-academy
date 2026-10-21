# Lab 03: swap the vector store to pgvector

## Goal

Replace Qdrant with Postgres/pgvector as the vector store, without changing how any engine
retrieves.

## Background

`src/slop_academy/store/retriever.py`'s `Retriever` and `store/ingest.py` use these
`VectorStore` methods: `dense_search`, `sparse_search`, `ensure`, `upsert`, `count`, `exists`,
`require`, `check_embedder`, `matches_embedder`, `matches_build`, `drop`, `meta`,
`all_chunks`/`iter_payloads`, `delete_chunks`. `src/slop_academy/store/qdrant.py`'s
`VectorStore` is a concrete class built around `qdrant_client.QdrantClient`, not a formal
`Protocol` (unlike `Reranker`, `DenseEncoder`/`SparseEncoder`, which are).

Three places still know about Qdrant, and the lab has to deal with them first:

- `Retriever.search()` imports `qdrant_client.models` and builds a `models.Filter` for the
  optional `source` filter, which it passes into `dense_search`/`sparse_search`. Change those
  two methods to take a backend-neutral `source: str | None` and build the filter inside the
  store, so a pgvector store never receives Qdrant filter objects.
- The sparse query vector format is backend-specific too; the pgvector store has to turn a
  `SparseVec` into whatever its sparse search uses.
- `runtime.py` types `Runtime.client` as `QdrantClient` and `close()` closes it, so
  `build_runtime()`/`open_client()` need to branch on the configured backend.

## Where to work

- `src/slop_academy/store/qdrant.py`: `VectorStore` is the class to reimplement against
  Postgres; read every method it exposes, since `Retriever` and `store/ingest.py` both call
  into it directly.
- `src/slop_academy/config.py`: `qdrant_url`/`qdrant_api_key` are the existing pattern for an
  optional external store; a `pg_dsn`-shaped setting alongside them is the natural fit.
- `src/slop_academy/runtime.py`: `build_runtime()` is where `VectorStore`/`open_client` get
  constructed; this is where a setting would choose between backends.

## Hints

- Qdrant's collection metadata (`embed_model`, `dim`) is what `check_embedder()` and
  `StoreMismatch` depend on; store the same two facts somewhere in Postgres (a small
  metadata table works) so switching embedding models is still refused loudly instead of
  silently mixing incompatible vectors.
- pgvector has no built-in IDF-weighted sparse vector type the way Qdrant does; Postgres
  full-text search (`tsvector`/`ts_rank`) is the natural sparse-side replacement, or you can
  store sparse indices/values as `jsonb` and do fusion in Python, same as `HashingBM25` does
  for tests.
- `VectorStore.upsert` stores each chunk's full payload (`c.model_dump()`); a `jsonb` column
  (or one column per `Chunk` field) both work, since `all_chunks()`/`iter_payloads()` need to
  reconstruct a `Chunk` from whatever's stored.
- The embedded-mode exclusive lock (`StoreLocked`) is a Qdrant-specific concern; a Postgres
  connection pool doesn't need it, but concurrent writers still need to not corrupt an
  in-progress ingest, so keep some equivalent safety net.

## Eval command

```sh
slop ingest   # against the new pgvector-backed store
slop eval run -e chain -n 15
```

Compare `hit@5`/`recall@5`/`mrr` against a Qdrant-backed run on the same dataset; they should
land in the same ballpark if the swap preserved retrieval behavior.

## Stretch goal

Make the backend a setting (`SLOP_STORE_BACKEND=qdrant|pgvector`) so both remain usable, and
add a unit test that runs the same store-level tests already in `tests/test_store.py` against
both backends.

---

Solution notes: [solutions/03-pgvector-store.md](solutions/03-pgvector-store.md). Open them only after attempting the lab.
