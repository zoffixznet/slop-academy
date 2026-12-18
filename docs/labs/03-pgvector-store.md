# Lab 03: swap the vector store to pgvector

## Goal

Replace Qdrant with Postgres/pgvector as the vector store, without changing how any engine
retrieves.

## Background

`VectorStore` in `src/slop_academy/store/qdrant.py` has these public methods: `exists`,
`require`, `meta`, `matches_embedder`, `matches_build`, `check_dim`, `check_embedder`, `drop`,
`ensure`, `count`, `upsert`, `delete_chunks`, `iter_payloads`, `document_hashes`,
`get_chunks`, `all_chunks`, `dense_search` and `sparse_search`. `Retriever`
(`src/slop_academy/store/retriever.py`), the ingest loop (`src/slop_academy/store/ingest.py`),
`./slop explain` (`src/slop_academy/explain.py`), the screener's question bank
(`src/slop_academy/screener/bank.py`) and `./slop eval synth` call them, and `get_chunks`
re-reads the chunks a stored eval run saw. It is a concrete class built around
`qdrant_client.QdrantClient`, not a formal `Protocol` (unlike `Reranker`, `DenseEncoder` and
`SparseEncoder`, which are). Several of those methods are backend-neutral once `meta()`,
`exists()`, `count()` and `iter_payloads()` exist (`require`, `matches_embedder`,
`matches_build`, `check_dim`, `check_embedder`, `document_hashes`, `all_chunks`); the rest
are storage and search.

Four places know about Qdrant, and the lab has to deal with them first:

- `source_filter()` in `src/slop_academy/store/retriever.py` turns a `Sources` value (one
  source name, a list of them, or `None`) into a `qdrant_client.models.Filter`, and
  `Retriever._search()` passes that filter to `dense_search` and `sparse_search`. Give the two
  methods a backend-neutral `source` argument and build the filter inside the store, so a
  pgvector store never receives Qdrant filter objects.
- `iter_payloads(fields, flt)` and `all_chunks(flt)` take the same filter type. `./slop
  explain` calls both with one (a `doc_hash` lookup by source and path, and every chunk of
  one source), and the screener's question bank builds one in `_named_chunks()` to find the
  chunks a question is grounded in (by source and path).
- The sparse side is backend-specific: Qdrant stores a named sparse vector with its IDF
  modifier, and `sparse_search` receives a `SparseVec` (`src/slop_academy/store/embeddings.py`,
  the indices and weights `FastEmbedBM25` produces); the pgvector store has to turn that into
  whatever its sparse search uses.
- `src/slop_academy/runtime.py` types `Runtime.client` as `QdrantClient`, `close()` closes
  it, and `build_runtime()` calls `open_client()`, so both need to branch on the configured
  backend; `./slop doctor` (`src/slop_academy/doctor.py`) opens the store the same way.

The store's errors are shared. `StoreNotBuilt`, `StoreLocked` and `StoreMismatch` in
`src/slop_academy/errors.py` are what the CLI, the engines and `./slop doctor` report, so the
new backend raises the same ones in the same situations.

## Before you start

- Lab [01](01-tune-chunking-and-recall.md)'s eval command: the retrieval-only loop and the
  paired diff are how this swap is proved.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md), "Where this repo
  uses it" and "Design trade-offs and alternatives": what the collection holds and why it is
  hybrid.
- Reading guide: [the Qdrant client](../field-guide/reading-the-source/qdrant-client.md).
  Local mode is a readable, brute-force vector database; it is the behaviour you are
  reproducing, IDF modifier included.
- The [chain walkthrough](../field-guide/walkthroughs/chain.md): the retrieval span, to know
  what a backend swap must leave unchanged.
- Design rationale: [Qdrant embedded versus
  server](../design-rationale.md#qdrant-embedded-versus-server), which names this lab and the
  Qdrant-specific paths, and [One retriever for every
  framework](../design-rationale.md#one-retriever-for-every-framework).
- No single failure mode is about the store. The [at a
  glance](../field-guide/failure-modes.md#at-a-glance) table is the regression list: a swap
  that preserves retrieval makes none of its rows worse.
- A Postgres server with the pgvector extension (a container is enough; `make qdrant-up` in
  the Makefile is the pattern for running one).

## Where to work

These hooks, settings and modules exist today; nothing below is solved.

- `src/slop_academy/store/qdrant.py`: `VectorStore` is the class to reimplement against
  Postgres. The seam is to split it into an abstract base (the backend-neutral methods move
  unchanged) and two backends, in new modules next to it, with one factory that reads the
  setting; nothing else in the code should know two backends exist.
- `src/slop_academy/store/retriever.py`: `source_filter()`, `Sources`,
  `Retriever._search()`; `src/slop_academy/explain.py`: the two filtered reads;
  `src/slop_academy/screener/bank.py`: `_named_chunks()`.
- `src/slop_academy/config.py`: `qdrant_url` and `qdrant_api_key` are the existing pattern for
  an optional external store; a backend choice and a DSN belong next to them, and in
  `SETTING_KEYS` (`src/slop_academy/evals/experiments.py`) so `./slop eval diff` lists the
  backend under "Settings that differ".
- `src/slop_academy/runtime.py`: `build_runtime()`, `Runtime.client`, `close()`;
  `src/slop_academy/doctor.py`: the store check.
- `tests/test_store.py`: every store-level test runs over `QdrantClient(":memory:")`;
  `tests/test_resilience.py` (`test_store_locked_by_another_process`) covers the embedded
  lock. The unit tests block the network by patching `socket.socket.connect`
  (`tests/conftest.py`); see the hints for why that does not protect you here.

## Hints

- Qdrant's collection metadata (`embed_model`, `dim`, `chunk_size`, `chunk_overlap`) is what
  `check_embedder()`, `matches_build()` and `StoreMismatch` depend on; store the same facts in
  Postgres (a small metadata table works) so switching embedding models or chunking is still
  refused loudly instead of silently mixing incompatible vectors. `meta()` on a missing
  collection must raise `StoreNotBuilt`, not return an empty dict, or a missing store reads as
  "built with an unknown embedder" and points the user at the wrong fix.
- pgvector has no IDF-weighted sparse vector type the way Qdrant does. Postgres full-text
  search (`tsvector`, `ts_rank`) is the natural replacement, with a different tokeniser and
  therefore different `hit@5`; or store the encoder's term weights (one row per chunk and
  term) and compute Qdrant's IDF at query time in SQL, counting the collection size and the
  document frequencies over the whole collection before any source filter, as Qdrant does.
  `HashingBM25` in `src/slop_academy/store/embeddings.py` is the small, readable sparse
  encoder the tests use if you want to see the weights without the fastembed model.
- `VectorStore.upsert` stores each chunk's full payload (`c.model_dump()`); a `jsonb` column
  (or one column per `Chunk` field) both work, since `all_chunks()`, `get_chunks()` and
  `iter_payloads()` need to reconstruct a `Chunk` from whatever is stored. The sparse terms
  are a bulk load, not a batch of inserts: this corpus is hundreds of thousands of rows.
- The embedded-mode exclusive lock (`StoreLocked`) is a Qdrant-specific concern; a Postgres
  connection does not need it, but concurrent writers still must not corrupt an in-progress
  ingest, so keep an equivalent safety net (a transaction per batch, an advisory lock).
- A filtered approximate search can come back short: an HNSW scan visits a fixed number of
  candidates and filters afterwards, so a source holding a small share of the index can return
  fewer than `fetch_k` rows. Find out what your pgvector version does about it before `./slop
  search -s` surprises you.
- The network block in `tests/conftest.py` patches Python's socket layer, and psycopg talks to
  Postgres through libpq in C, below it. Mark the Postgres tests, skip them unless a DSN
  environment variable is set, and keep `make test` offline; a test that connects by accident
  will not be caught the way an HTTP call would.

## Eval command

```sh
./slop eval run --retrieval-only -x lab03-qdrant --note "Qdrant, default chunking"
# point the runtime at Postgres (the setting you add), build the index there, score it:
SLOP_STORE_BACKEND=pgvector ./slop ingest
SLOP_STORE_BACKEND=pgvector ./slop eval run --retrieval-only -x lab03-pgvector --note "pgvector, same corpus and chunking"
./slop eval diff <lab03-qdrant run> <lab03-pgvector run>
SLOP_STORE_BACKEND=pgvector ./slop eval run --retrieval-only -d golden-hard -x lab03-hard-pgvector
# end to end on the same 40 cases, both backends:
./slop eval run -e chain -n 40 -x lab03-chain-qdrant
SLOP_STORE_BACKEND=pgvector ./slop eval run -e chain -n 40 -x lab03-chain-pgvector
./slop eval diff <lab03-chain-qdrant run> <lab03-chain-pgvector run>
./slop eval history -p lab03-
```

(`SLOP_STORE_BACKEND` is the setting you add; name it as you like.) Success is a
retrieval-only diff whose `hit@5` and `recall@5` rows read +0.00 [+0.00, +0.00] (no case
changed on either backend), an `mrr` row within a point or two (two approximate indexes and
two ways of breaking sparse-score ties), and a "Settings that differ" list that names only
the backend. The end-to-end rows should read "no detectable difference"; the chain run's
variance is the model's and the judge's, not the store's, and a 40-case sample cannot tell
the two apart, which is why the 254-case retrieval-only diff is the measurement that answers
the lab's question. Build both indexes from the same checkout: the repository is one of the
corpus sources, so a working tree that contains your solution holds more chunks than the one
the other index came from.

## Stretch goal

Make the backend a setting so both remain usable, and parametrize the store-level tests in
`tests/test_store.py` over both backends (the Postgres case skipped without a DSN). Then try
full-text search as the sparse side instead of the encoder's term weights and read the
`hit@5` row; fusion in SQL (both searches as CTEs and the reciprocal rank fusion as a window
function, so one round trip returns the fused list); and a connection pool for the case that
justifies Postgres in the first place, the web app and an eval run sharing the index at the
same time.

## Checkpoint questions

1. Which `VectorStore` methods can move to a shared base class unchanged, and which facts does
   the collection metadata have to carry for `./slop ingest` and the retriever to behave the
   same on both backends?
2. Why must the IDF statistics be computed over the whole collection before a source filter is
   applied, and what would change in a filtered search if they were not?
3. What does an interval of exactly [+0.00, +0.00] on `hit@5` tell you that "no detectable
   difference" alone does not?

---

Solution notes: [solutions/03-pgvector-store.md](solutions/03-pgvector-store.md). Open them only after attempting the lab.
