# Lab 03 solution notes: a pgvector store behind the same retriever

Open this only after attempting [the lab](../03-pgvector-store.md).

## Approach

The retriever and the ingest loop never cared which database held the chunks; they cared
about one class, `VectorStore`, that happened to be written around `QdrantClient`. The work
splits in two: first make that class a real seam, then write a second implementation of it
over Postgres with the pgvector extension and let a setting choose.

The seam. `VectorStore` becomes an abstract base class in `store/base.py`. Everything that
reasons about the collection's metadata (`require`, `matches_embedder`, `matches_build`,
`check_dim`, `check_embedder`, `all_chunks`) is backend-neutral once `meta()`, `exists()`,
`count()` and `iter_payloads()` exist, so it moves to the base class unchanged. What stays
abstract is storage and search: `exists`, `meta`, `drop`, `ensure`, `count`, `upsert`,
`delete_chunks`, `iter_payloads`, `get_chunks`, `dense_search`, `sparse_search`, `close`. The
Qdrant class is renamed `QdrantStore` and gets the Qdrant-specific pieces: the `uuid5` point
ids, the named dense and IDF-modified sparse vectors, and the `models.Filter` for a source,
which it now builds itself from the retriever's `Sources` value (one source name, a list of
them, or `None`): `source_filter()` moves from `store/retriever.py` into `store/qdrant.py`.
The retriever loses its `qdrant_client` import; the `Runtime` loses its `client` field and
closes the store instead.

The Postgres side. Three tables per collection, so the collection name stays the unit the
rest of the code talks about: `<name>_chunks` (one row per chunk: the id, the three payload
fields that get filtered or grouped on as columns, the full payload as `jsonb`, and the dense
vector), `<name>_terms` (one row per chunk and sparse term, with the BM25 weight the encoder
produced), and `<name>_meta` (key and `jsonb` value: `embed_model`, `dim`, `chunk_size`,
`chunk_overlap`). Dense search is pgvector's cosine operator with an HNSW index. Sparse search
is the part Postgres does not give you: Qdrant's `Modifier.IDF` multiplies each query term by
`ln((N - n + 0.5) / (n + 0.5) + 1)` at query time, and the same formula is one grouped join
over the terms table. Both searches take the optional `source` as a `WHERE source = ANY(%s)`
clause (a single name goes in as a one-element list).

Choosing. `SLOP_STORE_BACKEND=qdrant|pgvector` (default `qdrant`) and `SLOP_PG_DSN`
(default `postgresql://slop:slop@localhost:5432/slop`, which is what `make pgvector-up`
creates), read by one factory, `store/backend.py:open_store(settings)`. `build_runtime()` and
`./slop doctor` go through it; nothing else in the code base knows two backends exist.

One more caller to convert on the current code: `./slop explain` (`src/slop_academy/explain.py`)
reads the store with Qdrant filters of its own, `iter_payloads(["doc_hash"], flt)` on a source
and a path and `all_chunks(source_filter(source))`. Give those two methods plain arguments in
the seam (`iter_payloads(fields, source=None, path=None)`, `all_chunks(source=None)`) and have
`explain.py` pass names instead of building `models.Filter` objects; the pgvector side turns
them into the same `WHERE` clauses.

## The code

`src/slop_academy/store/base.py`: the seam. The shared methods are the ones that used to live
in `qdrant.py`; only their class changed. The abstract ones are the storage primitives, with
`source` replacing the Qdrant filter object in the two search signatures:

```python
class VectorStore(ABC):
    collection: str

    @abstractmethod
    def dense_search(self, vector: list[float], limit: int, source: Sources = None) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def sparse_search(self, vec: SparseVec, limit: int, source: Sources = None) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def close(self) -> None: ...

    # plus exists, meta, drop, ensure, count, upsert, delete_chunks, iter_payloads, get_chunks
    # (abstract)
    # and require, matches_embedder, matches_build, check_dim, check_embedder, all_chunks
    # (moved here as they were)
```

`src/slop_academy/store/qdrant.py`: `class QdrantStore(VectorStore)`, the old body minus the
shared methods, with the filter built inside (the retriever's `source_filter()`, moved):

```python
def source_filter(source: Sources) -> models.Filter | None:
    if not source:
        return None
    if isinstance(source, str):
        match = models.MatchValue(value=source)
    else:
        match = models.MatchAny(any=list(source))
    return models.Filter(must=[models.FieldCondition(key="source", match=match)])
```

`src/slop_academy/store/retriever.py`: drop `from qdrant_client import models` and
`source_filter()`, import `VectorStore` and `Sources` from `.base`, and pass the source
through:

```python
dense_hits = self.store.dense_search(qvec, self.fetch_k, source)
sparse_hits = self.store.sparse_search(self.sparse.encode_query(query), self.fetch_k, source)
```

`src/slop_academy/store/pgvector.py`: the new backend, on `psycopg` 3 (pinned in
`pyproject.toml`; the `pgvector` Python package is not needed because vectors go in as text
and never come back out). The schema, created by `ensure()` under the same write lock every
other write takes:

```sql
CREATE TABLE IF NOT EXISTS docs_chunks (
    id text PRIMARY KEY, source text NOT NULL, path text NOT NULL, doc_hash text NOT NULL,
    payload jsonb NOT NULL, dense vector(768) NOT NULL);
CREATE INDEX IF NOT EXISTS docs_chunks_source ON docs_chunks (source);      -- and path, doc_hash
CREATE INDEX IF NOT EXISTS docs_chunks_dense ON docs_chunks USING hnsw (dense vector_cosine_ops);
CREATE TABLE IF NOT EXISTS docs_terms (
    chunk_id text NOT NULL REFERENCES docs_chunks (id) ON DELETE CASCADE,
    term bigint NOT NULL, weight real NOT NULL, PRIMARY KEY (chunk_id, term));
CREATE INDEX IF NOT EXISTS docs_terms_term ON docs_terms (term);
CREATE TABLE IF NOT EXISTS docs_meta (key text PRIMARY KEY, value jsonb NOT NULL);
```

The table prefix is the collection name made into an identifier (`re.sub(r"\W+", "_", name)`),
composed with `psycopg.sql.Identifier`, and `vector(768)` takes the `dim` that `ensure()`
receives from the first embedding batch. The writes:

```python
@contextmanager
def _write(self):
    with self._lock, self.conn.transaction(), self.conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (self.prefix,))
        yield cur

def upsert(self, chunks, dense, sparse):
    with self._write() as cur:
        cur.executemany(
            "INSERT INTO docs_chunks (id, source, path, doc_hash, payload, dense)"
            " VALUES (%s, %s, %s, %s, %s, %s::vector)"
            " ON CONFLICT (id) DO UPDATE SET source = EXCLUDED.source, path = EXCLUDED.path,"
            " doc_hash = EXCLUDED.doc_hash, payload = EXCLUDED.payload, dense = EXCLUDED.dense",
            [(c.id, c.source, c.path, c.doc_hash, Jsonb(c.model_dump()), vector_literal(d))
             for c, d in zip(chunks, dense, strict=True)],
        )
        cur.execute("DELETE FROM docs_terms WHERE chunk_id = ANY(%s)", ([c.id for c in chunks],))
        with cur.copy("COPY docs_terms (chunk_id, term, weight) FROM STDIN") as copy:
            for c, s in zip(chunks, sparse, strict=True):
                for term, weight in zip(s.indices, s.values, strict=True):
                    copy.write_row((c.id, int(term), float(weight)))
```

`vector_literal` is `"[" + ",".join(repr(float(x)) for x in vector) + "]"`. `delete_chunks` is
one `DELETE ... WHERE id = ANY(%s)`; the terms go with the foreign key. `iter_payloads(fields)`
is `SELECT (SELECT coalesce(jsonb_object_agg(key, value), '{}') FROM jsonb_each(payload) WHERE
key = ANY(%s)) FROM docs_chunks`, fetched in one go so the lock is not held across a generator.
The two searches:

```sql
-- dense_search(vector, limit, source)
SELECT payload, 1 - (dense <=> %s::vector) FROM docs_chunks [WHERE source = ANY(%s)]
ORDER BY dense <=> %s::vector LIMIT %s;

-- sparse_search(vec, limit, source): Qdrant's IDF modifier, computed over the whole
-- collection even when the results are filtered to one source, as Qdrant does
WITH q AS (SELECT * FROM unnest(%s::bigint[], %s::real[]) AS q (term, weight)),
     stats AS (SELECT count(*)::float8 AS n FROM docs_chunks),
     df AS (SELECT t.term, count(*)::float8 AS n FROM docs_terms t JOIN q USING (term) GROUP BY t.term),
     scored AS (
         SELECT t.chunk_id,
                sum(t.weight * q.weight * ln((stats.n - df.n + 0.5) / (df.n + 0.5) + 1)) AS score
         FROM docs_terms t JOIN q USING (term) JOIN df USING (term) CROSS JOIN stats
         GROUP BY t.chunk_id)
SELECT c.payload, s.score FROM scored s JOIN docs_chunks c ON c.id = s.chunk_id
[WHERE c.source = ANY(%s)] ORDER BY s.score DESC, c.id LIMIT %s;
```

`connect(dsn, collection)` opens one autocommit connection, runs `CREATE EXTENSION IF NOT
EXISTS vector`, sets `hnsw.iterative_scan = strict_order` (ignored on pgvector before 0.8), and
turns `psycopg.OperationalError` into a `ConfigError` that names host, port and database but
never the password. `exists()` is `to_regclass('docs_chunks') IS NOT NULL`; `meta()` raises
`StoreNotBuilt` when the tables are missing, which is what the retriever's first
`check_embedder` turns into the usual "run `./slop ingest`" message.

`src/slop_academy/store/backend.py`:

```python
def open_store(settings: Settings, create: bool = False) -> VectorStore:
    name = settings.collection_name()
    if settings.store_backend == "pgvector":
        from .pgvector import PgVectorStore
        return PgVectorStore.connect(settings.pg_dsn, name)
    from .qdrant import QdrantStore, open_client
    return QdrantStore(open_client(settings, create=create), name)
```

`src/slop_academy/config.py`: `store_backend: Literal["qdrant", "pgvector"] = "qdrant"` and
`pg_dsn: str = "postgresql://slop:slop@localhost:5432/slop"`, next to `qdrant_url`.
`src/slop_academy/runtime.py`: `Runtime` keeps `store` and drops `client`; `build_runtime()`
takes `store=` (tests pass an in-memory `QdrantStore`) and otherwise calls `open_store()`;
`close()` calls `store.close()`. `./slop doctor` reports `docs: 6038 chunks (pgvector)` through
the same factory. `"store_backend"` joins `SETTING_KEYS` in
`src/slop_academy/evals/experiments.py`, so an eval diff lists it under the settings that
differ. `make pgvector-up` runs
`pgvector/pgvector:pg16` on localhost with the default DSN's user, password and database.

Tests. `tests/test_store.py` gets a `store` fixture parametrized over both backends: the
Qdrant case is the old `QdrantClient(":memory:")`; the pgvector case is marked `pg`, skipped
unless `SLOP_TEST_PG_DSN` is set, exempt from the unit tests' network block, and drops its
tables before and after each test. Every store-level test (idempotent ingest, rebuild on a
changed embedder or chunking, the refusal to drop unloaded sources, the reranker hook, the
new source-filter test) runs against both. `tests/test_pgvector.py` covers the parts that
need no database: identifier sanitising, the vector literal, the password-free DSN
description, the backend selection and the mapped connection error, and the experiment
record.

## Measurement

The swap is proved the same way lab 01 and lab 02 were: a retrieval-only run over the full
golden set on each backend, then `./slop eval diff` between them. Both indexes hold the same
corpus at the same chunking (1200/150) and the same embedding model, so every difference in
the diff is the store.

```sh
make pgvector-up
export SLOP_STORE_BACKEND=pgvector
./slop ingest
./slop eval run --retrieval-only -x lab03-pgvector-retrieval --note "pgvector store, retrieval only"
./slop eval diff <qdrant retrieval run> <pgvector retrieval run>
```

The paired diff over 254 cases (B minus A, Qdrant to pgvector). The Qdrant side is the
default-chunking retrieval run from lab 01 (experiment `lab01-chunk1200`, 6038 chunks); the
pgvector runs were recorded in a separate data directory and are not among the recorded runs,
so the commands above are the way to reproduce them:

| metric | Qdrant | pgvector | difference |
|---|---|---|---|
| hit@5 | 0.88 | 0.88 | +0.00 [+0.00, +0.00], no detectable difference |
| recall@5 | 0.88 | 0.88 | +0.00 [+0.00, +0.00], no detectable difference |
| MRR | 0.73 | 0.73 | +0.00 [-0.01, +0.01], no detectable difference |

An interval of exactly zero on `hit@5` and `recall@5` means no case changed on either: the
same expected chunk is in the top five, or not, on both backends for all 254 questions. MRR
moved on two cases, one each way (`lc-31` from rank 1 to rank 3, `fg-12` from rank 3 to rank
1), which is what two different approximate nearest-neighbour indexes (Qdrant's HNSW and
pgvector's) and two ways of breaking sparse-score ties look like. Both runs are retrieval only,
so the latency and LLM-call rows are zero on both sides and say nothing.

One caveat on the pairing. The repository is one of the corpus sources, and the Postgres index
was built from a checkout that already contained this solution, so it holds 6104 chunks where
the Qdrant index of the same corpus holds 6038. None of the 254 golden cases moved because of
those 66 chunks, but a strict replication builds both indexes from the same commit.

What the index costs in Postgres, from `pg_total_relation_size`: the chunks table with its
payloads, HNSW index (25 MB on its own) and three keyword indexes is 58 MB; the terms table is
279,790 rows (about 46 distinct terms per chunk) and 36 MB with its two indexes. The ingest
itself is bounded by the embedding model, not the store: the two `upsert` calls (one
transaction each) are a few seconds of the run.

End to end, `chain` on the first 40 golden cases against the pgvector store, paired against the
chain run behind the committed baseline on the same 40 case ids (`20261021-161835-chain-golden`,
then recorded as `chain/golden/258` in `evals/baseline.json`; A and B are means over the shared
cases):

| metric | baseline | pgvector | difference |
|---|---|---|---|
| citations ok | 0.71 | 0.62 | -0.09 [-0.24, +0.06], no detectable difference |
| coverage | 0.61 | 0.53 | -0.08 [-0.15, -0.02], worse |
| faithful | 0.76 | 0.76 | +0.00 [-0.02, +0.02], no detectable difference |
| hit@5 | 0.75 | 0.72 | -0.03 [-0.08, +0.00], no detectable difference |
| recall@5 | 0.71 | 0.68 | -0.03 [-0.08, +0.00], no detectable difference |
| MRR | 0.52 | 0.51 | -0.01 [-0.02, +0.00], no detectable difference |
| latency s | 4.04 | 4.41 | +0.36 [-0.17, +1.00], no detectable difference |
| LLM calls | 1.68 | 1.80 | +0.12 [-0.05, +0.35], no detectable difference |

Read the per-case data before blaming the store. Comparing the two runs' retrieved chunk ids
case by case, 37 of the 40 questions got the same five chunks from both stores and 34 got
them in the same order. The one lost hit (`adk-05`, the whole of the `hit@5` and `recall@5`
rows) and two of the three set differences are the caveat above: chunks from this solution's
own files in the repository source entered the top five. The five coverage drops of 0.25 or
more (`lc-05`, `lg-04`, `pai-01`, `pai-02`, `pai-08`) are all on questions whose five chunks
were identical, and seven citation checks flipped, five against and two for. That is the
generation and the judge varying between two runs, not retrieval, and a 40-case sample cannot
tell that variance from a real shift: lab 02's run against the same baseline put coverage at
-0.00 [-0.14, +0.13]. The control this comparison still needs is the same chain run repeated
on the Qdrant store; the retrieval-only diff over 254 cases is the measurement that answers
the lab's question, and it says the swap preserved retrieval.

## Gotchas

- The unit tests block the network by patching `socket.socket.connect`, and that does nothing
  to psycopg: `psycopg[binary]` talks to Postgres through libpq in C, below Python's socket
  layer. The `pg` marker is exempt from the block on purpose, and the skip without
  `SLOP_TEST_PG_DSN` is the only thing keeping `make test` offline. A test that connects by
  accident will not be caught the way an HTTP call would.
- Do not hold the store's lock across a generator. The first `iter_payloads` yielded rows from
  an open cursor under `self._lock`; any store call from the consumer's loop body would then
  deadlock on the same non-reentrant lock. Fetching the rows first costs nothing at this size
  (6104 chunks) and removes the trap.
- The sparse side is where the two backends can drift. Qdrant's IDF counts `N` and `n` over the
  whole collection, so the SQL computes `stats` and `df` before the `WHERE source` is applied,
  not after; filtering the terms join instead would change the score of every filtered search.
  Equal scores are ordered by chunk id, so ties are stable across runs.
- A filtered HNSW scan can come back short. pgvector walks `hnsw.ef_search` candidates (40 by
  default) and filters afterwards, so a source holding a small share of the index can return
  fewer than `fetch_k` rows, or none. `SET hnsw.iterative_scan = strict_order` (pgvector 0.8
  and later) keeps scanning until the limit is met; the setting is applied at connect time and
  ignored on older versions, which scan the whole index for filtered queries anyway.
- `meta()` on a missing collection must raise `StoreNotBuilt`, not return `{}`. The retriever's
  first call is `check_embedder()`, and an empty dict there turns a missing store into "built
  with an unknown embedder", pointing the user at the wrong fix.
- Use `COPY` for the terms. Each chunk carries about 46 distinct terms, so the corpus is
  279,790 rows in `docs_terms`; that is a bulk load, not a batch of inserts, and `COPY ...
  FROM STDIN` through `cursor.copy()` is the one path sized for it.
- Collection names are not identifiers. `docs` is fine; anything with a dash or a dot needs the
  `\W` to `_` rewrite and `psycopg.sql.Identifier` quoting, and the advisory lock needs a
  `bigint`, so it hashes the same prefix with `hashtext()`.
- The upsert is one transaction, so an interrupted ingest leaves nothing half-written. The
  Qdrant store writes batches of 128 points and relies on the next run's hash comparison to
  repair a partial write; the Postgres store either commits every chunk of the batch or none.

## What to try next

- Postgres full-text search (`tsvector`, `ts_rank_cd`) as the sparse side instead of the
  encoder's term weights: one column, one GIN index, no terms table, and a different
  tokeniser (stemming, stop words) whose effect on `hit@5` the same paired diff would show.
- `hnsw.ef_search` and the index's `m`/`ef_construction` against the exact scan (drop the
  index, or `SET enable_indexscan = off`), to see where approximate search starts to cost
  recall on this corpus.
- Fusion in SQL: both searches as CTEs and the reciprocal rank fusion as a window function,
  so one round trip returns the fused list and `Retriever` only renumbers.
- A connection pool (`psycopg_pool`) once two processes share the store, which is the reason
  to want Postgres in the first place: the web app and an eval run at the same time.

## Changelog

- 2026-10-22: brought the seam up to the current store and retriever: `get_chunks()` joins the
  abstract methods (stored runs are re-judged through it), the source filter takes one name or
  a list (`Sources`, `source_filter()`, `MatchAny`; the SQL uses `= ANY(%s)`), and
  `./slop explain`'s two filtered reads are listed as callers to convert. Named the runs behind
  the measurements and said which ones are not among the recorded runs. Added the link to the
  lab.
- 2026-10-22: cited the module under `src/slop_academy/evals/` by its full path; a bare
  `evals/` is the datasets directory at the top of the repository.
- 2026-10-23: the baselines were re-recorded, so the baseline entry named here now holds a newer
  run; the comparison still stands against the run it names.
