# Review 02 solution: Cache embeddings across requests

Diff: [`scripts/exercises/review/02-query-embedding-cache.diff`](../../../../scripts/exercises/review/02-query-embedding-cache.diff).
Line numbers are lines of that file ("diff line 36").

Caching query embeddings is a fair idea: the compare numbers in the description are plausible.
The implementation caches the wrong thing, under the wrong key, for too long.

## Planted problems

### 1. The cache key leaves out the model, and the cache defeats the vector-size check

Kind: silent behaviour change.

The cache is a module-level dict keyed by the text sent to the model (diff lines 9-13 and 23-28),
with the task prefix but without the model name. Two encoders for different models in one process
share entries whenever their prefixes match: `nomic-embed-text` and `slop-nomic-embed-text` both
use `search_query: `, and every model without a known prefix family uses the bare text. The
module-level placement, chosen so the cache survives between web jobs, also makes it outlive the
model it was filled from. In a long-running `./slop serve`, re-pointing the embedding tag (editing
a Modelfile and running `make models`) leaves every question already asked returning the old
model's vectors while new questions get the new model's.

That is the exact case `Retriever._search` guards against with `store.check_dim(len(qvec))` on
its first search (`src/slop_academy/store/retriever.py`, and `check_dim`'s docstring in
`store/qdrant.py`: "A tag re-pointed at another model can keep its name and change its vector
size"). With a warm cache, the first query of a job can be a cached vector of the old size, so the
check passes, and the failure moves to a later query as a Qdrant error, or, when both models have
the same dimension, to quietly worse retrieval that nothing reports.

The tests only ever use one model name (diff lines 76-89), so nothing could catch this.

Fix: key on `(self.model, text)` at minimum, and give the cache a lifetime tied to the runtime's
configuration (for example a cache object created with the encoder and kept by whatever builds
runtimes for the web jobs), so a configuration change starts a new one. Add a test with two
encoders for different models and the same text.

### 2. Ingest now makes one embedding request per chunk

Kind: performance.

`embed_documents` used to send batches of `batch_size` (32) texts per request. It now calls
`_embed_cached` once per text (diff lines 30-36), and `self.batch_size` is still set but no longer
used. Ingesting N chunks costs N HTTP round trips and N model invocations instead of N/32; for a
corpus of a few thousand chunks that turns seconds of embedding into minutes, on the same GPU
that the description says is busy.

The stated benefit does not exist. `ingest_documents` in `src/slop_academy/store/ingest.py`
already skips documents whose content hash is unchanged, so unchanged content is never
re-embedded. And `./slop ingest` is a new process each time, so the cache is empty when an ingest
starts anyway.

Fix: leave `embed_documents` as it was; documents do not belong in this cache at all.

### 3. The cache has no bound and keeps vectors nobody reads

Kind: performance.

Nothing ever evicts an entry (diff line 13). A vector of 768 floats decoded from JSON is a list of
Python float objects, roughly 25 KB, so an ingest of a few thousand chunks parks on the order of
100 MB in the process, and a `./slop serve` process grows with every distinct question for as long
as it runs. The document vectors are never read back: queries are stored under the
`search_query: ` prefix and documents under `search_document: `, so no query can hit a document
entry.

Fix: queries only, in a bounded LRU (a few hundred entries is plenty for evals and the web app).

## Fine as it is

- Caching per exact query text (with prefix) is the right granularity for queries.
- The web app runs one job at a time, so the unlocked dict is not a thread-safety problem today
  (it would become one if anything ran retrieval concurrently).

## A review comment that would do the job

> Requesting changes. Three things: (1) the key needs the model name; as written, two encoders
> or a re-pointed tag in a long-running `./slop serve` get each other's vectors, and the cached
> vector also gets past `check_dim`, which exists for exactly that case. (2) `embed_documents`
> now sends one request per chunk instead of batches of 32, and the re-ingest benefit cannot
> happen: ingest already skips unchanged documents by hash and runs in a fresh process. Please
> keep documents out of the cache. (3) Please bound it (an LRU over queries only). A test with
> two encoders for different models would cover (1).
