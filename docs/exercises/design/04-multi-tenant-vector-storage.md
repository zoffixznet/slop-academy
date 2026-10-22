# Design 04: Multi-tenant vector storage

A vector store for one corpus is a library call. A vector store for ten thousand customers
is an isolation guarantee, a capacity plan, a deletion procedure an auditor will ask about,
and a migration you will run every time the embedding model changes. The design is mostly
about the long tail and the top twenty.

## The prompt

> You run a software-as-a-service product that gives each customer (a tenant) an assistant
> over the documents they upload. Design the vector storage layer: how tenants share or do
> not share the index, how isolation is enforced, how the system is sized, how an embedding
> model upgrade and a tenant deletion are carried out, and how hybrid search behaves when
> many tenants share one index.

**Constraints.**

- Tenants: 2,000 today, 10,000 in 18 months. The distribution is a long tail: 90% of tenants
  have under 50,000 chunks, and the top 20 have 5 to 20 million chunks each. About 400
  million chunks in total at 768 dimensions, growing with the tenant count.
- Latency and load: retrieval (both legs and fusion) under 200 ms at the 95th percentile,
  with peaks of 500 queries a second across all tenants, while uploads are being indexed.
- Isolation: a tenant must never receive another tenant's chunk, under any query, bug or
  misconfiguration; this is contractual and part of the SOC 2 scope. Some tenants require
  their data to stay in the EU.
- Deletion: a churned tenant's data must be gone, provably, within 30 days, including from
  backups.
- Search: hybrid (dense plus BM25-style sparse) is a product requirement, because customers
  search for part numbers, codes and names that embeddings miss.
- Change: the embedding model is upgraded about once a year without downtime.
- Money: the vector storage infrastructure must stay under 15,000 USD a month.

## What a good answer must cover

- A tenancy model chosen per tier: shared collections with a mandatory tenant filter and
  tenant-keyed sharding for the long tail, dedicated collections (or nodes) for the largest
  tenants, and a separate in-region cluster for residency, with the rule that moves a tenant
  between tiers.
- Isolation enforced in code and in the data: a tenant scope that every store operation
  requires (no method takes a bare collection name), the filter composed server-side from the
  authenticated tenant and applied to both the dense and the sparse leg, point ids namespaced
  by tenant, per-collection credentials on the dedicated tier, and tests that prove a foreign
  chunk never comes back (including a nightly canary chunk per tenant searched from another
  tenant's scope).
- Capacity arithmetic: 400 million vectors at 768 dimensions in 32-bit floats is about
  1.2 TB before any index structure; what scalar or product quantisation does to that, what
  the graph index adds, where the sparse vectors and payloads go, and what the replication
  factor multiplies; then node count and a monthly cost against the ceiling.
- Query performance under a selective filter: why a tenant filter that matches 0.01% of a
  shared collection degrades a graph index unless the data is partitioned by tenant (shard
  key or payload-based partitioning), and when exact search for tiny tenants beats the graph.
- Hybrid search in a shared index: the sparse leg's IDF is computed over every tenant's
  documents, so a term common in one tenant's corpus and rare elsewhere is over-weighted
  (and the reverse); what that does to part-number search and which tier avoids it.
- Embedding model upgrade without downtime: the collection records the embedder and the
  vector size; a new collection per tenant filled from the source documents (never from the
  old vectors), shadow queries to compare recall on a per-tenant golden set, cutover by
  alias, old collection kept until the deletion window closes; the token or GPU cost of
  re-embedding 400 million chunks.
- Deletion that an auditor accepts: delete by tenant filter (or drop the collection), verify
  the count is zero, force the segments to physically drop the data, a deletion record with
  before and after counts, and backups handled by a retention window shorter than 30 days or
  by per-tenant encryption keys that are destroyed.
- Noisy neighbours: per-tenant rate limits on queries and upserts, an ingest queue with
  per-tenant concurrency of one, index-building cost under load, and physical isolation for
  the heaviest tenants.
- Operations: payload indexes on the fields every query filters by, replication for
  availability, snapshots per collection, per-tenant latency metrics, and an alert for a
  collection missing its payload index.
- Ingest identity: chunks keyed by (tenant, source, path) with a content hash, so a re-upload
  replaces rather than duplicates, and a rebuild is forced when the embedder or chunking
  changed.

## Trade-offs a strong candidate names

- Shared collection with a filter against a collection per tenant against a cluster per
  tenant: cheapest and simplest to strongest isolation and highest cost; ten thousand
  collections is an operational burden in metadata, memory and startup time, and most vector
  databases recommend payload partitioning for the many and dedicated collections for the few.
- Quantisation against recall: int8 scalar quantisation cuts memory by four with a small
  recall loss that must be measured per tenant; binary quantisation cuts more and needs
  rescoring from the original vectors on disk.
- In-memory against on-disk vectors: cost against the 200 ms budget; quantised vectors in
  memory with originals on disk is the usual middle.
- Replication against cost: a factor of two doubles the storage line and is the difference
  between a node failure and an outage.
- A purpose-built vector database against the team's Postgres with pgvector: row-level
  security gives the tenant filter for free, and the sparse leg, IDF and scale are where it
  runs out.
- A managed service with namespaces: no operations, a per-vector price that the ceiling may
  not cover at 400 million, residency depending on the regions offered, hybrid support
  varying by vendor.
- Global IDF against per-tenant collections for the sparse leg: accept the skew for small
  tenants, isolate the large ones, and have a migration path when a tenant complains.
- Re-embedding from source against converting old vectors: there is no conversion; the
  upgrade is a full re-embed, which is why it is yearly and budgeted.
- Deleting by filter against dropping a collection: the drop is instant and complete; the
  filter delete needs verification and a vacuum.
- Hard deletion against crypto-shredding for backups: shredding is cheaper than rewriting
  every backup and relies on key management being right.

## How this repository's design relates

The repository has one tenant and one collection, and its store wrapper already carries the
shapes that multi-tenancy generalises: a payload filter applied to both legs, collection
metadata that pins the embedder, an idempotent ingest keyed by identity and content hash, and
an embedded mode whose single-process lock is the first thing a service outgrows.
[RAG and vector databases](../../field-guide/rag-and-vector-databases.md) and the
[design rationale](../../design-rationale.md) give the reasons; lab
[03](../../labs/03-pgvector-store.md) swaps the store and lab
[24](../../labs/24-metadata-filters-and-source-routing.md) builds on the filter.

- **The wrapper.** `src/slop_academy/store/qdrant.py:VectorStore` is the only class that
  knows the vector database, and `src/slop_academy/store/qdrant.py:open_client` the only
  place that knows whether it is embedded (`QdrantClient(path=...)`, one process at a time,
  `src/slop_academy/errors.py:StoreLocked` when a second one tries) or a server
  (`SLOP_QDRANT_URL`). A tenant scope would be a required argument on this class, not a
  default.
- **Collection metadata and the mixing rule.**
  `src/slop_academy/store/qdrant.py:VectorStore.ensure` creates the dense and sparse vectors
  (sparse with the IDF modifier, so the server applies IDF at query time) and records the
  embedder, dimension and chunking settings in the collection's metadata;
  `src/slop_academy/store/qdrant.py:VectorStore.check_embedder` and
  `src/slop_academy/store/qdrant.py:VectorStore.matches_build` refuse to mix vectors from a
  different embedder (`src/slop_academy/errors.py:StoreMismatch`). The upgrade procedure in
  the exercise is that rule applied per tenant.
- **Payload indexes.** `src/slop_academy/store/qdrant.py:VectorStore._index_payload` creates
  keyword indexes on `source`, `path` and `doc_hash`, only on a server because embedded mode
  scans anyway; a tenant field would be the first index on the list.
- **The filter.** `src/slop_academy/store/retriever.py:source_filter` builds the payload
  filter for one source or several, and `src/slop_academy/store/retriever.py:Retriever._search`
  passes it to both the dense and the sparse search, which is the property the tenant filter
  must keep. `src/slop_academy/store/retriever.py:SourceRouter` picks sources when the caller
  did not; in a multi-tenant store there is no equivalent for tenants, because the tenant is
  never the retriever's decision.
- **Identity and deletion.** `src/slop_academy/store/qdrant.py:point_id` derives a stable
  point id from the chunk id (namespaced, so a tenant prefix is a one-line change);
  `src/slop_academy/store/qdrant.py:VectorStore.delete_chunks` and
  `src/slop_academy/store/qdrant.py:VectorStore.iter_payloads` are the delete and the
  verification scan; `src/slop_academy/store/ingest.py:ingest_documents` keys documents by
  (source, path), skips unchanged hashes, replaces changed documents, removes missing ones
  and refuses a partial rebuild when the embedder changed and some indexed sources are not
  being reloaded, which is the same reasoning as "never rebuild a tenant from half its
  sources".
- **The sparse leg.** `src/slop_academy/store/embeddings.py:FastEmbedBM25` computes term
  weights in the client and leaves IDF to the server, which is exactly why IDF is global to a
  collection and why the exercise's skew exists.
- **Tests that prove isolation.** `tests/test_store.py` runs the same wrapper over the
  in-memory client with fake encoders;
  `tests/test_resilience.py:test_store_locked_by_another_process` pins the single-process
  limit. The cross-tenant property test the exercise asks for would live beside them.
- **Deployment shape.** `docs/deploying.md` runs a Qdrant server in the compose stack with no
  authentication and bound to the loopback interface, which is the opposite end of the
  spectrum from per-collection credentials.

The [solution note](solutions/04-multi-tenant-vector-storage.md) has one worked design with
the sizing arithmetic. Write yours first.
