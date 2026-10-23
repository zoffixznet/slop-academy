# Design 04 solution: Multi-tenant vector storage

Exercise: [Multi-tenant vector storage](../04-multi-tenant-vector-storage.md).

The constraint that decides this design is the long tail: 10,000 tenants cannot each have a
collection without the metadata, memory and startup costs of 10,000 collections, and 20
tenants with 5 to 20 million chunks cannot share a collection with 9,980 small ones without
starving them. Two tiers, one filter that cannot be omitted, and a deletion procedure that
leaves a record.

## One worked design

### Tiers

- **Tier A, the long tail.** All tenants under a threshold (2 million chunks, or sustained
  query load above a limit) live in shared collections, one per region, with the tenant id
  as the shard key so a tenant's points sit together in their own segments, a keyword payload
  index on the tenant id, and the filter applied to every query. Today that is about 1,980
  tenants and 60 million chunks; at 10,000 tenants, about 250 million.
- **Tier B, the top tenants.** Each gets its own collection on dedicated shards (dedicated
  nodes for the top five), replication factor two, its own credentials, its own IDF. Today
  that is 20 tenants and about 340 million chunks.
- **Residency.** A second cluster in the EU with both tiers; a tenant's region is a property
  set at creation and never changes without a migration procedure.
- **Promotion.** A nightly job promotes a tenant to Tier B when it crosses the chunk
  threshold or when its 95th-percentile latency or its sparse-search quality (measured on its
  own golden set) degrades; promotion is a copy into a new collection, a shadow period, and a
  cutover by alias, the same procedure as the embedder upgrade.

### Isolation

- A tenant scope object (tenant id, region, tier, collection name) is a required argument of
  every store method; there is no method that takes a bare collection name, and the scope is
  built by the API layer from the authenticated tenant, never from a request body.
- The filter is composed in one function and passed to both the dense and the sparse leg;
  the retriever has no code path that searches a Tier A collection without it.
- Point ids are a namespaced hash of (tenant id, chunk id), so a chunk id collision across
  tenants cannot overwrite a point and a leaked id is useless without the tenant.
- Tier B credentials are per collection, so a Tier A key cannot read a Tier B collection
  even with the filter wrong.
- Tests: a property test over an in-memory store with random tenants and random queries
  asserts that no result's tenant differs from the scope's; a nightly job plants one canary
  chunk per tenant and searches for its exact text from a different tenant's scope, alerting
  on any hit; an audit log records every query's scope and the tenants of the points it
  returned (the second must be a subset of the first, checked continuously on a sample).

### Sizing

- Dense vectors: 400 million at 768 dimensions in 32-bit floats is 1.23 TB. Scalar
  quantisation to 8-bit puts 307 GB in memory for search and keeps the originals on disk for
  rescoring. Growth to 10,000 tenants adds about 190 million chunks on the Tier A side: plan
  for 600 million within 18 months, 460 GB quantised.
- Graph index: with 16 links per node in a two-layer graph, about 128 bytes per vector, 77 GB
  today and 115 GB at 600 million.
- Sparse vectors: 50 to 100 non-zero terms per chunk at 8 bytes each, about 40 GB today, 60 GB
  later; their inverted index is comparable.
- Payloads and ids: about 200 bytes per point, 80 GB today, 120 GB later.
- Hot set today: roughly 500 GB in memory and 1.3 TB on disk, replicated twice, so 1 TB of
  memory across the cluster and 2.6 TB of NVMe. Nodes with 64 GB of memory and 500 GB of NVMe:
  about 18 nodes today, 26 at 18 months, split across the two regions and the two tiers. At
  typical prices for that node shape, 8,000 to 11,000 USD a month today, rising towards the
  15,000 USD ceiling at 10,000 tenants, which is the signal to revisit quantisation (binary
  with rescoring for Tier A) before the ceiling is reached.
- Queries: 500 a second across the cluster is about 30 a second per node; a filtered
  tenant-keyed search on quantised vectors runs in 10 to 30 ms per leg, and both legs plus
  fusion comfortably inside 200 ms at the 95th percentile when the tenant's points are
  partitioned rather than post-filtered. Tiny tenants (under 10,000 chunks) skip the graph and
  use exact search inside their segment, which is faster and exact.

### Hybrid search and IDF

- In Tier A, IDF is computed over the whole shared collection. For part numbers and codes
  that is mostly harmless (rare globally, rare per tenant), and for a term that is common in
  one tenant's corpus and rare elsewhere the sparse leg over-weights it. The answer is not to
  fix IDF in the shared collection but to measure: each tenant gets a small golden set built
  from its own query log (clicked results), and the nightly job computes sparse-leg recall
  per tenant. A tenant whose recall falls below its own baseline is promoted to Tier B, where
  IDF is its own.
- Tier B collections compute IDF over the tenant's own documents, which is the product
  requirement met where it matters.

### Embedding model upgrade

- Each collection's metadata records the embedder name, the vector size and the chunking
  settings. The store refuses to write vectors from a different embedder into a collection.
- Per tenant: create the `v2` collection, re-embed from the source documents (never from the
  old vectors: there is no conversion), shadow-query both collections for a week and compare
  recall on the tenant's golden set, cut over by switching the alias, keep `v1` until the
  deletion window closes. Tier A is upgraded shard by shard the same way.
- Cost: 400 million chunks at about 300 tokens is 120 billion tokens. On the company's own
  GPUs, a small embedding model at tens of thousands of tokens a second per card is a few
  weeks of one card or a few days of ten; as a hosted embedding job it is a few thousand USD.
  The upgrade is scheduled, budgeted and run over a month, with Tier B tenants first because
  they notice quality most.

### Deletion

- Tier B: drop the collection, then verify it is gone from every node, then delete its
  snapshots.
- Tier A: delete by tenant filter, then count with the same filter (must be zero), then
  force the segments to optimise so the deleted points are physically removed rather than
  marked, then count again. A deletion record stores the tenant, the counts before and after,
  the timestamps and the operator, and is what the auditor reads.
- Backups: snapshots are retained for 14 days, inside the 30-day promise, so a deleted tenant
  ages out of every backup without rewriting it. For tenants whose contract demands faster
  erasure, payloads and originals on disk are encrypted with a per-tenant key and the key is
  destroyed at deletion (crypto-shredding), which makes the remaining bytes unreadable the
  same day.
- Source documents, query logs and the per-tenant golden set follow the same procedure; the
  deletion is of the tenant, not of the vectors.

### Noisy neighbours and operations

- Per-tenant rate limits on queries and upserts at the API; an ingest queue with per-tenant
  concurrency of one and a global concurrency sized to the cluster's indexing throughput;
  index building for a bulk upload runs on the ingest path, never on the query path's budget.
- Payload indexes on tenant id, source, path and document hash in every collection, with an
  alert for a collection that lacks one.
- Snapshots per collection nightly; replication factor two; per-tenant dashboards for
  latency, recall against the tenant's golden set, chunk count and ingest lag; cluster
  dashboards for memory per node, segment counts and optimiser backlog.
- Ingest identity: chunks are keyed by (tenant, source, path) with a content hash; a
  re-upload of an unchanged document is skipped, a changed one replaces its chunks, a missing
  one is deleted, and a change of embedder or chunking rebuilds the tenant from all of its
  sources or refuses.

### What is cut

No per-tenant embedding models (one embedder per region and version, or the upgrade becomes
10,000 upgrades), no cross-tenant search features of any kind, no in-place vector conversion,
no tenant-chosen chunking.

## Alternatives

**A collection per tenant for everyone.** The cleanest isolation story and the simplest IDF,
and at 10,000 collections the cluster spends its memory and its startup time on collection
metadata; most vector databases recommend payload partitioning for the many and dedicated
collections for the few, which is the two-tier design.

**Postgres with pgvector and row-level security.** The tenant filter becomes a database
policy the application cannot forget, which is the strongest isolation argument on the list,
and the team probably runs Postgres already. The sparse leg has to be built from full-text
search with its own ranking, fused in the application, and a graph index over 400 million
rows with a selective filter is where it runs out of road. Right at a tenth of the scale.

**A managed vector service with namespaces.** No cluster to run, namespaces as the tenant
boundary, residency in whichever regions the vendor offers. The per-vector price at 400
million is the thing to compute against the ceiling, hybrid support varies by vendor, and
deletion within backups is the vendor's promise rather than a procedure you can show.

**A search engine with dense and BM25 in one index.** The strongest sparse story (per-index
IDF, mature inverted indexes, good filtering) and a heavier cluster to run; the dense side is
younger. A fair choice when the sparse leg is the product and the dense leg is an addition.

**Binary quantisation everywhere.** Cuts the in-memory vectors by a further factor of eight
and needs rescoring from the originals on disk for acceptable recall; the right second step
when the ceiling approaches, measured per tenant before it is switched on.

**Per-tenant encryption keys for everything.** Crypto-shredding solves backups and makes a
breach of one node's disk useless; it costs key management, and the search index itself
cannot be encrypted at rest per tenant without giving up shared segments. Used here for the
originals and payloads only.

## Interviewer follow-ups

**A developer adds an internal "search everything" endpoint for support staff and forgets the
tenant filter. How does your design stop it reaching production?** The store API has no
method without a scope, so the endpoint has to construct one, and a scope for "all tenants"
does not exist as a type. If they build one by hand, the property test and the nightly canary
search fail in staging, and the audit log's subset check fires in production. Tier B
credentials would refuse the query outright. The lesson is that the guarantee is structural
at four layers, not a code-review item.

**Tenant 1,742 says their part-number search got worse the week you onboarded a tenant with
20 million chunks.** IDF skew in the shared collection: the new tenant's vocabulary changed
the term weights for everyone. Their per-tenant golden set shows the sparse-leg recall drop;
the fix is to promote the big tenant to Tier B (which the onboarding should have done at that
size) and re-measure. The design's promotion rule exists for exactly this.

**The auditor asks you to prove tenant X's data is gone.** The deletion record: counts
before and after with the filter, the forced optimisation, the snapshot retention window and
the dates it covers, the key destruction record if the tenant was crypto-shredded, and the
same for source documents and logs. Then a live count with the tenant's filter, in front of
them, returning zero.

**Can you upgrade the embedding model without downtime, and what does it cost?** Yes: a
second collection per tenant filled from source, a shadow period with recall measured on the
tenant's golden set, an alias switch, and the old collection kept until the deletion window
closes. The cost is a full re-embed of every chunk (120 billion tokens), scheduled over a
month; there is no conversion from old vectors, which is why the collection records its
embedder and refuses to mix.

**Why not quantise everything to binary from the start?** Recall. 8-bit scalar quantisation
loses almost nothing; binary loses a measurable amount unless the top candidates are rescored
from the originals, which costs disk reads per query. Start at 8-bit, measure recall per
tenant, and move Tier A to binary with rescoring when the memory line approaches the ceiling.

**What happens to your 95th percentile when a filter matches 0.01% of a shared collection?**
A graph index with a post-filter walks most of the graph to find enough matching points, and
latency climbs with selectivity. Tenant-keyed shards (or payload-based partitioning) keep each
tenant's points in their own segments so the filter is a segment choice, and tiny tenants use
exact search inside their segment. Without partitioning, the 200 ms budget is the first
thing that breaks.

**Where does this repository's embedded store break first for your design?** The exclusive
file lock: one process at a time. Then the lack of payload indexes in embedded mode (it scans),
then the absence of any credential. The wrapper class and the filter shape survive; the mode
does not.
