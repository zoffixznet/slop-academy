# Lab 54: vector index tuning, recall against latency against memory

## Goal

Move the real index onto a Qdrant server and measure what its approximate-nearest-neighbour
index trades: the HNSW graph's `m` and `ef_construct`, the search-time `hnsw_ef`, and vector
quantization (scalar int8 and binary, with and without rescoring and oversampling). For each
configuration report dense recall@10 against an exhaustive search, query latency (p50 and
p95), and the memory the vectors and the graph take; then the end-to-end retrieval metrics
(`hit@5`, `recall@5`, `MRR` on `golden`) for the configurations worth keeping, as paired
differences against the exhaustive baseline.

Time: about 3 to 5 hours hands-on. The GPU is needed only for embedding: one ingest into the
server (a few minutes for the whole corpus) and the query embeddings for each retrieval-only
eval run (a minute or two each). Building collections and measuring them is CPU work.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Embedding and the
  vector store", "Retrieval" and "Design trade-offs and alternatives". The index you tune is
  one half of a hybrid search; the other half (sparse BM25) is untouched.
- Reading guide: [Qdrant client](../field-guide/reading-the-source/qdrant-client.md), items 4
  and 9 (the embedded store's full scan, and the server client), and question 5.
- [LLM evals](../field-guide/evals.md): "Evaluators" (what `hit@5`, `recall@5` and `MRR`
  measure) and "Paired differences".
- [Running in containers, and CI](../deploying.md): "The pieces", for the Qdrant server the
  compose stack runs; `make qdrant-up` starts the same image on its own.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md#vector-index-tuning):
  "Vector index tuning", for the HNSW and quantization settings, the scale arithmetic and how
  to measure recall against exact search.
- Related labs: [03](03-pgvector-store.md) for the same index behind another store, and
  [39](39-embedding-model-comparison.md) for keeping one index per configuration.
- Dependencies: Docker for the Qdrant server (`make qdrant-up` pins the image). Nothing else.

## Background

The embedded store (`QdrantClient(path=...)`) has no approximate index: every dense query
scores every vector, which is exact and, at a few thousand chunks, fast enough. A Qdrant
server builds an HNSW graph instead: each vector is linked to about `m` neighbours (twice that
on the bottom layer), the build explores `ef_construct` candidates per insert, and a search
walks the graph keeping `hnsw_ef` candidates. Larger values find more of the true nearest
neighbours and cost memory, build time and query time. Quantization shrinks the vectors the
search compares: int8 scalar quantization keeps a byte per dimension instead of four, binary
keeps a bit. The quantized search finds candidates, and rescoring re-ranks them with the
original vectors; oversampling fetches more candidates than the limit so the rescoring has
something to recover.

Recall here means agreement with an exhaustive search over the same vectors: of the true top
ten, how many the indexed search returned. It is a property of the index, not of retrieval
quality; the eval's `hit@5` and `recall@5` measure the second, and the hybrid fusion can hide a
dense-side loss when the sparse search finds the same chunk.

The settings are in place. `SLOP_QDRANT_HNSW_M`, `SLOP_QDRANT_HNSW_EF_CONSTRUCT` and
`SLOP_QDRANT_QUANTIZATION` (`none`, `scalar` or `binary`) apply when a collection is created;
`SLOP_QDRANT_HNSW_EF` and `SLOP_QDRANT_EXACT` (an exhaustive search on the server, your ground
truth) apply to every dense search. `IndexParams` in `src/slop_academy/store/qdrant.py` turns
them into Qdrant's `HnswConfigDiff`, quantization config and `SearchParams`; `VectorStore`
passes the first two to `create_collection` in `ensure()` and the last to `query_points` in
`dense_search()`. The embedded store ignores all five. `SLOP_COLLECTION` names the collection,
so several configurations can live on one server side by side.

## Where to work

- A measurement script, for example a `lab54_index_sweep.py` in `scripts/`, that:
  copies one built collection into a new collection per configuration (scroll with
  `with_vectors=True` and the payloads, upsert in batches: no re-embedding), waits until each
  is indexed,
  embeds a set of real queries once (the `golden` questions, through the runtime's dense
  encoder), and for each configuration measures recall@10 against `exact=True`, latency over
  many queries, and memory. Write one JSON or CSV row per configuration.
- The copy has to carry everything the runtime checks and searches: both named vectors
  (`dense` and `sparse`; retrieval is hybrid), the payloads, and the collection's `metadata`
  (the embedding model, dimension and chunking that `check_embedder()` and `check_dim()` in
  `src/slop_academy/store/qdrant.py` compare). Without the metadata, `./slop eval run` refuses
  the collection as built by an unknown embedder.
- `IndexParams` in `src/slop_academy/store/qdrant.py` and the settings in
  `src/slop_academy/config.py`, for what is missing: rescoring
  and oversampling (`SLOP_QDRANT_RESCORE` and `SLOP_QDRANT_OVERSAMPLING` are the settings you
  add, passed as `QuantizationSearchParams` inside `SearchParams`), and anything you need to
  make the server build a graph at all (see the hints).
- Tests: `tests/test_lab_hooks_52_54.py` shows how the settings reach `create_collection` and
  `query_points` with a client that records its calls; extend it for your additions.

## Hints

- Check that there is an index before you tune it. `client.get_collection(name)` reports
  `indexed_vectors_count` and `segments_count`. At this corpus's size (vectors of 768 floats,
  a few tens of megabytes in all) and with Qdrant's defaults, the server splits the points
  across several segments (the default count follows the CPU count), each below
  `indexing_threshold` (in kilobytes), so no graph is built and every search is exhaustive
  whatever `m` says. A segment below the HNSW config's `full_scan_threshold` is also scanned
  in full even when it has a graph. Lower both thresholds for the experiment, and say in the
  write-up that you did and why a production index of this size would not need to.
- Indexing is asynchronous: collection status turns green and `indexed_vectors_count` reaches
  the point count some time after the upserts return. Measure before that and you measure the
  unindexed state.
- `update_collection` can change `hnsw_config` and `quantization_config` on an existing
  collection, and the server rebuilds in the background. One collection per configuration is
  easier to reason about and to compare side by side.
- Is your ground truth what you think it is? Compare `exact=True` on a quantized collection
  with `exact=True` on an unquantized one before using it as the reference for a quantized
  configuration.
- Rescoring re-ranks the candidates the quantized search found; it cannot bring back one that
  was never found. If rescoring alone leaves recall where it was, look at oversampling.
- Small `m` and small `hnsw_ef` are where the curve bends; at the defaults, recall on a corpus
  this size is close to one, which is a result too. Sweep `m` over 4, 8, 16, 32 and `hnsw_ef`
  over 4 to 128 before reaching for quantization.
- Latency at this scale is milliseconds, dominated by the HTTP round trip. Use a few hundred
  queries, report percentiles, and compare against the exhaustive search on the same server,
  not against the embedded store. The REST response carries the server's own `time`; gRPC
  (`prefer_grpc=True`) takes some of the transport out.
- Memory: compute the expected bytes (points times dimensions times bytes per value, plus
  roughly `m` times two links of four bytes per point for the graph) and compare with what the
  server reports (`/telemetry`, `/metrics`, or the container's memory). The server's own
  baseline is larger than this index, so build a larger synthetic collection (the real vectors
  plus noisy copies) to see the slope.

## Eval command

```sh
make qdrant-up
SLOP_QDRANT_URL=http://localhost:6333 ./slop ingest
SLOP_QDRANT_URL=http://localhost:6333 SLOP_QDRANT_EXACT=true ./slop eval run -d golden --retrieval-only -x lab54-exact
uv run python scripts/lab54_index_sweep.py --out lab54-sweep.json
SLOP_QDRANT_URL=http://localhost:6333 SLOP_COLLECTION=docs-m4 SLOP_QDRANT_HNSW_EF=8 ./slop eval run -d golden --retrieval-only -x lab54-m4-ef8
SLOP_QDRANT_URL=http://localhost:6333 SLOP_COLLECTION=docs-binary ./slop eval run -d golden --retrieval-only -x lab54-binary
./slop eval diff <lab54-exact run> <lab54-m4-ef8 run>
./slop eval history -p lab54-
```

Report the sweep as a table (configuration, dense recall@10, p50 and p95 latency, expected
and measured memory) and plot recall against latency, one point per configuration. Then the
paired differences in `hit@5`, `recall@5` and `MRR` on `golden` for the two or three
configurations you would choose, against `lab54-exact`. Expect the end-to-end differences to
be smaller than the dense recall differences, and explain why.

## Stretch goal

Repeat the sweep on a hundred-thousand-point collection (the real vectors plus perturbed
copies) and find where the default configuration starts to lose recall, and where binary
quantization with oversampling becomes the better trade. Then filter: add a `source` filter to
the queries and measure recall and latency again, since a filtered HNSW search behaves
differently from an unfiltered one (Qdrant's payload index on `source` is created only on a
server).

## Checkpoint questions

1. With Qdrant's defaults on this index, changing `m` from 16 to 4 changes nothing you can
   measure. Why, and what did you change to make it matter?
2. Binary quantization with rescoring scores lower recall@10 than int8 without rescoring.
   What does rescoring do and not do, and what would you add?
3. Dense recall@10 dropped noticeably for one configuration, but `hit@5` on `golden` barely
   moved. Give two reasons, and say which result you would report to someone choosing the
   production index.

---

Solution notes: [solutions/54-vector-index-tuning.md](solutions/54-vector-index-tuning.md). Open them only after attempting the lab.
