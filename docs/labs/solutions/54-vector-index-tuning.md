# Lab 54 solution notes: vector index tuning

Open this only after attempting [the lab](../54-vector-index-tuning.md).

## Approach

One ingest into a Qdrant server, then everything else from the stored vectors. `slop ingest`
with `SLOP_QDRANT_URL` set builds the `docs` collection (8731 chunks, 768 dimensions) with
Qdrant's defaults; a script copies it once per configuration into `docs-<name>` (vectors,
payloads and the collection metadata, so the eval accepts each copy) and measures every copy
with the same 321 query vectors: the `golden` and `golden-hard` questions, embedded once
through the runtime's dense encoder and cached in a JSON file. Only that embedding step and the
eval runs need the GPU; building and measuring collections is CPU work.

The ground truth is a brute-force search in NumPy over the vectors read back from `docs`, not
`exact=True`. That removes any question about what the server's exact search does on a
quantized collection, and it makes recall tie-aware: a returned point counts when its true
score reaches the k-th best, so two identical chunks trading places is not a miss (the index
holds four duplicate vectors, and one query has a tie at its 10th place). Recall is reported at
10 (what the lab asks) and at 20, which is `fetch_k`: the depth the dense leg actually feeds
into fusion.

The first measurement decided the shape of the rest. With Qdrant's defaults the server builds
no graph at all for this index, so `m` and `hnsw_ef` change nothing. Every graph configuration
in the sweep therefore lowers `indexing_threshold` and `full_scan_threshold`, which the
settings did not expose, so they became settings too, next to the rescoring and oversampling
the lab asks for. A production index of this size would not lower them: an exhaustive scan of
27 MB of vectors takes about half a millisecond on the server, which is the point of the
defaults.

## The code

### Settings and `IndexParams`

`src/slop_academy/config.py`, next to the existing five:

```python
qdrant_indexing_threshold: int | None = Field(None, ge=0)
qdrant_full_scan_threshold: int | None = Field(None, ge=10)
qdrant_segments: int | None = Field(None, ge=1)
...
qdrant_rescore: bool | None = None
qdrant_oversampling: float | None = Field(None, ge=1.0)
```

`ge=10` on the full-scan threshold is the server's own rule (it answers 422 below 10 KB).
`qdrant_rescore` is a tri-state on purpose: unset leaves the server's default, which differs
between scalar and binary quantization (see Gotchas).

`src/slop_academy/store/qdrant.py`: `IndexParams` grows the same five fields and
`from_settings()` copies them across. The build-time ones go into the configs `ensure()`
already passes to `create_collection`, plus one new one:

```python
def hnsw_config(self) -> models.HnswConfigDiff | None:
    if self.hnsw_m is None and self.hnsw_ef_construct is None and self.full_scan_threshold is None:
        return None
    return models.HnswConfigDiff(
        m=self.hnsw_m, ef_construct=self.hnsw_ef_construct,
        full_scan_threshold=self.full_scan_threshold,
    )

def optimizers_config(self) -> models.OptimizersConfigDiff | None:
    if self.indexing_threshold is None and self.segments is None:
        return None
    return models.OptimizersConfigDiff(
        indexing_threshold=self.indexing_threshold, default_segment_number=self.segments
    )

def search_params(self) -> models.SearchParams | None:
    quantization = None
    if self.rescore is not None or self.oversampling is not None:
        quantization = models.QuantizationSearchParams(
            rescore=self.rescore, oversampling=self.oversampling
        )
    if self.hnsw_ef is None and not self.exact and quantization is None:
        return None
    return models.SearchParams(hnsw_ef=self.hnsw_ef, exact=self.exact, quantization=quantization)
```

and in `VectorStore.ensure()`, one more keyword on `create_collection`:
`optimizers_config=self.index.optimizers_config()`. The embedded store still drops all of it.

`src/slop_academy/evals/experiments.py`: add `"collection"` and the eleven `qdrant_*` index
settings to `SETTING_KEYS`. Without that, two runs against `docs` and `docs-m4` record
identical settings and `slop eval diff` has nothing to show under "Settings that differ".
(`qdrant_url` stays out: the allowlist test refuses anything that looks like a URL or key.)

Tests (`tests/test_lab_hooks_52_54.py`): rescoring and oversampling from the environment become
`QuantizationSearchParams`, and `rescore=False` is kept as an explicit setting rather than
dropped; the thresholds and segment count land in `HnswConfigDiff` and `OptimizersConfigDiff`
and leave the search params alone; out-of-range values are refused; the recording client sees
`optimizers_config` in `create_collection`; experiment records carry the collection name and
index settings.

### The sweep script

Neither the script nor the extra settings this section describes (`qdrant_indexing_threshold`,
`qdrant_full_scan_threshold`, `qdrant_segments`, `qdrant_rescore`, `qdrant_oversampling`,
the matching `IndexParams` fields and the `optimizers_config` keyword) are in the repository:
`config.py` on master has the five existing Qdrant settings only, and there is no
`solutions/lab-54` branch. The snippets below are the record of the solution.

`scripts/lab54_index_sweep.py` has three subcommands: `embed` (under the GPU, writes the
query vectors), `sweep` (the real index) and `memory` (synthetic collections). The parts that
matter:

Copying a collection through the runtime's own `ensure()`, so the copy has both named vectors,
the payload indexes and the metadata `check_embedder()` and `check_dim()` compare:

```python
def copy_collection(srv, source, target, params: IndexParams) -> int:
    client = srv.client
    meta = dict(client.get_collection(source).config.metadata or {})
    store = VectorStore(client, target, params)
    chunking = {k: v for k, v in meta.items() if k not in ("embed_model", "dim")}
    store.ensure(meta["dim"], meta["embed_model"], chunking)
    offset = None
    while True:
        points, offset = client.scroll(source, limit=256, offset=offset,
                                       with_payload=True, with_vectors=True)
        client.upsert(target, wait=True, points=[
            models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points])
        if offset is None:
            break
```

The configurations, each a build plus the searches measured on it:

```python
GRAPH = {"indexing_threshold": 1, "full_scan_threshold": 10}  # 0 would turn indexing off
EFS = [4, 8, 16, 32, 64, 128]
CONFIGS = {
    "default": (IndexParams(), [IndexParams(), IndexParams(hnsw_ef=4)]),
    "m4-default": (IndexParams(hnsw_m=4), [IndexParams(), IndexParams(hnsw_ef=4)]),
    **{f"m{m}": (IndexParams(hnsw_m=m, **GRAPH),
                 [IndexParams(), *(IndexParams(hnsw_ef=ef) for ef in EFS)])
       for m in (4, 8, 16, 32)},
    "scalar": (IndexParams(quantization="scalar", **GRAPH),
               [IndexParams(), IndexParams(rescore=False), IndexParams(rescore=True),
                IndexParams(rescore=True, oversampling=2), IndexParams(exact=True)]),
    "binary": (IndexParams(quantization="binary", **GRAPH),
               [IndexParams(), IndexParams(rescore=False), IndexParams(rescore=True),
                *(IndexParams(rescore=True, oversampling=o) for o in (2, 4, 8)),
                IndexParams(exact=True)]),
}
```

Ground truth and tie-aware recall:

```python
class Truth:
    def __init__(self, ids, data, queries):  # data: the stored vectors, rows normalized
        self.row = {pid: i for i, pid in enumerate(ids)}
        qs = np.asarray(queries, dtype=np.float32)
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)
        self.scores = qs @ data.T
        self.kth = {k: -np.sort(-self.scores, axis=1)[:, k - 1] for k in (10, 20)}

    def recall(self, qi, ids, k):
        floor = self.kth[k][qi] - 1e-5
        return float(sum(self.scores[qi, self.row[pid]] >= floor for pid in ids[:k])) / k
```

Each query goes through the client's own REST call one level down, which keeps the server's
`time` next to the client-side time:

```python
api = client._client.http.search_api
request = models.QueryRequest(query=vector, using="dense", limit=20, params=p.search_params())
start = time.perf_counter()
res = api.query_points(collection, query_request=request)
took = time.perf_counter() - start  # res.time is the server's own seconds
```

Waiting for the index reads telemetry, because the collection-level count cannot tell you
(Gotchas). `GET /telemetry?details_level=10` lists every segment with
`info.vector_data.dense.num_indexed_vectors` and `config.vector_data.dense.index.type`
(`plain` or `hnsw`). The script waits for status green and, when a graph is expected, for the
dense indexed count to stop changing for five one-second polls.

Memory comes from the server's files, by part: `docker exec <container> find
/qdrant/storage/collections/<name>/0/segments -type f -printf '%s %P\n'`, summed into
`vector_index-dense/` (the graph), `vector_storage-dense/` files with `quantized` in the path
(the quantized copy), the rest of `vector_storage-dense/` (the originals) and everything else.
With the default storage each part is held in RAM or mapped into it, so the file sizes are the
memory the collection asks for. Read them twice, five seconds apart, and keep the read when they
agree. The `memory` subcommand also records the server process's `VmRSS` before and after each
build (from `/proc/$(pidof qdrant)/status`; pid 1 in the image is the entrypoint script).

Commands, against a server on its default port:

```sh
make qdrant-up
export SLOP_QDRANT_URL=http://localhost:6333
slop ingest
uv run python scripts/lab54_index_sweep.py embed --out lab54-queries.json   # needs the embedder
uv run python scripts/lab54_index_sweep.py sweep --queries lab54-queries.json --drop --out lab54-sweep.json
uv run python scripts/lab54_index_sweep.py memory --queries lab54-queries.json --points 100000
SLOP_QDRANT_EXACT=true slop eval run -d golden --retrieval-only -x lab54-exact
SLOP_COLLECTION=docs-m4 SLOP_QDRANT_HNSW_EF=8 slop eval run -d golden --retrieval-only -x lab54-m4-ef8
SLOP_COLLECTION=docs-binary SLOP_QDRANT_RESCORE=false slop eval run -d golden --retrieval-only -x lab54-binary
SLOP_COLLECTION=docs-binary SLOP_QDRANT_RESCORE=true SLOP_QDRANT_OVERSAMPLING=4 \
  slop eval run -d golden --retrieval-only -x lab54-binary-os4
slop eval diff <lab54-exact run> <lab54-binary run>
```

The `sweep` and `memory` subcommands take `--container` (default `slop-qdrant`, the name
`make qdrant-up` gives it) for the file sizes and RSS, and `--only <config>...` to rebuild a
subset.

## Measurement

### The sweep on the real index

8731 points, 768 dimensions, 321 queries, two rounds each for latency (642 timed queries per
row). Recall against the brute-force truth; latency in milliseconds at the client (REST over
loopback) and as reported by the server; sizes in MB from the segment files. Qdrant 1.19.1.
Searches use limit 20.

| configuration | search | recall@10 | recall@20 | queries < 1 | p50 / p95 ms | server p50 / p95 ms | vectors / graph / quantized MB |
|---|---|---|---|---|---|---|---|
| `docs`, exhaustive | `exact` | 1.000 | 1.000 | 0 | 1.77 / 2.65 | 0.45 / 0.81 | (no graph) |
| defaults (`m=16`) | default | 1.000 | 1.000 | 0 | 1.71 / 2.52 | 0.43 / 0.70 | 276.8 / 0 / 0 |
| defaults, `m=4` | `hnsw_ef=4` | 1.000 | 1.000 | 0 | 1.73 / 2.65 | 0.44 / 0.72 | 276.8 / 0 / 0 |
| `m=4`, graph | default | 0.999 | 0.999 | 2 | 1.53 / 2.37 | 0.32 / 0.58 | 27.9 / 0.33 / 0 |
| `m=4`, graph | `hnsw_ef=8` | 0.953 | 0.945 | 85 | 1.39 / 2.12 | 0.19 / 0.49 | |
| `m=4`, graph | `hnsw_ef=32` | 0.984 | 0.984 | 34 | 1.40 / 2.47 | 0.23 / 0.54 | |
| `m=4`, graph | `hnsw_ef=128` | 1.000 | 0.999 | 1 | 1.52 / 2.41 | 0.36 / 0.66 | |
| `m=8`, graph | `hnsw_ef=8` | 0.981 | 0.978 | 43 | 1.29 / 2.15 | 0.18 / 0.42 | 27.9 / 0.37 / 0 |
| `m=8`, graph | `hnsw_ef=32` | 0.998 | 0.998 | 7 | 1.42 / 2.32 | 0.26 / 0.57 | |
| `m=16`, graph | `hnsw_ef=4` | 0.989 | 0.987 | 31 | 1.37 / 2.15 | 0.22 / 0.50 | 27.9 / 0.38 / 0 |
| `m=16`, graph | `hnsw_ef=8` | 0.990 | 0.988 | 29 | 2.06 / 3.05 | 0.25 / 0.53 | |
| `m=16`, graph | `hnsw_ef=32` | 0.999 | 0.999 | 3 | 2.44 / 3.33 | 0.39 / 0.71 | |
| `m=16`, graph | default | 1.000 | 1.000 | 0 | 1.51 / 2.40 | 0.40 / 0.71 | |
| `m=16`, graph | `exact` | 1.000 | 1.000 | 0 | 3.72 / 4.95 | 0.77 / 1.17 | |
| `m=32`, graph | `hnsw_ef=8` | 0.991 | 0.990 | 26 | 1.66 / 2.74 | 0.25 / 0.50 | 27.9 / 0.40 / 0 |
| `m=32`, graph | `hnsw_ef=32` | 0.998 | 0.999 | 5 | 2.20 / 3.18 | 0.36 / 0.70 | |
| int8, graph | default (no rescoring) | 0.971 | 0.975 | 92 | 1.29 / 2.18 | 0.24 / 0.49 | 27.9 / 0.38 / 6.74 |
| int8, graph | `rescore` | 1.000 | 1.000 | 0 | 2.46 / 4.23 | 0.36 / 1.97 | |
| int8, graph | `exact` | 1.000 | 1.000 | 0 | 1.73 / 2.63 | 0.48 / 0.73 | |
| binary, graph | `rescore=false` | 0.603 | 0.617 | 321 | 1.43 / 2.32 | 0.26 / 0.60 | 27.9 / 0.40 / 0.84 |
| binary, graph | default (rescoring) | 0.988 | 0.962 | 29 | 1.56 / 2.70 | 0.33 / 1.51 | |
| binary, graph | `rescore`, `oversampling=2` | 0.997 | 0.990 | 6 | 1.46 / 2.28 | 0.30 / 0.69 | |
| binary, graph | `rescore`, `oversampling=4` | 0.999 | 0.998 | 2 | 1.50 / 2.41 | 0.28 / 0.61 | |
| binary, graph | `rescore`, `oversampling=8` | 1.000 | 1.000 | 0 | 1.51 / 2.53 | 0.32 / 0.68 | |
| binary, graph | `exact` | 1.000 | 1.000 | 0 | 1.79 / 2.65 | 0.45 / 0.81 | |

(The full output has every `hnsw_ef` from 4 to 128 for each `m`; the rows left out sit on the
same curves. A second run of the sweep over the same collections reproduced every recall
figure to four decimals: a built graph searches deterministically.)

Reading it:

- **Recall.** The curve bends where the lab said it would, at small `m` and small `hnsw_ef`:
  `m=4` at `hnsw_ef` 4 or 8 loses about one true top-10 neighbour in twenty and 85 of 321
  queries miss at least one. From `m=8` with `hnsw_ef=32` up, recall is 0.998 or better; at the
  defaults (`m=16`, search `ef` at its default) it is 1.000. `hnsw_ef` 4 and 8 give almost the
  same recall at every `m`, consistent with the search keeping at least `limit` (20)
  candidates whatever `hnsw_ef` says.
- **Latency.** Nothing in this table is a latency result. Every client p50 is 1.3 to 3.7 ms,
  of which the server accounts for 0.2 to 0.8; the graph saves at most a quarter of a
  millisecond of server time against the exhaustive scan, and the spread between rows of the
  same configuration measured twice is about as large as the spread between configurations.
  A recall-against-latency plot of these rows is a vertical line.
- **Memory.** Expected and measured agree for the vectors (8731 x 768 x 4 = 26.8 MB against
  27.9 MB of files), int8 (6.7 MB against 6.74) and binary (0.84 against 0.84). The graph does
  not: the estimate of `2 x m x 4` bytes per point says 0.28 MB at `m=4` and 2.2 MB at `m=32`,
  the files hold 0.33 and 0.40 MB. Qdrant 1.19 writes the links compressed
  (`links_compressed.bin`), so the graph barely grows with `m`. Quantization adds its copy on
  top of the originals; nothing in the default storage removes them from RAM.

### The memory slope: 100,000 synthetic points

The real vectors plus noisy copies (Gaussian noise, sigma 0.02 per dimension, renormalized),
dense only. At this size the segments pass the default thresholds, so the defaults build a
graph without any threshold changes (seven of eight segments; the eighth, appendable, stays a
plain scan). One build per configuration, measured, then dropped.

| configuration | search | recall@10 | recall@20 | server p50 ms | vectors / graph / quantized MB (expected) | RSS before, after MB |
|---|---|---|---|---|---|---|
| float, defaults | default | 1.000 | 1.000 | 0.95 | 333.5 / 1.5 / 0 (307.2 / 12.8 / 0) | 304, 561 |
| float, `m=4` | default | 0.961 | 0.946 | 0.57 | 333.5 / 1.2 / 0 (307.2 / 3.2 / 0) | 236, 531 |
| int8 | default | 0.970 | 0.968 | 0.61 | 333.5 / 1.5 / 75.1 (307.2 / 12.8 / 76.8) | 207, 589 |
| binary | default (rescoring) | 0.981 | 0.952 | 0.31 | 333.5 / 2.2 / 42.9 (307.2 / 12.8 / 9.6) | 253, 556 |
| binary | `rescore`, `oversampling=4` | 0.997 | 0.994 | 0.37 | | |
| binary, originals on disk | default | 0.966 | 0.921 | 1.05 | | 206, 424 |
| binary, originals on disk | `rescore`, `oversampling=4` | 0.994 | 0.992 | 0.94 | | |

What it shows:

- At 100,000 points the default configuration (`m=16`, `ef_construct=100`) still finds the
  true top 10 every time; recall starts to fall only at `m=4`, as on the small index. Finding
  where the defaults themselves start to lose recall needs a larger collection than this.
- Binary quantization with rescoring and `oversampling=4` is the best recall-per-server-time
  configuration here (0.997 at 0.37 ms against 1.000 at 0.95 ms for floats), and the smallest
  quantized copy. Its measured size, 42.9 MB, is four times the 9.6 MB of one bit per
  dimension; at 8731 points the binary file matched the arithmetic exactly. I did not find out
  where the extra comes from.
- The RSS numbers are the weakest in the set. The server maps vector files rather than
  allocating them, the "before" reading carries whatever the previous, dropped collection left
  resident (206 to 304 MB), and the "after" depends on how many pages the 321 queries touched.
  Only one comparison is clear enough to state: putting the originals on disk
  (`VectorParams(on_disk=True)`, quantized copy pinned with `always_ram=True`) grew RSS by 218
  MB against 257 to 382 MB for the in-RAM builds, and tripled the server time (1.05 against
  0.31 ms), because rescoring now reads originals from the page cache. That is the trade the
  memory saving of quantization actually depends on.

### End to end on `golden`

Retrieval-only runs over the full golden set (254 cases with expected sources, top-k 5,
fetch-k 20), all against the same server, each paired with `slop eval diff` against
`lab54-exact` (run `20261029-152505-retrieval@k5-golden`: `docs` with `SLOP_QDRANT_EXACT=true`;
hit@5 0.87 [0.83, 0.91], recall@5 0.86 [0.82, 0.90], MRR 0.73 [0.69, 0.78]). B minus A, paired,
95% intervals:

| experiment | collection and search | dense recall@20 | hit@5 | recall@5 | MRR |
|---|---|---|---|---|---|
| `lab54-default` | `docs`, defaults (no graph) | 1.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| `lab54-m4-ef8` | `docs-m4`, `hnsw_ef=8` | 0.945 | -0.008 [-0.020, +0.000] | -0.008 [-0.020, +0.000] | -0.016 [-0.034, -0.001] |
| `lab54-scalar` | `docs-scalar`, `rescore=false` | 0.975 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.005 [-0.013, +0.002] |
| `lab54-binary` | `docs-binary`, `rescore=false` | 0.617 | -0.055 [-0.091, -0.028] | -0.055 [-0.091, -0.028] | -0.051 [-0.076, -0.027] |
| `lab54-binary-os4` | `docs-binary`, `rescore`, `oversampling=4` | 0.998 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

(Dense recall@20 is the sweep's figure over all 321 queries, golden and golden-hard.)

- The defaults are the exhaustive search: no case changed, as the sweep predicted.
- `m=4, hnsw_ef=8` drops 5.5% of the dense top 20 and costs two hits (no detectable
  difference in `hit@5`) and nine rank changes, enough for MRR's interval to just exclude
  zero: 0.016 worse.
- int8 without rescoring loses 2.5% of the dense top 20 and moves four ranks; no detectable
  difference anywhere.
- Binary without rescoring loses 38% of the dense top 20 and costs 5.5 points of `hit@5`
  (15 cases lost, one gained) and 5 points of MRR, both clearly worse. With rescoring and
  `oversampling=4` the eval cannot tell it from the exhaustive search.

The end-to-end losses are an order of magnitude smaller than the dense ones, for three
reasons. Fusion: the sparse leg finds most expected chunks on its own (these are API docs
full of exact identifiers), so a chunk the dense leg drops often still reaches the top 5
through BM25. Relevance: a dense miss costs something only when the missed chunk is the
expected one and the sparse leg does not rank it either; most of the true top 20 are near
neighbours that were never going to be in the fused top 5. And the metric is coarse: one expected source per case, binary per case, 254 cases, so a 5% dense
loss shows up as two flipped cases. The configuration I would choose for this corpus is the
default with no graph at all; for a production index at a size where the graph matters, `m=16`
with `hnsw_ef` 64 or more, or binary with rescoring and oversampling 4 and the originals
on disk when RAM is the constraint (quantization alone keeps the originals in RAM).

### Checkpoint questions, briefly

1. Qdrant's defaults left the ingested index in eight segments of about 1100 points (3.4 MB
   of vectors each), every one under the 10,000 KB `indexing_threshold`, so no segment had a
   graph and every search was a full scan: `m` was stored and never used. Lowering
   `indexing_threshold` to 1 KB and `full_scan_threshold` to 10 KB (the minimum) gave seven of
   eight segments a graph; then `m=4` with a small `hnsw_ef` measurably lost recall.
2. Rescoring re-ranks the candidates the quantized search returned using the original
   vectors; it cannot add a candidate the binary search never found. On this index binary
   with rescoring (0.988 at 10, 0.962 at 20) beats int8 without rescoring at 10 (0.971) and
   loses to it at 20 (0.975), which is the depth that matters for fusion. Add oversampling:
   at 2 binary is at 0.990 at depth 20, at 8 it is exact.
3. See the end-to-end section: the hybrid fusion lets the sparse leg supply the chunk the dense
   leg missed, and `hit@5` asks only whether one expected chunk is in the fused top 5, so a
   dense miss of any other neighbour costs nothing. To someone choosing the production
   index I would report the dense recall at `fetch_k` against an exhaustive search, measured
   at production size, with the end-to-end numbers as the check that it matters.

## Gotchas

- **No graph with the defaults, and the obvious check says otherwise.** `get_collection()`
  reported `indexed_vectors_count: 8731` (every point) on the default collection, which has no
  dense graph at all: the count includes the sparse vectors, whose inverted index counts as
  indexed. Per-segment telemetry (`vector_data.dense.num_indexed_vectors`, `index.type`) is
  the reliable reading. Qdrant 1.19.1 reports an `indexing_threshold` of 10,000 KB in the
  collection's `optimizer_config`; read it there rather than from documentation, which has
  quoted 20,000.
- **The thresholds have edges.** `indexing_threshold: 0` switches indexing off instead of
  indexing everything, so the smallest useful value is 1. `full_scan_threshold` below 10 is
  refused with a 422.
- **One segment stays plain.** The appendable segment the optimizer keeps for new writes is
  never indexed while it is under the threshold. A wait that requires every dense vector in a
  graph hangs forever; wait for the count to stop changing instead.
- **Green is not finished on disk.** Right after the collection turned green the 100,000-point
  float build showed 1.1 GB of vector files, three times its size: the optimizer had not yet
  deleted the segments it replaced. And an unoptimized collection is large anyway: the default
  `docs` copy, eight appendable segments, holds 277 MB of preallocated vector files for 27 MB
  of vectors.
- **The transport can hide the index.** My first timing loop posted JSON with a bare
  `httpx.Client` and measured a flat 43 ms per query on every configuration, against about
  3 ms through `qdrant-client` on the same server and the same request. A fixed floor of about
  40 ms is the signature of delayed ACKs meeting a request written in two pieces; I did not
  chase the cause and timed through the client's own transport instead. Always look at the
  server's `time` next to the client's.
- **Defaults differ by quantization type.** With no `rescore` given, int8 searches did not
  rescore (identical to `rescore=false`, 0.971) and binary searches did (identical to
  `rescore=true`, 0.988). Set it explicitly in every row you compare.
- **`exact=True` on a quantized collection was exact here.** The lab's warning did not
  reproduce on 1.19.1: `exact=True` on the int8 and binary copies matched the brute-force
  truth at 1.000. A brute-force truth outside the server still costs ten lines and settles the
  question for any version.
- **Copies keep the point ids.** `copy_collection()` upserts with the source ids, so recall can
  compare ids across collections directly; ids generated afresh would need the payload's `id`
  instead.

## What to try next

- A larger collection (a million synthetic points) to find where the default `m=16` and
  default search `ef` first lose recall, and whether `hnsw_ef=64` buys it back.
- The same sweep with a `source` filter (the stretch goal's second half): Qdrant switches
  between the graph and a payload-index scan by the filter's estimated cardinality against
  `full_scan_threshold`, so filtered recall and latency move with the threshold, not with `m`.
- Several builds per configuration with different insertion orders, to put an interval on the
  graph's recall instead of one number per build.
- `on_disk` for the graph and the originals together with binary quantization, measured with
  a cold page cache (drop caches between runs), which is where the RAM saving costs latency.
- gRPC (`prefer_grpc=True`) for the client timings, to take more of the transport out.
