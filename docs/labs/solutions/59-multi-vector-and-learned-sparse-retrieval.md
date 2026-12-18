# Lab 59 solution notes: multi-vector and learned sparse retrieval

Open this only after attempting [the lab](../59-multi-vector-and-learned-sparse-retrieval.md).

## Approach

Two legs, eight configs, three indexes, one encoding pass. The `colbert` leg wraps fastembed's
`answerdotai/answerai-colbert-small-v1` (96-dimensional token vectors, MaxSim in Qdrant) and
the `splade` leg wraps `prithivida/Splade_PP_en_v1` (learned sparse weights, no IDF modifier).
Each is a `VectorLeg` that loads its model on first use. The configs registered in
`VECTOR_CONFIGS` are the lab's table: `colbert` and `splade` fuse the leg with the dense and
BM25 pair, `colbert-only` and `splade-only` search the leg alone, `colbert-dense` and
`splade-dense` put the leg in BM25's place, and `all` fuses all four rankings.

The index built under `all` serves every one of those configs. That rests on a rule the
extension point gained: the store used to compare the config's *name* with the name the
collection was built under, so `colbert-only` could not search the `colbert` index the lab's
own hint says it should. A search now needs its config's legs present in the collection (`legs`
in the collection metadata), and an ingest still rebuilds unless the legs match exactly, since
it would write fewer vectors than the points have. So the measurement is one encoding pass over
the corpus and eight experiment names on one index, with the hybrid baseline on its own index
built the ordinary way.

Both models ran on the CPU for indexing (fastembed's default ONNX runtime) and for the query
side of every retrieval-only run; the GPU held only the Ollama embedder. Nothing in this lab
puts the two ONNX models on the card, so every ingest second below is CPU time and every
query millisecond includes a CPU encode of the question.

The encoding pass is separated from the ingest. `./slop ingest` under `all` works and is what
the lab's commands do, but it holds the embedder for the whole run while the two models spend
most of an hour on the CPU; `scripts/lab59_legs.py encode` reads the chunks back from the
hybrid index, encodes both legs once and saves them, and `build` copies the hybrid index's
dense and sparse vectors and payloads into a new data dir and writes the saved legs through
the same `VectorStore.ensure()` and `upsert()` an ingest uses. The result is the index `./slop
ingest` would have built under that config, with the same point ids and metadata, and the
chunks are identical across every index by construction (the `repo` source indexes the
checkout, so two ingests from different commits would differ).

## The code

### The legs

`src/slop_academy/store/late_interaction.py`:

```python
class ColbertLeg:
    name = "colbert"

    def __init__(self, model=COLBERT_SMALL, cache_dir=None, batch_size=16, threads=None): ...

    @property
    def dim(self) -> int:
        from fastembed import LateInteractionTextEmbedding
        for desc in LateInteractionTextEmbedding.list_supported_models():
            if desc["model"] == self.model:
                return int(desc["dim"])
        raise ConfigError(...)

    def params(self) -> models.VectorParams:
        return models.VectorParams(
            size=self.dim, distance=models.Distance.COSINE,
            multivector_config=models.MultiVectorConfig(
                comparator=models.MultiVectorComparator.MAX_SIM),
        )

    def load(self):
        if self._model is None:
            from fastembed import LateInteractionTextEmbedding
            self._model = LateInteractionTextEmbedding(
                self.model, cache_dir=fastembed_cache(self.cache_dir), threads=self.threads)
        return self._model

    def encode_documents(self, texts):
        return [np.asarray(v, dtype=np.float32)
                for v in self.load().embed(texts, batch_size=self.batch_size)]

    def encode_query(self, text):
        return np.asarray(next(iter(self.load().query_embed(text))), dtype=np.float32)
```

`params()` reads the vector size from fastembed's static model list, so creating the
collection never loads the model, and `load()` runs on the first encode, so a search under a
config that leaves the leg out never pays for it. The vectors are float32 arrays on purpose:
the corpus comes to over a hundred million floats, and as Python lists that is several
gigabytes before a single point is written. `LegVector` in `store/vectors.py` gained
`np.ndarray`, `leg_query()` calls `.tolist()` per point, and `leg_empty()` replaced the `if
not vector` check in `leg_search()`, which an array cannot answer.

`src/slop_academy/store/learned_sparse.py` is the same shape over `SparseTextEmbedding`:

```python
class SpladeLeg:
    name = "splade"

    def params(self) -> models.SparseVectorParams:
        return models.SparseVectorParams(modifier=models.Modifier.NONE)

    def encode_documents(self, texts):
        return [SparseVec(e.indices.tolist(), e.values.tolist())
                for e in self.load().embed(texts, batch_size=self.batch_size)]
```

`fastembed_cache()` in `store/embeddings.py` is the cache-dir rule `FastEmbedBM25` had inline
(`FASTEMBED_CACHE_PATH`, else the user's cache dir), shared by the three fastembed models.

### The configs

`src/slop_academy/store/vectors.py`:

```python
def _learned(name, legs, fuse):
    def build(settings):
        from .late_interaction import ColbertLeg
        from .learned_sparse import SpladeLeg
        builders = {COLBERT: ColbertLeg, SPLADE: SpladeLeg}
        return VectorConfig(name, tuple(builders[leg]() for leg in legs), fuse)
    return build

VECTOR_CONFIGS = {
    HYBRID: lambda settings: VectorConfig(HYBRID),
    COLBERT: _learned(COLBERT, (COLBERT,), None),
    "colbert-only": _learned("colbert-only", (COLBERT,), (COLBERT,)),
    "colbert-dense": _learned("colbert-dense", (COLBERT,), (DENSE, COLBERT)),
    SPLADE: _learned(SPLADE, (SPLADE,), None),
    "splade-only": _learned("splade-only", (SPLADE,), (SPLADE,)),
    "splade-dense": _learned("splade-dense", (SPLADE,), (DENSE, SPLADE)),
    "all": _learned("all", (COLBERT, SPLADE), None),
}
```

### Compatibility by legs, not by name

`VectorConfig.searchable_on()` and the store:

```python
# vectors.py
def searchable_on(self, built_legs) -> bool:
    return set(self.leg_names) <= set(built_legs)

# qdrant.py
def built_legs(self) -> list[str]:
    return [str(name) for name in self.meta().get("legs") or []]

def matches_build(self, embedder, chunking, dim=None) -> bool:
    ...
    return (meta.get("embed_model") == embedder
            and all(meta.get(k) == v for k, v in chunking.items())
            and set(self.built_legs()) == set(self.vectors.leg_names))

def check_vector_config(self) -> None:
    built_legs = self.built_legs()
    if self.vectors.searchable_on(built_legs):
        return
    missing = [name for name in self.vectors.leg_names if name not in built_legs]
    raise StoreMismatch(
        f"the vector store was built with the {self.built_vectors()} vector config "
        f"({', '.join(built_legs) or 'no extra legs'}), but SLOP_VECTOR_CONFIG is "
        f"{self.vectors.name}, which needs the {', '.join(missing)} leg(s)", hint=...)
```

`doctor._index_embedder_check()` applies the same rule (it builds `vector_config(settings)`,
which loads nothing, and reports the missing legs). A collection from before configs has no
`legs` key and counts as the hybrid pair, as before.

### Batched upsert

`VectorStore.upsert()` checks every vector count up front and then builds `PointStruct`s 128
at a time instead of all of them before the first write. The qdrant client converts an array
to a list of Python floats inside the model, so with the token vectors that is the difference
between a few hundred megabytes and several gigabytes of peak memory during an ingest.

### The script

`scripts/lab59_legs.py` has three subcommands. The diff of this solution is too large for
snippets to carry (two leg modules, the store and doctor changes, the tests and this script),
so the branch `solutions/lab-59` holds the full change:

```sh
uv run python scripts/lab59_legs.py encode --from data-hybrid --out lab59-legs.npz
uv run python scripts/lab59_legs.py build --from data-hybrid --legs lab59-legs.npz --config all --data-dir data-all
uv run python scripts/lab59_legs.py build --from data-hybrid --legs lab59-legs.npz --config colbert --data-dir data-colbert
uv run python scripts/lab59_legs.py build --from data-hybrid --legs lab59-legs.npz --config splade --data-dir data-splade
uv run python scripts/lab59_legs.py measure --data-dir data-all
```

`encode` writes the token vectors as one float32 array plus offsets (about half a gigabyte),
the sparse vectors as concatenated indices and values, and a `.json` next to it with the
per-leg timings and counts (the `embed:<leg>` numbers an ingest would report). `build` opens
the source collection, scrolls its points with vectors, and for each batch of 256 calls
`store.upsert(chunks, dense, sparse, {"colbert": ..., "splade": ...})` on a store made with
the target config; the target's metadata comes from `store.ensure()` with the source's
embedder, dimension and chunking. `measure` reports the data dir's `qdrant/` size on disk,
the seconds `QdrantClient(path=...)` takes to open the collection, and the process's resident
memory before and after.

Tests (`tests/test_vector_legs.py`, 11 tests) swap `fastembed.LateInteractionTextEmbedding`
and `fastembed.SparseTextEmbedding` for fakes with the real classes' shape (one row per token
and 32 per query; word-piece ids under the BERT vocabulary): `params()` of each leg, lazy
loading, the cache dir, the registry's legs and fuse lists, one in-memory index under `all`
searched under every config with the right legs queried and the sparse rank absent when not
fused, the refusal naming the missing leg without loading its model, the batched upsert with
array legs, and the doctor's verdicts. One slow test, skipped unless both models are already
in the fastembed cache, encodes three strings with the real models, checks unit token vectors
and the 32-row query, and compares a hand-computed MaxSim and sparse dot product with the
embedded store's `leg_search()` scores. Two of the lab's own tests changed with the
compatibility rule (`tests/test_lab_hooks_59.py`: the refusal now runs the other way round,
and the doctor accepts a config the index serves).

## Measurement

Every index holds the same 8800 chunks (485 documents of the default corpus, 1200-character
chunks with a 150-character overlap), the same `nomic-embed-text` dense vectors and the same
BM25 vectors; the three leg indexes were derived from the hybrid one as described above. The
numbers below were measured with other processes sharing the CPU, so the ingest seconds are
an upper bound on a quiet machine; the lab's own figures (64 ms and 280 ms per chunk for a
200-chunk sample on one idle CPU) are the lower one.

### Cost

| index (`SLOP_VECTOR_CONFIG` it was built under) | legs stored | ingest s per leg, full corpus (busy CPU) | ms per chunk, 200-chunk sample (quiet CPU) | query encode ms | on disk | open s | resident memory with it open |
|---|---|---|---|---|---|---|---|
| `hybrid` | dense + BM25 | 64 (embed, GPU) + 30 (write) | - | - | 81 MB | 0.8 | 450 MB |
| `colbert` | + colbert | 1071 | 63 | 9 | 1236 MB | 14.4 | 6.8 GB |
| `splade` | + splade | 4439 | 214 | 24 | 98 MB | 1.0 | 570 MB |
| `all` | + colbert + splade | 1071 + 4439 | 63 + 214 | 9 + 24 | 1251 MB | 16.4 | 7.0 GB |

Disk is the data dir's `qdrant/`; open seconds and resident memory are from `measure`
(`QdrantClient(path=...)` on the collection, `VmRSS` after minus before). The "busy CPU"
seconds are the wall-clock of one `encode` over 8800 chunks while other processes shared the
machine; the quiet-CPU sample is 200 chunks taken every 44th, average 831 characters, batch
size 16, which reproduces the lab's own sample within a few percent for ColBERT and runs
faster for SPLADE. SPLADE's encoder peaks near 7 GB of resident memory at batch size 16
(the vocabulary-wide logits of a batch), and the ColBERT index's 6.8 GB is mostly not the
vectors (see Gotchas).

Encoding ran on the CPU for both models, with fastembed's default ONNX runtime, one process
with the runtime's default thread count. The embedder ran on the GPU for the dense vectors
and for every query. The "ingest s" figures are what `timings["embed:<leg>"]` reports for a
full ingest; the hybrid row's 64 s is the embedder plus BM25, and the 30 s write is for the
pair alone. Token vectors per chunk: mean 158, maximum 390 (1,390,805 in total, 96 floats
each). Nonzero SPLADE weights per chunk: mean 143, maximum 308 (1,262,216 in total; BM25 has
about 50). On the fixture corpus (37 chunks) a plain `./slop ingest` under `all` reported
`embed` 2.0 s, `embed:colbert` 3.4 s and `embed:splade` 9.3 s, model loads included, which is
the product path the script replaces for the full corpus.

### Retrieval

Retrieval-only runs, top-k 5, fetch-k 20, every row paired with `./slop eval diff` against the
hybrid baseline on the same case ids (B minus A, 95% paired bootstrap intervals; `./slop eval
history -p lab59-` lists every run). The settings section of each diff showed `vector_config`
as the only change.

`golden` (254 cases with expected sources). Baseline `lab59-hybrid`: hit@5 0.87 [0.83, 0.91],
recall@5 0.86 [0.82, 0.90], MRR 0.73 [0.68, 0.78].

| experiment | fused | hit@5 | recall@5 | MRR | cases gained / lost (hit@5) | query p50 ms (leg) |
|---|---|---|---|---|---|---|
| `lab59-colbert` | dense + BM25 + colbert | 0.878 (+0.008 [-0.016, +0.032]) | 0.870 (+0.010 [-0.014, +0.034]) | **0.750 (+0.020 [+0.001, +0.037])** | 6 / 4 | 923 (colbert 787) |
| `lab59-colbert-only` | colbert | 0.858 (-0.012 [-0.055, +0.032]) | 0.850 (-0.010 [-0.051, +0.032]) | 0.732 (+0.002 [-0.034, +0.038]) | 13 / 16 | 830 (colbert 781) |
| `lab59-colbert-dense` | dense + colbert | 0.854 (-0.016 [-0.047, +0.016]) | 0.847 (-0.014 [-0.043, +0.016]) | 0.713 (-0.017 [-0.043, +0.009]) | 6 / 10 | 794 (colbert 749) |
| `lab59-splade` | dense + BM25 + splade | 0.858 (-0.012 [-0.039, +0.012]) | 0.850 (-0.010 [-0.035, +0.014]) | 0.714 (-0.016 [-0.040, +0.006]) | 4 / 7 | 426 (splade 223) |
| `lab59-splade-only` | splade | **0.795 (-0.075 [-0.118, -0.032])** | **0.789 (-0.071 [-0.116, -0.029])** | **0.643 (-0.087 [-0.130, -0.047])** | 8 / 27 | 491 (splade 443) |
| `lab59-splade-dense` | dense + splade | **0.831 (-0.039 [-0.075, -0.004])** | 0.825 (-0.035 [-0.073, +0.000]) | **0.694 (-0.036 [-0.068, -0.005])** | 6 / 16 | 507 (splade 459) |
| `lab59-all` | dense + BM25 + colbert + splade | 0.858 (-0.012 [-0.043, +0.016]) | 0.850 (-0.010 [-0.039, +0.020]) | 0.733 (+0.003 [-0.022, +0.029]) | 6 / 9 | 1196 (colbert 757, splade 237) |

Bold marks an interval that excludes zero. The query column is the median `ms` of the
`retrieval` log record over the run's 254 queries (embedder call, every leg's encode and
search, fusion) with the median `leg_ms` of the extra legs in brackets; the hybrid baseline's
own median was 388 ms, but it ran while the leg encoding was using every core, so the fairer
bound on the pair's cost is the `colbert-only` row, where everything but ColBERT is the
embedder call plus the dense scan: about 50 ms.

`golden-hard` (51 cases with expected sources). Baseline `lab59-hybrid-hard`: hit@5 0.73
[0.61, 0.84], recall@5 0.50 [0.40, 0.61], MRR 0.52 [0.41, 0.63].

| experiment | fused | hit@5 | recall@5 | MRR | cases gained / lost (hit@5) | query p50 ms (leg) |
|---|---|---|---|---|---|---|
| `lab59-colbert-hard` | dense + BM25 + colbert | 0.667 (-0.059 [-0.137, +0.020]) | 0.451 (-0.049 [-0.108, +0.000]) | 0.504 (-0.017 [-0.073, +0.043]) | 1 / 4 | 1506 (colbert 1119) |
| `lab59-colbert-only-hard` | colbert | 0.706 (-0.020 [-0.137, +0.098]) | 0.451 (-0.049 [-0.128, +0.039]) | 0.475 (-0.046 [-0.157, +0.071]) | 4 / 5 | 1040 (colbert 901) |
| `lab59-colbert-dense-hard` | dense + colbert | 0.804 (+0.078 [-0.020, +0.176]) | 0.500 (+0.000 [-0.069, +0.059]) | 0.538 (+0.017 [-0.055, +0.093]) | 5 / 1 | 1044 (colbert 910) |
| `lab59-splade-hard` | dense + BM25 + splade | 0.706 (-0.020 [-0.078, +0.039]) | 0.441 (-0.059 [-0.118, +0.000]) | 0.532 (+0.011 [-0.047, +0.072]) | 1 / 2 | 664 (splade 327) |
| `lab59-splade-only-hard` | splade | 0.627 (-0.098 [-0.216, +0.039]) | **0.363 (-0.137 [-0.235, -0.039])** | 0.439 (-0.082 [-0.189, +0.028]) | 3 / 8 | 514 (splade 329) |
| `lab59-splade-dense-hard` | dense + splade | 0.765 (+0.039 [-0.039, +0.118]) | 0.451 (-0.049 [-0.118, +0.010]) | 0.528 (+0.007 [-0.076, +0.089]) | 3 / 1 | 510 (splade 335) |
| `lab59-all-hard` | dense + BM25 + colbert + splade | 0.667 (-0.059 [-0.137, +0.020]) | 0.431 (-0.069 [-0.137, +0.000]) | 0.523 (+0.002 [-0.063, +0.069]) | 1 / 4 | 1601 (colbert 923, splade 351) |

The ColBERT scan is slower on this set (900 to 1100 ms against 750 to 790 on `golden`):
fastembed keeps query tokens beyond the 32-token padding, the hard questions are long, and
MaxSim's cost grows with the number of query vectors.

### Reading it

- **Fused with the pair, ColBERT is the only leg that moves anything, and barely.** On
  `golden` it lifts MRR by 0.02 [+0.00, +0.04], an interval that just excludes zero, while
  `hit@5` and `recall@5` do not move detectably (six cases gained, four lost). On
  `golden-hard` the same config is 0.06 worse on `hit@5` with an interval that includes zero
  and loses four cases for one. The cost of that MRR point is the whole right half of the cost
  table: fifteen times the index on disk, seven gigabytes resident in every process that opens
  it, fifteen seconds to open it, and 750 to 1100 ms more per query.
- **Alone, neither leg beats the pair.** `colbert-only` is within noise of the hybrid pair on
  both sets, with the most churn of any row (13 gained, 16 lost on `golden`): it finds
  different chunks, not better ones. `splade-only` is clearly worse on `golden` (0.075 of
  `hit@5`, 27 cases lost against 8 gained) and on `golden-hard`'s recall. The lost cases are
  the identifier questions the lab predicted: `OLLAMA_KV_CACHE_TYPE`, `before_tool_callback`,
  `interrupt_before` are one BM25 token each and six to nine word pieces for SPLADE, and the
  expansion terms pull in every chunk about caches, callbacks and interrupts.
- **In BM25's place, worse.** `splade-dense` loses 0.04 of `hit@5` on `golden` with an
  interval that excludes zero; `colbert-dense` loses the same within noise. On `golden-hard`
  `colbert-dense` is the one row with a positive sign that looks like a signal, +0.078 of
  `hit@5` with five cases gained and one lost, but 51 cases put the interval at [-0.02,
  +0.18]; it is the configuration to re-test when the hard set is larger, not a result.
- **All four legs: no detectable difference from the pair on either set,** at three times the
  latency. RRF gives every leg one vote, so two learned legs that agree with each other on a
  wrong chunk outvote the pair that agreed on the right one; `all` loses `lc-12`, `pai-04`
  and `adk-24` the same way `splade` and `colbert` do separately.
- **The flips are not random.** `repo-05` and `fg-19` are gained by every configuration and
  `repo-06` and `adk-24` lost by every one: chunks where the pair and the learned legs rank
  different near-duplicates of the same section first, which `hit@5` scores by path and
  heading. Those four cases are the first thing to look at in `./slop search` under each config
  before trusting any row above by more than its interval.

### What I would ship

The hybrid pair, unchanged. On this corpus (API documentation and source, where the
questions name identifiers and the chunks are short) the one statistically visible gain is
two MRR points from fusing ColBERT with the pair on the easy set, against a 1.2 GB index that
needs 7 GB of RAM and a second per query in the embedded store, and no gain on the hard set.
SPLADE buys nothing fused and costs retrieval alone; its hour of CPU per ingest is the most
expensive leg for the least return. "Keep the hybrid pair" is what the table says.

Where the answer changes: a corpus ten times the size does not change the quality side (the
legs are per-chunk representations; what they add or lose per question stays), but it takes
the embedded store off the table, since 70 GB of resident memory is not a workstation index,
and makes ColBERT a server question (HNSW over token vectors, originals on disk, quantized
token vectors, or MaxSim as a reranker over a dense prefetch). A server with the multivectors
on disk makes the leg cheap to hold and expensive per query the other way round: the scan
becomes a few hundred candidate rescorings instead of 8800, so the 800 ms falls to tens of
milliseconds, and the index cost moves from RAM to disk. A GPU for the query side removes the
24 ms SPLADE and 9 ms ColBERT encodes, which are not where the time goes here; it would matter
for the ingest (ten minutes and an hour of CPU) and for the stretch goal's on-the-fly
reranking, where twenty document encodes per question are the cost. And a corpus of prose
questions rather than identifiers (support tickets, long-form articles) is where SPLADE's
expansion and ColBERT's phrase matching have their published wins; `golden-hard`'s
`colbert-dense` row is the hint that multi-hop, descriptive questions are where to look.

### Checkpoint questions, briefly

1. One pair: 32 query vectors against 300 chunk vectors of 96 floats is a 32 x 300 matrix
   of dot products, 921,600 multiplications, then a row-wise maximum and a sum. The embedded
   store does that for every point: 8800 chunks of 158 tokens on average is about 4.3 billion
   multiplications per query, as one NumPy matrix product per point inside a Python loop,
   which is where the per-leg latency in the table comes from. A server with HNSW over the
   multivectors visits a few hundred candidates instead of every point, and with the originals
   on disk it reads only those candidates' rows for the rescoring, so the scan cost is replaced
   by graph traversal plus a few hundred small matrix products.
2. Learned weights carry term importance learned from relevance judgements rather than from
   counts (a rare token that never helps retrieval gets a low weight), and expansion terms the
   text never contained. The IDF modifier is right for BM25 because its stored values are term
   frequencies and the rarity factor is applied at query time; applied to SPLADE it multiplies
   a weight that already encodes rarity by rarity again. `OLLAMA_KV_CACHE_TYPE` becomes word
   pieces (`oll`, `##ama`, `_`, `k`, `##v`, `_`, `cache`, `_`, `type`), so under SPLADE it
   soft-matches any chunk about caches and types, where BM25 matched the whole identifier or
   nothing.
3. RRF scores rank positions, not scores. A leg that ranks the expected chunk first on its own
   contributes 1/61 to it; if the pair ranks it outside their top 20 and ranks five other chunks
   in both of their lists, those chunks collect two terms each and overtake it, so the fused top
   5 loses what the leg found. The numbers that show it are `recall@5` under `<leg>-only`
   against `<leg>`, and the `leg_ranks` of the cases that flipped: the expected chunk with
   `colbert#1` and no `dense#` or `sparse#`. The first thing to change is `fuse` (drop the leg
   that disagrees, or run the leg in BM25's place); a larger `fetch_k` only helps when the pair
   had the chunk just outside the pool; changing the leg is last.

## Gotchas

- **The extension point once compared config names, not legs.** `check_vector_config()` and
  `matches_build()` as the lab first shipped them compared `vector_config` in the collection
  metadata with the config's name, so `colbert-only` could not search the `colbert` index even
  though the lab's hint says one ingest serves both. The store now has the rule:
  `VectorConfig.searchable_on()` (every leg the config queries is in the collection's `legs`),
  `VectorStore.built_legs()`, `check_vector_config()` naming the missing legs,
  `matches_build()` comparing leg sets, the same rule in `doctor._index_embedder_check()`, and
  two tests in `tests/test_lab_hooks_59.py` turned round to match (the refusal now runs from a
  hybrid index to a config with legs). A collection may hold more legs than a config fuses; an
  ingest still rebuilds unless the leg sets are equal.
- **Half a gigabyte is the arithmetic, not the index.** The embedded store persists each point
  as a pickled `PointStruct`, whose multivector is a list of lists of Python floats (about nine
  bytes per float in the pickle), and loads it back with `np.array(vector)`, which makes
  float64 arrays. Disk and resident memory for the ColBERT leg are therefore around twice the
  float32 figure (see the cost table), and opening the collection means unpickling every
  point. A server stores float32 and can quantize; the embedded store does neither.
- **Arrays in, lists out.** `PointStruct` accepts a NumPy array for a named vector and converts
  it to a list inside the model, so handing arrays to the client does not avoid the Python
  floats, it only delays them until the point is built. That is why `upsert()` builds 128
  points at a time; before the change, 8800 points with their token vectors existed at once.
  And `if not vector` on an array raises, which is what `leg_empty()` is for.
- **Faking fastembed needs `list_supported_models()`.** Creating a `QdrantClient` calls
  `SparseTextEmbedding.list_supported_models()` through the client's fastembed integration,
  so a fake class standing in for fastembed's in a test must carry that classmethod or every
  test that opens a client fails far from the leg under test.
- **One process per embedded data dir.** The embedded store refuses a second process
  (`StoreLocked`), so the `encode` subcommand reads the chunks, closes the client and only
  then starts encoding, which lets eval runs use the hybrid index during the hour the models
  take. A Qdrant server (`make qdrant-up`, `SLOP_QDRANT_URL`) removes the restriction and is
  what the stretch goal's two-stage query needs anyway.
- **Timings depend on who else has the CPU.** The ONNX runtime takes every core by default; the
  per-chunk figures above were taken while other work shared the machine and came out at
  roughly double the lab's idle-CPU sample. Time a sample on a quiet machine before planning
  an ingest around the numbers, and set `threads=` on the leg when the ingest must leave cores
  for something else.

## What to try next

- The stretch goal: the same ColBERT model as a `Reranker` over the fused `fetch_k`
  candidates, encoding twenty chunks per question instead of nine thousand at ingest. With the
  leg's query encode at tens of milliseconds and documents at about a hundred, a question
  would cost two to three seconds of CPU and no index at all; the question is whether MaxSim
  over the pair's candidates recovers what the indexed leg found.
- Pool the token vectors (cluster neighbouring tokens, keep the centroids) to half and a
  quarter and plot `recall@5` against index size; the MaxSim scan time falls with the same
  factor.
- A Qdrant server with the multivector leg: HNSW over the token vectors, the originals on disk,
  and the two-stage form (`Prefetch` by the dense vector, rescore by MaxSim in one
  `query_points`), timed against the embedded scan.
- `colbert-ir/colbertv2.0` (128 dimensions, four times the model) and the GPU build
  (`fastembed-gpu`, `cuda=True`, beside the embedder in the budget) to see how much of the
  ingest hour is the small model and how much the CPU.
- Weighted fusion: RRF gives every leg one vote, so `all` lets two learned legs outvote the
  pair. A per-leg weight on the reciprocal rank, or dropping the weakest leg per dataset, is
  the cheap next experiment on the same index.

## Changelog

- 2026-11-18: the rule that a search needs its config's legs in the collection is described
  as part of the store, where it now lives, instead of as a change to carry over from the
  branch. No figure changed.
