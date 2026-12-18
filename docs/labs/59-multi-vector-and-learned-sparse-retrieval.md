# Lab 59: multi-vector and learned sparse retrieval

## Goal

Put two newer kinds of vector beside the hybrid pair and find out what they buy on this
corpus. A ColBERT-style late-interaction leg stores one small vector per token and scores a
chunk by MaxSim; a SPLADE leg stores a learned sparse vector whose weights come from a model
rather than from term counts. Build one index per configuration (the hybrid baseline, each new
leg alone, each beside the pair, and all of them fused), measure retrieval on `golden` and
`golden-hard` (`hit@5`, `recall@5`, `mrr`, as paired differences against the baseline), and
next to the quality numbers the costs: index size on disk and in memory, ingest time per leg,
and query latency per leg. End with a recommendation you can defend from the table, including
"keep the hybrid pair" if that is what the numbers say.

## Time and requirements

- About 5 hours hands-on. Unattended time is about 1.5 hours in total, mostly CPU: with
  fastembed's default ONNX runtime on the CPU, the small ColBERT encodes the default corpus
  (about 9,000 chunks) in roughly 10 minutes and SPLADE++ in roughly 40, one process each, so
  plan the six indexes around something else. About half an hour of it is GPU: the Ollama embedder at
  each ingest and for the query side of every retrieval-only run.
- GPU: the budgeted embedding model only. Retrieval-only evals never load the chat model. The
  two fastembed models run on the CPU unless you install the GPU build in the lab's own
  environment (`fastembed-gpu`, then `cuda=True` on the model), where their weights (about 130
  MB and 530 MB) plus the ONNX runtime's workspace fit beside the embedder inside the 5 GB
  budget, but not beside the chat model as well. Say in your notes which placement each number
  was measured with: a CPU-encoded index is the same index, but its ingest time is not.
- Dependencies: `fastembed==0.9.1` is already installed and ships
  `LateInteractionTextEmbedding` (`answerdotai/answerai-colbert-small-v1`, 96 dimensions, and
  `colbert-ir/colbertv2.0`, 128) and `SparseTextEmbedding` (`prithivida/Splade_PP_en_v1`).
  The models download once from Hugging Face into `~/.cache/fastembed` (or
  `FASTEMBED_CACHE_PATH`) when you pass the cache dir the way `FastEmbedBM25` does; a model
  built without one uses fastembed's own default under the system temp dir, which is cleared
  on reboot. Nothing goes into the main dependency list. `fastembed-gpu` cannot go into an
  optional extra: it installs beside `fastembed` and `onnxruntime` rather than replacing them,
  and ONNX Runtime's CPU and CUDA packages both provide the `onnxruntime` module, so only one
  of them may be in an environment. To try the GPU, build a separate environment from the
  lock and swap the two packages there, then run `.venv-gpu/bin/slop` from the checkout:

  ```sh
  uv venv .venv-gpu
  uv pip install --python .venv-gpu -r <(uv export --frozen --no-dev --no-hashes)
  uv pip uninstall --python .venv-gpu fastembed onnxruntime
  uv pip install --python .venv-gpu fastembed-gpu==0.9.1
  ```

  The CUDA build of ONNX Runtime needs the CUDA and cuDNN libraries it was built against.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Embedding and the
  vector store" and "Retrieval" under "Where this repo uses it", then "Common mistakes" and
  "How to debug it" for reading `./slop search --json` and the retrieval-only eval.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md#multi-vector-and-learned-sparse-retrieval):
  "Multi-vector and learned sparse retrieval", for what late interaction and learned sparse
  vectors are, how Qdrant stores them, what they cost at this corpus size and the vector
  config that carries them here.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md#vector-index-tuning):
  "Vector index tuning", "The scale question" paragraph, for the arithmetic of the dense index
  you are putting a twenty-times-larger one next to.
- [LLM evals](../field-guide/evals.md): "Evaluators" (what `hit@5`, `recall@5` and `mrr`
  measure), "Paired differences" and
  "Experiment records, `slop eval list` and `slop eval diff`", for comparing indexes on the
  same case ids.
- Reading guide: [the Qdrant client](../field-guide/reading-the-source/qdrant-client.md),
  items 2 (the vector and sparse vector parameters), 4 (how the embedded store holds vectors)
  and 6 (the distance code), and question 5 (its memory at scale).
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "Where VRAM
  actually goes" and "How to measure it", if you put the ONNX models on the GPU.
- Failure mode [11, retrieval misses on multi-hop questions](../field-guide/failure-modes.md#11-retrieval-misses-on-multi-hop-questions):
  `golden-hard` is where a second representation of each chunk has the most room to help.
- Design rationale: [hybrid retrieval with fusion](../design-rationale.md#hybrid-retrieval-with-fusion),
  for why a leg that is better alone can move the fused ranking less than expected.
- Related labs: [39](39-embedding-model-comparison.md) for the one-index-per-configuration
  setup this lab reuses, [54](54-vector-index-tuning.md) for the dense index's own knobs, and
  [02](02-cross-encoder-reranker.md) for the reranker hook the stretch goal uses.

## Background

The hybrid pair compresses each chunk twice: a single 768-dimensional vector from the
embedder, and a bag of term weights from BM25. Two things are lost. The dense vector averages a
whole chunk into one point, so a chunk that answers the question in one sentence and talks
about something else in five scores like the something else. The sparse vector knows only the
exact tokens, so `interrupt_before` and "pausing before a node" never meet.

Late interaction keeps one vector per token instead of one per chunk. ColBERT encodes a query
into about 32 token vectors and a chunk into as many as it has tokens, and scores the pair
with MaxSim: for each query token, the best match among the chunk's tokens, summed. The chunk
is never averaged, which is what makes the method strong on long or mixed chunks and on
questions that hinge on one phrase. The price is the index: with the small ColBERT this lab
starts from, an average chunk of this corpus is about 160 token vectors of 96 floats, about 60
KB in float32 against 3 KB for the dense vector, so the multivectors of the whole corpus come
to roughly half a gigabyte where the dense vectors are 27 MB. Qdrant stores them as a
multivector (`MultiVectorConfig` with the `max_sim` comparator) and compares a query's vectors
with every stored token vector of a candidate.

Learned sparse retrieval keeps the sparse shape and changes where the weights come from.
SPLADE runs a BERT-sized model over the text and produces, for the whole vocabulary of word
pieces, a weight that is the model's estimate of how much each piece matters for retrieval,
including pieces that are not in the text at all (expansion). Only the nonzero entries are
stored: about 140 per chunk here, against about 50 for BM25. The weights already carry the
model's notion of term importance, so Qdrant must not apply its IDF modifier on top. Query and
document go through the same model; a query comes out with about 30 nonzero pieces. The cost
is encoding: a 110M-parameter model per chunk, roughly four times the small ColBERT's.

Neither replaces the pair by decree. Each is one more ranked list for `rrf_fuse`
(`src/slop_academy/store/retriever.py`), and the question this lab answers is which lists,
fused, retrieve best on this corpus per megabyte and per millisecond. The measurement is the
same retrieval-only loop as lab 39: `golden` (258 cases) and `golden-hard` (63, scoped to five
sources) scored on the first retrieval, no chat model involved, and the paired difference
against the hybrid baseline on the same case ids.

## Where to work

- The vector config: `VectorLeg`, `VectorConfig` and `VECTOR_CONFIGS` in
  `src/slop_academy/store/vectors.py`. A leg is a named vector with its Qdrant parameters
  (`params()`) and an encoder for documents and queries; a config is a tuple of legs plus
  `fuse`, the legs whose rankings the search fuses. Only `hybrid` is registered.
  `SLOP_VECTOR_CONFIG` (`Settings.vector_config` in `src/slop_academy/config.py`) selects a
  config by name, and `vector_config()` builds it from the settings.
- What the config drives, so you do not have to: `VectorStore.ensure()` in
  `src/slop_academy/store/qdrant.py` creates every leg's named vector from its `params()`,
  `upsert()` writes them, `leg_search()` queries one, and the collection's metadata records
  the config and its legs (`built_vectors()`, `built_legs()`), so a search whose config needs
  a leg the collection lacks raises `StoreMismatch` (`check_vector_config()`), a collection
  with more legs than a config queries serves it, and an ingest under a config with other
  legs rebuilds. `ingest_documents()`
  in `src/slop_academy/store/ingest.py` encodes each leg and times it (`timings["embed:<leg>"]`).
  `Retriever._search()` fuses whatever the config names and records each leg's rank on
  `RetrievedChunk.leg_ranks` (`src/slop_academy/schemas.py`); `./slop search` prints them and the
  `retrieval` log record carries `leg_ms` per leg.
- Your legs: a module of your own in `src/slop_academy/store/` (say `late_interaction.py` and
  `learned_sparse.py`) with a ColBERT leg over `LateInteractionTextEmbedding` and a SPLADE leg
  over `SparseTextEmbedding`. Decide the cache dir the way `FastEmbedBM25` in
  `src/slop_academy/store/embeddings.py` does, the batch size, the thread count, and whether
  the model is loaded lazily (a `./slop search` that never touches a leg should not load it).
- Your configs: entries in `VECTOR_CONFIGS` for each configuration you measure, named so the
  experiment names read well (`colbert`, `splade`, `colbert-only`, ...), with `fuse` doing
  the "alone" and "instead of BM25" variants. Each index lives in its own data dir, as in lab
  39, with `corpus` linked from the default one.
- Tests: a leg's `params()` (the multivector comparator, the sparse modifier), the config's
  registration, and the leg's encoders against a fake fastembed model object injected in place
  of the real one, so the unit suite never downloads anything. One slow, cache-gated test may
  run the real small model on three strings.

## Hints

- The leg sees exactly what the embedder sees: `_embed_text()` in
  `src/slop_academy/store/ingest.py` puts `title > heading` above the chunk. Count the tokens
  that come out of each model before you trust the 512-token truncation: the average chunk
  here is around 160 word pieces and the longest around 320, so nothing is cut, but a bigger
  `SLOP_CHUNK_SIZE` would change that silently.
- fastembed pads every ColBERT query to 32 tokens with `[MASK]` on purpose (query
  augmentation; `MIN_QUERY_LENGTH` in `fastembed/late_interaction/colbert.py`). Leave it. A
  query that is shorter is not cheaper, and a longer one is kept up to the 512-token limit
  documents have.
- `Modifier.NONE` for SPLADE, `Modifier.IDF` for BM25. Applying IDF to learned weights
  double-counts rarity; check the first few `leg_search()` scores by hand against a dot product
  of the two sparse vectors.
- Measure the index three ways: the data dir's size on disk, the process's resident memory
  with the collection open (the embedded store loads every vector into NumPy arrays at open and
  pickles them into `storage.sqlite`), and the count of stored token vectors (sum the lengths
  of what the leg produced). Compare each with the dense leg's 27 MB. Opening a half-gigabyte
  collection takes seconds; note that time too.
- Latency per leg is in the log: `./slop --verbose search "<query>"` prints the `retrieval` record
  with `ms` and `leg_ms`. The embedded store's MaxSim is a matrix product per candidate, so it
  scales with the collection and with the number of query tokens; the sparse legs are inverted
  index lookups. Warm the models before timing (the first call loads them).
- Build a leg once and let the config choose. `fuse=("colbert",)` measures the leg alone on the
  same index that `fuse=None` measures fused, so one ingest serves two experiments; the dense
  leg is still queried for the refusal floor, which costs one embedder call you can subtract.
- The pool is `fetch_k` (20) per leg. A leg whose top 20 is good but whose top 5 is not can
  still lift the fusion; a leg whose top 5 is good but whose next 15 are noise can lower it.
  Read `leg_ranks` on the cases that flipped in `./slop eval diff` before you blame a model.
- The runs of each data dir live under its own `runs/`. Link or copy the run directories into
  one `runs/` before `./slop eval diff`, or keep every retrieval-only run in the default data dir
  by pointing only `SLOP_QDRANT_URL` elsewhere (a Qdrant server, one collection per config).
- Exact identifiers are where the three legs disagree most. Try `./slop search` on
  `OLLAMA_KV_CACHE_TYPE`, `before_tool_callback` and `interrupt_before` under each config and
  look at which leg put the right chunk where: SPLADE sees word pieces (`kv`, `##_`, `cache`),
  BM25 sees the whole token, ColBERT sees both and the context.
- Expect small differences. With 258 cases a two-point change in `hit@5` has an interval that
  crosses zero; `recall@5` on `golden-hard` and the per-case flips are where the story is, and
  "no measurable gain for twenty times the index" is a result worth writing down.

## Eval command

```sh
./slop eval run -d golden --retrieval-only -x lab59-hybrid --note "baseline, dense + BM25"
./slop eval run -d golden-hard --retrieval-only -x lab59-hybrid-hard
SLOP_DATA_DIR=data-colbert SLOP_VECTOR_CONFIG=colbert ./slop ingest
SLOP_DATA_DIR=data-colbert SLOP_VECTOR_CONFIG=colbert ./slop eval run -d golden --retrieval-only -x lab59-colbert
SLOP_DATA_DIR=data-colbert SLOP_VECTOR_CONFIG=colbert-only ./slop eval run -d golden --retrieval-only -x lab59-colbert-only
SLOP_DATA_DIR=data-colbert SLOP_VECTOR_CONFIG=colbert ./slop eval run -d golden-hard --retrieval-only -x lab59-colbert-hard
SLOP_DATA_DIR=data-splade SLOP_VECTOR_CONFIG=splade ./slop ingest
SLOP_DATA_DIR=data-splade SLOP_VECTOR_CONFIG=splade ./slop eval run -d golden --retrieval-only -x lab59-splade
SLOP_DATA_DIR=data-splade SLOP_VECTOR_CONFIG=splade ./slop eval run -d golden-hard --retrieval-only -x lab59-splade-hard
./slop eval diff <lab59-hybrid run> <lab59-colbert run>
./slop eval diff <lab59-hybrid-hard run> <lab59-splade-hard run>
./slop eval history -p lab59-
```

Success is a table with one row per configuration: the legs fused, `hit@5`, `recall@5` and
`mrr` on both datasets with the paired difference against `lab59-hybrid`, ingest seconds per
leg (and the placement, CPU or GPU, they were measured with), index size on disk and resident
memory, and query latency per leg. The settings section of each `./slop eval diff` should show
`vector_config` as the only change. Add one paragraph on which configuration you would ship
for this corpus and why, and one on where the answer would change (a corpus ten times the
size, a server with the multivectors on disk, a GPU for the query side).

## Stretch goal

Late interaction without the index. Implement the `Reranker` protocol
(`src/slop_academy/store/retriever.py`) with the same ColBERT model: encode the query once,
encode the `fetch_k` fused candidates on the fly, score them with MaxSim in NumPy and reorder.
The index stays 27 MB and the model runs on twenty chunks per question instead of nine
thousand at ingest. Measure it against the indexed leg on both datasets and in latency per
query. Then shrink the indexed leg: pool each chunk's token vectors (cluster neighbouring
tokens and keep the centroids) to half and to a quarter, and plot `recall@5` against index
size. If a Qdrant server is up (`make qdrant-up`), try the two-stage form in one
`query_points` call: a dense `Prefetch` of a few hundred candidates rescored by the
multivector, and compare its latency with the embedded store's full MaxSim scan.

## Checkpoint questions

1. A chunk of 300 tokens and a query of 32 tokens. Count the floating-point multiplications
   MaxSim spends on that one pair with the 96-dimensional model, then estimate what the
   embedded store does for a query over the whole corpus, and say what a server changes with
   HNSW over multivectors and with the originals on disk.
2. SPLADE and BM25 both produce a sparse vector over tokens. Name two things the learned
   weights carry that the counts do not, explain why the IDF modifier is wrong for one and
   right for the other, and say what happens to `OLLAMA_KV_CACHE_TYPE` under a word-piece
   vocabulary.
3. A leg scores better than the hybrid pair on its own and worse once fused with it. Using
   `leg_ranks` and the `fetch_k` pool, explain how that can happen, which number in your
   table shows it, and what you would change: the config's `fuse`, `fetch_k`, or the leg.

---

Solution notes: [solutions/59-multi-vector-and-learned-sparse-retrieval.md](solutions/59-multi-vector-and-learned-sparse-retrieval.md). Open them only after attempting the lab.
