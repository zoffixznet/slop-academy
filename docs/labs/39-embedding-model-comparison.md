# Lab 39: embedding models compared, one index per model

## Goal

Find out whether the default embedding model is the right one for this corpus. Build one
index per candidate model, each in its own data dir, and compare them on retrieval alone over
`golden` and `golden-hard`: `hit@5`, `recall@5` and `mrr` with paired differences against the
default, next to what each model costs (VRAM, ingest time, index size, query latency). End
with a recommendation you can defend from the numbers, including "keep the default" if that
is what they say.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Embedding and the
  vector store" and "Retrieval" under "Where this repo uses it", then "Common mistakes" and
  "How to debug it" for reading `./slop search --json` and the retrieval-only eval.
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "Where VRAM actually
  goes" and "The knobs and their trade-offs", for what a larger embedder costs next to the
  chat model.
- [LLM evals](../field-guide/evals.md): "Paired differences" and "Experiment records,
  `./slop eval list` and `./slop eval diff`", for comparing indexes on the same case ids.
- Reading guides: [the Qdrant client](../field-guide/reading-the-source/qdrant-client.md) and
  [the Ollama HTTP API](../field-guide/reading-the-source/ollama.md) (the `/api/embed` call).
- Failure mode [11, retrieval misses on multi-hop questions](../field-guide/failure-modes.md#11-retrieval-misses-on-multi-hop-questions).
- Design rationale: [hybrid retrieval with fusion](../design-rationale.md#hybrid-retrieval-with-fusion)
  (why a better embedder moves the fused ranking less than the dense one) and
  [the VRAM budget and derived model tags](../design-rationale.md#the-vram-budget-and-derived-model-tags).
- Related labs: [01](01-tune-chunking-and-recall.md) for the retrieval-only workflow and
  [12](12-vram-budget-bigger-model.md) for fitting a bigger model in the budget.

## Background

Retrieval is hybrid: a dense search over embeddings and a BM25 search over terms, fused by
rank with `rrf_fuse` (`src/slop_academy/store/retriever.py`). Only the dense half depends on
the embedding model, so a better embedder moves the fused ranking less than it moves dense
retrieval on its own. Every hit records both (`dense_rank` and `sparse_rank` on
`RetrievedChunk` in `src/slop_academy/schemas.py`), and `./slop search --json` prints them.

The default is `nomic-embed-text` through the derived tag in
`ollama/slop-nomic-embed-text.Modelfile`, which pins `num_ctx 2048` so its VRAM footprint is
small and predictable. Candidates that are worth a run: `qwen3-embedding:0.6b`, `bge-m3`,
`mxbai-embed-large`, `embeddinggemma` and `snowflake-arctic-embed2`. They differ in vector
size (768 or 1024 dimensions), context length, whether they expect task prefixes, and
footprint. A 0.6B embedder can need several times the VRAM of nomic: at `num_ctx 2048` the
Qwen3 one takes about 2.2 GB, which fits the 5 GB budget only while the chat model is
unloaded. Retrieval-only evals never load the chat model, which is what makes this lab cheap.

Prefixes matter and fail silently. `PREFIXES` and `prefixes_for()` in
`src/slop_academy/store/embeddings.py` add `search_document: ` / `search_query: ` for nomic,
an instruction for Qwen3, and the documented strings for EmbeddingGemma and mxbai. A model
with no entry gets none, which is right for `bge-m3` and wrong for any model whose card asks
for a prefix.

The collection remembers what built it: `VectorStore.ensure()` stores the embedder name and
the vector size in the collection metadata, and `VectorStore.check_embedder()` and
`check_dim()` (`src/slop_academy/store/qdrant.py`) refuse a search with a different model,
because vectors from two models are not comparable even when their sizes match. The error
names the model and size the index was built with, the configured one, and the ways out. The
first one is the setup this lab uses: one data dir per model. The second, `./slop ingest` in the
same data dir, drops the old index and rebuilds it, which is what you want after switching for
good and not what you want in the middle of a comparison. `./slop doctor` shows the same thing
as its "index embedder" line.

Ingest is the other cost. `./slop ingest --json` reports `timings` per phase (`load`,
`compare`, `embed`, `write`) and `seconds` in total; the `embed` phase is the model's.

## Where to work

- `ollama/`: a Modelfile per candidate, like `slop-nomic-embed-text.Modelfile`, pinning
  `num_ctx` and `num_gpu 99` so the footprint is the same on every call. `make models`
  creates every tag from the Modelfiles in that directory.
- `PREFIXES` in `src/slop_academy/store/embeddings.py`, for a candidate that needs task
  prefixes and is not listed. Read the model card; do not guess.
- A data dir per model. Link the corpus and the runs directory from the default data dir, so
  the corpus is not fetched again and every run lands where `./slop eval diff` can find it:

```sh
mkdir -p data-bge-m3
ln -s "$PWD/data/corpus" data-bge-m3/corpus
ln -s "$PWD/data/runs" data-bge-m3/runs
SLOP_DATA_DIR=data-bge-m3 SLOP_EMBED_MODEL=bge-m3 ./slop ingest --json
SLOP_DATA_DIR=data-bge-m3 SLOP_EMBED_MODEL=bge-m3 ./slop doctor
```

- `tests/test_lab_hooks_39_42.py` shows the mismatch errors, the doctor check and the ingest
  timings on fake encoders.

## Hints

- Run the default first and keep its run ids: it is the baseline every diff is against.
  Then add one model at a time. Unload the previous embedder (`ollama stop <tag>`) before the
  next one loads and check `./slop vram` with the candidate configured.
- Make the error happen once on purpose: point `SLOP_EMBED_MODEL` at a candidate without
  changing `SLOP_DATA_DIR` and run `./slop search`. Read what it tells you before you ingest
  anything, then decide where the new index goes.
- Check what each model's server context length does to long chunks. Code chunks (one per
  function or class) are the longest in the index; a model whose context is shorter than a
  chunk embeds a truncated chunk without any error.
- `golden` has 258 cases, so its intervals are narrow; `golden-hard` has 63 and its
  multi-hop `hm-` cases are the ones where `recall@5` (the share of the two chunks found)
  and `hit@5` (at least one found) part ways. Read both before calling a winner, and look at `mrr` for whether the
  right chunk moved up rather than just into the top five.
- The fused ranking hides some of the difference. For a few cases where two models disagree,
  compare `dense_rank` in `./slop search --json` under each model to see whether the dense
  half changed and BM25 masked it.
- `min_dense_score` (the weak-context floor in `src/slop_academy/config.py`) was set from
  nomic's cosine scores. Retrieval-only runs ignore it, but a full run with another model
  will refuse or answer differently because each model's scores sit in a different range.
  Measure that range with `./slop search` before a full eval.
- Index size: `du -sh data-<model>/qdrant`. Query latency: `duration_s` in each run's
  `report.json` divided by its case count, with the embedder already loaded.

## Eval command

```sh
./slop eval run --retrieval-only -d golden -x lab39-nomic-golden
./slop eval run --retrieval-only -d golden-hard -x lab39-nomic-hard
SLOP_DATA_DIR=data-bge-m3 SLOP_EMBED_MODEL=bge-m3 ./slop eval run --retrieval-only -d golden -x lab39-bge-m3-golden
SLOP_DATA_DIR=data-bge-m3 SLOP_EMBED_MODEL=bge-m3 ./slop eval run --retrieval-only -d golden-hard -x lab39-bge-m3-hard
./slop eval diff <lab39-nomic-golden run> <lab39-bge-m3-golden run>
./slop eval diff <lab39-nomic-hard run> <lab39-bge-m3-hard run>
./slop eval history -p lab39-
```

Success is a table with one row per model: vector size, VRAM from `ollama ps` with the model
loaded, ingest `embed` seconds, index size, mean query latency, and `hit@5`, `recall@5` and
`mrr` on both datasets with their paired differences against nomic. The settings section of
each `./slop eval diff` should show `embed_model` as the only change. Add one paragraph on
which model you would ship under the 5 GB budget, next to the 4B chat model, and why.

## Stretch goal

Matryoshka-trained models (Qwen3-Embedding, EmbeddingGemma) keep most of their quality when
their vectors are cut short. Add a setting that truncates every vector to its first N
dimensions and re-normalizes it (in `OllamaEncoder` or a wrapper encoder), build 256- and
512-dimensional indexes, and plot `recall@5` against index size. Then run the winning model
through a full `chain` eval on `golden-hard`, with `min_dense_score` re-set for it, to see
whether a retrieval gain survives into `coverage` and `faithfulness`.

## Checkpoint questions

1. Only the dense half of hybrid retrieval depends on the embedding model. Which numbers from
   `./slop search --json` show how much a new embedder moved the fused ranking, and why can
   `recall@5` barely move when dense retrieval improved?
2. Why does each candidate get its own data dir instead of a re-ingest in place, and what do
   `VectorStore.check_embedder()` and the "index embedder" line of `./slop doctor` protect you
   from?
3. A candidate gains 0.03 on `hit@5` with an interval that spans zero and needs 2 GB more
   VRAM. What do you recommend, and what would change your answer?

---

Solution notes: [solutions/39-embedding-model-comparison.md](solutions/39-embedding-model-comparison.md). Open them only after attempting the lab.
