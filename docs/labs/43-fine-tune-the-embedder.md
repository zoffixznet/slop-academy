# Lab 43: fine-tune the embedding model on this corpus

## Goal

Make dense retrieval better for this corpus by training the embedder on it, and prove the gain
on questions the model never saw. Build training pairs (question, the chunk that answers it)
from the golden set and from synthetic paraphrases, fine-tune a small embedding model with
sentence-transformers inside the VRAM budget (or on the CPU, for a small enough model), serve
it to the app, build its index in its own data dir, and compare it with the base embedder on
retrieval alone over held-out `golden` cases and all of `golden-hard`.

## Before you start

- Do [lab 39](39-embedding-model-comparison.md) first, or at least its "Where to work"
  section: this lab uses the same one-index-per-model setup and the same retrieval-only
  comparison, with one more candidate that you made yourself.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Embedding and the
  vector store" and "Retrieval" under "Where this repo uses it", then "How to debug it".
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "Where VRAM actually
  goes" and "The knobs and their trade-offs". Training needs memory for gradients and
  optimizer state on top of the weights, so the inference numbers on that page are a floor.
- [LLM evals](../field-guide/evals.md): "Datasets", "Paired differences" and "How eval cases
  are reviewed". The last one matters here: training on eval questions turns an eval into a
  memory test unless you split first.
- Reading guides: [the Qdrant client](../field-guide/reading-the-source/qdrant-client.md) and
  [the Ollama HTTP API](../field-guide/reading-the-source/ollama.md) (`/api/embed`, and
  `/api/create` if you serve the model through Ollama).
- Failure mode [11, retrieval misses on multi-hop questions](../field-guide/failure-modes.md#11-retrieval-misses-on-multi-hop-questions).
- Design rationale: [hybrid retrieval with fusion](../design-rationale.md#hybrid-retrieval-with-fusion)
  and [the VRAM budget and derived model tags](../design-rationale.md#the-vram-budget-and-derived-model-tags).
- [Fine-tuning](../field-guide/fine-tuning.md): "What training memory is made of" and "The
  pipeline, end to end" (the GGUF and Modelfile route works for an embedder too).
- Related labs: [01](01-tune-chunking-and-recall.md) for the retrieval-only loop and
  [27](27-semantic-caching.md) for the paraphrase set.

## Background

A general embedding model has never seen this corpus's vocabulary used the way this corpus
uses it: "interrupt" in LangGraph, "callback" in ADK, "output validator" in PydanticAI. A few
hundred (question, passage) pairs from the corpus itself can pull those questions toward the
right chunks. The usual recipe is contrastive: `MultipleNegativesRankingLoss` in
sentence-transformers treats every other passage in the batch as a negative, so the pairs are
all you need, and larger batches give more negatives. Hard negatives (a passage that looks
right and is not, such as the sibling section of the same page) teach more per pair than
random ones; `sentence_transformers.util.mine_hard_negatives` finds them with the base model.

The pairs come from three places already in the repo:

- The golden set. Each case has a question and `expected_sources` (source, path and a heading
  prefix). `ExpectedSource.matches()` in `src/slop_academy/evals/datasets.py` is the same test
  the retrieval metrics use, and `VectorStore.all_chunks()` in
  `src/slop_academy/store/qdrant.py` lists every indexed chunk, so the positives are the chunks
  your current index already has.
- Paraphrases. `evals/datasets/cache-paraphrases.yaml` (lab 27) rewords sixteen golden
  questions; the `cp-` cases keep their seed's expected sources.
- Synthetic questions. `./slop eval synth` samples chunks and has the chat model write a question
  for each one, saved next to the excerpt it came from. A draft is a ready-made pair, and
  `--seed` gives you a different sample each time. Read a few: a question the excerpt does not
  answer is a wrong pair.

The trap is the eval. Golden cases you train on can no longer measure the model: it has seen
those exact questions next to those exact chunks. Split before you train. `golden-hard` is
never training data. For `golden`, keep a held-out part, and decide whether the split is by
case or by document: two questions about the same section on both sides of a split measure
memory of the section, not generalisation.

Serving the model is the other half. The app takes its dense encoder from a provider registry:
`DENSE_PROVIDERS` in `src/slop_academy/store/embeddings.py`, selected by
`SLOP_EMBED_PROVIDER` (default `ollama`). There are two ways in:

- **An in-process provider.** Register a factory that loads your model directory with
  sentence-transformers and returns an object with `name`, `embed_documents()` and
  `embed_query()`. The `name` is what the index records (`<provider>:<model>`, see
  `encoder_name()`), and every search compares it with the index, so a model trained further
  or saved elsewhere cannot silently query an index built by another.
- **A derived Ollama tag.** Convert the model to GGUF with llama.cpp's converter (it supports
  BERT-style and Nomic-BERT embedders), write a Modelfile that points `FROM` at the file and
  pins `num_ctx` as the others in `ollama/` do, and `ollama create` it. The app then talks to
  it like any other tag. A tag whose name contains `nomic-embed-text` gets nomic's task
  prefixes from `prefixes_for()`, which is right only if you trained with those prefixes.

Either way the index refuses the new model until you build an index for it: `check_embedder()`
compares names, and `check_dim()` compares vector sizes when you change the base model (768 for
nomic, 384 for most small models). Read the error the first time instead of re-ingesting over
your baseline index; it names both models and suggests a data dir per model.

## Where to work

- A training script of your own (a `finetune_embedder.py` under `scripts/`, say) that writes the
  pairs, trains and saves a model directory under your data dir (models are not committed).
  sentence-transformers and PyTorch are not dependencies of the app; add them as a dependency
  group (`uv add --group finetune sentence-transformers`, then `uv sync --group finetune`) so
  `uv sync` does not remove them.
- `DENSE_PROVIDERS` in `src/slop_academy/store/embeddings.py`, for the in-process route, or a
  new Modelfile in `ollama/`, for the Ollama route.
- `PREFIXES` in the same file. Whatever prefixes the model was trained with must be the ones
  the app adds at query and document time.
- A data dir for the tuned model, with the corpus and the runs linked from the default one as
  in lab 39:

```sh
mkdir -p data-tuned
ln -s "$PWD/data/corpus" data-tuned/corpus
ln -s "$PWD/data/runs" data-tuned/runs
SLOP_DATA_DIR=data-tuned SLOP_EMBED_PROVIDER=tuned SLOP_EMBED_MODEL=data/models/nomic-ft ./slop ingest --json
SLOP_DATA_DIR=data-tuned SLOP_EMBED_PROVIDER=tuned SLOP_EMBED_MODEL=data/models/nomic-ft ./slop doctor
```

- `tests/test_lab_hooks_43_45.py` registers a fake provider, builds and queries an index with
  it, and shows the mismatch an index built by the base model raises.

## Hints

- Write the split down as a dataset file, not a list in your head: a `golden-heldout.yaml`
  with the held-out cases (in your data dir, or in `evals/datasets/` if you mean to keep it),
  so `./slop eval run -d <path>` measures exactly those cases before and after.
- Start from the model you serve today. nomic-embed-text's weights are on Hugging Face as
  `nomic-ai/nomic-embed-text-v1.5` (it needs `trust_remote_code=True`) and expect the
  `search_query: ` and `search_document: ` prefixes; train with them. For the CPU route, a
  model around 30M parameters trains on a few hundred pairs in minutes.
- Memory: the weights, their gradients and the AdamW state are about four copies of the model
  in fp32, plus activations that grow with batch size and sequence length. Unload the chat
  model (`ollama stop`), use bf16 or fp16, cap `max_seq_length` near your chunk length, and if
  the batch does not fit, `CachedMultipleNegativesRankingLoss` keeps a large batch of
  negatives at a small memory cost. Watch `nvidia-smi` during the first steps, not after.
- One or two epochs over a few hundred pairs is plenty. Many more and the model starts to
  forget what it knew; the held-out cases and `golden-hard` tell you when.
- Normalise the output vectors. The store uses cosine distance, and a model trained with a
  dot-product loss can produce vectors of uneven length.
- Fine-tuning moves the dense half only. Look at `dense_rank` in `./slop search --json` for a few
  held-out questions under both models before you read the fused metrics.
- The experiment record keeps `SLOP_EMBED_MODEL` but not the provider; say which provider and
  which training run in `--note`.

## Eval command

```sh
./slop eval run --retrieval-only -d golden-heldout.yaml -x lab43-base-heldout
./slop eval run --retrieval-only -d golden-hard -x lab43-base-hard
SLOP_DATA_DIR=data-tuned SLOP_EMBED_PROVIDER=tuned SLOP_EMBED_MODEL=data/models/nomic-ft ./slop eval run --retrieval-only -d golden-heldout.yaml -x lab43-tuned-heldout --note "MNRL, 2 epochs, 640 pairs"
SLOP_DATA_DIR=data-tuned SLOP_EMBED_PROVIDER=tuned SLOP_EMBED_MODEL=data/models/nomic-ft ./slop eval run --retrieval-only -d golden-hard -x lab43-tuned-hard
./slop eval diff <lab43-base-heldout run> <lab43-tuned-heldout run>
./slop eval diff <lab43-base-hard run> <lab43-tuned-hard run>
./slop eval history -p lab43-
```

Success is a paired difference on `hit@5`, `recall@5` and `mrr` for the held-out cases and for
`golden-hard`, against the base embedder in its own index, with the settings section of each
diff showing only `embed_model` changed. Next to it: how many pairs of each kind you trained
on, the split rule, the training time and peak memory, and the run on the training cases too,
so the gap between seen and unseen questions is on the page. A model that gains on the
training cases and not on the held-out ones has memorised; report that as the result if it is
the result.

## Stretch goal

Add hard negatives mined with the base model and train again; compare the two tuned models on
the same held-out cases. Then take the better one through a full `chain` eval on
`golden-hard`, with `min_dense_score` re-measured for it (fine-tuning moves the whole score
distribution), to see whether a retrieval gain reaches `coverage` and `faithfulness`.

## Checkpoint questions

1. Why is a gain measured on the golden cases you trained on worthless, and what does a split
   by document protect against that a split by case does not?
2. You re-ingest with the tuned model in the default data dir. What do `check_embedder()` and
   `check_dim()` say, and what did you lose by rebuilding in place?
3. The tuned model gains 0.05 on held-out `hit@5` and nothing on `golden-hard`. What does that
   tell you about where the gain came from, and what would you try before shipping it?
