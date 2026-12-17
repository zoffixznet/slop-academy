# Lab 39 solution notes: embedding models compared, one index per model

Open this only after attempting [the lab](../39-embedding-model-comparison.md).

## Approach

Six indexes over the same corpus, one data dir each, every one built from the same checkout so
the chunks are identical (8311 of them) and only the vectors differ: the default
`nomic-embed-text` and the five candidates the lab lists, `qwen3-embedding:0.6b`, `bge-m3`,
`embeddinggemma`, `mxbai-embed-large` and `snowflake-arctic-embed2`. Each candidate gets a
derived tag from a Modelfile that pins `num_ctx` and `num_gpu 99`, like the default's. Each
index then runs retrieval-only over `golden` (254 cases with expected sources) and
`golden-hard` (51 of its 63 cases have expected sources; the other 12 must be refused), and
every run is diffed against the nomic run on the same dataset.

The nomic baseline is rebuilt too, in its own data dir, rather than read from the default
index. The `repo` source indexes the checkout's own `src/` and `docs/`, so an index built from
an older tree has different chunks, and a diff between it and a fresh candidate index would
measure the corpus as well as the model.

Retrieval-only runs never load the chat model, so a candidate only has to fit the budget on
its own. Each model ran alone on the GPU: everything else unloaded first, the candidate
loaded by the ingest, `ollama ps` read while it was still resident, and `ollama stop` at the
end.

Two extra measurements answer what the eval rows cannot. A small script ran the dense half
alone (`VectorStore.dense_search` with the query vector, top 5) for every case, next to the
fused ranking, to show how much of an embedder's gain survives the fusion with BM25. The
same script recorded each case's top dense score, which is what `min_dense_score` compares
against.

## The code

The solution adds five Modelfiles, one prefix entry, and the stretch goal's truncation setting.

`ollama/slop-embeddinggemma.Modelfile` (the others follow the same shape; `mxbai-embed-large`
pins `num_ctx 512`, its trained maximum, and the rest 2048):

```
# Embedding candidate: EmbeddingGemma (300M), 768-d, Matryoshka-trained. 2k tokens is the
# context it was trained on.
FROM embeddinggemma
PARAMETER num_ctx 2048
PARAMETER num_gpu 99
```

Each new tag also goes into `DERIVED_TAG_BASES` in `src/slop_academy/llm.py`
(`"slop-embeddinggemma": "embeddinggemma"`, and so on); a unit test checks that the map and
the Modelfiles agree. Then `ollama create slop-embeddinggemma -f ollama/slop-embeddinggemma.Modelfile`,
or `make models` for all of them.

`PREFIXES` in `src/slop_academy/store/embeddings.py` already covered nomic, Qwen3,
EmbeddingGemma and mxbai. Of the two remaining, BGE-M3's card says it needs no instruction,
and arctic-embed-l-v2.0's card prefixes queries with `query: ` and leaves documents bare:

```python
"snowflake-arctic-embed2": ("", "query: "),
```

The key is `snowflake-arctic-embed2`, not `snowflake-arctic-embed`: `prefixes_for()` matches the
family name anywhere in the tag, and the v1 models use a different query prefix.

The stretch goal, Matryoshka truncation, is a wrapper encoder and one setting. In
`src/slop_academy/config.py`:

```python
# Keep only the first N dimensions of every dense vector, re-normalised (0 keeps them all).
# Only for Matryoshka-trained embedders (Qwen3-Embedding, EmbeddingGemma, arctic-embed2):
# cutting any other model's vectors short throws away information it spread evenly.
embed_dim: int = Field(0, ge=0)
```

In `src/slop_academy/store/embeddings.py`:

```python
class TruncatedEncoder:
    """Keeps the first `dim` dimensions of another encoder's vectors and re-normalises them,
    for Matryoshka-trained models. The name records the cut, so an index built at one size
    refuses a search at another instead of comparing vectors that do not line up."""

    def __init__(self, inner: DenseEncoder, dim: int) -> None:
        if dim < 1:
            raise ConfigError(f"cannot truncate vectors to {dim} dimensions")
        self.inner = inner
        self.dim = dim
        self.name = f"{inner.name}@{dim}"

    def _cut(self, vec: list[float]) -> list[float]:
        if len(vec) < self.dim:
            raise ConfigError(
                f"{self.inner.name} returns {len(vec)}-dimensional vectors, "
                f"fewer than SLOP_EMBED_DIM={self.dim}",
                hint="lower SLOP_EMBED_DIM, or set it to 0 to keep every dimension",
            )
        head = vec[: self.dim]
        norm = math.sqrt(sum(x * x for x in head)) or 1.0
        return [x / norm for x in head]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._cut(v) for v in self.inner.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self._cut(self.inner.embed_query(text))


def dense_encoder(settings: Settings) -> DenseEncoder:
    ...
    encoder = factory(settings)
    return TruncatedEncoder(encoder, settings.embed_dim) if settings.embed_dim else encoder


def encoder_name(settings: Settings) -> str:
    if settings.embed_provider == "ollama":
        name = f"ollama:{cpu_base(settings.ollama_tag(settings.embed_model))}"
    else:
        name = f"{settings.embed_provider}:{settings.embed_model}"
    return f"{name}@{settings.embed_dim}" if settings.embed_dim else name
```

The name is the part that matters. `VectorStore.check_embedder()` compares the stored name
with the configured one, so `ollama:slop-embeddinggemma@256` and `ollama:slop-embeddinggemma`
are different embedders and a 256-d index refuses a full-size query (the dimension check
would catch that pair as well, but not two cuts of two models that happen to share a size).
`encoder_name()` has to produce the same string without building the encoder, because
`./slop doctor` uses it. `rebuild_hint()` in `src/slop_academy/store/qdrant.py` splits the
suffix off, so the error tells you to set `SLOP_EMBED_MODEL` back to the model and
`SLOP_EMBED_DIM` back to the size instead of naming a model called `slop-embeddinggemma@256`.
`"embed_dim"` goes into `SETTING_KEYS` in `src/slop_academy/evals/experiments.py`, so
`./slop eval diff` lists it under "Settings that differ".

Tests (`tests/test_embedder_candidates.py`): the two prefix entries; truncation of a fixed
`[3, 4, 12]` vector to `[0.6, 0.8]`; a `ConfigError` when the cut is larger than the model's
vectors; `dense_encoder()` and `encoder_name()` agreeing on the suffixed name and leaving the
encoder unwrapped at 0; an in-memory index built at 32 dimensions searching fine at 32 and
raising `StoreMismatch` at 16; and the rebuild hint naming both settings.

The per-model setup, for one candidate:

```sh
mkdir -p data-gemma
ln -s "$PWD/data/corpus" data-gemma/corpus
ln -s "$PWD/data/runs" data-gemma/runs
ollama create slop-embeddinggemma -f ollama/slop-embeddinggemma.Modelfile
export SLOP_DATA_DIR=data-gemma SLOP_EMBED_MODEL=slop-embeddinggemma
./slop ingest --json > gemma-ingest.json      # timings.embed is the model's share
ollama ps                                     # VRAM, while it is still loaded
./slop eval run --retrieval-only -d golden -x lab39-gemma-golden
./slop eval run --retrieval-only -d golden-hard -x lab39-gemma-hard
du -sh data-gemma/qdrant
ollama stop slop-embeddinggemma
```

and for a truncated index, a data dir of its own plus `SLOP_EMBED_DIM=512`.

The dense-only measurement, run once per data dir with the same environment:

```python
from slop_academy.config import get_settings
from slop_academy.evals.datasets import load_dataset
from slop_academy.evals.evaluators import first_relevant_rank, recall_at_k
from slop_academy.runtime import build_runtime

with build_runtime(get_settings()) as rt:
    for c in load_dataset("golden-hard").cases:
        dense = rt.store.dense_search(rt.dense.embed_query(c.question), 20, None)
        ranked = [(ch.source, ch.path, ch.heading) for ch, _ in dense]
        top_dense = dense[0][1]                     # what min_dense_score is compared with
        if c.expected_sources:
            dense_hit = first_relevant_rank(ranked[:5], c) is not None
            dense_recall = recall_at_k(ranked, c, 5)
```

Paired intervals on the dense-only numbers come from `paired_bootstrap()` in
`src/slop_academy/evals/stats.py`, the function behind `./slop eval diff`, with the same seed and
2000 resamples.

## Measurement

Every run is a named experiment (`lab39-<model>-golden`, `lab39-<model>-hard`, and
`lab39-<model>-chain-hard` for the two end-to-end runs); `./slop eval history -p lab39-` lists
them and the run ids it prints work with `./slop eval diff`.

### Cost

| model | dims | VRAM (`ollama ps`) | ingest `embed` s | index size | query latency |
|---|---|---|---|---|---|
| nomic-embed-text (default) | 768 | 0.32 GB | 49 | 80 MB | 123 ms |
| qwen3-embedding:0.6b | 1024 | 2.13 GB | 185 | 103 MB | 189 ms |
| bge-m3 | 1024 | 0.66 GB | 128 | 103 MB | 224 ms |
| embeddinggemma | 768 | 0.68 GB | 87 | 80 MB | 183 ms |
| mxbai-embed-large | 1024 | 0.62 GB | 108 | 103 MB | 153 ms |
| snowflake-arctic-embed2 | 1024 | 0.66 GB | 134 | 103 MB | 247 ms |

VRAM is `size_vram` from `/api/ps` with the model loaded alone at its pinned context (all of
them reported `size_vram` equal to `size`, so fully on the GPU). Ingest is 8311 chunks; the
other phases (load, compare, write) took 21 to 36 seconds for every model. Index size is
`du` of the data dir's `qdrant/`. Query latency is the golden run's `duration_s` over its 254
cases with the model already loaded, so it includes BM25 and the Qdrant search, not just the
embedding call.

### Retrieval, fused (the eval rows)

Every row is B minus A from `./slop eval diff <lab39-nomic-…> <lab39-model-…>`, paired over the
same case ids, with its 95% interval. The settings section of each diff listed `embed_model`
as the only change.

`golden` (254 cases; nomic: hit@5 0.874 [0.83, 0.91], recall@5 0.864 [0.82, 0.90], MRR
0.730 [0.68, 0.78]):

| model | hit@5 | recall@5 | MRR |
|---|---|---|---|
| qwen3-embedding | 0.890 (+0.016 [-0.016, +0.047]) | 0.884 (+0.020 [-0.010, +0.049]) | 0.738 (+0.008 [-0.025, +0.043]) |
| bge-m3 | 0.886 (+0.012 [-0.016, +0.039]) | 0.876 (+0.012 [-0.016, +0.039]) | 0.750 (+0.021 [-0.009, +0.053]) |
| embeddinggemma | **0.909 (+0.035 [+0.004, +0.067])** | **0.900 (+0.035 [+0.004, +0.067])** | **0.771 (+0.042 [+0.011, +0.075])** |
| mxbai-embed-large | 0.902 (+0.028 [+0.000, +0.055]) | **0.896 (+0.032 [+0.004, +0.059])** | 0.747 (+0.018 [-0.013, +0.048]) |
| arctic-embed2 | **0.902 (+0.028 [+0.008, +0.051])** | **0.892 (+0.028 [+0.008, +0.051])** | 0.756 (+0.027 [-0.001, +0.054]) |

`golden-hard` (51 cases with expected sources; nomic: hit@5 0.431 [0.29, 0.57], recall@5
0.275 [0.19, 0.37], MRR 0.246 [0.16, 0.35]):

| model | hit@5 | recall@5 | MRR |
|---|---|---|---|
| qwen3-embedding | 0.451 (+0.020 [-0.059, +0.098]) | 0.294 (+0.020 [-0.039, +0.078]) | 0.295 (+0.049 [-0.030, +0.127]) |
| bge-m3 | 0.412 (-0.020 [-0.118, +0.078]) | 0.275 (+0.000 [-0.078, +0.078]) | 0.259 (+0.012 [-0.064, +0.086]) |
| embeddinggemma | 0.510 (+0.078 [-0.020, +0.196]) | 0.333 (+0.059 [-0.020, +0.137]) | **0.336 (+0.089 [+0.014, +0.166])** |
| mxbai-embed-large | 0.451 (+0.020 [-0.059, +0.118]) | 0.294 (+0.020 [-0.049, +0.088]) | 0.270 (+0.024 [-0.050, +0.095]) |
| arctic-embed2 | 0.431 (+0.000 [-0.078, +0.078]) | 0.284 (+0.010 [-0.069, +0.078]) | 0.242 (-0.004 [-0.051, +0.041]) |

Bold is an interval that excludes zero (`./slop eval diff` says "B better by"). mxbai's
hit@5 interval touches zero, and the diff calls that "no detectable difference".

EmbeddingGemma is the only candidate that is better on all three `golden` metrics, and the
only one with a detectable change on `golden-hard` (MRR: the right chunk moved up, not just
into the top five). Qwen3-Embedding, the most expensive by far, shows nothing detectable
anywhere.

### Retrieval, dense half alone

The same cases, ranked by the dense search alone, against nomic's dense search:

| model | golden dense hit@5 | golden-hard dense hit@5 | golden-hard dense recall@5 |
|---|---|---|---|
| nomic-embed-text | 0.791 | 0.392 | 0.235 |
| qwen3-embedding | 0.803 (+0.012 [-0.039, +0.063]) | 0.490 (+0.098 [+0.000, +0.216]) | 0.304 (+0.069 [-0.010, +0.157]) |
| bge-m3 | 0.854 (+0.063 [+0.020, +0.110]) | 0.569 (+0.176 [+0.020, +0.333]) | 0.373 (+0.137 [+0.029, +0.245]) |
| embeddinggemma | 0.882 (+0.091 [+0.043, +0.142]) | 0.608 (+0.216 [+0.098, +0.353]) | 0.373 (+0.137 [+0.069, +0.216]) |
| mxbai-embed-large | 0.823 (+0.031 [-0.012, +0.079]) | 0.549 (+0.157 [+0.020, +0.294]) | 0.324 (+0.088 [+0.010, +0.176]) |
| arctic-embed2 | 0.882 (+0.091 [+0.047, +0.134]) | 0.471 (+0.078 [-0.059, +0.216]) | 0.304 (+0.069 [-0.029, +0.167]) |

This is the table the fused numbers hide. On `golden-hard`, three of the five candidates make
dense retrieval detectably better (BGE-M3, EmbeddingGemma, mxbai), by up to 0.22 on hit@5,
and the fused ranking passes on a third of that or less. Worse: for every candidate the dense half alone beats the fused
ranking on `golden-hard` (EmbeddingGemma 0.608 dense against 0.510 fused; BGE-M3 0.569
against 0.412). With nomic, fusion helped (0.392 dense, 0.431 fused). With a better
embedder, BM25 now drags the hard cases down.

The mechanism is in `rrf_fuse`: a chunk scores `1/(60 + rank)` per list it appears in, so a
chunk only one half found in its top 20 scores at most 1/61 ≈ 0.0164, and any chunk both
halves found scores at least 2/80 = 0.025. A dense-only first place loses to everything BM25
also liked. `hm-10` ("how do evaluators attached to the Dataset, to a single Case, and report
evaluators differ…") is one: EmbeddingGemma's dense search ranks an expected chunk first,
BM25 does not have it in its top 20, and `./slop search --json` shows the fused top five made
of chunks with `sparse_rank` 1, 7, 2, 5 and 3. Multi-hop and paraphrased questions are
exactly the ones where the words of the question and the words of the answer differ, so they
are where BM25 has the least to offer and where this costs most.

### Matryoshka truncation (stretch)

Each truncated index diffed against the full-size index of the same model (`embed_dim` the
only setting that differs):

| index | dims | size | golden recall@5 | golden MRR | golden-hard recall@5 | golden-hard MRR |
|---|---|---|---|---|---|---|
| embeddinggemma | 768 | 80 MB | 0.900 | 0.771 | 0.333 | 0.336 |
| embeddinggemma@512 | 512 | 66 MB | 0.900 (+0.000 [-0.012, +0.012]) | 0.773 (+0.002 [-0.011, +0.016]) | 0.353 (+0.020 [+0.000, +0.049]) | 0.330 (-0.006 [-0.031, +0.011]) |
| embeddinggemma@256 | 256 | 43 MB | 0.894 (-0.006 [-0.028, +0.016]) | **0.753 (-0.018 [-0.036, -0.001])** | 0.324 (-0.010 [-0.069, +0.039]) | 0.282 (-0.054 [-0.122, +0.011]) |
| qwen3-embedding | 1024 | 103 MB | 0.884 | 0.738 | 0.294 | 0.295 |
| qwen3-embedding@512 | 512 | 66 MB | 0.880 (-0.004 [-0.020, +0.008]) | 0.723 (-0.015 [-0.031, +0.000]) | 0.324 (+0.029 [+0.000, +0.059]) | 0.297 (+0.002 [-0.031, +0.034]) |
| qwen3-embedding@256 | 256 | 43 MB | 0.864 (-0.020 [-0.047, +0.008]) | **0.717 (-0.021 [-0.044, -0.002])** | 0.275 (-0.020 [-0.059, +0.020]) | **0.257 (-0.038 [-0.085, -0.001])** |

Recall against index size on `golden`, the stretch goal's plot as a table (nomic for
reference):

| index size | nomic | embeddinggemma | qwen3-embedding |
|---|---|---|---|
| 43 MB (256-d) | | 0.894 | 0.864 |
| 66 MB (512-d) | | 0.900 | 0.880 |
| 80 MB (768-d) | 0.864 | 0.900 | |
| 103 MB (1024-d) | | | 0.884 |

Half the dimensions cost nothing measurable for either model; a quarter starts to cost MRR
(the right chunk slips down the top five before it drops out of it). EmbeddingGemma at 512 is
the same retrieval as at 768 in an index 14 MB smaller, and still better than nomic at 768.
The index is mostly not vectors, though: 8311 vectors at 768 floats are 25 MB of the 80, the
rest is chunk text, sparse vectors and payload, which is why a 3x cut in dimensions only
halves the directory.

### End to end on golden-hard (stretch)

`chain` over all 63 `golden-hard` cases, judged by the chat model, once on the nomic index
(`lab39-nomic-chain-hard`, floor 0.5) and once on the EmbeddingGemma index
(`lab39-gemma-chain-hard`, floor 0.45; see the next section). The diff lists `embed_model` and
`min_dense_score` as the settings that differ:

| metric | nomic | embeddinggemma | difference |
|---|---|---|---|
| hit@5 | 0.43 | 0.51 | +0.08 [-0.02, +0.20], no detectable difference |
| recall@5 | 0.27 | 0.33 | +0.06 [-0.02, +0.14], no detectable difference |
| MRR | 0.25 | 0.34 | +0.09 [+0.01, +0.17], B better |
| coverage | 0.32 | 0.40 | +0.08 [-0.03, +0.19], no detectable difference |
| faithfulness | 0.59 | 0.60 | +0.01 [-0.07, +0.09], no detectable difference |
| citations ok | 0.59 | 0.66 | +0.07 [-0.14, +0.25], no detectable difference |
| refusal ok | 0.92 | 0.94 | +0.02 [-0.06, +0.10], no detectable difference |
| latency s | 4.98 | 4.60 | -0.37 [-1.63, +0.72], no detectable difference |

The retrieval gain carries through in direction: coverage rises by about as much as recall.
At 44 judged cases the interval is too wide to call it. Citation checks flipped 19 times (11
to pass, 8 to fail) and the refusal check 5 times (3 to pass, 2 to fail), which is mostly the
4B model's run-to-run variance and not the embedder. The peak VRAM during the run, summed
from `/api/ps` every 20 seconds, was 4.55 GB (chat model 3.87, EmbeddingGemma 0.68) against
4.20 GB with nomic: inside the budget with 0.45 GB to spare.

### The `min_dense_score` floor

Top dense score per case, over all 305 cases with expected sources and the 16 that must be
refused (`golden` and `golden-hard` together):

| model | answerable: lowest | answerable: median | refusal: median | refusal: highest |
|---|---|---|---|---|
| nomic-embed-text | 0.699 | 0.809 | 0.737 | 0.830 |
| embeddinggemma | 0.524 | 0.695 | 0.553 | 0.691 |
| bge-m3 | 0.550 | 0.712 | 0.630 | 0.715 |
| arctic-embed2 | 0.527 | 0.710 | 0.579 | 0.723 |
| qwen3-embedding | 0.696 | 0.817 | 0.757 | 0.813 |
| mxbai-embed-large | 0.654 | 0.818 | 0.740 | 0.814 |

With nomic the 0.5 floor never fires on either kind of case: it is a floor for empty
retrieval, as its comment says. EmbeddingGemma and arctic-embed2 sit about 0.15 lower across
the board, and at 0.5 the floor starts refusing questions on its own (two of the 16 refusal
cases fall under it with each model), which is a behaviour change nobody asked for. For the
chain run above, EmbeddingGemma's floor was re-set to 0.45: below its lowest answerable score
with some margin, the same role 0.5 plays for nomic. No model separates answerable from
unanswerable questions by this score: the highest refusal case sits above the median
answerable case for nomic, BGE-M3 and arctic-embed2, and within 0.005 of it for the others.

### Recommendation

Ship EmbeddingGemma, at 768 or truncated to 512. It is the one candidate that is better than
nomic on every `golden` metric with intervals that exclude zero, the only one with a
detectable gain on `golden-hard` (MRR +0.089 [+0.014, +0.166]), and the best dense retriever
of the six. It costs 0.36 GB more VRAM than nomic (0.68 against 0.32); next to the 4B chat model
the pair measured 4.55 GB, inside the 5 GB budget; ingest takes 1.8 times as long and a
query about 60 ms more. Qwen3-Embedding is out on cost alone: 2.1 GB does not fit next to the
chat model, and it bought nothing detectable. mxbai and arctic-embed2 cost about what EmbeddingGemma costs and
gain less: a small detectable gain on `golden`, nothing on `golden-hard`. BGE-M3 shows nothing
detectable fused, despite the second-best dense numbers. End to end on `golden-hard` it moved
MRR and pointed coverage the same way without a detectable change, which is the honest size of
the win. Switching also means re-setting `min_dense_score` (about 0.45) and re-recording the
baselines on the new index.

The bigger finding is that the fusion now caps what any embedder can do: the hard cases a
better embedder finds, RRF throws away when BM25 did not find them too. The next change worth
measuring is in `rrf_fuse`, not in the model (see below).

## Gotchas

- **The corpus moves with the checkout.** The `repo` source indexes `src/` and `docs/` of the
  tree you run from. Every index in a comparison has to be built from the same tree, the
  baseline included, and nothing under `docs/` or `src/` can change between ingests (writing
  these notes into `docs/` in the middle would have changed the chunk set).
- **`./slop vram`'s estimate is wrong for Qwen3-Embedding.** With it configured, `./slop vram`
  estimated 1084 MB and a total of 4867 MB next to the chat model, inside the budget; the
  loaded model measured 2029 MB, which with the chat model is about 5.9 GB. The estimate
  covers weights, KV cache and a fixed buffer; an embedding model run over batches of long
  inputs needs a much larger compute buffer than that. Trust `ollama ps` with the model
  loaded, not the estimate. EmbeddingGemma's estimate (891 MB) was high instead (650 MB
  measured).
- **Context truncation is silent, but it barely matters here.** Chunks are cut at 1200
  characters, so they are short: counted with each model's tokenizer the longest is 739
  BERT tokens, 797 XLM-R tokens (bge-m3, arctic) and 975 Qwen tokens, all far below a 2048
  context. Only mxbai, at 512, truncates: 60 of 8311 chunks, 27 of them code (long functions
  in `cli.py`, the guardrail checks module) and the rest long README and field-guide sections.
  No error, no log line: the vectors just describe the first 512 tokens.
- **The mismatch error is the right first experiment.** Pointing `SLOP_EMBED_MODEL` at
  `slop-qwen3-embedding` with the nomic data dir makes `./slop search` exit 4 with "the vector
  store was built with ollama:slop-nomic-embed-text (768-dimensional vectors), but the
  configured embedder is ollama:slop-qwen3-embedding", followed by the three ways out, and
  `./slop doctor` shows the same as a failed "index embedder" line. EmbeddingGemma also makes
  768-d vectors, so for that pair only the name check stands between you and a search that
  returns confident nonsense.
- **The file size is not the VRAM.** BGE-M3 and arctic-embed2 are 1.2 GB downloads and
  measured 0.66 GB loaded; Qwen3-Embedding is a 0.64 GB download and measured 2.13 GB. Only
  `ollama ps` with the model loaded at the pinned context answers the budget question.
- **Lingering models.** With `SLOP_OLLAMA_KEEP_ALIVE=2m`, the chat model from an earlier run
  can still be resident when the next ingest loads a candidate. Measure VRAM after an
  explicit `ollama stop` of everything else, or the number is the sum of two models.
- **Re-normalising after the cut is cosmetic here.** The collection uses cosine distance,
  which normalises anyway; the truncated vectors are unit length so the stored scores mean
  the same as a full-size model's and a dot-product index would work too.
- **Latency is not just the model.** The per-query number includes BM25 encoding and the
  embedded Qdrant search (a scan in local mode), so it is an upper bound on the embedding
  cost and the differences between models are partly noise when other work shares the GPU.

## What to try next

- Weighted fusion: give `rrf_fuse` per-list weights (or a larger `k` for the sparse list) and
  measure EmbeddingGemma with dense weighted up. The dense-only `golden-hard` hit@5 of 0.608
  against 0.510 fused is the headroom.
- A dense-only run per model as an eval mode (`--retrieval-only` with the sparse half off), so
  the table above comes out of `./slop eval diff` instead of a script.
- EmbeddingGemma's query prompts per task: its card lists prompts for question answering and
  code retrieval as well as `search result`; the repo's code cases might prefer the code one.
- Re-run the comparison with `chunk_size` 2000: longer chunks are where context limits and
  the models' long-input quality start to differ.

## Changelog

- 2026-10-24: `golden-hard` now runs inside a retrieval scope (see
  `docs/evals/dataset-changelog.md`). The golden-hard runs here searched the whole index, so a
  re-run gives different absolute numbers; the paired differences within each run pair stand.
