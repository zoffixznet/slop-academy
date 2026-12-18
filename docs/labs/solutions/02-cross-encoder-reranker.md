# Lab 02 solution notes: a cross-encoder reranker

Open this only after attempting [the lab](../02-cross-encoder-reranker.md).

## Approach

Hybrid retrieval already finds good candidates: dense similarity and BM25, fused with
reciprocal rank fusion, over `fetch_k` (20) chunks, cut to `top_k` (5). What it cannot do is
read the query and a passage together; each side is embedded on its own. A cross-encoder does
exactly that, at a cost that rules it out for the whole index and makes it fine for 20
candidates. So the change is small: keep retrieval as it is, and reorder the 20 fused
candidates with a cross-encoder before the `top_k` cut.

The model is fastembed's ONNX build of `Xenova/ms-marco-MiniLM-L-6-v2` (80 MB), which runs on
the CPU. That matters here: the GPU budget is spoken for by the chat and embedding models, and
a torch-based reranker would either compete for VRAM or pull in a very large dependency.
fastembed is already installed for the BM25 sparse vectors.

## The code

The retriever already has the hook (`Reranker` protocol and the `reranker=` argument on
`Retriever` in `src/slop_academy/store/retriever.py`): when a reranker is set it keeps
`fetch_k` candidates instead of `top_k`, calls `rerank(query, candidates)`, cuts to `top_k`
and renumbers the ranks. Three pieces plug into it.

`src/slop_academy/store/rerank.py`:

```python
from fastembed.rerank.cross_encoder import TextCrossEncoder

class CrossEncoderReranker:
    def __init__(self, model_name="Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=None):
        self.model_name = model_name
        self.cache = os.environ.get("FASTEMBED_CACHE_PATH") or str(cache_dir or default_model_cache())
        self._model = None  # loaded on first use

    def _load(self):
        if self._model is None:
            try:
                self._model = TextCrossEncoder(self.model_name, cache_dir=self.cache)
            except ValueError as exc:
                raise ConfigError(f"unknown reranker model {self.model_name!r}: {exc}") from exc
        return self._model

    def scores(self, query, texts):
        return [float(s) for s in self._load().rerank(query, texts)]

    def rerank(self, query, candidates):
        scored = self.scores(query, [c.chunk.text for c in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scored[i])
        return [candidates[i].model_copy(update={"score": round(scored[i], 4)}) for i in order]
```

`scores()` is split out so a unit test can subclass it with a fake scorer and never load the
model. The cross-encoder's score replaces the RRF score on each hit, so what `./slop search` and
the web inspector print is the number the final order came from; the dense and sparse ranks
stay on the hit for comparison.

`src/slop_academy/config.py`: one setting, empty by default.

```python
reranker: str = ""  # a fastembed cross-encoder name; empty keeps the RRF order
```

`src/slop_academy/runtime.py`: build it when set and hand it to the retriever.

```python
reranker = CrossEncoderReranker(settings.reranker) if settings.reranker else None
retriever = Retriever(store, dense, sparse, top_k=settings.top_k, fetch_k=settings.fetch_k, reranker=reranker)
```

Add `"reranker"` to `SETTING_KEYS` in `src/slop_academy/evals/experiments.py` so the
experiment record shows which runs had it on; `./slop eval diff` then lists it under "Settings
that differ".

Tests (`tests/test_rerank.py`): a `WordScorer(CrossEncoderReranker)` that scores a passage by
how often the query's last word appears in it proves the reordering, the score on the hits and
the renumbered ranks with the in-memory store and hash encoders; a second test checks the
setting wires a reranker into the runtime and that the default leaves `retriever.reranker`
as `None`.

## Measurement

Two retrieval-only runs over the full golden set (254 cases with expected sources), fetch-k
20, top-k 5 (experiments `lab02-rrf` and `lab02-rerank`), then `./slop eval diff` between them
(B minus A, paired):

| metric | RRF only | cross-encoder | difference |
|---|---|---|---|
| hit@5 | 0.89 [0.85, 0.93] | 0.89 [0.85, 0.93] | +0.00 [-0.04, +0.04], no detectable difference |
| recall@5 | 0.88 [0.84, 0.92] | 0.88 [0.84, 0.92] | +0.00 [-0.04, +0.04], no detectable difference |
| MRR | 0.74 [0.69, 0.78] | 0.71 [0.67, 0.76] | -0.02 [-0.07, +0.02], no detectable difference |

The reranker moved a score of 0.25 or more on 153 of the 254 cases, 71 up and 82 down. It
reorders a great deal and improves nothing: the expected chunk is already in the top 5 for
nine cases in ten, and when the cross-encoder moves it, it moves it down slightly more often
than up. `ms-marco-MiniLM-L-6-v2` was trained on web search passages; on API documentation
where the right chunk shares exact identifiers with the question, BM25 inside the RRF fusion
is already doing the cross-encoder's job.

End to end, `chain` on the first 40 golden cases with the reranker (experiment
`lab02-chain-rerank`), paired against the chain run behind the committed baseline on the same
40 case ids (`20261021-161835-chain-golden`, the `rebaseline` run then recorded as
`chain/golden/258` in `evals/baseline.json`; A and B are means over the shared cases):

| metric | baseline | reranker | difference |
|---|---|---|---|
| citations ok | 0.71 | 0.68 | -0.03 [-0.24, +0.18], no detectable difference |
| coverage | 0.61 | 0.60 | -0.00 [-0.14, +0.13], no detectable difference |
| faithful | 0.76 | 0.78 | +0.02 [-0.05, +0.10], no detectable difference |
| hit@5 | 0.75 | 0.72 | -0.03 [-0.17, +0.11], no detectable difference |
| MRR | 0.52 | 0.49 | -0.03 [-0.15, +0.09], no detectable difference |
| latency s | 4.04 | 4.79 | +0.74 [-0.16, +1.61], no detectable difference |
| LLM calls | 1.68 | 1.73 | +0.05 [-0.30, +0.40], no detectable difference |

Eight citation checks flipped, four each way, and one refusal turned into an answer. The only
row with a direction is latency: scoring 20 candidates on the CPU costs most of a second per
question. The honest conclusion for this corpus and this model is to leave the reranker off,
and to treat the two retrieval runs (two minutes each, no model) as the test to repeat with
the next candidate reranker before paying for a judged run.

## Gotchas

- The first use downloads the model into the fastembed cache (`~/.cache/fastembed`, or
  `FASTEMBED_CACHE_PATH`), the same place the BM25 model lives. Do it once before an eval run,
  or the first case pays for it.
- `fetch_k` is now the real knob. With `fetch_k=20` the reranker can only promote something RRF
  already ranked in the top 20; if the expected chunk sits at 25, no reranker helps. Raising
  `fetch_k` costs cross-encoder time linearly.
- The scores are raw logits (negative numbers are normal); only their order matters. Do not
  compare them with the RRF scores of a run without the reranker.
- Reranking changes the ranking the retrieval metrics score (`first_retrieval` is taken after
  the reranker), which is the point, but it means `hit@5` and `MRR` are no longer the
  retriever's own numbers: keep a run without the reranker next to one with it.
- The `langgraph` engine grades documents with the model anyway; a reranker and a grader are
  doing overlapping work, so measure that engine separately before keeping both.

## What to try next

- `fetch_k=40` with the reranker, to see whether the ceiling or the reranker was the limit.
- A larger cross-encoder (`Xenova/ms-marco-MiniLM-L-12-v2`, `BAAI/bge-reranker-base`) and
  the latency row of the diff next to the quality rows.
- Rerank only when the fused scores are close (a confidence gate), to spend the CPU where the
  order was uncertain.

## Changelog

- 2026-10-22: named the runs behind both tables; the end-to-end baseline is the run behind
  `chain/golden/258` in `evals/baseline.json`, not the 40-case `chain/golden/40` entry.
- 2026-10-22: the runs predate the golden set's second pass (`fg-16`'s expected source
  changed; see `docs/evals/dataset-changelog.md`), so a re-run against the current file can
  differ on that one case.
- 2026-10-23: the baselines were re-recorded, so the baseline entry named here now holds a newer
  run; the comparison still stands against the run it names.
