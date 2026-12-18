# Lab 02: add a cross-encoder reranker and measure it

## Goal

Implement the `Reranker` extension point in `src/slop_academy/store/retriever.py` with a
real cross-encoder, and measure whether it improves ranking quality over plain RRF fusion.

## Background

`Retriever._search()` runs a dense and a sparse search over `fetch_k` candidates each, fuses
the two rankings with reciprocal rank fusion (`rrf_fuse()`, `RRF_K` 60) and cuts the result to
`top_k`. Each `RetrievedChunk` (`src/slop_academy/schemas.py`) keeps the fused `score`, its
`rank`, and its `dense_score`, `dense_rank` and `sparse_rank`, which `./slop search` prints. A
cross-encoder scores each `(query, candidate)` pair jointly (a dense embedding scores query
and document independently), which is usually more accurate but too slow to run over the
whole corpus, so it only makes sense as a second pass over a small candidate pool. The
retriever already has a hook for exactly that:

```python
class Reranker(Protocol):
    """Extension point: reorder fused candidates (for example with a cross-encoder)."""

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...
```

When a reranker is set, `_search()` keeps `fetch_k` fused candidates instead of `top_k`, calls
`rerank(query, results)`, cuts to `k` and renumbers `rank` from 1, so the reranker has a wider
pool to reorder than the results RRF already ranked highest. The eval's retrieval metrics
score what the retriever returns, so with a reranker on, `hit@5`, `recall@5` and `mrr`
measure the reranked order. Nothing sets the hook by default: `build_runtime()` in
`src/slop_academy/runtime.py` constructs `Retriever(store, dense, sparse, top_k=...,
fetch_k=...)` and leaves `reranker` as `None`.

## Before you start

- Lab [01](01-tune-chunking-and-recall.md), or at least its eval command: the same
  retrieval-only loop measures this lab.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): hybrid retrieval
  and fusion, and "Design trade-offs and alternatives" on rerankers versus RRF.
- [LLM evals](../field-guide/evals.md#confidence-intervals-and-experiment-discipline),
  "Confidence intervals and experiment discipline".
- The [chain walkthrough](../field-guide/walkthroughs/chain.md): the retrieval span and its
  share of a request's time, which a reranker adds to.
- Reading guide: [the Qdrant client](../field-guide/reading-the-source/qdrant-client.md),
  for what the two search legs return before fusion.
- Failure modes [1, unfounded
  citations](../field-guide/failure-modes.md#1-unfounded-citations) (14 of 189 citation-clean
  answers cite a real chunk that does not answer the question) and [4, answering when it
  should refuse](../field-guide/failure-modes.md#4-answering-when-it-should-refuse), the two
  this lab is listed under.
- Design rationale: [Hybrid retrieval with
  fusion](../design-rationale.md#hybrid-retrieval-with-fusion), which names this hook and
  this lab.

## Where to work

These hooks, settings and modules exist today; nothing below is solved.

- `src/slop_academy/store/retriever.py`: `Reranker`, `Retriever(..., reranker=...)` and
  `fetch_k`. The hook's contract is tested in `tests/test_store.py`
  (`test_reranker_hook_reorders`, a reversing fake over the in-memory store). Your
  implementation goes in a new module next to the retriever, with a test next to that one
  that subclasses it with a fake scorer so no model loads in the unit suite.
- `src/slop_academy/runtime.py`: `build_runtime()`, where a configured reranker is built and
  handed to `Retriever`.
- `src/slop_academy/config.py`: a setting, empty by default, that names the reranker model,
  the way `guard_classifier` and `guard_model` make the safety classifier optional. Add it to
  `SETTING_KEYS` in `src/slop_academy/evals/experiments.py` so the experiment record shows
  which runs had it and `./slop eval diff` lists it under "Settings that differ".
- `src/slop_academy/store/embeddings.py`: `FastEmbedBM25` shows how this repository loads a
  fastembed model (`default_model_cache()`, `FASTEMBED_CACHE_PATH`, the error raised when the
  model is not cached); a fastembed cross-encoder fits the same pattern.

## Hints

- `fastembed` (pinned here for the BM25 sparse vectors) ships `TextCrossEncoder` in
  `fastembed.rerank.cross_encoder`, with ONNX builds of the `ms-marco-MiniLM` cross-encoders
  that run on the CPU: no Ollama call, nothing against the VRAM budget, no torch dependency.
  The first use downloads the model into the fastembed cache; do that once before an eval run
  or the first case pays for it.
- Decide what `score` means after reranking. Replacing the RRF score with the cross-encoder's
  makes `./slop search` and the web inspector show the number the final order came from. Those
  scores are raw logits (negative is normal) and only their order matters, so never compare
  them with a run without the reranker. Keep `dense_rank` and `sparse_rank` on the hit so the
  hybrid ranking stays visible.
- `fetch_k` is the real knob once a reranker is in: it can only promote something RRF already
  ranked in the top `fetch_k`. Raising it costs cross-encoder time linearly.
- Measure latency, not just quality: `./slop search` for one query, and the `latency s` row of a
  diff with the model in the loop. Scoring 20 candidates on the CPU costs a fraction of a
  second per question, on every question.
- Expect the reranker to reorder a great deal and improve less than that. On API documentation
  where the right chunk shares exact identifiers with the question, BM25 inside the fusion is
  already doing much of a cross-encoder's job. The per-case table of the diff (which cases
  gained, which lost) is the finding, not the aggregate.
- The `langgraph` engine grades retrieved documents with the model; a reranker and a grader do
  overlapping work, so measure that engine separately before keeping both.

## Eval command

```sh
./slop eval run --retrieval-only -x lab02-rrf --note "RRF only, fetch_k 20"
SLOP_RERANKER=<model name> ./slop eval run --retrieval-only -x lab02-rerank --note "cross-encoder over fetch_k 20"
./slop eval diff <lab02-rrf run> <lab02-rerank run>
# the hard set, where recall@5 needs both sources of a multi-hop case:
./slop eval run --retrieval-only -d golden-hard -x lab02-hard-rrf
SLOP_RERANKER=<model name> ./slop eval run --retrieval-only -d golden-hard -x lab02-hard-rerank
./slop eval diff <lab02-hard-rrf run> <lab02-hard-rerank run>
# end to end, with the citation check and the judge in the loop:
./slop eval run -e chain -n 40 -x lab02-chain-rrf
SLOP_RERANKER=<model name> ./slop eval run -e chain -n 40 -x lab02-chain-rerank
./slop eval diff <lab02-chain-rrf run> <lab02-chain-rerank run>
./slop eval history -p lab02-
```

(`SLOP_RERANKER` is the setting you add; name it as you like.) Success is a table of `hit@5`,
`recall@5` and `mrr` for the two retrieval-only runs on each set with their paired differences,
a count of how many cases moved each way, and the end-to-end diff's `citations ok`,
`coverage`, `faithful` and `latency s` rows. "No detectable difference" on every quality row
at the default `fetch_k` is a real result; say what it cost and what you would try before
paying for another judged run.

## Stretch goal

Make the reranker configurable (on or off, which model) and compare configurations.
`./slop compare` varies engines and chat models (`--model`), not retriever settings, so either
script one run per setting and `./slop eval diff` them, or add a repeatable option for the
reranker the way `--model` repeats. Then `fetch_k` 40 with the reranker (was the pool or the
reranker the limit?), a larger cross-encoder, and a confidence gate that reranks only when the
fused scores are close, so the CPU is spent where the order was uncertain.

## Checkpoint questions

1. Why does the retriever fetch `fetch_k` candidates instead of `top_k` once a reranker is set,
   and what can no reranker fix?
2. After reranking, which fields of a `RetrievedChunk` still describe the hybrid search and
   which describes the reranker, and why must the scores of a reranked run never be compared
   with a plain one?
3. A retrieval-only diff says "no detectable difference" on every metric while most cases
   moved by 0.25 or more. What happened, and what do you look at next?

---

Solution notes: [solutions/02-cross-encoder-reranker.md](solutions/02-cross-encoder-reranker.md). Open them only after attempting the lab.
