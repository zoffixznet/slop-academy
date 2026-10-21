# Lab 02: add a cross-encoder reranker and measure it

## Goal

Implement the `Reranker` extension point in `src/slop_academy/store/retriever.py` with a
real cross-encoder, and measure whether it improves ranking quality over plain RRF fusion.

## Background

`Retriever.search()` fuses dense and sparse rankings with reciprocal rank fusion and returns
the top `k`. A cross-encoder reranker scores each `(query, candidate)` pair jointly (unlike a
dense embedding, which scores query and document independently), which is usually more
accurate but too slow to run over the whole corpus, so it only makes sense as a second pass
over a small candidate pool. The retriever already has a hook for exactly that:

```python
class Reranker(Protocol):
    """Extension point: reorder fused candidates (for example with a cross-encoder)."""
    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...
```

When a `Reranker` is set, `Retriever` fetches `fetch_k` candidates (instead of just `top_k`)
before handing them to it, specifically so the reranker has a wider pool to reorder rather
than only the results RRF already ranked highest.

## Where to work

- `src/slop_academy/store/retriever.py`: implement `Reranker`, and wire an instance into
  `Retriever(..., reranker=...)`.
- `src/slop_academy/runtime.py`: `build_runtime()` currently constructs `Retriever` without a
  `reranker`; that's where a configured reranker would get plugged in.
- `src/slop_academy/config.py`: add a setting if you want the reranker to be optional and
  configurable (the pattern used for `guard_classifier` is worth copying).

## Hints

- A small cross-encoder (for example one of the `cross-encoder/ms-marco-*` models via
  `sentence-transformers`, or `fastembed`'s `TextCrossEncoder`, since `fastembed` is already
  a pinned dependency here for BM25 sparse vectors) is enough; this doesn't need to run
  through Ollama or count against the Ollama VRAM budget, since it's a separate, typically
  CPU-fine, model.
- `RetrievedChunk.rank` needs to be reassigned after reranking (`Retriever.search()` already
  does this when a reranker is set: check how it renumbers `results` after calling
  `rerank()`).
- Keep the reranker fast enough that `fetch_k` candidates don't dominate a request's latency;
  measure before and after with `slop search`.

## Eval command

```sh
slop eval run -e chain -n 15
```

Compare `hit@5`, `recall@5`, and `mrr` against a baseline run without the reranker, and check
`mean_latency_s` in the same report to see what the reranker cost.

## Stretch goal

Make the reranker configurable (on/off, which model) via a setting, and run `slop compare`
across a couple of reranker configurations the same way `--model` compares chat models.

---

Solution notes: [solutions/02-cross-encoder-reranker.md](solutions/02-cross-encoder-reranker.md). Open them only after attempting the lab.
