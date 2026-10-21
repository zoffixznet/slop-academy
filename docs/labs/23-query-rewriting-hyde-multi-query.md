# Lab 23: query rewriting, HyDE and multi-query retrieval on multi-hop questions

## Goal

Implement three query transforms behind the retriever's `QueryTransform` hook (an LLM
rewrite, HyDE, and multi-query decomposition), and measure each on the questions single-pass
retrieval is worst at: the `golden-hard` set's multi-hop (`hm-`) and cross-framework (`hx-`)
cases, whose answers need two chunks. Show which transform raises `recall@5` (both sources
found), what each costs in LLM calls and latency, and whether the gain survives into answer
`coverage`.

## Background

`Retriever.search()` in `src/slop_academy/store/retriever.py` runs one hybrid search: dense
(nomic embeddings) and BM25-style sparse, fused with reciprocal rank fusion (`rrf_fuse()`).
Its optional `query_transform` hook takes the question and returns the queries to actually
run: one query replaces the question; several are each searched (top k apiece) and fused
again with RRF by `fuse_results()`, which keeps every chunk's best dense score so the
refusal floor (`min_dense_score`) still means something. Nothing sets the hook by default.
The hook runs for every search, including the queries agentic engines send through
`search_docs`.

The `golden-hard` dataset (`slop eval run -d golden-hard`) lists two expected sources on
every `hm-` and `hx-` case. `hit@5` counts a case when either source is in the top five;
`recall@5` only counts both, which is the number a multi-hop transform has to move.
`--retrieval-only` scores retrieval with no answer generation in seconds, and `--case`
takes patterns, so `--case 'hm-*' --case 'hx-*'` selects exactly those 35 cases. The
`langgraph` engine already does one kind of rewriting: it rewrites the query when grading
keeps fewer than two chunks (`_route_grade` in
`src/slop_academy/engines/langgraph_rag.py`), which is the baseline for "rewrite when
needed". The [RAG](../field-guide/rag-and-vector-databases.md) page covers the retrieval
pipeline.

## Where to work

- A new module next to `src/slop_academy/store/retriever.py` with three classes that satisfy
  `QueryTransform` (`transform(query) -> list[str]`).
- `src/slop_academy/config.py` and `src/slop_academy/runtime.py`: a setting that picks a
  transform (empty by default), built in `build_runtime()` and passed to `Retriever(...,
  query_transform=...)`, the way lab 02 wires a reranker.
- `src/slop_academy/evals/experiments.py`: add the setting to `SETTING_KEYS`, so the
  experiment records show which runs had which transform and `slop eval diff` lists it under
  "Settings that differ".
- `src/slop_academy/llm.py`: `langchain_chat_model()` or `pydantic_ai_model()` for the
  transform's own model call; structured output (a `list[str]` field) keeps multi-query
  parseable.
- `tests/test_lab_hooks.py` has the hook's contract as tests; add yours with a fake model
  next to them.

## Hints

- Rewrite: one call that turns a conversational question into a keyword-dense search query.
  Measure it on the whole golden set too, not only the hard cases: a rewrite that helps
  multi-hop questions and hurts simple ones is a net loss for an always-on transform.
- Multi-query has two flavours that behave differently on multi-hop questions: paraphrases
  of the same question (more chances at the same chunk) and decomposition into one
  sub-question per hop ("what does LangGraph do for X", "what does ADK do for X"). The
  `hx-` cases are built for the second. Return the original question as one of the queries
  and see whether it helps.
- HyDE asks the model to write a passage that would answer the question, then searches with
  the passage. The hook hands its strings to `dense.embed_query()`, which adds nomic's
  `search_query: ` prefix (`prefixes_for()` in `src/slop_academy/store/embeddings.py`), and
  to BM25. A hypothetical passage is a document, not a query: compare embedding it as a
  query against a variant that embeds it with the document prefix (a small encoder wrapper,
  or a retriever subclass), and decide whether the sparse half should see the passage at
  all.
- Fusion is per query top k. With four sub-queries and k=5 that is up to 20 candidates
  fused down to 5; try fusing each query's `fetch_k` instead and see whether recall moves.
- The transform's model calls are invisible to the eval: `--retrieval-only` rows report zero
  LLM calls, and engine runs count only the engine's own calls. Count yours (a counter on the
  transform, or a tracing span around `transform()`) and put calls per question and added
  latency in the table next to recall.
- A 4B model writing HyDE passages hallucinates API names. That is the point of HyDE (the
  passage only has to look like the right document), but check the cases where recall
  dropped: a confidently wrong passage pulls in the wrong framework's page.
- With 35 cases, intervals are wide. Pair every comparison (`slop eval diff` on the same
  case patterns) and expect "no detectable difference" unless the effect is large.

## Eval command

```sh
slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x qt-none
SLOP_QUERY_TRANSFORM=rewrite slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x qt-rewrite
SLOP_QUERY_TRANSFORM=hyde slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x qt-hyde
SLOP_QUERY_TRANSFORM=multi slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x qt-multi
slop eval diff <qt-none run> <qt-multi run>
# the winner, end to end, against the plain chain and against langgraph's own rewrite loop:
slop eval run -e chain -d golden-hard --case 'hm-*' --case 'hx-*' -x qt-chain-none
SLOP_QUERY_TRANSFORM=multi slop eval run -e chain -d golden-hard --case 'hm-*' --case 'hx-*' -x qt-chain-multi
slop eval run -e langgraph -d golden-hard --case 'hm-*' --case 'hx-*' -x qt-langgraph
slop eval diff <qt-chain-none run> <qt-chain-multi run>
```

(`SLOP_QUERY_TRANSFORM` is the setting you add; name it as you like.) Success is a
retrieval-only diff whose `recall@5` row reads "B better by ..." for at least one transform,
a table of `recall@5`, `hit@5`, `mrr`, transform calls per question and added latency for all
three, and an end-to-end diff that shows whether `coverage` follows recall. Then run the
winner over the main golden set with `--retrieval-only` and check it does not lose there.

## Stretch goal

Make the transform conditional: run the plain search first and only transform when the top
dense score or the spread of sources says the first pass was weak, the way the `langgraph`
engine decides to rewrite. Show with two diffs (hard set and main set) that it keeps most of
the recall gain at a fraction of the calls.
