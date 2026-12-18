# Lab 23: query rewriting, HyDE and multi-query retrieval on multi-hop questions

## Goal

Implement three query transforms behind the retriever's `QueryTransform` hook (an LLM
rewrite, HyDE, and multi-query decomposition), and measure each on the questions single-pass
retrieval is worst at: the `golden-hard` set's multi-hop (`hm-`) and cross-framework (`hx-`)
cases, whose answers need two chunks. Show which transform raises `recall@5` (how many of
the two sources are found), what each costs in LLM calls and latency, and whether the gain
survives into answer `coverage`.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Retrieval" (the
  two legs, reciprocal rank fusion and the hooks), "Embedding and the vector store" (the
  nomic query and document prefixes, which decide how a HyDE passage is embedded), "Common
  mistakes" and "How to debug it" (`./slop search`, the retrieval span, the retrieval-only
  eval).
- [LangGraph](../field-guide/langgraph.md): "The `langgraph` engine: corrective RAG" under
  "Where this repo uses it", the rewrite loop that is the baseline for rewriting only when
  needed.
- [LLM evals](../field-guide/evals.md): "Datasets" (what `golden-hard` holds and how the
  `hm-` and `hx-` cases are built), "Evaluators" (`hit@5`, `recall@5`, `mrr` and what each
  counts with two expected sources) and "Paired differences".
- Walkthroughs: [langgraph](../field-guide/walkthroughs/langgraph.md) (the grading call and
  the conditional edge that decides to rewrite) and [chain](../field-guide/walkthroughs/chain.md)
  (one retrieval, the retrieval span you will see widen).
- Reading the source: [Qdrant client](../field-guide/reading-the-source/qdrant-client.md)
  (what a query costs, so several per question are priced) and
  [LangGraph](../field-guide/reading-the-source/langgraph.md) if the transform becomes a
  graph node rather than a retriever hook.
- [Exercise 01](../exercises/01-hybrid-search-sparse-half.md): what a retrieval regression
  looks like in the metrics, which is what an always-on transform risks on simple questions.
- Failure modes: [11, retrieval misses on multi-hop questions](../field-guide/failure-modes.md#11-retrieval-misses-on-multi-hop-questions)
  (measured on exactly these cases, with the recorded recall) and
  [3, refusal when an answer existed](../field-guide/failure-modes.md#3-refusal-when-an-answer-existed)
  (what a missed hop turns into downstream).
- [Design rationale](../design-rationale.md#hybrid-retrieval-with-fusion): why two legs and
  RRF, which is the fusion your queries go through again;
  [One retriever for every framework](../design-rationale.md#one-retriever-for-every-framework)
  (a transform on the retriever reaches every engine, including the agents' `search_docs`
  calls) and [Labs left unsolved](../design-rationale.md#labs-left-unsolved) for the
  `QueryTransform` protocol.
- Related: [lab 13](13-multi-agent-orchestration.md) decomposes in a graph instead of in the
  retriever, [lab 28](28-graphrag-lite.md) follows relations between chunks,
  [lab 24](24-metadata-filters-and-source-routing.md) routes instead of rewriting, and
  [lab 02](02-cross-encoder-reranker.md) wires a hook the same way this lab does.

## Background

`Retriever.search()` in `src/slop_academy/store/retriever.py` runs one hybrid search: dense
(nomic embeddings) and BM25-style sparse, fused with reciprocal rank fusion (`rrf_fuse()`).
Its optional `query_transform` hook takes the question and returns the queries to actually
run: one query replaces the question; several are each searched (top k apiece) and fused
again with RRF by `fuse_results()`, which keeps every chunk's best dense score so the
refusal floor (`min_dense_score`) still means something. Nothing sets the hook by default.
The hook runs for every search, including the queries agentic engines send through
`search_docs`.

The `golden-hard` dataset (`./slop eval run -d golden-hard`) lists two expected sources on
every `hm-` and `hx-` case. `hit@5` counts a case when either source is in the top five;
`recall@5` is the fraction of the two that are, so a case scores 1 only when both hops were
found, which is the number a multi-hop transform has to move.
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
  experiment records show which runs had which transform and `./slop eval diff` lists it under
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
- With 35 cases, intervals are wide. Pair every comparison (`./slop eval diff` on the same
  case patterns) and expect "no detectable difference" unless the effect is large.

## Eval command

```sh
./slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x lab23-qt-none
SLOP_QUERY_TRANSFORM=rewrite ./slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x lab23-qt-rewrite
SLOP_QUERY_TRANSFORM=hyde ./slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x lab23-qt-hyde
SLOP_QUERY_TRANSFORM=multi ./slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x lab23-qt-multi
./slop eval list
./slop eval diff <lab23-qt-none run> <lab23-qt-multi run>
# the winner, end to end, against the plain chain and against langgraph's own rewrite loop:
./slop eval run -e chain -d golden-hard --case 'hm-*' --case 'hx-*' -x lab23-chain-none
SLOP_QUERY_TRANSFORM=multi ./slop eval run -e chain -d golden-hard --case 'hm-*' --case 'hx-*' -x lab23-chain-multi
./slop eval run -e langgraph -d golden-hard --case 'hm-*' --case 'hx-*' -x lab23-langgraph
./slop eval diff <lab23-chain-none run> <lab23-chain-multi run>
# the winner on the main golden set, so an always-on transform is priced on simple questions too:
./slop eval run --retrieval-only -x lab23-golden-none
SLOP_QUERY_TRANSFORM=multi ./slop eval run --retrieval-only -x lab23-golden-multi
./slop eval diff <lab23-golden-none run> <lab23-golden-multi run>
./slop eval history -p lab23-
```

(`SLOP_QUERY_TRANSFORM` is the setting you add; name it as you like, and put it in
`SETTING_KEYS` so each diff's "Settings that differ" line names the transform.) Success is
a retrieval-only diff whose `recall@5` row reads "B better by ..." with the bracket clear of
zero for at least one transform, a table of `recall@5`, `hit@5`, `mrr`, transform calls per
question and added latency for all three, an end-to-end diff that shows whether `coverage`
follows recall, and a main-set diff that reads "no detectable difference" or better. On 35
cases a recall gain has to be large to clear zero; `./slop eval history -p lab23-` shows the
retrieval-only runs side by side with their brackets, which is the honest way to present
three transforms that all landed inside the noise.

## Stretch goal

Make the transform conditional: run the plain search first and only transform when the top
dense score or the spread of sources says the first pass was weak, the way the `langgraph`
engine decides to rewrite. Show with two diffs (hard set and main set) that it keeps most of
the recall gain at a fraction of the calls.

## Checkpoint questions

1. What does `fuse_results()` keep for each chunk across the per-query lists, and why does
   the refusal floor depend on it? With four queries and `k` of 5, how many candidates are
   fused and how many survive?
2. Why are a transform's own model calls invisible to the eval rows, and how do you get
   calls per question and added latency into the table anyway?
3. How is a HyDE passage embedded by default, why is that the wrong prefix for it, and what
   would you change to embed it as a document?

---

Solution notes: [solutions/23-query-rewriting-hyde-multi-query.md](solutions/23-query-rewriting-hyde-multi-query.md). Open them only after attempting the lab.
