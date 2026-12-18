# Lab 24: metadata-filtered retrieval and source routing

## Goal

Route each question to the corpus sources that can answer it and retrieve with a metadata
filter, then measure when that helps and what a wrong route costs. Build at least two routers
(cheap rules or embeddings, and an LLM classifier), score their routing accuracy against the
golden sets' expected sources, and show the effect on `hit@5`, `recall@5` and `mrr` with
paired intervals, including the cross-framework questions a single-source route gets wrong
by construction.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Corpus and
  chunking" (the payload every chunk carries), "Indexing source code: the `repo` source"
  (why repo questions want two sources), "Retrieval" (the hooks, and where the filter is
  applied) and "In production" (payload indexes and filters at scale).
- [LLM evals](../field-guide/evals.md), "Datasets": `expected_sources` and `topic` on every
  golden case, the routing ground truth this lab scores against.
- [The chain walkthrough](../field-guide/walkthroughs/chain.md): the retrieval step and its
  span, where a `source` attribute will appear once a router is set.
- Reading the source: [Qdrant client](../field-guide/reading-the-source/qdrant-client.md)
  (filters, payload indexes, what the embedded store does with a filter) and
  [LangGraph](../field-guide/reading-the-source/langgraph.md) if the LLM router becomes a
  graph node.
- [Exercise 07](../exercises/07-chunker-heading-metadata.md): a payload field nobody reads
  is worth nothing, and the stretch goal adds one. The
  [multi-tenant vector storage](../exercises/design/04-multi-tenant-vector-storage.md)
  design exercise uses the same filter as an isolation boundary.
- Failure modes: [3, refusal when an answer existed](../field-guide/failure-modes.md#3-refusal-when-an-answer-existed)
  (a missed route caps recall at zero and ends in a refusal) and
  [11, retrieval misses on multi-hop questions](../field-guide/failure-modes.md#11-retrieval-misses-on-multi-hop-questions)
  (the cross-framework cases a single-source route fails by construction).
- [Design rationale](../design-rationale.md#qdrant-embedded-versus-server): payload filtering
  by source was a requirement from the start, and what the server path indexes;
  [One retriever for every framework](../design-rationale.md#one-retriever-for-every-framework)
  (a router on the retriever reaches every engine) and
  [Labs left unsolved](../design-rationale.md#labs-left-unsolved) for the `SourceRouter`
  protocol.
- Related: [lab 23](23-query-rewriting-hyde-multi-query.md) rewrites instead of routing,
  [lab 28](28-graphrag-lite.md) adds structure the payload does not have, and
  [lab 03](03-pgvector-store.md) is the same filter on another store.

## Background

Every chunk's payload in Qdrant carries `source`, `path`, `title`, `heading`, `url`,
`doc_hash` and, for code, `line_start` and `line_end` (`Chunk` in
`src/slop_academy/schemas.py`). The sources are the ones in
`src/slop_academy/corpus/sources.yaml`: `langchain` (which holds the LangGraph pages too,
under `data/corpus/langchain/src/oss/langgraph/` once fetched), `pydantic-ai`, `adk`, `field-guide` and `repo`.
`Retriever.search(query, k, source)` in `src/slop_academy/store/retriever.py` already takes
a filter: one source name or a list of them, turned into a Qdrant `FieldCondition` with
`MatchValue` or `MatchAny` by `source_filter()` and applied to the dense and the sparse
search alike. `./slop search -s adk "..."` shows a filtered search from the command line.

The `router` hook on the same class takes a `SourceRouter` (`route(query) -> list[str] |
None`). When it is set and the caller gave no explicit source, the retriever asks it and
filters by its answer; `None` or an empty list means "search everything". Nothing sets it by
default, and like every retriever hook it also applies to the searches agentic engines run
through `search_docs`.

The ground truth for routing is already in the datasets: every golden case lists
`expected_sources` with their `source`, and a `topic`. On a Qdrant server, filtering on an
indexed payload field is cheap (`_index_payload()` in `src/slop_academy/store/qdrant.py`
indexes `source`, `path` and `doc_hash`); the embedded store scans either way. The
[RAG](../field-guide/rag-and-vector-databases.md) page covers how retrieval works here.

## Where to work

- A new module next to `src/slop_academy/store/retriever.py` with your routers.
- `src/slop_academy/config.py`, `src/slop_academy/runtime.py` and `SETTING_KEYS` in
  `src/slop_academy/evals/experiments.py`: a setting that selects a router, wired into
  `Retriever(..., router=...)` and recorded with every experiment, as lab 02 does for the
  reranker.
- A small script under `scripts/` (or a test-style helper) that runs each router over the
  golden cases and prints routing accuracy, without retrieving.
- `tests/test_lab_hooks.py` has the router and list-filter contract as tests.

## Hints

- Start with routing accuracy, offline: for each case, the set of expected sources versus
  the router's set. Count three outcomes separately: exact, superset (safe, less useful),
  and missed (the right source filtered out, which caps recall at zero for that case).
  Misses are what the retrieval numbers will punish; supersets only cost the precision you
  were trying to buy.
- Rules first: framework names and API names ("StateGraph", "Runner", "RunContext") are
  strong signals and free. An embedding router can reuse the dense encoder: a centroid per
  source from a sample of its chunks (`VectorStore.iter_payloads()`), then cosine against
  `rt.dense.embed_query(question)`. An LLM router returns a `list[Literal[...]]` with
  structured output and costs a call per question; put its latency in the table.
- Return lists, not a single source. Cross-framework questions (the `golden-hard` set's
  `hx-` cases) need two sources, and a one-label classifier fails all of them. Questions
  about this repository's own code want `repo` plus whichever framework it wraps.
- A hard filter is all or nothing. A soft alternative searches twice (filtered and
  unfiltered) and fuses, or lets the router abstain below a confidence threshold. Compare a
  hard and a soft version on the same cases; the per-case table in `./slop eval diff` shows
  which questions a hard filter broke.
- Expect the effect to be small on the main golden set: when the question names the
  framework, the unfiltered search already finds it. Look for gains where wording is
  generic ("how do I pause for a human?") and several frameworks have a page on the same
  idea.
- LangGraph and LangChain share the `langchain` source, so a source filter cannot separate
  them. That needs a field the payload does not have yet; see the stretch goal.

## Eval command

```sh
./slop eval run --retrieval-only -x lab24-route-none
SLOP_ROUTER=rules ./slop eval run --retrieval-only -x lab24-route-rules
SLOP_ROUTER=llm ./slop eval run --retrieval-only -x lab24-route-llm
./slop eval list
./slop eval diff <lab24-route-none run> <lab24-route-rules run>
./slop eval run --retrieval-only -d golden-hard -x lab24-route-none-hard
SLOP_ROUTER=llm ./slop eval run --retrieval-only -d golden-hard -x lab24-route-llm-hard
./slop eval diff <lab24-route-none-hard run> <lab24-route-llm-hard run>
./slop eval run -e chain -n 40 -x lab24-chain-none
SLOP_ROUTER=llm ./slop eval run -e chain -n 40 -x lab24-chain-llm
./slop eval diff <lab24-chain-none run> <lab24-chain-llm run>
./slop eval history -p lab24-
```

(`SLOP_ROUTER` is the setting you add, recorded through `SETTING_KEYS` so the diff names
the router under "Settings that differ".) Success is a routing-accuracy table (exact,
superset, missed) per router, retrieval diffs on both golden sets whose `recall@5` and `mrr`
rows you can explain from it, and the list of cases each router broke, taken from the
diff's "Score changes of 0.25 or more" table (`hit@5` and `recall@5` are per-case scores,
so a case a filter broke shows there as a drop to zero). A router whose diff reads "no detectable difference" with fewer
missed routes than another is a fine result; say so. The retrieval-only runs over the whole
golden set give the narrowest brackets you will see in these labs, so a `recall@5` change
that still does not clear zero there is a real "no effect".

## Stretch goal

Add a `framework` payload field at ingest (derived from source and path, so LangGraph pages
get their own value), index it on the server path, and route on it instead of `source`.
Re-ingest, re-run the diffs and check that the `langgraph` and `langchain` questions are now
separable. Then give `./slop search` a repeatable `-s` so the list filter is reachable from
the command line.

## Checkpoint questions

1. Of exact, superset and missed routes, which one do the retrieval numbers punish and why,
   and what does a hard filter do to a case with a missed route that a soft one does not?
2. Why can a `source` filter not separate LangGraph questions from LangChain ones, and what
   has to change at ingest, in the payload index and in the router for it to work?
3. When does the router not run at all, and what does that mean for the queries the agentic
   engines send through `search_docs`?

---

Solution notes: [solutions/24-metadata-filters-and-source-routing.md](solutions/24-metadata-filters-and-source-routing.md). Open them only after attempting the lab.
