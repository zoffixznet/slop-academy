# Lab 28: GraphRAG-lite: entities, relations and graph-neighbourhood retrieval

## Goal

Build a small knowledge graph from the corpus with the local model (entities such as
classes, functions, settings and concepts, and typed relations between them, each linked to
the chunks it came from), retrieve by graph neighbourhood, and fuse that with the existing
hybrid retrieval. Measure it against plain hybrid retrieval on the `golden-hard` multi-hop
(`hm-`) and cross-framework (`hx-`) cases, where the second chunk an answer needs is often
connected to the first by a named thing rather than by wording. Report what the graph costs
to build and to query, and where it helps or hurts.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Retrieval" for
  the hybrid search and the fusion a graph's list joins, "Indexing source code: the `repo`
  source" for the chunks whose headings are qualified names (the easiest entities to
  resolve), and in "Common mistakes" the entries "Asking a one-shot retriever a two-chunk
  question" and "Treating a source filter as monotone under fusion".
- [Structured output validation](../field-guide/structured-output.md): "Where this repo uses
  it" for the structured calls the extractor reuses, and "Trusting an output mode because it
  works on another provider" in "Common mistakes" before you pick one for it.
- [Multi-agent orchestration](../field-guide/multi-agent-orchestration.md), "Orchestration
  vs. a better single retrieval" in "Design trade-offs and alternatives": graph expansion as
  one of the answers to the multi-hop miss that needs no second model call, and the one diff
  that compares them all.
- Reading guides: [Qdrant client](../field-guide/reading-the-source/qdrant-client.md), item
  7 (`reciprocal_rank_fusion`, the library's version of `fuse_results()`), and
  [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md), item 5, for how a
  structured output is requested and validated.
- Failure mode [11, retrieval misses on multi-hop questions](../field-guide/failure-modes.md#11-retrieval-misses-on-multi-hop-questions):
  the cases and the recall numbers this lab tries to move.
- [Exercise 01](../exercises/01-hybrid-search-sparse-half.md): one leg of the hybrid search
  silently dropped, which is what a bad expander does to the fusion from the other side.
- Design rationale: [hybrid retrieval with fusion](../design-rationale.md#hybrid-retrieval-with-fusion),
  [one retriever for every framework](../design-rationale.md#one-retriever-for-every-framework)
  (why the hook is in the retriever and reaches every engine) and
  [the repository as its own corpus](../design-rationale.md#the-repository-as-its-own-corpus).
- Related labs: [23](23-query-rewriting-hyde-multi-query.md) attacks the same cases by
  rewriting the query and is the comparison in the stretch goal;
  [24](24-metadata-filters-and-source-routing.md) adds filters a graph can seed from;
  [13](13-multi-agent-orchestration.md) splits a multi-hop question across workers instead.

## Background

`Retriever.search()` in `src/slop_academy/store/retriever.py` runs one hybrid search (dense
plus BM25-style sparse, fused with RRF). Its `expander` hook (the `Expander` protocol in the
same file) receives the query, the hybrid hits and `k`, and returns one more ranked list of
chunks; the retriever fuses that list with the hits using `fuse_results()`, so a chunk the
graph ranks high and hybrid also found rises, and a chunk only the graph found can still
enter the top k. Chunks the expander returns without a `dense_score` keep `None`, so the
refusal floor (`min_dense_score`) still depends on what the hybrid search found. The hook
runs for every search, including the agentic engines' `search_docs` calls.

`VectorStore.all_chunks()` in `src/slop_academy/store/qdrant.py` returns every stored chunk
(id, source, path, heading, text, `doc_hash`), which is what you extract from;
`VectorStore.get_chunks(ids)` turns the chunk ids your graph stores back into chunks.
Chunk ids are stable across re-ingests while the text is unchanged, and `doc_hash` tells you
when a document changed and its extractions are stale.

The multi-hop and cross-framework cases in `golden-hard` list two expected sources each, and
`recall@5` is the fraction of the two in the top five, so a case scores 1 only when both
are. `--retrieval-only` scores
retrieval with no answer generation, and `--case 'hm-*' --case 'hx-*'` selects those 35
cases. Lab 23 attacks the same cases by rewriting the query; this lab attacks them by
following links in the data. The [RAG](../field-guide/rag-and-vector-databases.md) page
covers the retrieval pipeline.

## Where to work

- A script under `scripts/` that extracts entities and relations from chunks with the local
  model and writes them to a graph store under the data directory. Structured output keeps
  the extraction parseable: a Pydantic model with a list of entities (name, type) and a list
  of relations (subject, relation, object), through `pydantic_ai_model()` or
  `langchain_chat_model()` in `src/slop_academy/llm.py`.
- The graph store: SQLite tables (entities, aliases, edges, entity-to-chunk mentions) are
  enough and need no new dependency. Keep extractions keyed by chunk id and `doc_hash`, so a
  rerun only extracts what changed.
- A class that satisfies `Expander`, next to `src/slop_academy/store/retriever.py`, wired
  from a setting in `src/slop_academy/config.py` and `build_runtime()` in
  `src/slop_academy/runtime.py` (`Retriever(..., expander=...)`), and listed in
  `SETTING_KEYS` in `src/slop_academy/evals/experiments.py`.
- `tests/test_lab_hooks_27_30.py` shows the hook's contract; test your expander against a
  tiny hand-built graph over the fixture corpus.

## Hints

- Count before you extract. The full corpus is thousands of chunks, and one extraction call
  per chunk with a 4B model is hours. Start with the sources the `hm-` and `hx-` cases cite
  plus a sample of the rest, measure seconds per chunk and entities per chunk, then decide
  how far to go. A run that can stop and resume (skip chunk ids already extracted) is worth
  writing first.
- Entity resolution is most of the work. `interrupt`, `interrupt()`, `langgraph.types.interrupt`
  and "the interrupt function" are one node. Normalise names (case, trailing parentheses,
  module prefixes), keep an alias table, and look at the 30 most-connected entities before
  trusting anything: if they are "agent", "model" and "tool", those hubs connect everything
  to everything and the neighbourhood is the whole corpus.
- Give the model the entity types you care about (class, function, parameter, setting,
  concept, framework) and an example of each in the prompt. Ask for relations only between
  entities in the same chunk, with a small fixed vocabulary (`configures`, `returns`,
  `raises`, `part_of`, `alternative_to`), and drop the rest; a free-form relation label per
  edge is unqueryable.
- Linking the query to the graph: exact and alias matches on the query's identifiers first
  (backticks, CamelCase, snake_case, `()`), then an embedding match on entity names for the
  rest. Seeding from the entities in the top two or three hybrid hits as well is often
  better than the query alone; the hook passes you the hits for that reason.
- Ranking the neighbourhood: one hop is usually enough. Score a candidate chunk by how many
  seed entities and one-hop neighbours it mentions, with hub entities down-weighted (inverse
  degree), and return it ranked. Cap the list (20 or so): the fusion only needs the top.
- `hx-` cases name two frameworks; an `alternative_to` or shared-concept edge between, say,
  LangGraph's interrupt and ADK's long-running tools is exactly the link hybrid retrieval
  misses. Check whether your graph has any cross-framework edges at all before measuring.
- Report the build cost (model calls, wall time, entities, edges) next to the recall gain,
  and look at the cases that got worse: graph chunks that push a correct hybrid hit out of
  the top five are the price of fusion.

## Eval command

```sh
./slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x lab28-hybrid
SLOP_EXPANDER=graph ./slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' \
    -x lab28-graph
./slop eval diff <lab28-hybrid run> <lab28-graph run>
# whole golden set, to check the graph does not hurt single-hop questions:
./slop eval run --retrieval-only -x lab28-hybrid-main
SLOP_EXPANDER=graph ./slop eval run --retrieval-only -x lab28-graph-main
./slop eval diff <lab28-hybrid-main run> <lab28-graph-main run>
# end to end on the hard cases, to see whether recall turns into coverage:
./slop eval run -e chain -d golden-hard --case 'hm-*' --case 'hx-*' -x lab28-chain-hybrid
SLOP_EXPANDER=graph ./slop eval run -e chain -d golden-hard --case 'hm-*' --case 'hx-*' -x lab28-chain-graph
./slop eval diff <lab28-chain-hybrid run> <lab28-chain-graph run>
./slop eval history -p lab28-
```

(`SLOP_EXPANDER` is the setting you add; name it as you like.) Success is a retrieval-only
diff on the hard cases whose `recall@5` row reads "B better by ..." with its interval, no
detectable loss on the main golden set, and a table with build cost, `recall@5`, `hit@5`,
`mrr` and added latency per query for hybrid alone and hybrid plus graph. The write-up names
two cases the graph fixed and one it broke, with the graph path that explains each.

## Stretch goal

Add community summaries, the part of GraphRAG that answers "global" questions: cluster the
graph (connected components after dropping hubs is a fine start), have the model write a
short summary of each cluster, index the summaries as extra chunks, and test them on
questions that span a whole framework ("what are the ways LangGraph can pause a run?").
Then compare against lab 23's best query transform on the same cases: which one is worth
its cost?

## Checkpoint questions

1. A chunk only the graph returned has a `dense_score` of `None`. Where does it land after
   fusion relative to a chunk both lists ranked tenth, and why can it never move the refusal
   floor?
2. Which facts about a hub entity (its degree, what it connects, what a query seeded from it
   returns) tell you to down-weight or drop it, and what does the `recall@5` table look like
   when you do not?
3. Chunk ids survive a re-ingest while the text is unchanged. Which stored field tells you an
   extraction is stale, and what does the build script skip on its second run because of it?

---

Solution notes: [solutions/28-graphrag-lite.md](solutions/28-graphrag-lite.md). Open them only after attempting the lab.
