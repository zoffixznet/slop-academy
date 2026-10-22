# Lab 24: metadata-filtered retrieval and source routing

## Goal

Route each question to the corpus sources that can answer it and retrieve with a metadata
filter, then measure when that helps and what a wrong route costs. Build at least two routers
(cheap rules or embeddings, and an LLM classifier), score their routing accuracy against the
golden sets' expected sources, and show the effect on `hit@5`, `recall@5` and `mrr` with
paired intervals, including the cross-framework questions a single-source route gets wrong
by construction.

## Background

Every chunk's payload in Qdrant carries `source`, `path`, `title`, `heading`, `url`,
`doc_hash` and, for code, `line_start` and `line_end` (`Chunk` in
`src/slop_academy/schemas.py`). The sources are the ones in
`src/slop_academy/corpus/sources.yaml`: `langchain` (which holds the LangGraph pages too,
under `data/corpus/langchain/src/oss/langgraph/` once fetched), `pydantic-ai`, `adk`, `field-guide` and `repo`.
`Retriever.search(query, k, source)` in `src/slop_academy/store/retriever.py` already takes
a filter: one source name or a list of them, turned into a Qdrant `FieldCondition` with
`MatchValue` or `MatchAny` by `source_filter()` and applied to the dense and the sparse
search alike. `slop search -s adk "..."` shows a filtered search from the command line.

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
  hard and a soft version on the same cases; the per-case table in `slop eval diff` shows
  which questions a hard filter broke.
- Expect the effect to be small on the main golden set: when the question names the
  framework, the unfiltered search already finds it. Look for gains where wording is
  generic ("how do I pause for a human?") and several frameworks have a page on the same
  idea.
- LangGraph and LangChain share the `langchain` source, so a source filter cannot separate
  them. That needs a field the payload does not have yet; see the stretch goal.

## Eval command

```sh
slop eval run --retrieval-only -x route-none
SLOP_ROUTER=rules slop eval run --retrieval-only -x route-rules
SLOP_ROUTER=llm slop eval run --retrieval-only -x route-llm
slop eval diff <route-none run> <route-rules run>
slop eval run --retrieval-only -d golden-hard -x route-none-hard
SLOP_ROUTER=llm slop eval run --retrieval-only -d golden-hard -x route-llm-hard
slop eval diff <route-none-hard run> <route-llm-hard run>
slop eval run -e chain -n 40 -x route-chain-none
SLOP_ROUTER=llm slop eval run -e chain -n 40 -x route-chain-llm
slop eval diff <route-chain-none run> <route-chain-llm run>
```

(`SLOP_ROUTER` is the setting you add.) Success is a routing-accuracy table (exact, superset,
missed) per router, retrieval diffs on both golden sets whose `recall@5` and `mrr` rows you
can explain from it, and the list of cases each router broke, taken from the diff's
per-case section. A router whose diff reads "no detectable difference" with fewer missed
routes than another is a fine result; say so.

## Stretch goal

Add a `framework` payload field at ingest (derived from source and path, so LangGraph pages
get their own value), index it on the server path, and route on it instead of `source`.
Re-ingest, re-run the diffs and check that the `langgraph` and `langchain` questions are now
separable. Then give `slop search` a repeatable `-s` so the list filter is reachable from
the command line.

---

Solution notes: [solutions/24-metadata-filters-and-source-routing.md](solutions/24-metadata-filters-and-source-routing.md). Open them only after attempting the lab.
