# Lab 28 solution notes: GraphRAG-lite, a knowledge graph next to hybrid retrieval

Open this only after attempting [the lab](../28-graphrag-lite.md).

## Approach

Three pieces, each small on its own: an extraction script that turns chunks into entities and
typed relations with the local model, a SQLite graph store keyed by chunk id and `doc_hash`,
and a `GraphExpander` that the retriever's `expander` hook calls on every search.

The order of work followed the hints. Counting first: the index holds 8,146 chunks, and the
4B chat model takes about 4 seconds per chunk with structured output, so the whole corpus is
about nine hours of GPU time. The 51 documents the `hm-` and `hx-` cases cite are 1,477 of
those chunks. The graph was built over all of them plus a seeded 3% sample of the rest, 1,655
chunks in 6,686 seconds of model time (1 h 51 min) with no failed extraction. To know whether
the model's extraction is worth that, a second extractor needs no model at all: it takes the
code-shaped names in a chunk (backticks, dotted paths, CamelCase, snake_case) and builds a
graph of shared names with no relations, over the whole corpus, in 55 seconds.

Most of the effort went into two places the hints point at: entity resolution (one normalised
key per thing, an alias table for the surface forms) and deciding how much of the top five the
graph is allowed to touch. Fusing the whole ranked neighbourhood with the hybrid hits as an
equal RRF list lifts MRR on the hard cases and costs recall and MRR on the main golden set,
because a chunk that mentions many seed entities outranks a correct single-hop hit. The
default is therefore one slot: the graph proposes at most one new chunk, which can only take
fifth place, and only for an entity the query names. A stricter option, `graph_gap_only`,
takes the slot only for a named entity that none of the hits mentions. Neither moves `recall@5`
on the hard cases; the measurement below says why.

The full change is about 1,200 lines (`graph.py` alone is over 500), more than snippets can
carry, so it lives on the `solutions/lab-28` branch. The snippets below are the parts that
carry the design.

## The code

### The graph store

`src/slop_academy/store/graph.py` holds the schema, the name normalisation, the store and the
expander. One SQLite file under the data directory, no new dependency:

```sql
CREATE TABLE extractions (chunk_id TEXT PRIMARY KEY, doc_hash TEXT NOT NULL, source TEXT NOT NULL,
    model TEXT NOT NULL, seconds REAL NOT NULL, entities INTEGER NOT NULL,
    relations INTEGER NOT NULL, error TEXT);
CREATE TABLE entities (id INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
    type TEXT NOT NULL);
CREATE TABLE aliases (alias TEXT PRIMARY KEY, entity_id INTEGER NOT NULL REFERENCES entities(id));
CREATE TABLE mentions (entity_id INTEGER NOT NULL, chunk_id TEXT NOT NULL,
    PRIMARY KEY (entity_id, chunk_id));
CREATE TABLE edges (src INTEGER NOT NULL, rel TEXT NOT NULL, dst INTEGER NOT NULL,
    chunk_id TEXT NOT NULL, PRIMARY KEY (src, rel, dst, chunk_id));
CREATE TABLE entity_vectors (entity_id INTEGER PRIMARY KEY, model TEXT NOT NULL, vec BLOB NOT NULL);
```

`extractions` is what makes reruns cheap: `GraphStore.extracted()` returns chunk id to
`doc_hash` for every chunk extracted without an error, the build script skips a chunk whose
hash still matches, and `GraphStore.prune()` drops chunks that left the index. Saving a chunk
first forgets its old mentions and edges, so a changed chunk is replaced, not merged.

Entity resolution is a normalised key:

```python
def normalize(name: str) -> str:
    s = name.strip().strip("`'\"").strip()
    while _CALL.search(s):                 # interrupt() -> interrupt
        s = _CALL.sub("", s).strip()
    s = s.lower()
    for article in ("the ", "a ", "an "):
        if s.startswith(article):
            s = s[len(article):]
    for word in (" function", " method", " class", " parameter", " argument", " setting",
                 " option", " decorator", " attribute", " field"):
        if s.endswith(word) and len(s) > len(word):
            s = s[: -len(word)]            # "the interrupt function" -> interrupt
    s = s.strip()
    if "." in s and " " not in s and not s.startswith("."):
        _, _, last = s.rpartition(".")
        if last and last not in _FILE_EXT:  # langgraph.types.interrupt -> interrupt
            s = last
    return re.sub(r"[\s_\-]+", " ", s).strip(" .:")   # thread_id and "thread id" meet
```

`GraphStore._entity()` looks a name up by alias, then by key, inserts it if new, and records
both the key and the lower-cased surface form as aliases. The whole graph is loaded into
memory for queries (`GraphStore.load()` returns names, alias keys, entity to chunks, chunk to
entities and the undirected neighbour sets): a few thousand entities load in tens of
milliseconds.

### Extraction

`src/slop_academy/store/graph_extract.py`. The Literal fields become enums in the JSON schema
Ollama constrains decoding with, so the types and the relation vocabulary cannot drift:

```python
EntityType = Literal["class", "function", "parameter", "setting", "concept", "framework"]
Relation = Literal["configures", "returns", "raises", "part_of", "alternative_to"]

class ExtractedEntity(BaseModel):
    name: str = Field(description="As written in the text, without call parentheses")
    type: EntityType

class ExtractedRelation(BaseModel):
    subject: str
    relation: Relation
    object: str

class Extraction(BaseModel):
    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]
```

The prompt lists each type with real examples from the corpus (`StateGraph`, `interrupt`,
`thread_id`, `recursion_limit`, "tool confirmation", "Google ADK"), asks for at most 12
entities and 10 relations, tells the model to skip generic words ("agent", "model", "tool",
"user"), and gives the passage with its source and heading, cut to 2,000 characters.
`clean()` deduplicates by normalised key and keeps only relations whose two ends are among the
chunk's own entities. The loop saves one chunk per transaction, so stopping it loses at most
one chunk:

```python
structured = llm.with_structured_output(Extraction, method="json_schema", include_raw=True)
for chunk in chunks:
    if deadline is not None and time.monotonic() >= deadline:
        break
    started = time.perf_counter()
    parsed, error = None, None
    for _ in range(retries + 1):
        try:
            parsed = structured.invoke(prompt_for(chunk)).get("parsed")
        except Exception as exc:  # a timeout or a dropped connection costs one chunk
            error = f"{type(exc).__name__}: {exc}"[:300]
        if parsed is not None:
            error = None
            break
    if parsed is None:
        graph.save(chunk, [], [], model=model, seconds=..., error=error or "no parseable extraction")
    else:
        entities, relations = clean(parsed)
        graph.save(chunk, entities, relations, model=model, seconds=...)
```

The model-free control, `identifier_entities(chunk)`, runs a regular expression for
backticked spans, dotted paths, CamelCase and snake_case over the chunk text and types each
name by its shape (UPPER_SNAKE is a setting, CamelCase a class, dotted or snake_case a
function), at most 30 per chunk, with no relations.

`scripts/build_graph.py` drives both:

```sh
uv run python scripts/build_graph.py --plan                       # counts, no model calls
uv run python scripts/build_graph.py --docs cited.txt --minutes 60  # source:path per line
uv run python scripts/build_graph.py --sample 0.1 --seed 7         # a tenth of every document
uv run python scripts/build_graph.py --extractor identifiers       # no model, whole corpus
uv run python scripts/build_graph.py --report                      # stats and top entities
```

After extracting it embeds every entity name it has not embedded yet (`"name (type)"` with the
configured dense encoder, stored in `entity_vectors` under the encoder's name) and prints the
build cost and the 30 most-mentioned entities.

### The expander

`GraphExpander` in `src/slop_academy/store/graph.py` satisfies the `Expander` protocol.

Linking the query: every identifier in it (backticks, dotted paths, CamelCase, snake_case,
`name()`) and every one-to-three-word n-gram that does not start or end with a stop word is
looked up by alias, normalised key and naive singular, skipping any form shorter than three
characters (`re.S` normalises to `s`, which the "s" of "what's" would otherwise match); a match
gets weight 1. Then the five
entity names nearest the query embedding with a cosine of at least 0.75 join with their
similarity as the weight. Entities mentioned by more than 2% of the extracted chunks are hubs
and never link anything:

```python
def _hub(self, entity):
    g = self.data
    return g.df(entity) > max(3, self.max_df * g.chunks)
```

Ranking the neighbourhood: the query's entities, the entities of the top three hybrid hits
(weight 0.5), and the one-hop neighbours of both (half their seed's weight), each scored by
weight times `log(1 + chunks / df)`, summed per chunk that mentions them, top 20.

What `expand()` returns is the part that decides whether the graph helps. `fuse_results()` is
plain RRF, so a list that repeats the first hits ahead of one new chunk keeps those hits in
their places and contests only the last one:

```python
def expand(self, query, hits, k):
    linked = self.link(query)
    ranked = self.rank(query, hits, linked)
    known = {h.chunk.id: h.chunk for h in hits}
    if self.slots > 0:
        g = self.data
        wanted = set(linked)
        if self.gap_only:
            # Only entities the query names outright (weight 1), not its nearest names.
            named = {e for e, w in linked.items() if w >= 1.0}
            wanted = named.difference(*(g.chunk_entities.get(h.chunk.id, ()) for h in hits))
        ranked = [(cid, s) for cid, s in ranked
                  if cid not in known and g.chunk_entities.get(cid, set()) & wanted]
    fetched = {c.id: c for c in self.store.get_chunks([c for c, _ in ranked if c not in known])}
    hit_docs = {(h.chunk.source, h.chunk.path) for h in hits}
    found = []
    for chunk_id, score in ranked:
        chunk = known.get(chunk_id) or fetched.get(chunk_id)
        if chunk is None:
            continue  # extracted from a chunk that has since been re-ingested away
        if self.slots > 0:
            if self.other_docs and (chunk.source, chunk.path) in hit_docs:
                continue
            if len(found) == self.slots:
                break
        found.append(RetrievedChunk(chunk=chunk, score=round(score, 4), rank=0))
    if self.slots > 0 and found:
        found = hits[: max(0, k - 1 - self.slots)] + found
    return [h.model_copy(update={"rank": i}) for i, h in enumerate(found, start=1)]
```

With k = 5 and one slot the list is three hits and the graph chunk. After fusion the first
three hits score twice and keep places one to three, the graph chunk and the fourth hit tie
on `1/(60+4)` (`rrf_fuse()` breaks ties by chunk id), and the fifth hit drops out. Graph
chunks carry no `dense_score`, so the refusal floor still depends on what hybrid search found.

### Wiring

`src/slop_academy/config.py`:

```python
# One more ranked list fused into every search: "graph" reads the knowledge graph that
# scripts/build_graph.py builds (graph_db, default <data_dir>/graph.sqlite). Empty is off.
expander: Literal["", "graph"] = ""
graph_db: Path | None = None
# How many of the top k places the graph may take; 0 fuses its whole neighbourhood as an
# equal ranking instead.
graph_slots: int = Field(1, ge=0)
# Only let the graph add a chunk for an entity the query names that no hit mentions.
graph_gap_only: bool = False

@property
def graph_path(self) -> Path:
    return (self.graph_db or self.data_path / "graph.sqlite").expanduser()
```

`build_runtime()` in `src/slop_academy/runtime.py` passes
`build_expander(settings.expander, settings.graph_path, store, dense, slots=settings.graph_slots, gap_only=settings.graph_gap_only)`
to `Retriever(..., expander=expander)`; `build_expander()` returns `None` for an empty name
and raises a `ConfigError` with a hint to run the build script when the graph file is
missing. `expander`, `graph_db`, `graph_slots` and `graph_gap_only` go into `SETTING_KEYS` in
`src/slop_academy/evals/experiments.py`, so `./slop eval diff` lists them under "Settings that
differ".

Tests (`tests/test_graph.py`, 22 of them) build a five-chunk graph by hand over the fixture
corpus: `interrupt()` and `checkpointer` in the human-in-the-loop chunk, `checkpointer` and
`thread_id` in the persistence chunk, `before_model_callback` in the ADK callbacks chunk, and
LangGraph in four chunks so it is a hub. They cover the normalisation of each spelling,
replacing a chunk on save, pruning, `clean()`, the extraction loop with a fake structured
model (including a failure and the deadline), hubs linking nothing, seeding from hits,
linking a paraphrase through entity vectors from the hash embedder, one- and two-letter keys
linking nothing, the one-slot list, the
document and gap filters, stale mentions, fusion through `Retriever.search()` with the
`dense_score` left empty, and the settings wiring.

## Measurement

All runs are retrieval-only at k = 5 against the same index, on the 35 `hm-`/`hx-` cases of
`golden-hard` ("hard") and the 254 cases of `golden` ("main"), each paired with its hybrid
baseline through `./slop eval diff`:

```sh
./slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x lab28-hybrid
./slop eval run --retrieval-only -x lab28-hybrid-main
SLOP_EXPANDER=graph ./slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x lab28-graph
SLOP_EXPANDER=graph ./slop eval run --retrieval-only -x lab28-graph-main
SLOP_EXPANDER=graph SLOP_GRAPH_SLOTS=0 ./slop eval run --retrieval-only -d golden-hard \
    --case 'hm-*' --case 'hx-*' -x lab28-graph-all
SLOP_EXPANDER=graph SLOP_GRAPH_GAP_ONLY=1 ./slop eval run --retrieval-only -d golden-hard \
    --case 'hm-*' --case 'hx-*' -x lab28-graph-gap
./slop eval diff <lab28-hybrid run> <lab28-graph run>
```

Each variant also runs on the main set (`-x lab28-graph-all-main` and so on). The identifier
graph is a second graph file, built and selected with `SLOP_GRAPH_DB`:

```sh
SLOP_GRAPH_DB=data/graph-ids.sqlite uv run python scripts/build_graph.py --extractor identifiers
SLOP_EXPANDER=graph SLOP_GRAPH_DB=data/graph-ids.sqlite ./slop eval run --retrieval-only \
    -d golden-hard --case 'hm-*' --case 'hx-*' -x lab28-ids
```

### Build cost

| graph | chunks | time | entities | mentions | edges | cross-source edges |
|---|---|---|---|---|---|---|
| model (`--docs` cited + `--sample 0.03`) | 1,655 | 6,686 s, 4.04 s/chunk, one structured call per chunk plus retries, none failed | 5,055 | 17,107 | 13,602 | 7,083 |
| identifiers only (`--extractor identifiers`) | 8,146 | 55 s, no model calls | 12,776 | 62,619 | 0 | 0 |

Both graphs also embed every entity name once with the dense encoder (`"name (type)"`), which
the linker uses for paraphrases. The model graph has cross-framework edges in plenty: 7,083
distinct entity pairs joined by an edge have their two ends mentioned in different sources.

### Retrieval

| variant | hard hit@5 | hard recall@5 | hard MRR | main hit@5 | main recall@5 | main MRR |
|---|---|---|---|---|---|---|
| hybrid alone | 0.60 | 0.37 | 0.37 | 0.87 | 0.86 | 0.73 |
| model graph, one slot (default) | 0.60 | 0.37 | 0.36 | 0.86 | 0.85 | 0.73 |
| model graph, one slot, gap only | 0.57 | 0.36 | 0.36 | 0.86 | 0.85 | 0.73 |
| model graph, whole neighbourhood (`graph_slots=0`) | 0.69 | 0.43 | 0.53 | 0.83 | 0.82 | 0.58 |
| identifier graph, one slot | 0.57 | 0.34 | 0.36 | 0.87 | 0.86 | 0.73 |
| identifier graph, whole neighbourhood | 0.57 | 0.36 | 0.39 | 0.86 | 0.85 | 0.65 |

The paired differences (graph minus hybrid, 95% bootstrap interval):

| variant | hard recall@5 | hard MRR | main recall@5 | main MRR |
|---|---|---|---|---|
| model graph, one slot | +0.00 [-0.06, +0.07] | -0.00 [-0.02, +0.02] | -0.01 [-0.02, +0.01] | -0.00 [-0.01, +0.00] |
| model graph, gap only | -0.01 [-0.07, +0.04] | -0.01 [-0.03, +0.01] | -0.01 [-0.02, +0.01] | -0.00 [-0.01, +0.00] |
| model graph, whole neighbourhood | +0.06 [-0.01, +0.13] | **+0.16 [+0.08, +0.25]** | **-0.04 [-0.07, -0.01]** | **-0.14 [-0.18, -0.11]** |
| identifier graph, one slot | -0.03 [-0.09, +0.03] | -0.01 [-0.03, +0.02] | +0.00 [-0.02, +0.02] | -0.00 [-0.00, +0.00] |
| identifier graph, whole neighbourhood | -0.01 [-0.07, +0.03] | +0.02 [-0.06, +0.11] | -0.01 [-0.02, +0.01] | **-0.08 [-0.12, -0.05]** |

Bold rows are the ones `./slop eval diff` calls "better" or "worse"; every other cell reads "no
detectable difference".

The success criterion is not met. No variant gives a `recall@5` row on the hard cases that
reads "B better by ...". The default one-slot graph is a wash on both sets. The whole
neighbourhood is the only variant that does something on the hard cases: MRR better by 0.16
[+0.08, +0.25] and recall@5 +0.06 with an interval that just crosses zero. It pays for that
on single-hop questions: recall@5 worse by 0.04 and MRR worse by 0.14 on the main set. The
graph without a model is no worse than the model's graph at one slot and costs a hundredth of
the build time; the model's relations only show up in the whole-neighbourhood variant, where
they lift MRR and the identifier graph does not.

### Added latency

Timed in-process over the 35 hard questions and the first 80 main questions, the hybrid search
on its own against `GraphExpander.expand()` on its hits:

| | median | p90 |
|---|---|---|
| hybrid search | 124 ms | 150 ms |
| graph expansion, model graph | 33 ms | 37 ms |
| graph expansion, identifier graph | 37 ms | 40 ms |
| loading the graph, once per process | 20 ms (model), 51 ms (identifiers) | |

The expansion embeds the query a second time for the entity-name match; the rest is a walk
over in-memory sets and one `get_chunks()` call for the chunks it proposes.

### Fixed and broken cases, with their graph paths

The one-slot graph fixed three hard cases and broke three, which is why its row is flat:

- `hx-08` fixed (hit@5 0 to 1). The query names `ParallelAgent`; no hit's chunk mentions it.
  Path: `ParallelAgent` (CamelCase in the query, an exact alias match) to the chunk "Parallel
  template workflow agent" of `adk:docs/agents/workflow-agents/parallel-agents.md`, the
  expected ADK source. This is the case the design is for, and the gap-only variant keeps it.
- `hx-04` fixed (hit@5 0 to 1). The query's "memory" and "conversation" link two concept
  entities. Path: `memory` to "Basic usage" in `langchain:src/oss/langgraph/stores.mdx`, the
  expected LangGraph source. The hits already mention `memory`, so gap only drops this fix.
- `hx-17` fixed on recall@5 (0.5 to 1). Path: "unit tests" to
  `langchain:src/oss/langgraph/test.mdx`.
- `hx-10` broken (hit@5 1 to 0). Path: `Ollama` to "Questions you should be able to answer" in
  `field-guide:vram-budget.md`, which took fifth place from `adk:docs/agents/models/ollama.md`,
  the expected source. That ADK chunk is about Ollama, but its extraction does not carry the
  `Ollama` entity, so to the graph the query's Ollama looked uncovered.
- `hx-11` broken (hit@5 1 to 0). Path: `pydantic_evals` and "evals" to the README's "What is in
  it", which took fifth place from `adk:docs/evaluate/criteria.md`.
- `hm-11` broken (recall@5 1 to 0.5). Path: "comparison" to the `ConfusionMatrixEvaluator`
  chunk of the pydantic-ai report evaluators page, which pushed out
  `repo:src/slop_academy/evals/stats.py`'s `paired_bootstrap`.

The graph proposed a chunk for all 35 hard cases. Each proposal costs the fifth hybrid hit (see
Gotchas), so the one-slot design is a bet on the fifth place every time, and it won as often as
it lost. The identifier graph breaks the same three cases (`hx-10`, `hx-11`, `hm-11`) and fixes
only `hx-15`.

The whole-neighbourhood variant brings a first expected chunk into the top five on `hm-08`,
`hm-10`, `hx-04` and `hx-08`, completes the pair on `hx-11` and `hx-17` (recall@5 0.5 to 1),
and lifts MRR to 1 on seven cases (`hm-01`, `hm-03`, `hm-09`, `hm-13`, `hx-11`, `hx-14`,
`hx-16`); it loses `hx-10` and half of `hm-13`. On the main set it costs the top place on
dozens of cases (MRR 1 to 0.5 is the common pattern), pushes twelve cases out of the top five
altogether and brings two in.

### End to end

```sh
./slop eval run -e chain -d golden-hard --case 'hm-*' --case 'hx-*' -x lab28-chain-hybrid
SLOP_EXPANDER=graph ./slop eval run -e chain -d golden-hard --case 'hm-*' --case 'hx-*' -x lab28-chain-graph
```

With the one-slot graph, coverage is 0.30 in both runs (0.00 [-0.11, +0.13]), faithfulness
0.54 against 0.57 (+0.03 [-0.03, +0.09]), valid citations 0.72 against 0.66 (-0.07 [-0.28,
+0.14]) and correct refusals 0.86 against 0.83 (-0.03 [-0.09, +0.00]): no detectable
difference on any metric. With retrieval unchanged in aggregate, there was nothing for the
answers to gain.

### Routing the graph to cross-framework questions (offline)

The whole neighbourhood helps the hard cases and hurts single-hop ones, so the obvious next
step is to use it only where it helps. As a cheap check, the per-case scores of the two runs
already made were recombined offline: the whole-neighbourhood result for a question that names
two or more frameworks (LangChain or `create_agent`, LangGraph, PydanticAI or pydantic-evals,
ADK), the hybrid result otherwise. That rule picks 18 of the 35 hard questions and 3 of the 254
main ones. Against hybrid alone: hard MRR better by 0.07 [+0.01, +0.15], hard recall@5 +0.04
[-0.01, +0.10], and no detectable difference on any metric of the main set. This is a
recombination of scores, not a run of a router, so take it as the reason to build one, not as
its result.

## Gotchas

- **Every graph proposal costs the fifth hit.** With one slot, `expand()` returns the first
  three hits and the graph chunk. After RRF the graph chunk and the fourth hit tie on
  `1/(60+4)` and the fifth hit falls to `1/(60+5)`, out of the top five. So whenever the graph
  proposes anything, the fifth hybrid hit is gone, and it proposed something for all 35 hard
  questions. On multi-hop questions the second expected chunk is often exactly that fifth
  hit, which is how `hx-10`, `hx-11` and `hm-11` broke.
- **The prompt's examples became the most-tagged concepts.** The extraction prompt gives
  "human-in-the-loop, tool confirmation, structured output, checkpointing" as example
  concepts. Those are four of the eight most-mentioned entities, and mostly in chunks that
  never use the phrase: `checkpointing` is tagged on 261 chunks and appears in the text of 6
  (2%), `tool confirmation` 163 and 8 (5%), `structured output` 526 and 46 (9%),
  `human-in-the-loop` 228 and 27 (12%). Code names are honest by comparison: `create_agent`
  91%, `interrupt` 91%, `RunContext` 100%. The hub rule (more than 2% of chunks) keeps these
  concepts out of linking, which hides the problem and also means the concept layer adds
  almost nothing.
- **Plain words are entities too.** The model extracts "memory", "comparison", "local",
  "check", "score" and "evals" as entities, each under the 2% hub line, so the n-gram linker
  matches them in ordinary questions. `hx-11` linked fourteen entities. Two of the three
  broken cases came in through such a word.
- **Short normalised keys match anything.** Dropping a module prefix turns `re.S` into `s`
  and `z.number` into `number`; the "s" of "what's" then linked `re.S` on 17 of the 35 hard
questions. The
  linker now skips forms shorter than three characters (the metrics did not move with the
  fix). The `number` kind of collision remains: the prefix rule that merges
  `langgraph.types.interrupt` with `interrupt` also merges unrelated names.
- **An entity missing from one chunk misleads the gap test.** `graph_gap_only` asks "does any
  hit mention this entity?". The ADK Ollama chunk in `hx-10` is about Ollama but its
  extraction does not carry the entity, so the graph treated Ollama as uncovered and replaced
  that very chunk.
- **The build holds the chat model for hours.** At about 4 seconds a chunk, even the cited
  documents are an hour and a half. `--minutes` stops starting new chunks after a time budget
  and each chunk is its own transaction, so the build runs in slices that release the model
  between them; a slice stopped with a signal keeps every chunk saved before it, and the next
  run skips every chunk whose `doc_hash` is unchanged.
- **Fusing the whole neighbourhood reorders the hits.** The neighbourhood list contains hit
  chunks in its own order. RRF averages the two orders, so the first hit, if the graph ranks
  it low, loses first place: main-set MRR drops by 0.14 while recall@5 drops by only 0.04.

## What to try next

- Build the router the offline check argues for: the whole neighbourhood for questions that
  name two frameworks, nothing for the rest, and measure it as its own experiment against
  `lab28-hybrid` on both sets.
- Let a cross-encoder (lab 02) choose between the fifth hit and the graph's chunk instead of an
  RRF tie, so the graph only wins the place when its chunk reads as more relevant.
- Link only code-shaped names (backticks, CamelCase, snake_case, dotted paths) to the slot,
  not plain-word n-grams. On the cases above that keeps `hx-08` and drops `hx-04`, `hx-10` and
  `hm-11`; `hx-11` would still break through `pydantic_evals`.
- Keep an extracted entity only if its name, or an alias, occurs in the chunk text. That would
  have dropped most of the prompt-example concepts, and it costs nothing at query time.
- The stretch goal (community summaries for "global" questions) and the comparison with lab
  23's best query transform on the same 35 cases were not attempted here.

## Changelog

- 2026-10-24: `golden-hard` now runs inside a retrieval scope (see
  `docs/evals/dataset-changelog.md`). The golden-hard runs here searched the whole index, so a
  re-run gives different absolute numbers; the paired differences within each run pair stand.
