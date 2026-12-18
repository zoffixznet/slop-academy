# Lab 24 solution notes: metadata filters and source routing

Open this only after attempting [the lab](../24-metadata-filters-and-source-routing.md).

## Approach

The retriever already had everything below the router: `Retriever.search(query, k,
source)` turns one source or a list into a Qdrant filter for both legs, and the `router`
hook asks a `SourceRouter` when the caller gave no source. So the work is two routers, a
setting that picks one, a soft mode, and an offline scorer that measures routing accuracy
before any retrieval runs.

- `rules`: whole-word matches on framework and API names (`LangGraph`, `StateGraph`,
  `RunContext`, `ModelRetry`, `LlmAgent`, `ToolContext`, "slop", ...). No match means
  abstain (search everything). Free.
- `llm`: the chat model returns `{"sources": [...]}` through structured output, a
  `list[Literal[...]]` over the five sources, at temperature 0. One call per search.
- `SLOP_ROUTER_SOFT=true`: search the routed sources and everything, then fuse the two
  rankings with RRF, so a wrong route demotes the right chunk instead of removing it.

Both routers return lists, never one label: 23 of the 51 `golden-hard` cases (all 20 `hx-`
cases and 3 `hm-` cases) expect two sources, so a single-label classifier misses every one
of them by construction.

The embedding-centroid router from the hints was not built; the rules router already
reaches zero misses on the hard set at no cost, which leaves little room for it (see
What to try next).

## The code

`src/slop_academy/store/routing.py`, the rules router:

```python
SOURCES = ("langchain", "pydantic-ai", "adk", "field-guide", "repo")
SourceName = Literal["langchain", "pydantic-ai", "adk", "field-guide", "repo"]

KEYWORDS: dict[str, tuple[str, ...]] = {
    "langchain": ("langchain", "langgraph", "lcel", "langsmith", "create_agent", "stategraph",
                  "checkpointer", "basecheckpointsaver", "add_messages",
                  "humanintheloopmiddleware"),
    "pydantic-ai": ("pydantic ai", "pydantic-ai", "pydanticai", "pydantic_ai", "pydantic-graph",
                    "pydantic_graph", "pydantic-evals", "pydantic_evals", "runcontext",
                    "modelretry"),
    "adk": ("adk", "agent development kit", "llmagent", "sequentialagent", "parallelagent",
            "loopagent", "invocationcontext", "toolcontext", "callbackcontext"),
    "field-guide": ("field guide", "field-guide"),
    "repo": ("slop", "slop academy", "this repo", "this repository", "this codebase"),
}

_PATTERNS = {
    source: re.compile(r"(?<![\w-])(" + "|".join(re.escape(w) for w in words) + r")(?![\w-])", re.I)
    for source, words in KEYWORDS.items()
}

class KeywordRouter:
    name = "rules"

    def __init__(self, always: tuple[str, ...] = ("field-guide",)) -> None:
        self.always = always

    def route(self, query: str) -> list[str] | None:
        hits = {s for s in SOURCES if _PATTERNS[s].search(query)}
        if not hits:
            return None
        return [s for s in SOURCES if s in hits or s in self.always]
```

`always=("field-guide",)` is the one design decision that mattered (see Gotchas): the field
guide writes about every framework, so a framework name in the question does not rule it
out. The lookarounds treat `-` as part of a word so "pydantic-ai" does not also fire on a
bare "pydantic", and "padkit" is not ADK.

The LLM router, same module:

```python
class Route(BaseModel):
    sources: list[SourceName] = Field(
        description="Every source that could hold part of the answer; empty if unsure."
    )

ROUTER_PROMPT = """\
Pick the documentation sources that can answer the question. Sources:
- langchain: LangChain and LangGraph docs (agents, middleware, graphs, checkpointers).
- pydantic-ai: PydanticAI docs, including pydantic-graph and pydantic-evals.
- adk: Google Agent Development Kit (ADK) docs.
- field-guide: general guide to RAG, evals, guardrails, structured output, local models, VRAM.
- repo: the source code of the slop study-hall app itself (its engines, retriever, guards, evals).
Return every source that could hold part of the answer: a question comparing two frameworks
needs both, a question about slop's own code needs repo. Return an empty list when unsure.

Question: {question}"""

class LLMRouter:
    name = "llm"

    def __init__(self, chat: Any) -> None:
        self.structured = chat.with_structured_output(Route, method="json_schema", include_raw=True)

    def route(self, query: str) -> list[str] | None:
        started = time.perf_counter()
        try:
            out = self.structured.invoke(ROUTER_PROMPT.format(question=query))
            parsed = out.get("parsed") if isinstance(out, dict) else out
        except Exception as exc:  # a router failure must not fail the search
            log_event(log, "route_failed", error=str(exc)[:200])
            return None
        sources = sorted(set(parsed.sources), key=SOURCES.index) if parsed else []
        log_event(log, "route", sources=sources, ms=round((time.perf_counter() - started) * 1000))
        return sources or None

def build_router(name: str, settings: Any) -> KeywordRouter | LLMRouter | None:
    if not name:
        return None
    if name == "rules":
        return KeywordRouter()
    if name == "llm":
        from ..llm import langchain_chat_model
        return LLMRouter(langchain_chat_model(settings.chat, settings, temperature=0.0))
    raise ValueError(f"unknown router {name!r}")
```

`include_raw=True` makes a parse failure come back as `parsed=None` instead of an
exception, and either way the router abstains, so a bad route never fails a search.

`src/slop_academy/config.py`, two settings, both added to `SETTING_KEYS` in
`src/slop_academy/evals/experiments.py` so every experiment records them:

```python
router: Literal["", "rules", "llm"] = ""
router_soft: bool = False
```

`src/slop_academy/runtime.py` passes `router=build_router(settings.router, settings)` and
`route_soft=settings.router_soft` to `Retriever(...)`. In `Retriever.search()` the soft mode
is three lines around the existing fusion:

```python
soft = False
if not source and self.router is not None:
    source = self.router.route(query) or None
    soft = self.route_soft and source is not None
...
rankings = [self._search(q, k, source) for q in queries]
if soft:
    rankings += [self._search(q, k, None) for q in queries]
hits = rankings[0] if len(rankings) == 1 else fuse_results(rankings, k)
```

An explicit `source` from the caller (`./slop search -s adk`) still wins and is never
softened; soft mode only applies to what the router decided.

`scripts/route_accuracy.py` loads each dataset, calls `router.route(case.question)` and
buckets every case against the set of `expected_sources`:

```python
def bucket(expected: set[str], routed: list[str] | None) -> str:
    if not routed:
        return "abstain"
    got = set(routed)
    if got == expected:
        return "exact"
    return "superset" if expected <= got else "missed"
```

It times each call and prints a markdown table, with `-v` listing every missed case
(`uv run python scripts/route_accuracy.py rules llm -v`).

Tests (`tests/test_routing.py`): the keyword router's lists, whole-word matching and the
`always` sources; the LLM router with a fake structured chat (duplicates dropped and
ordered, an empty list and unparseable output both abstain); soft routing keeping
unrouted sources in the ranking on the in-memory store; the settings wiring a router into
the runtime and the default leaving it `None`.

## Measurement

### Routing accuracy, offline

| router | dataset | cases | exact | superset | abstain | missed | ms/question (median) |
|---|---|---|---|---|---|---|---|
| rules | golden | 254 | 0 | 221 | 32 | 1 | 0 |
| rules | golden-hard | 51 | 3 | 48 | 0 | 0 | 0 |
| llm | golden | 254 | 203 | 24 | 4 | 23 | 231 |
| llm | golden-hard | 51 | 43 | 6 | 0 | 2 | 254 |

The rules router is never "exact" on golden because every route adds the field guide, and
golden cases each expect one source; that is the price of its single miss (`repo-01`, which
names "the langgraph engine's `_route_grade`" without saying "slop", so it routes to
langchain and the field guide). The LLM router is much more precise and misses 23 golden
cases: 21 are `fg-` questions on general ideas ("how do you calibrate an LLM judge against
hand labels?") that it sends to a framework or to `repo` instead of the field guide, plus
`lc-05` (routed to pydantic-ai) and `repo-01` (routed to langchain). On the hard set it
misses `hm-11` and `hm-15`, again by dropping the field guide from a field-guide plus repo
question.

### Retrieval, golden (254 cases)

Retrieval-only runs, top-k 5, fetch-k 20, each diffed against `lab24-route-none` (B minus
A, paired):

| run | hit@5 | recall@5 | MRR | diff vs none |
|---|---|---|---|---|
| none | 0.89 [0.85, 0.93] | 0.88 [0.84, 0.92] | 0.74 [0.69, 0.78] | |
| rules | 0.89 [0.85, 0.93] | 0.89 [0.85, 0.93] | 0.74 [0.69, 0.78] | recall +0.00 [-0.01, +0.02], MRR +0.00 [-0.01, +0.01]: no detectable difference |
| rules, soft | 0.89 [0.85, 0.93] | 0.89 [0.85, 0.92] | 0.74 [0.69, 0.78] | recall +0.00 [0.00, +0.01], MRR -0.00 [-0.00, +0.00]: no detectable difference |
| llm | 0.83 [0.79, 0.88] | 0.83 [0.78, 0.87] | 0.71 [0.66, 0.76] | recall -0.06 [-0.09, -0.03], MRR -0.03 [-0.06, -0.00]: worse |
| llm, soft | 0.89 [0.85, 0.93] | 0.88 [0.84, 0.92] | 0.73 [0.68, 0.77] | recall +0.00 [-0.01, +0.01], MRR -0.01 [-0.03, +0.01]: no detectable difference |

The per-case sections explain every row from the routing table:

- rules (hard filter): three gains (`lc-06`, `pai-32`, `adk-11` go from a miss to a hit:
  the filter removed other sources' chunks that had pushed the right one out of the top
  5) and two losses:
  `repo-01`, the one routing miss, and `pai-48`, which was routed correctly (pydantic-ai
  plus the field guide) and still fell out of the top 5. See Gotchas.
- rules, soft: keeps `lc-06` and loses nothing.
- llm (hard filter): two gains (`lc-06`, `adk-11`), MRR up on `lc-01`, `lc-36`,
  `pai-04`, `pai-07`, `pai-16`, `fg-14`, `fg-23`, `repo-05`, and 16 cases lost outright: `lc-05`, `repo-01` and
  14 of the 21 `fg-` misses (`fg-02`, `fg-05`, `fg-18`, `fg-19`, `fg-26`, `fg-28`, `fg-29`,
  `fg-30`, `fg-31`, `fg-32`, `fg-34`, `fg-36`, `fg-41`, `fg-44`). The other seven `fg-`
  misses were already misses without routing, so the filter cost nothing there. This is
  the lab's "missed caps recall at zero", measured: -0.06 recall@5.
- llm, soft: the fusion brings 15 of the 16 back into the top 5 and keeps the gains; only
  `fg-44` is still lost. MRR still drops on most of the rescued `fg-` cases, from 1.0 to
  between 0.2 and 0.5, because only the unfiltered ranking carries them.

### Retrieval, golden-hard (51 cases)

| run | hit@5 | recall@5 | MRR | diff vs none |
|---|---|---|---|---|
| none | 0.67 [0.53, 0.80] | 0.45 [0.35, 0.56] | 0.42 [0.33, 0.53] | |
| rules | 0.71 [0.59, 0.82] | 0.47 [0.37, 0.58] | 0.45 [0.35, 0.56] | hit +0.04 [0.00, +0.10], recall +0.02 [-0.02, +0.06], MRR +0.03 [-0.00, +0.07]: no detectable difference |
| llm | 0.73 [0.61, 0.84] | 0.48 [0.38, 0.58] | 0.48 [0.38, 0.59] | hit +0.06 [0.00, +0.12], recall +0.03 [-0.01, +0.08], MRR +0.06 [-0.01, +0.13]: no detectable difference |
| llm, soft | 0.73 [0.61, 0.84] | 0.49 [0.39, 0.60] | 0.47 [0.37, 0.58] | recall +0.04 [+0.01, +0.08]: better; hit and MRR no detectable difference |

This is where routing earns something. `hx-01` (LangGraph versus ADK human approval) and
`hm-05` (a PydanticAI deferred approval) go from no hit to a hit under both routers; with
the LLM router `hr-15` (how slop chunks Python files) joins them, and `hx-13` finds its
second source. The losses are the routing misses: `hm-11` and `hm-15` keep their `repo`
half but lose MRR (1.0 to 0.33 and to 0.2), and `hm-11` half its recall, because the
field-guide half was filtered out; the
rules router's only loss is `hx-10` dropping from both sources to one, a superset route that
still lost a chunk. LLM routing with the soft fusion is the only configuration whose
interval clears zero, on recall@5 only, by +0.04 [+0.01, +0.08].

### End to end, chain on 40 golden cases

`lab24-route-chain-none` against `lab24-route-chain-llm` (judged; same 40 case ids):

| metric | none | llm router | difference |
|---|---|---|---|
| citations ok | 0.68 | 0.71 | +0.03 [-0.19, +0.26], no detectable difference |
| coverage | 0.60 | 0.60 | -0.00 [-0.10, +0.09], no detectable difference |
| faithful | 0.78 | 0.76 | -0.02 [-0.07, +0.02], no detectable difference |
| hit@5 | 0.75 | 0.75 | +0.00 [-0.08, +0.08], no detectable difference |
| MRR | 0.52 | 0.54 | +0.03 [-0.06, +0.10], no detectable difference |
| refusal correct | 0.93 | 0.90 | -0.03 [-0.10, +0.05], no detectable difference |
| schema valid | 1.00 | 0.97 | -0.03 [-0.07, 0.00], no detectable difference |
| latency s | 4.26 | 5.76 | +1.50 [-0.39, +4.54], no detectable difference |

The first 40 golden cases are `lc-`, `lg-`, `pai-` and `adk-` questions that name their
framework, so routing changes little: `lc-06` gains its hit and is answered instead of
refused, `lc-05` loses its hit (the LLM sent `with_structured_output` to pydantic-ai) and is
refused. The schema failure is `lc-04`: routed to langchain, all five chunks came from the
same structured-output page and the model's answer ran on until the JSON was cut off, three
calls and 57 seconds. That one case is almost all of the latency row; without it the paired
median cost of routing is +0.39 s per question, in line with the 231 ms routing call.

### Verdict

On the main golden set, routing is worth nothing and the LLM router as a hard filter is a
measurable regression (-0.06 recall@5) caused entirely by its missed routes. On the hard
set both routers lean positive and LLM routing with soft fusion is the one detectable
gain. The rules router, with the field guide always included, is the safe default: free,
one miss in 305 cases, no detectable harm. If you route with an LLM, route soft.

## Gotchas

- The first rules router did not add the field guide. It was "exact" on 200 golden cases
  and missed 22: 21 `fg-` questions mention a framework while the expected page is the
  field guide's, plus `repo-01`. On the hard set it missed `hm-11` and `hm-15`. Adding
  `field-guide` to every routed answer turned all of those into supersets. The LLM router
  makes exactly the same mistake on its own, which a prompt line could only partly fix.
- A correct superset route can still lose a case (`pai-48`, `hx-10`). Each leg fetches
  `fetch_k` (20) candidates before RRF; a filter removes competitors from both legs, so a
  chunk that sat at sparse rank 25 unfiltered enters the sparse top 20, gains a second
  RRF term and overtakes the right chunk. Filtering is not monotone under rank fusion with
  a cut.
- Retrieval-only runs reported `mean_latency_s` 0 when these runs were made, so the router's
  cost never showed in their diffs; the accuracy script's timing column and the chain run are
  where it showed. They now record each search's time (see the changelog).
- The router hook applies to every search the retriever runs, including each
  `search_docs` call an agentic engine makes. With the LLM router that is one extra chat
  call per tool call, not per question.
- "slop" as a keyword is both too broad and too narrow: it fires on any question that
  says "slop" and misses a question about the repo's code that only names an internal
  function (`repo-01`).
- Soft mode doubles the searches (two dense and two sparse queries per question). The
  embedded store scans either way, so on it a filter saves no time; on a Qdrant server the
  `source` payload index makes the filtered leg cheap.

## What to try next

- An abstaining LLM router: ask for a confidence too and abstain below a threshold, or
  only trust it when it agrees with the rules router; the misses are concentrated on
  general-concept questions where it is least sure.
- The embedding-centroid router from the hints, scored with the same script. Expect it to
  struggle on the field guide for the same reason the LLM does: its pages are about the
  same ideas as the framework docs.
- The stretch goal: a `framework` payload field so LangGraph questions can be separated
  from LangChain ones, then rerun the `lg-` cases routed to it.
- Raise `fetch_k` with the hard filter to see whether the `pai-48` style losses disappear,
  and whether routing then gains on the main set.

## Changelog

- 2026-10-22: the runs above predate the datasets' second pass (`docs/evals/dataset-changelog.md`):
  three golden-hard expected sources (`hx-06`, `hx-07`, `hx-17`) and one golden one (`fg-16`)
  changed, so re-running the retrieval-only commands against the current files can move the
  hard-set rows by a case or two. The cases named above (`fg-36`, `fg-41`, `hm-11`, `hm-15`,
  `hx-13`) only had key points edited, which routing and retrieval metrics never read.
- 2026-10-24: `golden-hard` now runs inside a retrieval scope (see
  `docs/evals/dataset-changelog.md`). The golden-hard runs here searched the whole index, so a
  re-run gives different absolute numbers; the paired differences within each run pair stand.
- 2026-12-17: retrieval-only rows now record each search's own time as `latency_s` (the
  router's call included), so a diff of two retrieval-only runs shows the router's cost in its
  `latency s` row. The runs above predate that and recorded 0.
