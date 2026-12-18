# Lab 23 solution notes: query rewriting, HyDE and multi-query retrieval

Open this only after attempting [the lab](../23-query-rewriting-hyde-multi-query.md).

## Approach

The retriever already has the hook (`QueryTransform` on `Retriever` in
`src/slop_academy/store/retriever.py`): the transform turns the question into the queries
actually run; one query replaces the question, several are each searched and fused. So the
work is three transforms that each make one model call, a setting that picks one, and a way to
see what they cost, since their model calls happen inside `search()` where no engine counts
them.

- **Rewrite**: one call that turns the question into a keyword-dense search query.
- **HyDE**: one call that writes the documentation passage that would answer the question,
  then searches with the passage. Three variants: the passage alone (`hyde`), the passage
  embedded with nomic's document prefix instead of the query prefix (`hyde-doc`), and the
  question plus the passage, fused (`hyde-q`).
- **Multi-query**: one structured-output call that splits the question into one
  self-contained query per framework or fact (decomposition, not paraphrase), with the
  original question kept as the first query (`multi`) or dropped (`multi-only`).

Each transform falls back to the plain question when its model call fails: a transform must
never turn a working search into an error. On top of the transforms, two retriever options
came out of the measurements: how several queries' rankings are merged (`rrf`, `rrf-fetch`,
`interleave`), and a gate that runs the transform only after a weak plain search (the
stretch goal).

## The code

`src/slop_academy/store/query_transforms.py` holds the transforms. The shared base counts
calls and seconds and swallows model failures:

```python
class _ModelTransform:
    name = ""

    def __init__(self, model):
        self.model = model  # a LangChain chat model
        self.calls = 0
        self.seconds = 0.0

    def transform(self, query: str) -> list[str]:
        started = time.perf_counter()
        self.calls += 1
        try:
            queries = self._queries(query)
        except Exception as exc:  # any model failure means "search as asked"
            log_event(log, "query_transform.error", transform=self.name, error=str(exc)[:200])
            queries = [query]
        self.seconds += time.perf_counter() - started
        queries = [q.strip() for q in queries if q and q.strip()] or [query]
        log_event(log, "query_transform", transform=self.name, query=query, queries=queries)
        return queries

    def _text(self, system: str, query: str) -> str:
        msg = self.model.invoke([SystemMessage(system), HumanMessage(query)])
        return str(msg.content).strip()
```

The three transforms are a prompt each. Multi-query uses structured output so the sub-queries
come back as a list, not as text to parse:

```python
class SubQueries(BaseModel):
    queries: list[str] = Field(description="self-contained search queries, at most 4")

class RewriteTransform(_ModelTransform):
    name = "rewrite"
    def _queries(self, query):
        return [self._text(REWRITE_PROMPT, query).splitlines()[0].strip().strip('"')]

class HydeTransform(_ModelTransform):
    name = "hyde"
    def __init__(self, model, keep_question=False):
        super().__init__(model)
        self.keep_question = keep_question
    def _queries(self, query):
        passage = self._text(HYDE_PROMPT, query)
        return [query, passage] if self.keep_question else [passage]

class MultiQueryTransform(_ModelTransform):
    name = "multi"
    def __init__(self, model, keep_question=True, max_queries=4):
        super().__init__(model)
        self.keep_question = keep_question
        self.max_queries = max_queries
        self._structured = model.with_structured_output(SubQueries, method="json_schema")
    def _queries(self, query):
        out = self._structured.invoke([SystemMessage(MULTI_PROMPT), HumanMessage(query)])
        subs = [q for q in out.queries if q.strip()][: self.max_queries]
        if self.keep_question:
            subs = [query, *[q for q in subs if q.strip() != query.strip()]]
        return subs
```

The prompts, in short: rewrite asks for "one search query ... keep every framework name, API
name and technical term from the question, drop filler words, add the most likely API names,
reply with the query only"; HyDE asks for "the documentation passage that answers the
question, as it would appear in the official docs of the framework it is about ... one
paragraph, at most 120 words"; multi-query asks to "split the question into the separate
searches needed ... one self-contained search query per framework or fact, naming the
framework in each. A simple question needs one query. At most 4 queries." Both rewrite and
HyDE name the corpus's frameworks so a 4B model knows what kind of docs it is writing for.

`hyde-doc` needs the passage embedded as a document. The retriever hands every query to
`dense.embed_query()`, so the runtime wraps the encoder instead of changing the retriever:

```python
class DocumentPrefixQueries:
    def __init__(self, inner: DenseEncoder):
        self.inner = inner
        self.name = inner.name  # the store's embedder check still passes
    def embed_documents(self, texts):
        return self.inner.embed_documents(texts)
    def embed_query(self, text):
        return self.inner.embed_documents([text])[0]
```

`build_query_transform(name, model)` maps the setting's value (`rewrite`, `hyde`, `hyde-doc`,
`hyde-q`, `multi`, `multi-only`) to an instance.

`src/slop_academy/config.py`: three settings, all off by default, each validated against its
list of names.

```python
query_transform: str = ""         # SLOP_QUERY_TRANSFORM
query_fusion: str = "rrf"         # SLOP_QUERY_FUSION: rrf, rrf-fetch or interleave
query_transform_gate: float = 0.0 # SLOP_QUERY_TRANSFORM_GATE: transform only below this top dense score
```

`src/slop_academy/runtime.py` builds the transform with the configured chat model at
temperature 0 and passes everything to the retriever:

```python
transform = None
search_dense = dense
if settings.query_transform:
    transform = build_query_transform(
        settings.query_transform,
        langchain_chat_model(ModelSpec(settings.chat_model), settings, temperature=0.0),
    )
    if settings.query_transform == "hyde-doc":
        search_dense = DocumentPrefixQueries(dense)
retriever = Retriever(
    store, search_dense, sparse, top_k=settings.top_k, fetch_k=settings.fetch_k,
    query_transform=transform, fusion=settings.query_fusion,
    transform_gate=settings.query_transform_gate,
)
```

All three names go into `SETTING_KEYS` in `src/slop_academy/evals/experiments.py`, so
`./slop eval diff` lists them under "Settings that differ".

Counting the cost: `--retrieval-only` rows used to report zero latency and zero LLM calls
(the runner now records the search's time on its own; see the changelog).
`_run_retrieval_only()` in `src/slop_academy/evals/runner.py` now reads the transform's
counter around each search and records the search's wall time, so `mean_llm_calls` and
`mean_latency_s` in the diff are the transform's price:

```python
transform = rt.retriever.query_transform

def task(question):
    calls_before = getattr(transform, "calls", 0)
    started = time.perf_counter()
    hits = rt.retriever.search(question)
    usage = Usage(
        llm_calls=getattr(transform, "calls", 0) - calls_before,
        latency_s=round(time.perf_counter() - started, 3),
    )
    return EngineResult(engine="retrieval", question=question, status="answered",
                        retrieved=hits, usage=usage)
```

and the case rows take `latency_s` and `llm_calls` from `rc.output.usage` instead of zeros.
In engine runs the transform's calls are still not in `mean_llm_calls`; add them yourself
(one per search) when comparing engines.

Merging several queries. The measurements below showed that per-query RRF lets chunks every
query agrees on crowd out the one chunk only the second hop's query found, so the retriever
got a round-robin alternative next to `fuse_results()`:

```python
def interleave_results(rankings, k):
    best = {}
    for hits in rankings:
        for h in hits:
            best[h.chunk.id] = max(best.get(h.chunk.id, 0.0), h.dense_score or 0.0)
    out, taken = [], set()
    depth = max((len(hits) for hits in rankings), default=0)
    for i in range(depth):
        for hits in rankings:
            if len(out) == k:
                return out
            if i >= len(hits) or hits[i].chunk.id in taken:
                continue
            h = hits[i]
            taken.add(h.chunk.id)
            rank = len(out) + 1
            out.append(h.model_copy(update={
                "score": 1.0 / (RRF_K + rank), "rank": rank,
                "dense_score": best[h.chunk.id] or h.dense_score,  # the refusal floor reads it
            }))
    return out
```

and `Retriever.search()` picks the merge and, with a gate, searches the question first:

```python
queries = [query]
first = None
if self.query_transform is not None:
    if self.transform_gate > 0:
        first = self._search(query, k, source)
        if self.max_dense_score(first) < self.transform_gate:
            first = None  # weak first pass: transform
    if first is None:
        queries = [q for q in self.query_transform.transform(query) if q.strip()] or [query]
...
if first is not None:
    hits = first
elif len(queries) == 1:
    hits = self._search(queries[0], k, source)
elif self.fusion == "interleave":
    hits = interleave_results([self._search(q, k, source) for q in queries], k)
else:
    per_query = self.fetch_k if self.fusion == "rrf-fetch" else k
    hits = fuse_results([self._search(q, per_query, source) for q in queries], k)
```

Tests (`tests/test_query_transforms.py`, scripted `FakeStructuredChat` models, in-memory
store): each transform's output shape and call counter, the fallback on unparseable
structured output and on an exhausted model, multi-query fusing one search per sub-query,
the document-prefix wrapper, the settings wiring (including rejecting unknown names), the
retrieval-only report carrying the calls, interleave keeping a chunk RRF outvotes, each fusion
mode matching its function, and the gate skipping the model call above the threshold and
making it below.

## Measurement

All runs use the local 4B chat model at temperature 0 for the transforms, the configured
nomic embeddings, and `top_k` 5. Retrieval-only runs cover the 35 `hm-` and `hx-` cases of
`golden-hard` (`--case 'hm-*' --case 'hx-*'`), each diffed against a plain run made in the
same session. The interval is the paired 95% bootstrap interval from `./slop eval diff`.

```sh
./slop eval run --retrieval-only -d golden-hard --case 'hm-*' --case 'hx-*' -x lab23-qt-none
for t in rewrite hyde hyde-doc hyde-q multi multi-only; do
  SLOP_QUERY_TRANSFORM=$t ./slop eval run --retrieval-only -d golden-hard \
    --case 'hm-*' --case 'hx-*' -x lab23-qt-$t
done
./slop eval diff <lab23-qt-none run> <lab23-qt-multi run>
```

**The three transforms, default RRF merge** (plain: recall@5 0.49, hit@5 0.71, MRR 0.51,
0.11 s per search):

| transform | recall@5 | B minus A | hit@5 | MRR | calls / question | latency / question |
|---|---|---|---|---|---|---|
| rewrite | 0.43 | -0.06 [-0.17, +0.04] | 0.66 | 0.43 | 1 | 0.48 s |
| hyde | 0.40 | -0.09 [-0.21, +0.04] | 0.66 | 0.43 | 1 | 0.95 s |
| hyde-doc | 0.39 | -0.10 [-0.21, 0.00] | 0.63 | 0.42 | 1 | 0.96 s |
| hyde-q | 0.44 | -0.04 [-0.10, +0.01] | 0.69 | 0.56 | 1 | 1.09 s |
| multi | 0.46 | -0.03 [-0.10, +0.04] | 0.74 | **0.61**, +0.10 [+0.02, +0.19] | 1 | 1.01 s |
| multi-only | 0.50 | +0.01 [-0.06, +0.09] | 0.77 | 0.59 | 1 | 0.90 s |

No transform moved `recall@5`, the number the lab is about: every row is "no detectable
difference", and rewrite and both HyDE-alone variants lean negative. The one paired win is
multi-query's MRR: the first expected source moves up (to rank 1 from rank 2 to 4 in six
cases), but the second does not come in. At `top_k` 5 the lab's success criterion is not
met by any transform; the `top_k` 10 runs at the end are where it is.

**Where the second hop goes.** A separate script ran the question and each `multi`
sub-query as its own plain search (top 20) and recorded the rank of each expected source.
Taking the union of every query's top 5, both sources are present for a recall of 0.66,
against 0.49 for the question alone (0.80 against 0.64 at top 20). So decomposition works:
the sub-queries find the second hop, usually at rank 1 or 2 of "how does ADK do X". The
merge into five slots throws it away (the RRF gotcha below).

```python
rt = build_runtime(Settings(query_transform="multi"))
multi, rt.retriever.query_transform = rt.retriever.query_transform, None
for case in hard_cases:  # the hm- and hx- cases of golden-hard
    ranks = []
    for q in multi.transform(case.question):  # the question first, then the sub-queries
        hits = rt.retriever.search(q, k=20)
        ranks.append([next((h.rank for h in hits
                            if e.matches(h.chunk.source, h.chunk.path, h.chunk.heading)), None)
                      for e in case.expected_sources])
    # a source counts at depth d if any query ranked it at d or better
```

Hence the fusion options:

| variant (against a plain rerun) | recall@5 | B minus A | hit@5 | MRR | calls | latency |
|---|---|---|---|---|---|---|
| multi, interleave | 0.49 | 0.00 [-0.07, +0.07] | 0.74 | 0.52 | 1 | 1.12 s |
| multi-only, interleave | 0.47 | -0.01 [-0.10, +0.07] | 0.74 | 0.58 | 1 | 0.93 s |
| hyde-q, interleave | 0.49 | 0.00 [-0.09, +0.07] | 0.74 | 0.50 | 1 | 1.10 s |
| multi, rrf-fetch | 0.46 | -0.03 [-0.09, +0.03] | 0.71 | 0.49 | 1 | 1.02 s |
| multi-only, rrf-fetch | 0.41 | -0.07 [-0.17, +0.03] | 0.69 | 0.46 | 1 | 0.90 s |
| hyde-q, rrf-fetch | 0.44 | -0.04 [-0.11, +0.03] | 0.71 | 0.55 | 1 | 1.51 s |
| multi, gate 0.80 | 0.51 | +0.03 [-0.04, +0.10] | 0.77 | **0.62**, +0.11 [+0.03, +0.20] | 0.77 | 1.04 s |

Interleaving gets the second hop into the five slots but pushes out a chunk the question
found, so recall is a wash and MRR falls back (multi with interleave against multi with RRF:
MRR -0.09 [-0.19, -0.01]). Fusing `fetch_k` per query is worse on every row.

**The main golden set** (254 cases, plain recall@5 0.88, MRR 0.74):

| transform | recall@5 B minus A | MRR B minus A | calls | latency |
|---|---|---|---|---|
| rewrite | **-0.05 [-0.09, -0.02]** | **-0.04 [-0.07, -0.01]** | 1 | 0.45 s |
| multi | -0.02 [-0.04, +0.01] | **-0.04 [-0.06, -0.01]** | 1 | 0.93 s |
| multi, gate 0.80 | -0.01 [-0.03, 0.00] | **-0.02 [-0.04, -0.01]** | 0.41 | 0.49 s |

As the lab warns, the always-on rewrite is a measurable loss on simple questions (worse on
recall, hit@5 and MRR, all with intervals clear of zero). Multi-query costs MRR there:
a single-hop question split into sub-queries is a question plus paraphrases, and the fused
list reshuffles a top hit that was already right.

**The stretch goal: a gate on the first pass's top dense score.** With
`SLOP_QUERY_TRANSFORM_GATE=0.8` the question is searched first and multi-query only runs when
the best dense score is under 0.80. On the hard set it fired on 77% of questions (the hard
questions are hard for the embedder too) and kept multi's MRR gain (+0.11 [+0.03, +0.20]
against plain) with 0.23 [0.09, 0.37] fewer calls per question than always-on multi. On the
main set it fired on 41% and halved multi's MRR cost. There was no recall gain for it to
keep, so the stretch goal's "most of the gain at a fraction of the calls" holds for MRR only.

**End to end** (`chain` engine, same 35 cases, answers judged by the same local 4B model,
which grades its own answers; a stronger judge needs a cloud key). Run headlines; coverage
and faithfulness are scored on answered cases only (28 of 35 here), and the diffs below pair
the cases both runs answered:

| run | coverage | faithfulness | recall@5 | LLM calls | latency |
|---|---|---|---|---|---|
| chain, no transform | 0.32 | 0.51 | 0.49 | 1.63 | 6.2 s |
| chain, multi | 0.36 | 0.56 | 0.51 | 1.60 + 1 transform call | 5.3 s |
| langgraph (its own rewrite loop) | 0.26 | 0.54 | 0.49 | 3.31 | 12.0 s |

`chain` with multi against plain `chain`: coverage 0.00 [-0.09, +0.11], faithfulness +0.04
[-0.02, +0.10], latency -0.96 s [-4.50, +1.32]: no detectable difference anywhere. Coverage
does not follow because recall did not move. `langgraph` against plain `chain`: coverage
**-0.08 [-0.14, -0.02]** ("B worse") at twice the calls and latency, so the lab's "rewrite
when needed" baseline is the worst of the three here. (`mean_llm_calls` in engine runs does
not include the transform's call; add one per search.)

**Giving the second hop room: `top_k` 10.** The union figure says the sub-queries find the
second source, but five slots cannot hold the question's best chunks and the hop's. With
`-k 10` (`recall@10`; plain 0.56, hit@10 0.74):

```sh
./slop eval run --retrieval-only -k 10 -d golden-hard --case 'hm-*' --case 'hx-*' -x lab23-k10-none
SLOP_QUERY_TRANSFORM=multi SLOP_QUERY_FUSION=interleave ./slop eval run --retrieval-only -k 10 \
  -d golden-hard --case 'hm-*' --case 'hx-*' -x lab23-k10-multi-interleave
```

| variant | recall@10 | B minus A | hit@10 | MRR | latency |
|---|---|---|---|---|---|
| multi, rrf | 0.63 | **+0.07 [+0.03, +0.14]** | 0.83 | 0.59 | 1.07 s |
| multi, interleave | 0.64 | **+0.09 [+0.03, +0.16]** | 0.83 | 0.53 | 1.02 s |
| multi-only, interleave | 0.63 | +0.07 [-0.01, +0.17] | 0.83 | 0.58 | 0.93 s |

This is the lab's "B better" recall row: multi-query decomposition raises recall on the
multi-hop cases once the result list is long enough to keep both hops. And end to end
(`chain`, `-k 10`):

| run (all `chain`) | coverage | faithfulness | citations_valid | refusal_correct | LLM calls | latency |
|---|---|---|---|---|---|---|
| k 5, no transform | 0.32 | 0.51 | 0.71 | 0.80 | 1.63 | 6.2 s |
| k 10, no transform | 0.51 | 0.69 | 0.54 | 1.00 | 2.20 | 7.9 s |
| k 10, multi, interleave | 0.58 | 0.67 | 0.45 | 0.94 | 2.31 + 1 | 10.3 s |

The paired diffs:

- k 10 against k 5, no transform: coverage **+0.18 [+0.08, +0.29]**, faithfulness
  **+0.18 [+0.11, +0.26]**, refusal_correct **+0.20 [+0.09, +0.34]** (at k 5 the model
  refused six of the 35 answerable questions and one run errored; at k 10, none). The price: twice the prompt
  tokens, and the 4B model's citations fail validation more often (citations_valid -0.18
  [-0.39, +0.04]), so the validation retry fires more (retries per question 0.63 to 1.20,
  calls **+0.57 [+0.20, +0.91]**).
- k 10 with multi against k 10 plain: recall@10 +0.09 [+0.03, +0.16], coverage +0.04
  [-0.04, +0.12], no detectable difference; latency **+2.4 s [+1.1, +3.9]**.
- k 10 with multi against k 5 plain: coverage **+0.27 [+0.13, +0.40]**, citations_valid
  **-0.31 [-0.54, -0.04]** ("B worse").

So the answer to "does the gain survive into coverage" is: the recall gain is real at k 10,
but on 35 cases its coverage effect is too small to separate from zero, while simply
retrieving ten chunks instead of five is a large, detectable win with no transform model at
all. For multi-hop questions on this corpus, the context budget mattered more than the
query; the transform is worth its call only on top of a context big enough to hold what it
finds.

## Gotchas

- **Rewrite strips questions into keyword salad, and nomic wants questions.** "What is an ADK
  LlmAgent, and what forms can the tools it's given take?" became "ADK LlmAgent tools forms",
  and the expected chunk fell out of the top 5. The dense half of hybrid search is an
  embedding model trained on natural queries; telling the model to "drop filler words"
  optimises for BM25 and costs the dense side more than BM25 gains.
- **A 4B model copies the system prompt into the query.** One rewrite came back as "unit test
  PydanticAI agent without real model call LangChain PydanticAI Google ADK pydanticevals
  Qdrant LiteLLM": the framework list from the prompt, appended. BM25 then matches every
  framework's pages. Listing the corpus in the prompt helps HyDE pick a vocabulary and hurts
  rewrite; check the logged `query_transform` events, not just the metrics.
- **HyDE is confidently wrong about the less famous framework.** For "if the process dies in
  the middle of a multi-step agent run, how do you pick it up again in ADK compared with
  LangGraph?" the passage said ADK "lacks built-in state persistence or checkpointing", so it
  retrieved five LangGraph chunks and lost ADK's `runtime/resume.md`, which the plain
  question found at rank 4. The passage only has to look like the right document, but a
  passage that asserts the opposite of the docs looks like the wrong one.
- **HyDE passages look like the field guide.** A generic, explanatory paragraph is closest to
  the repo's own summary pages (`field-guide/*.md`), so HyDE pulled "Design trade-offs" and
  "Questions you should be able to answer" sections into the top 5 in place of framework docs.
  A corpus with summary pages is a bad fit for HyDE.
- **The document prefix did not matter.** Embedding the passage as a document (`hyde-doc`)
  against as a query (`hyde`): -0.01 [-0.10, +0.07] recall@5, no detectable difference.
  Nomic's prefixes matter for short queries against long documents; a 120-word passage is
  already document-shaped.
- **Long queries cost dense and sparse alike.** The hook hands the same string to the encoder
  and to BM25, so HyDE's sparse half searches with a 120-word paragraph, every common word in
  it a term. Fusing the passage with the question (`hyde-q`) is the cheap fix and was the best
  HyDE variant; a dense-only passage would need the hook to return (dense, sparse) pairs.
- **Per-query RRF outvotes the second hop.** With the question and two sub-queries each
  searched for top 5, a chunk found at rank 1 by one sub-query scores 1/61 = 0.016, while a
  chunk at rank 3 in two lists scores 2/63 = 0.032. The chunks all queries agree on fill the
  fused top 5 and the hop only one query found is cut. Fusing each query's `fetch_k` instead
  (`rrf-fetch`) makes this worse, not better: more lists overlap deeper down.
- **Temperature 0 is not deterministic through Ollama.** Across three `multi` runs over the
  same 35 questions, about one question in three got different sub-queries from one run to
  the next, and recall@5 with the same settings read 0.46 in one run and 0.51 in another. Pair
  every comparison, and read the logged `query_transform` events before crediting or blaming
  the fusion for a single case.
- **Five slots are the real limit, not the query.** The sub-queries found the second hop
  (rank 1 or 2 for "how does ADK do X" was common), and every merge into five slots lost it
  again. Measure the union of the per-query lists before tuning prompts: it tells you
  whether the transform or the merge is failing.
- **More context made the 4B model cite worse.** At `-k 10`, `citations_valid` fell and the
  chain's validation retry fired twice as often; coverage and refusals still improved a lot,
  but the prompt tokens doubled and each answer took longer. Read the whole diff, not the metric you
  were aiming at.
- **The retrieval columns of an engine run are the first search only.** `langgraph`'s rewrite
  loop fires after the first retrieval, so its hit@5, recall@5 and MRR are identical to
  `chain`'s by construction; only answer metrics and cost can show what the loop buys.

## What to try next

- **Rerank the union instead of fusing it.** Each sub-query's top 5, unioned, holds both
  sources for 0.66 recall against 0.49 for the question; RRF and interleave both lose that
  on the way down to five. Lab 02's cross-encoder scoring the 10 to 15 union candidates
  against the original question is the obvious merge to try, at the cost of one reranker
  pass instead of a model call.
- **A quota merge.** Guarantee each sub-query its top one or two chunks, then fill the rest
  of `k` by RRF. That is interleave without letting the sub-queries' second and third
  results push out the question's best chunk.
- **Decompose without a model.** The `hx-` questions name two frameworks. A rule (or lab
  24's source router) that turns "how do LangGraph and ADK differ in X" into two
  source-filtered searches of the question needs no LLM call and cannot hallucinate a
  sub-query.
- **A better gate.** The top dense score fires on 77% of the hard questions, so it barely
  saves calls where they are needed. Gate on source spread instead (the question names two
  frameworks, the top k has chunks from one), and reuse the first pass's hits for the
  question instead of searching it again when the transform runs, which the current gate
  does.
- **HyDE for the dense half only.** Let the hook return (dense query, sparse query) pairs, so
  the passage goes to the embedder with the document prefix and BM25 keeps the question.
- **The paraphrase flavour** of multi-query (three rewordings of the same question), which
  was not measured here; on these cases decomposition is the flavour that targets the
  missing hop, but paraphrases may help the single-hop golden set where decomposition cost
  MRR.
- **A stronger judge.** The coverage diff for multi at k 10 is +0.04 [-0.04, +0.12] with the
  4B model grading itself; a cloud judge (needs a key) and more multi-hop cases would tell
  whether that is a real gain or none.

## Changelog

- 2026-10-24: `golden-hard` now runs inside a retrieval scope (see
  `docs/evals/dataset-changelog.md`). The golden-hard runs here searched the whole index, so a
  re-run gives different absolute numbers; the paired differences within each run pair stand.
- 2026-12-17: the runner's `_run_retrieval_only()` now records each search's time as `latency_s`
  (pydantic-evals' `task_duration` for the case), so only the transform's LLM calls still need
  the counter above. The latency half of the snippet stays correct; it measures the same search.
