# Lab 13 solution notes: a supervisor, fan-out workers and synthesis, twice

Open this only after attempting [the lab](../13-multi-agent-orchestration.md).

## Approach

Every engine answers from one search of the question as typed. A broad question ("explain
persistence end to end: the checkpointer, what every invocation passes, interrupt and resume")
is three searches in one sentence, and the top five of one hybrid search rarely holds all three
pages. The orchestration is the obvious fix; the lab's point is to pay for it knowingly: one
supervisor call to split the question, one search per sub-question with no model in the loop,
one synthesis call over the pool, and a diff that shows what that bought.

Both versions run the same plan, in this order:

1. The input guard, as everywhere.
2. Search the original question. This search is the run's `first_retrieval`, so `hit@5`,
   `recall@5` and `MRR` score exactly the retrieval `chain` gets; the orchestration can only
   move `coverage` and the cost rows. The pooled alternative (set `first_retrieval` to the
   fan-in pool) measures what synthesis saw instead; I took the comparable one because it is a
   built-in control: when the diff says "no detectable difference" on `recall@5` and "B better"
   on `coverage`, the fan-out did it, not retrieval luck.
3. The supervisor: one structured call returning `SubQuestions`, cleaned (trimmed, deduped,
   capped at three). No decomposition (unparseable reply, empty list) means no workers, and the
   engine answers from the first search the way `chain` would.
4. The workers: one per sub-question, a search plus the context guard, no model.
5. Fan-in: interleave the searches by rank (every search's top hit, then every second hit,
   ...), dedupe by chunk id, cut at twelve chunks, renumber the ranks.
6. Synthesis: the ordinary answer prompt over the pool, then each framework's existing
   validate, retry and output-guard tail.

Steps 3 and 5 are shared code (`src/slop_academy/engines/supervisor.py`). What differs is only
how each framework says "fan out and wait": LangGraph with a conditional edge that returns
`Send` objects and a reducer on the key the workers write, ADK with a fixed-width fan-out in the
edge list and a `JoinNode`. Both engines subclass the engine they extend, so the nodes that do
not change (input guard, generate, validate, output guard, finalize) are the same objects the
`langgraph` and `adk` engines run.

## The code

The full change is about 950 lines across two engines, a refactor of the ADK workflow
builder, three test files and six new coverage cases, too much to reproduce here; it lives on
the `solutions/lab-13` branch. The snippets below are the parts that carry the design.

`src/slop_academy/engines/supervisor.py`: the constants, the prompt, the schema and the pool.

```python
MAX_WORKERS = 3
POOL_LIMIT = 12

PLAN_SYSTEM_PROMPT = """\
You plan documentation research for a question about AI engineering (LangChain, LangGraph, \
PydanticAI, Google ADK, RAG, evals, structured output, guardrails).

Split the question into at most {max_workers} focused sub-questions. Each sub-question \
covers a different part of the original question and reads like a search query for one \
section of the documentation: specific, using the terminology the question uses. Do not \
answer the question and do not add parts the question did not ask about. A question with \
one part needs one sub-question.
"""
PLAN_FORMAT_HINT = 'Respond with JSON matching this shape: {"questions": [str, ...]}'


class SubQuestions(BaseModel):
    questions: list[str] = Field(description="focused sub-questions, one per part of the original question, in order")


def clean_sub_questions(questions, limit=MAX_WORKERS):
    out, seen = [], set()
    for raw in questions or []:
        q = " ".join(str(raw).split())
        if q and q.lower() not in seen:
            out.append(q)
            seen.add(q.lower())
        if len(out) == limit:
            break
    return out


def parse_sub_questions(text):   # for the ADK planner, which has no schema enforcement
    try:
        data = json.loads(strip_code_fence(text))
    except ValueError:
        return []
    if isinstance(data, dict):
        data = data.get("questions")
    return clean_sub_questions([q for q in data if isinstance(q, str)]) if isinstance(data, list) else []


def pool_chunks(groups, limit=POOL_LIMIT):
    pooled, seen = [], set()
    for i in range(max((len(g) for g in groups), default=0)):
        for g in groups:
            if i < len(g) and g[i].chunk.id not in seen:
                seen.add(g[i].chunk.id)
                pooled.append(g[i])
    return [r.model_copy(update={"rank": n}) for n, r in enumerate(pooled[:limit], start=1)]
```

`_strip_code_fence` moved from `engines/adk/agent.py` to `engines/common.py`, renamed
`strip_code_fence`, so both parsers share it.

### LangGraph: `src/slop_academy/engines/langgraph_multi.py`

The state. `findings` is the key every worker writes; its reducer appends, which is what lets
several tasks of one super-step write to one key. The index makes the pool independent of the
order the workers finished in.

```python
class MultiState(TypedDict, total=False):
    query: str
    sub_questions: list[str]
    findings: Annotated[list[tuple[int, list[RetrievedChunk]]], operator.add]
    relevant: list[RetrievedChunk]      # the pooled context generate is shown
    answer: Answer | None               # plus schema_problems, problems, feedback, attempt,
    result: EngineResult | None         # raw: the langgraph engine's generate/validate keys


class WorkerState(TypedDict):           # what a Send carries: the worker's job, not the graph state
    index: int
    sub_question: str
```

The engine subclasses `LangGraphEngine` and skips its constructor: it builds its own two chains
(the answer chain through `answer_prompt()`, hoisted out of `langgraph_rag.py`, and the plan
chain) and its own graph, and reuses `_input_guard_node`, `_generate_node`, `_validate_node`,
`_output_guard_node`, `_route_input_guard` and `_route_validate` untouched.

```python
class LangGraphMultiEngine(LangGraphEngine):
    name = "lg-multi"

    def __init__(self, rt, model=None):
        Engine.__init__(self, rt, model)
        llm = model or langchain_chat_model(self.settings.chat, self.settings)
        self._generate_chain = answer_prompt() | llm.with_structured_output(Answer, method="json_schema", include_raw=True)
        prompt = ChatPromptTemplate.from_messages([("system", plan_prompt()), ("human", "Question: {question}")])
        self._plan_chain = prompt | llm.with_structured_output(SubQuestions, method="json_schema", include_raw=True)
        self._graph = _build_graph(self._nodes(), self._route_input_guard, self._fan_out, self._route_validate).compile()

    def _plan_node(self, state, runtime):
        run = _run(runtime)
        run.step(PLAN)
        kept = run.set_retrieved(self.rt.retriever.search(state["query"]))   # first_retrieval
        out = self._plan_chain.invoke({"question": run.clean_question})
        run.usage.llm_calls += 1
        run.usage.add_tokens(*usage_from_langchain(out.get("raw")))
        parsed = out.get("parsed")
        return {"sub_questions": clean_sub_questions(parsed.questions if parsed else []), "findings": [(0, kept)]}

    def _worker_node(self, state: WorkerState, runtime):
        run = _run(runtime)
        run.step(WORKER)
        kept = run.set_retrieved(self.rt.retriever.search(state["sub_question"]))
        return {"findings": [(state["index"], kept)]}

    def _synthesize_node(self, state, runtime):
        run = _run(runtime)
        run.step(SYNTHESIZE)
        groups = [kept for _, kept in sorted(state["findings"], key=lambda f: f[0])]
        pool = pool_chunks(groups)
        run.top_dense = max((r.dense_score or 0.0 for r in pool), default=0.0)
        return {"relevant": pool}

    def _fan_out(self, state):
        subs = state.get("sub_questions") or []
        if not subs:
            return SYNTHESIZE
        return [Send(WORKER, WorkerState(index=i, sub_question=q)) for i, q in enumerate(subs, 1)]

    def answer(self, question):
        run = RunState(self.name, question, self.rt.guardrails)
        with translate_errors(self.settings):
            final = self._graph.invoke(MultiState(), config={"recursion_limit": 25, "max_concurrency": 1},
                                       context=RunContext(run))
        return final["result"]
```

The wiring. The conditional edge after `plan` takes a list of possible targets rather than a
mapping, because it returns `Send` objects (one task each) or a node name:

```python
g.add_edge(START, INPUT_GUARD)
g.add_conditional_edges(INPUT_GUARD, route_input, {"blocked": END, "ok": PLAN})
g.add_conditional_edges(PLAN, fan_out, [WORKER, SYNTHESIZE])
g.add_edge(WORKER, SYNTHESIZE)        # runs once, after every worker of the super-step
g.add_edge(SYNTHESIZE, GENERATE)
g.add_edge(GENERATE, VALIDATE)
g.add_conditional_edges(VALIDATE, route_validate, {"retry": GENERATE, "ok": OUTPUT_GUARD, "fail": END})
g.add_edge(OUTPUT_GUARD, END)
```

`max_concurrency: 1` is the one line that keeps this honest on a single local model server:
LangGraph runs the `Send` tasks of a super-step on a thread pool sized by that setting, so the
fan-out is real (one task per worker, visible as `worker` steps in the trace) but the workers
run one at a time. `RunState` is not built for concurrent writers either.

### ADK: `src/slop_academy/engines/adk/multi.py`

`build_workflow()` in `engines/adk/agent.py` is split first: its `guard_input`, `refuse`,
`validate` and `finalize` closures become factories (`guard_input_node(engine)` and so on, each
returning the inner function, whose name is the node's name), and the after-model callback
that counts calls and catches a leaked canary becomes `after_model_guard(engine)`. The study
workflow composes the same pieces it did before.

The multi workflow. The width is fixed by the edges: `plan` fans out to all three workers every
time (a tuple of targets in an edge is a fan-out), each feeds the `JoinNode`, and a worker with
no sub-question returns an empty finding so the join always has three outputs.

```python
def build_multi_workflow(engine, planner, synthesizer):
    guard_input, refuse = guard_input_node(engine), refuse_node(engine)
    validate, finalize = validate_node(engine), finalize_node(engine)

    def retrieve(ctx, node_input: str) -> str:
        run = engine.run
        run.step("retrieve")
        engine.findings[0] = run.set_retrieved(engine.rt.retriever.search(node_input))
        return f"Question: {node_input}"                     # the planner agent's input

    def plan(ctx, node_input: str) -> list[str]:
        engine.run.step("plan")
        return parse_sub_questions(node_input)               # every worker receives this list

    def worker_node(index):
        def worker(ctx, node_input: list[str]) -> dict:
            if index > len(node_input):
                return {"sub_question": None, "chunks": 0}   # the join still needs an output
            run = engine.run
            run.step("worker")
            kept = run.set_retrieved(engine.rt.retriever.search(node_input[index - 1]))
            engine.findings[index] = kept
            return {"sub_question": node_input[index - 1], "chunks": len(kept)}
        return FunctionNode(func=worker, name=f"worker_{index}")

    workers = tuple(worker_node(i) for i in range(1, MAX_WORKERS + 1))
    join = JoinNode(name="join")

    def synthesize(ctx, node_input: dict) -> str:            # node_input: the join's outputs by worker name
        run = engine.run
        run.step("synthesize")
        pool = pool_chunks(engine.findings)
        run.retrieved = pool
        run.top_dense = max((r.dense_score or 0.0 for r in pool), default=0.0)
        return f"{format_context(pool)}\n\nQuestion: {run.clean_question}"

    return Workflow(name="slop_multi_workflow", edges=[
        (START, guard_input),
        (guard_input, {"blocked": refuse, "ok": retrieve}),
        (retrieve, planner),
        (planner, plan),
        (plan, workers),
        *[(w, join) for w in workers],
        (join, synthesize),
        (synthesize, synthesizer),
        (synthesizer, validate),
        (validate, {"done": finalize, "retry": synthesizer}),
        (refuse, finalize),
    ])
```

The two agents have no tools (the workers already searched) and share the after-model hook:

```python
planner = Agent(name="planner", model=llm, instruction=f"{plan_prompt()}\n{PLAN_FORMAT_HINT}",
                after_model_callback=after_model_guard(engine))
synthesizer = Agent(name="synthesizer", model=llm,
                    instruction=f"{system_prompt(engine.rt.guardrails)}{ANSWER_FORMAT_HINT}",
                    after_model_callback=after_model_guard(engine))
```

`ADKMultiEngine(ADKEngine)` builds those and the workflow in its constructor, keeps the chunks
of each search in `self.findings` (reset in `begin()`, so the session events carry only the
small worker dicts), and inherits `answer()` and `_drive()`.

Registration is two lines in `REGISTRY` (`engines/base.py`), after which the CLI's engine
choices, `./slop eval`, `./slop compare` and the web app's engine chips all have them; the chips
want a line each in `ENGINE_NOTES` (`web/app.py`).

Tests. `tests/test_supervisor.py` covers the cleaning, the parser (object, bare list, fenced,
prose) and the pool (interleaving, dedupe, the cut, every search represented). The two engine
files script the models as the `langgraph` and `adk` tests do: a plan reply then an answer
reply. The happy path asserts two model calls, the trace (`plan`, one `worker` per
sub-question, `synthesize`, then the inherited tail), that a chunk the original search does not
return is in the pool and cited, that `first_retrieval` equals the original search, and (ADK)
that the idle workers still let the join fire. Then: an unparseable plan answers from the first
search alone, five sub-questions become three workers, a bad citation retries the synthesis
without re-searching, an injection is blocked before any model call, and a leaked canary in the
synthesis is blocked.

## Measurement

Six runs, all with the default chat model as generator and judge. The four coverage runs are
the lab's eval command with `lab13-` experiment names; the two golden runs check what the
orchestration costs and buys on ordinary questions, most of which have one part.

```sh
./slop eval run -d coverage -e chain     -x lab13-cov-chain     --note "one retrieval pass, 12 coverage cases"
./slop eval run -d coverage -e langgraph -x lab13-cov-langgraph --note "corrective RAG, 12 coverage cases"
./slop eval run -d coverage -e lg-multi  -x lab13-cov-lg-multi  --note "supervisor + Send workers, 12 coverage cases"
./slop eval run -d coverage -e adk-multi -x lab13-cov-adk-multi --note "planner, 3 workers, JoinNode, 12 coverage cases"
./slop eval run -e lg-multi  -n 40 -x lab13-golden40-lg-multi  --note "lg-multi, first 40 golden cases"
./slop eval run -e adk-multi -n 40 -x lab13-golden40-adk-multi --note "adk-multi, first 40 golden cases"
./slop eval list
./slop eval diff <cov chain run> <cov lg-multi run>    # and the other pairs below
```

### The coverage set (12 multi-part questions)

The dataset shipped with six cases; I added six more (`cov-07` to `cov-12`), each a question
whose key points sit on two or three different documentation pages (LangGraph retries and
errors, subgraphs, agent streaming, LangChain tools, PydanticAI robustness, pydantic-evals),
because six cases cannot separate anything but a huge effect.

Paired differences, B minus A, with the bootstrap 95% interval; bold is a difference whose
interval excludes zero, "n.s." one whose interval includes it. Ten of the twelve cases are
judged (the judged metrics need an answer); retrieval metrics cover all twelve.

| A vs B | coverage | faithfulness | citations ok | llm calls | latency (s) |
|---|---|---|---|---|---|
| chain vs lg-multi | 0.41 → 0.79, **+0.37 [+0.13, +0.63]** | **+0.28 [+0.11, +0.47]** | **-0.40 [-0.70, -0.10]** | 1.75 → 3.25 | 6.7 → 11.6 |
| langgraph vs lg-multi | 0.36 → 0.73, **+0.37 [+0.15, +0.60]** | **+0.28 [+0.12, +0.42]** | -0.18 [-0.55, +0.18] | 3.08 → 3.25 (n.s.) | 11.8 → 11.6 (n.s.) |
| chain vs adk-multi | 0.45 → 0.67, **+0.22 [+0.07, +0.38]** | **+0.23 [+0.07, +0.40]** | -0.30 [-0.70, +0.10] | 1.75 → 3.42 | 6.7 → 18.3 |
| langgraph vs adk-multi | 0.38 → 0.62, **+0.24 [+0.09, +0.44]** | **+0.20 [+0.07, +0.36]** | -0.18 [-0.64, +0.27] | 3.08 → 3.42 (n.s.) | 11.8 → 18.3 |
| lg-multi vs adk-multi | -0.14 [-0.28, 0.00] (n.s.) | -0.05 [-0.17, +0.05] (n.s.) | 0.00 [-0.55, +0.45] | n.s. | 11.6 → 18.3 |
| chain vs langgraph | -0.05 [-0.14, +0.03] (n.s.) | 0.00 | -0.20 [-0.60, +0.20] | 1.75 → 3.08 | 6.7 → 11.8 |

`hit@5`, `recall@5` and `MRR` are identical in every pair (0.75, 0.40, 0.46), as designed: the
first search is the original question, so the retrieval columns are a control, and every
coverage point above came from the fan-out, not from a different first search.

The reading: on questions that span three pages, both orchestrations add a quarter to a third
of the key points, and faithfulness rises with coverage (the answer now has a source for each
part instead of stretching one page over three). Corrective RAG, the `langgraph` engine, costs
about as many model calls as the orchestrations and buys nothing here: grading the five hits of
one search cannot find the pages that search never returned. Per case, `cov-08` (subgraphs: a
different state schema, per-thread state, streaming the subgraph's output) goes from 0.00 to
1.00 coverage, `cov-07` (retry policy, timeouts and the error handler) from 0.33 to 1.00. The
planner wrote three sub-questions for ten of the twelve cases in both engines.

The price, from the per-case rows: input tokens per case go from 3.1k (`chain`) and 4.0k
(`langgraph`) to 8.3k (`lg-multi`) and 8.1k (`adk-multi`); the pool is up to twelve chunks, and
every validation retry re-sends it. And `citations ok` falls, significantly for `lg-multi`
against `chain`. The failing verdicts say why: "removed 1 quote(s) not found verbatim in the
cited chunk" on five cases (a 4B model paraphrases more when it has twelve chunks to quote from
and three parts to cover), and on `cov-02` the model cited `bb3e9f4`, the first seven
characters of a twelve-character chunk id, the retries ran out on the same mistake, and the
case was refused. Retries rose from 9 (`chain`) to 15 (`lg-multi`) and 17 (`adk-multi`) over
the twelve cases, and each one is a full synthesis call over the pool.

### The golden set (first 40 cases)

Baselines: the full-golden `chain` rebaseline run for `lg-multi` (`20261021-161835-chain-golden`,
the run then behind `chain/golden/258` in `evals/baseline.json`; the diff pairs the 40 shared ids)
and a 40-case `adk` run for `adk-multi` (`20261021-232351-adk-golden`, experiment
`lab20-adk-before`), so each orchestration is measured against a
single-search engine built on the same stack.

| A vs B | coverage | faithfulness | citations ok | llm calls | latency (s) |
|---|---|---|---|---|---|
| chain vs lg-multi | 0.61 → 0.77, **+0.17 [+0.09, +0.26]** | **+0.09 [+0.03, +0.15]** | -0.03 [-0.24, +0.18] | 1.68 → 2.92 | 4.0 → 14.0 |
| adk vs adk-multi | 0.57 → 0.86, **+0.29 [+0.16, +0.42]** | **+0.17 [+0.10, +0.24]** | -0.15 [-0.29, +0.03] | 1.60 → 3.08 | 3.1 → 10.5 |
| lg-multi vs adk-multi | **+0.09 [+0.01, +0.19]** | **+0.08 [+0.02, +0.14]** | +0.03 [-0.23, +0.29] | n.s. | 14.0 → 10.5 |

For scale, three other 40-case `chain` runs against the same baseline moved coverage by +0.01,
-0.04 and -0.04, all with intervals across zero: run-to-run noise on this set is a few points,
well under the gains above. Retrieval columns are identical again (`hit@5` 0.75, `recall@5`
0.71, `MRR` 0.52).

Two things here I did not expect. First, the gain survives on ordinary questions: the planner
in `lg-multi` wrote one sub-question for 20 of the 40, and even those gained (+0.16 mean
coverage over the 16 judged): one extra search of a reworded question adds a few chunks the
first search missed. Second, the engines' planners differ: `adk-multi`'s planner (free text,
parsed by hand) split 31 of 40 questions into two or three, `lg-multi`'s (schema-constrained
JSON) split 20. More searches, more coverage, at about the same number of model calls, and the
ADK runs answered with fewer output tokens (492 vs 682 per case), which is why it was faster on
this set. So "one sub-question per part" is a prompt the 4B model reads differently depending
on how its output is constrained, and the difference is measurable.

What these numbers do not show: the judge is the same small model that answers, and coverage
is its call on whether each key point is present. Answer length did not grow (409 vs 408
characters for `chain` vs `lg-multi`), so the gain is not the judge rewarding longer answers,
but a stronger judge would make the absolute values more trustworthy (lab 04). A cloud model
as generator would likely paraphrase less and keep `citations ok` level; that needs a key.

## Gotchas

- A `Send` payload is the worker's whole state. A worker typed on `MultiState` sees only
  `{"index", "sub_question"}` at run time; type it on its own `WorkerState`. Its return value
  still merges into the graph state through the reducer, which is the point of the pattern.
- Everything a node returns must be a key of the state schema. The reused input-guard node
  returns `query`, so `MultiState` declares it even though only `plan` reads it.
- The reused generate node logs its own step, so the trace reads `plan, worker, worker,
  synthesize, generate, validate, output_guard`, not `synthesize, validate`.
- `FunctionNode` names default to the function's `__name__`. Three closures all called
  `worker` are three nodes with one name; pass `name="worker_1"` and so on.
- Every predecessor of a `JoinNode` must finish with an output, and the join's predecessor set
  is static. A worker that returns `None` for a missing sub-question leaves the join waiting
  forever; return an empty dict instead. The docs warn about the first half of this.
- The planner has no `output_schema`, for the reason the study agent has none: the schema is
  not enforced on every provider path. Parse by hand and accept the shapes a small model
  actually produces (a fenced object, a bare list, prose). The `lg-multi` planner gets the
  schema through `with_structured_output(method="json_schema")` and never needs the fallback.
- Pool size is a context-window decision. Four searches at `top_k` 5 are 20 chunks of up to
  1200 characters, about 6k tokens before the system prompt and the answer, and the default
  Modelfile context is 8192. Cap the pool (`POOL_LIMIT` 12 here) and watch `input_tokens` on
  the per-case rows; if the model starts dropping citations, `citations ok` falls before
  `coverage` does.
- A bigger context costs citation discipline before it costs coverage. With twelve chunks in
  the prompt the model truncated a chunk id (`bb3e9f4` for `bb3e9f45983d`) and paraphrased
  quotes it presented as verbatim. The validate-and-retry loop catches both, but every retry
  re-sends the whole pool, so the retries are where the extra input tokens and latency go.
  Read the `citations` verdict reasons per case, not just the `citations ok` mean.
- The ADK synthesizer has no schema enforcement, and a long three-part answer is where its JSON
  breaks: `cov-12` and one golden case ended as errors with "expected `,` or `}`" after the
  retries. `lg-multi`'s constrained decoding never produced invalid JSON in these runs.
- The same planner prompt splits differently under different output constraints. Constrained
  to the `SubQuestions` schema, the planner answered one sub-question for half the golden
  questions; asked for the same JSON in free text, it split three quarters of them. Count the
  `worker` steps in the per-case traces before comparing the two engines' quality.
- On the fixture corpus a unit test's sub-question must hit something the base search does
  not return, or the test proves nothing: with the combined question as the base search the
  PydanticAI chunk was already in the top five. Check the premise with an assertion in the test.
- YAML: a key point containing `: ` (a dict literal in prose) must be quoted, or the dataset
  loader fails on "mapping values are not allowed here" far from the line you edited.

## What to try next

- The pooled `first_retrieval`: set it to the fan-in pool and re-run the diff, so `recall@5`
  measures what synthesis saw. Two settings, two diffs, one table.
- The stretch goal: skip the supervisor call entirely for single-part questions (a cheap
  heuristic on the question) and check with the golden diff whether coverage holds.
  The measurement above says it may not: one-sub-question cases still gained, so the second
  search, not the decomposition, may be doing part of the work. Separating the two is one run
  with the planner replaced by "search a paraphrase", which is lab 23's multi-query in
  disguise.
- Grade each worker's hits with one `DocGrade` call per worker (the `langgraph` grader), and
  price it: `mean_llm_calls` goes from 2 to up to 5.
- Show the planner the headings of the first search's hits, so it decomposes by what the docs
  actually contain instead of by how the question was phrased.
- Remove `max_concurrency` against a server that batches requests and watch `mean_latency_s`;
  on a single local model it is the request queue, not the graph, that decides.
- A variable-width ADK version with `@node` and `ctx.run_node` (`graphs/dynamic.md`), so a
  one-part question runs one worker instead of three node activations.

## Changelog

- 2026-10-22: the ADK helper is `_strip_code_fence` in `engines/adk/agent.py`; the note now
  says it is renamed when it moves. Named the two baseline runs of the golden table.
- 2026-10-23: the baselines were re-recorded, so the baseline entry named here now holds a newer
  run; the comparison still stands against the run it names.
