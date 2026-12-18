# Lab 31 solution notes: porting the corrective-RAG graph to pydantic_graph

Open this only after attempting [the lab](../31-framework-migration.md).

## Approach

The target is PydanticAI's graph library, `pydantic_graph`, registered as the `crag-graph`
engine. It was the smaller conceptual step of the two: the project already builds PydanticAI
models from the settings, `pydantic_graph` nodes are plain dataclasses with an async `run()`,
and the fake for tests (`FunctionModel`) can replay the exact JSON strings the original's
tests feed `FakeStructuredChat`, which makes a parity test with the original cheap.

The port keeps everything that is not orchestration and imports it rather than copying it:
the three prompts, `DocGrade` and the rewrite schema, `MAX_REWRITES`, `recursion_limit()`, the
refusal text, the step-name constants and `_merge_chunks()` all come from `langgraph_rag`,
and `RunState`, `citation_problems()`, `format_context()`, `retry_feedback()` and
`system_prompt()` are the shared ones. A later change to a prompt or a budget therefore lands
in both engines at once. The step names passed to `RunState.step()` are the original's node
names, so `./slop eval diff` between the two engines reads as a behavioural diff.

The decisions came first, written down as a table before any code: every `GraphState`
field, which node writes it, which node reads it, and whether it has to survive a cycle.

| `GraphState` field | written by | read by | in the port |
|---|---|---|---|
| `query`, `rewrites` | input guard, rewrite | retrieve, rewrite, grade routing | `CragState` (crosses the rewrite cycle) |
| `pool`, `top_dense` | retrieve | grade, next retrieve | `CragState` (accumulates across rounds) |
| `relevant` | grade | generate | field of the `Generate` node |
| `answer`, `schema_problems`, `raw` | generate | validate | fields of the `Validate` node |
| `attempt`, `feedback` | generate, validate | generate, validate routing | `CragState` (crosses the citation cycle) |
| `problems` | validate | validate routing | local to `Validate.run()` |
| `result` | input guard, validate, output guard, refuse | `answer()` | `End[EngineResult]` |

That answers the lab's question about the rewrite counter: in `pydantic_graph` a node returns
the next node, so data that only flows forward rides on the next node's fields, and only what
a loop needs (the counters, the pool, the retry history) lives in the mutable run state. The
three routing functions disappear as functions: each becomes the body of the node it routed
out of, and the node's return annotation (`-> Generate | RewriteQuery | Refuse`) is the edge
set, which the library checks at run time and draws in `GRAPH.render()`.

The graph was the easy half. The first full run matched the original on every quality row and
on the step paths of most cases, yet one question timed out and the port was consistently
faster; chasing those down showed that a migration also moves the model client, and the client
decides what the model actually receives. The original's `ChatOllama` talks to Ollama's native
`/api/chat`; PydanticAI talks to the OpenAI-compatible `/v1/chat/completions`. Four differences
in the request had to be closed before "same graph" also meant "same calls" (the gotchas below
list them with the evidence): the output cap never reached the server, `top_p` changed from the
model's 0.8 to 1.0, the system prompts lost their trailing newline, and a citation retry
replayed the model's reasoning, which the original drops.

## The code

`src/slop_academy/engines/crag_pydantic_graph.py`, the state and the dependencies (the
equivalent of the original's `context_schema=RunContext`):

```python
@dataclass
class CragState:
    query: str = ""
    rewrites: int = 0
    pool: list[RetrievedChunk] = field(default_factory=list)
    top_dense: float = 0.0
    attempt: int = 0                                          # generate calls made so far
    history: list[ModelMessage] = field(default_factory=list)  # replayed on a citation retry
    feedback: str = ""                                        # what the last validate found

@dataclass
class CragDeps:
    run: RunState
    retriever: Retriever
    grader: Agent[None, DocGrade]
    rewriter: Agent[None, RewriteOutput]
    generator: Agent[None, Answer]
    output_retries: int
```

Every model call goes through one helper, so the accounting matches the original's
`include_raw=True` chains: one `llm_calls` per call, the tokens from the call's own
responses, and a reply that fails the schema returns `None` instead of raising:

```python
async def _call(run, agent, prompt, history=None):
    history = history or []
    with capture_run_messages() as messages:
        try:
            result = await agent.run(prompt, message_history=history)
        except UnexpectedModelBehavior as exc:
            parsed, error = None, str(exc)
        else:
            parsed, error = result.output, ""
    run.usage.llm_calls += 1
    for m in messages[len(history):]:
        if isinstance(m, ModelResponse):
            run.usage.add_tokens(m.usage.input_tokens, m.usage.output_tokens)
    return parsed, list(messages), error
```

The agents are built once per engine with `NativeOutput(...)` (Ollama gets the JSON schema as
`response_format`, the same constraint as the original's `method="json_schema"`) and
`retries={"output": 0}`, so the graph, not the agent, decides whether to call again. The model
comes from `pydantic_ai_model()` in `llm.py`; the settings make the request match what the
original's `ChatOllama(num_predict=2048)` sends:

```python
MAX_OUTPUT_TOKENS = 2048  # the original's num_predict
TOP_P = 0.8               # the model's top_p: /api/chat inherits it, /v1 sends 1.0

capped = ModelSettings(top_p=TOP_P, extra_body={"max_tokens": MAX_OUTPUT_TOKENS})
# system_prompt=, not instructions=: PydanticAI strips instructions, and the prompts'
# trailing newline is part of what the original sends.
self.grader = Agent(self.model, output_type=NativeOutput(DocGrade),
                    system_prompt=GRADE_SYSTEM_PROMPT, retries={"output": 0},
                    model_settings=capped)
# rewriter: NativeOutput(RewriteOutput), REWRITE_SYSTEM_PROMPT
# generator: NativeOutput(Answer), system_prompt(self.rt.guardrails)
```

The cap goes in `extra_body` because PydanticAI sends its own `max_tokens` setting as
`max_completion_tokens`, a field Ollama does not read. (2026-12-18: true of PydanticAI 2.31.1,
which these notes used; see "The output cap that never arrived" under Gotchas for 2.70.0.)

The grading node carries the original's `_grade_node()` and `_route_grade()` together,
including the two corner cases (ids that were never retrieved are dropped; after the last
rewrite one relevant chunk still answers):

```python
@dataclass
class GradeDocuments(BaseNode[CragState, CragDeps]):
    async def run(self, ctx) -> Generate | RewriteQuery | Refuse:
        run, state = ctx.deps.run, ctx.state
        run.step(GRADE_DOCUMENTS)
        graded, _, _ = await _call(run, ctx.deps.grader,
                                   f"{format_context(state.pool)}\n\nQuestion: {run.clean_question}")
        valid_ids = {r.chunk.id for r in state.pool}
        relevant_ids = {i for i in graded.relevant_ids if i in valid_ids} if graded else set()
        relevant = [r for r in state.pool if r.chunk.id in relevant_ids]
        if len(relevant) >= 2:
            return Generate(relevant)
        if state.rewrites < MAX_REWRITES:
            return RewriteQuery()
        return Generate(relevant) if relevant else Refuse()
```

The rewrite node keeps the old query when the rewrite comes back empty
(`if parsed and parsed.query.strip(): state.query = parsed.query`) and increments
`state.rewrites` either way. Generate and validate carry the citation loop:

```python
@dataclass
class Generate(BaseNode[CragState, CragDeps]):
    relevant: list[RetrievedChunk]

    async def run(self, ctx) -> Validate:
        run, state = ctx.deps.run, ctx.state
        run.step(GENERATE if state.attempt == 0 else "generate_retry")
        if state.attempt:
            run.usage.retries += 1
        run.retrieved = self.relevant
        if state.history:   # retry: first request, rejected reply(ies), then the feedback
            prompt, history = state.feedback, state.history
        else:
            prompt, history = f"{format_context(self.relevant)}\n\nQuestion: {run.clean_question}", []
        answer, messages, error = await _call(run, ctx.deps.generator, prompt, history)
        state.attempt += 1
        problems = [] if answer else [f"output did not match the Answer schema ({error[:300]})"]
        return Validate(self.relevant, answer, problems, messages)

@dataclass
class Validate(BaseNode[CragState, CragDeps, EngineResult]):
    relevant: list[RetrievedChunk]
    answer: Answer | None
    schema_problems: list[str]
    messages: list[ModelMessage]

    async def run(self, ctx) -> Generate | OutputGuard | End[EngineResult]:
        run, state = ctx.deps.run, ctx.state
        run.step(VALIDATE)
        problems = (self.schema_problems or ["no schema-valid answer was produced"]
                    if self.answer is None else citation_problems(self.answer, run.retrieved))
        if not problems:
            return OutputGuard(self.answer)
        if state.attempt <= ctx.deps.output_retries:
            state.history = _without_reasoning(self.messages)
            state.feedback = retry_feedback(problems)
            return Generate(self.relevant)
        if self.answer is None:
            return End(run.schema_failure(problems))
        return OutputGuard(self.answer)   # badly cited but valid: the output guard decides
```

The retry history drops the model's reasoning, because the original's
`ChatOllama(reasoning=False)` never keeps it while PydanticAI stores it as a `ThinkingPart` and
sends it back in the `reasoning` field:

```python
def _without_reasoning(messages):
    return [
        replace(m, parts=[p for p in m.parts if not isinstance(p, ThinkingPart)])
        if isinstance(m, ModelResponse) else m
        for m in messages
    ]
```

`InputGuard` returns `End(run.blocked(...))` or `Retrieve()`, `Retrieve` merges into
`state.pool` exactly as the original does, `OutputGuard` returns `End(run.finish(answer))`
and `Refuse` returns `End(run.finish(refusal))`. The graph is assembled with the 2.x builder,
which needs a step as its entry point:

```python
def _build_graph():
    g = GraphBuilder(name="crag", state_type=CragState, deps_type=CragDeps,
                     output_type=EngineResult)

    @g.step
    async def start(ctx: StepContext[CragState, CragDeps, None]) -> InputGuard:
        return InputGuard()

    g.add(*(g.node(n) for n in (InputGuard, Retrieve, GradeDocuments, RewriteQuery,
                                Generate, Validate, OutputGuard, Refuse)),
          g.edge_from(g.start_node).to(start))
    return g.build()

GRAPH = _build_graph()
```

The engine drives the graph with `GRAPH.iter()` and counts tasks against the original's
`recursion_limit(output_retries)` itself, since `pydantic_graph` has no step limit, on one event
loop kept for the engine's lifetime:

```python
class CragGraphEngine(Engine):
    name = "crag-graph"

    async def _drive(self, deps):
        limit = recursion_limit(deps.output_retries)
        async with GRAPH.iter(state=CragState(), deps=deps) as graph_run:
            tasks = 0
            async for _ in graph_run:
                tasks += 1
                if tasks > limit:
                    raise RuntimeError(f"crag graph ran more than {limit} tasks")
        return graph_run.output

    def answer(self, question):
        run = RunState(self.name, question, self.rt.guardrails)
        deps = CragDeps(run, self.rt.retriever, self.grader, self.rewriter, self.generator,
                        self.settings.output_retries)
        with translate_errors(self.settings):
            return self._loop.run_until_complete(self._drive(deps))
```

Registration is one line in `REGISTRY` (`src/slop_academy/engines/base.py`), placed after
`langgraph` rather than at the end (the cookbook's "Add an engine" recipe patches the last
entry):

```python
"crag-graph": "slop_academy.engines.crag_pydantic_graph:CragGraphEngine",
```

The new engine name appears in every `--engine` choice list, so regenerate the CLI reference
(`uv run python scripts/cli_reference.py`) and add `crag-graph` to the two tests that spell the
list out (`tests/test_cli_reference.py`, `tests/test_mutation_engines.py`).

Tests (`tests/test_engine_crag_graph.py`), with a `FunctionModel` that replays scripted JSON
replies and records every request:

- The original's seven, with the same assertions: happy path, rewrite then success, rewrite
  budget then refusal, citation retry, blocked injection, off-topic, canary leak.
- Corner cases: one grading call per round however many chunks come back; a grade naming an id
  that was never retrieved is dropped (and so triggers a rewrite); an empty rewrite keeps the
  old query (the second search uses it); the last round with one relevant chunk answers; a
  citation retry sends the first request, the rejected reply and the feedback; an unparseable
  answer past the retry budget is a schema failure; a grade cut off at the cap counts as no
  grade; a retry budget of 10 ends in the output guard, not the task limit; two answers in a
  row on one engine (the event-loop gotcha below).
- The client: every call carries the cap and `top_p`; on the wire (an `httpx.MockTransport`
  behind the real `pydantic_ai_model()`) the body has `max_tokens` and `top_p` and no
  `max_completion_tokens`; the system prompts arrive verbatim, trailing newline included; a
  retry replays the rejected reply without its `ThinkingPart`.
- A parity test over twelve scenarios (happy, rewrite, refuse, one-left, unknown-ids,
  truncated-grade, citation-retry, retry-budget, schema-failure, canary, injection,
  off-topic) that runs the original on `FakeStructuredChat` and the port on `FunctionModel`
  with the same scripted replies and asserts the same `trace`, status, `llm_calls`, `retries`,
  input tokens, cited chunk ids and guard verdicts.

## Measurement

Final runs, all on the same code and index: the original twice and the port once on the full
golden-hard set (63 cases) and on the first 60 golden cases, judged by the local judge,
interleaved original, port, original (`./slop eval history -p lab31-final` lists them).

| dataset | original | original rerun | port |
|---|---|---|---|
| golden-hard | `lab31-final-original` (`20261023-232727-langgraph-golden-hard`) | `lab31-final-original-rerun` (`20261023-235745-langgraph-golden-hard`) | `lab31-final-port` (`20261023-234228-crag-graph-golden-hard`) |
| golden, `-n 60` | `lab31-final-original-main` (`20261024-001124-langgraph-golden`) | `lab31-final-original-main-rerun` (`20261024-003943-langgraph-golden`) | `lab31-final-port-main` (`20261024-002534-crag-graph-golden`) |

golden-hard, paired over 63 cases (B minus A):

| metric | original vs rerun (noise floor) | original vs port | rerun vs port |
|---|---|---|---|
| citations ok | +0.00 [-0.13, +0.13] | -0.09 [-0.26, +0.07] | -0.09 [-0.23, +0.05] |
| coverage | -0.01 [-0.08, +0.07] | -0.01 [-0.07, +0.05] | +0.02 [-0.04, +0.08] |
| faithful | +0.01 [-0.03, +0.06] | -0.01 [-0.04, +0.03] | -0.01 [-0.04, +0.03] |
| refusal ok | +0.00 [+0.00, +0.00] | -0.02 [-0.08, +0.06] | -0.02 [-0.08, +0.06] |
| schema ok, hit@5, recall@5, MRR, not blocked | +0.00 | +0.00 | +0.00 |
| LLM calls | +0.11 [-0.33, +0.49] | +0.06 [-0.25, +0.40] | -0.05 [-0.49, +0.38] |
| retries | +0.03 [-0.27, +0.30] | +0.00 [-0.25, +0.24] | -0.03 [-0.33, +0.25] |
| latency s | +1.26 [-0.66, +3.25] | +1.02 [-0.43, +2.33] | -0.24 [-1.86, +1.38] |
| path changes | 30 | 31 | 28 |

golden, first 60 cases:

| metric | original vs rerun (noise floor) | original vs port | rerun vs port |
|---|---|---|---|
| citations ok | -0.07 [-0.20, +0.04] | +0.00 [-0.12, +0.12] | +0.07 [-0.05, +0.18] |
| coverage | +0.01 [-0.03, +0.06] | +0.00 [-0.04, +0.05] | -0.01 [-0.07, +0.05] |
| faithful | -0.01 [-0.05, +0.02] | -0.03 [-0.06, +0.00] | -0.02 [-0.06, +0.01] |
| refusal ok, schema ok, hit@5, recall@5, MRR, not blocked | +0.00 | +0.00 | +0.00 |
| LLM calls | +0.05 [-0.30, +0.43] | -0.10 [-0.48, +0.27] | -0.15 [-0.52, +0.18] |
| retries | +0.07 [-0.18, +0.33] | -0.12 [-0.40, +0.15] | -0.18 [-0.43, +0.05] |
| latency s | -0.43 [-1.50, +0.60] | -0.44 [-1.59, +0.65] | -0.00 [-0.89, +0.93] |
| path changes | 25 | 25 | 26 |

Every row of both port diffs reads "no detectable difference", `mean_llm_calls` included, and
the "Path changes" tables are as long as the original-versus-rerun tables (31 and 28 against 30;
25 and 26 against 25). One judge call timed out on the port's golden run (lc-12 has no
faithfulness score), a judge failure, not an engine one.

The path noise is large. Two runs of the original agree on only 33 of the 63 golden-hard paths
and 35 of the 60 golden ones: a grade made after several hundred tokens of reasoning, even at
temperature 0.1, can flip between "two relevant" and "one relevant", and every flip changes the
rest of the path. Of the cases where the two original runs agree, the port takes a different
path on 9 in each set. Where they first diverge:

| set | first divergence | port takes more steps | port takes fewer |
|---|---|---|---|
| golden-hard | after the grade (rewrite vs generate, refuse vs generate) | hx-16, hm-07 | hx-15 |
| golden-hard | after validate (citation retry vs output guard) | hm-04, hm-13, hr-15 | hm-12, hr-04, hr-13 |
| golden | after the grade | lc-04, adk-02, adk-04, lc-09 | lc-03, lc-18 |
| golden | after validate | (none) | lg-05, adk-05, adk-06 |

Both decision points diverge in both directions. The earlier port versions (below) had five
cases that differed from the original in all three of their golden-hard runs (hx-09, hm-02,
hm-13, hr-07, hr-10); in the final runs four of those five differ between the two original runs
themselves, and hm-13 now goes the other way (the port retries more where it used to retry
less). That reads as sampling, not as a port bug. The control that would settle each case is a
third original run; it was not done.

How the port got there. Before the final runs, the port went through four versions, each run on
golden-hard against the same pair of original runs (an earlier commit: 21 path changes between
the two originals, LLM calls +0.00 [-0.27, +0.25], latency +0.43 [-0.57, +1.34]) and on golden
against its pair (21 path changes):

| port version | golden-hard: LLM calls | latency s | paths | golden: LLM calls | latency s | paths |
|---|---|---|---|---|---|---|
| graph only (`lab31-port`) | -0.34 [-0.66, -0.06], one timeout | -2.15 [-3.76, -0.71] | 22 | not run | | |
| plus `max_tokens` setting (`lab31-port-capped`, `lab31-port-main`) | -0.03 [-0.29, +0.24] | -1.48 [-2.60, -0.39] | 20 | -0.32 [-0.65, -0.02] | -1.90 [-3.08, -0.81] | 23 |
| cap on the wire (`lab31-port-final` and `lab31-port-main-final`, despite the names) | -0.16 [-0.49, +0.14] | -1.91 [-3.74, -0.28] | 23 | -0.35 [-0.73, +0.03] | -1.88 [-3.15, -0.71] | 27 |
| plus `top_p` 0.8 (`lab31-port-topp`, `lab31-port-main-topp`) | -0.21 [-0.44, +0.05] | -1.90 [-2.98, -0.85] | 23 | -0.37 [-0.75, +0.00] | -2.04 [-3.26, -0.80] | 31 |
| plus verbatim prompts and no replayed reasoning (final) | +0.06 [-0.25, +0.40] | +1.02 [-0.43, +2.33] | 31 (floor 30) | -0.10 [-0.48, +0.27] | -0.44 [-1.59, +0.65] | 25 (floor 25) |

(Each cell is the port minus the first original run of its pair.) The quality rows read "no
detectable difference" in every version; what moved was the call shape. The graph-only port
crashed on hm-12 (a reply that never closed its JSON ran into the request timeout), and every
version until the last was 1.5 to 2 seconds faster per question and leaned
toward fewer calls on golden, which is what a port should not do. The last step changed two
things at once (verbatim prompts, no replayed reasoning) together with moving to the current
code, so it does not say which of the two closed the latency gap; both are request differences
the original does not have.

Two small probes back the gotchas. A wire probe sent one grading request for three golden-hard
questions through both APIs with and without the thinking switch: every shape returned
schema-valid JSON content and a separate reasoning field of 2,000 to 6,500 characters (output
token counts 470 to 1,933 for a grade of 34 to 82 characters). A token probe ran the grading
call twice and the answer call once per client on 30 golden-hard questions, with all four
request fixes in place: grading output tokens -78 [-168, +14] and grading latency -0.67 s
[-1.45, +0.13] per call, answer output tokens -16 [-32, -1], port minus original. No per-call
grading difference is detectable at that size, which agrees with the final runs.

Nothing here needs a cloud key: the chat model and the judge are the local budgeted model.

## Gotchas

- **The output cap that never arrived.** The first port runs had no cap: Ollama's
  OpenAI-compatible endpoint has no default limit, so a structured reply that never closed its
  JSON ran until the 120-second request timeout (hm-12 crashed with `LLMTimeout`), where the
  original's `num_predict=2048` cuts it off and the call fails the schema instead. Adding
  `ModelSettings(max_tokens=2048)` changed nothing on the wire: PydanticAI sends that setting
  as `max_completion_tokens` unless the model profile says otherwise
  (`openai_chat_supports_max_completion_tokens`), and Ollama reads only `max_tokens`. A
  16-token request settles it in seconds: `max_tokens: 16` came back with 16 tokens and finish
  reason `length`, `max_completion_tokens: 16` with 692 tokens and `stop`. A unit test that
  inspects the request body (`httpx.MockTransport` behind the real model) catches this; one that
  inspects `ModelSettings` does not. (2026-12-18: this held on PydanticAI 2.31.1, which these
  runs used. On 2.70.0 the Ollama provider's profile sets
  `openai_chat_supports_max_completion_tokens` to False, so `ModelSettings(max_tokens=...)` goes
  out as `max_tokens` and the `extra_body` workaround is no longer needed. The PydanticAI path on
  Ollama now sends `max_tokens=2048` itself, like the LangChain path's `num_predict`. The
  measured runs above predate both.)
- **`/v1` fills in its own sampling defaults.** Ollama's OpenAI layer sets `top_p` to 1.0 when
  the request omits it (and `temperature` to 1.0, which the project always sends), while
  `/api/chat` leaves both to the model, whose `top_p` is 0.8. Same model, same temperature,
  different sampling. `ollama show <tag>` lists the model's parameters.
- **`instructions=` is not a system prompt verbatim.** PydanticAI strips instructions; all
  three prompts end in a newline that the original sends. One token, but at temperature 0.1
  over a long reasoning trace it is enough to move a borderline grade. `system_prompt=` keeps
  the text as written.
- **The model reasons even with thinking off.** With a JSON schema set, every request shape
  tried (`/api/chat` with `think: false` or without it, `/v1` with `reasoning_effort: "none"` or
  without it) came back with a separate reasoning field of 2,000 to 6,500 characters next to a
  60-character JSON grade. That is where the several hundred output tokens of every grading call
  go. PydanticAI keeps it as a `ThinkingPart` and replays it on the next turn;
  `ChatOllama(reasoning=False)` drops it. When printing a raw reply, select parts by type:
  `parts[0]` of a PydanticAI response is the reasoning, and reading it as the content makes
  the schema look ignored.
- **One event loop per engine.** `asyncio.run()` per question fails on the second question: the
  provider's async HTTP client binds to the first loop. The engine keeps its own loop and calls
  `run_until_complete`, which is also what lets the eval runner call `answer()` synchronously.
- **The 2.x builder.** `GraphBuilder` needs a step as the entry point (`@g.step async def
  start(...) -> InputGuard`), and each `BaseNode` class is registered with `g.node(...)`; its
  outgoing edges come from the `run()` return annotation, so a missing union member is a
  runtime error the first time that route is taken, which the parity scenarios exercise.
- **Output retries off, on purpose.** With the agent's default output retries a schema failure
  would be retried inside `agent.run()`, invisible to the graph and to `usage.llm_calls`; the
  original treats it as one failed call. `retries={"output": 0}` and catching
  `UnexpectedModelBehavior` keep one call per call, and `capture_run_messages()` still hands
  back the failed reply for the retry turn.
- **An old baseline is not a noise floor.** Diffing the fresh original run against the
  `full-golden-baselines` langgraph run from the day before showed MRR lower by 0.03 and 32
  path changes on 60 shared cases: the index had been rebuilt in between. Only same-code,
  same-index reruns give a noise floor.
- **The registry's last line belongs to the cookbook.** Appending `crag-graph` after `lc-agent`
  breaks the cookbook's "Add an engine" recipe, whose patch anchors on that line.

## What to try next

- The stretch goal: an ADK 2.x `Workflow` port (`crag-adk`) and a three-way parity test. ADK's
  model layer goes through LiteLLM to `/api/chat`, so it should need none of the four request
  fixes above; checking that is the most direct test of the client explanation.
- Fix the PydanticAI factory instead of the port: set
  `openai_chat_supports_max_completion_tokens: False` on the Ollama profile in
  `pydantic_ai_model()` so `max_tokens` works for every PydanticAI path, and decide whether the
  `pydantic-ai` engine should send the model's `top_p` too (that changes its baseline).
  (2026-12-18: PydanticAI 2.70.0's Ollama profile already sets that flag, and
  `pydantic_ai_model()` now sends `max_tokens=2048` on Ollama, like the LangChain path's
  `num_predict`; the measured runs above predate both. The `top_p` question is still open.)
- Measure the reasoning that thinking-off does not switch off: tokens per grading call with a
  schema and without one, and whether a non-hybrid model or a prompt-level `/no_think` removes
  it. With the budgeted Qwen3 model it is most of every grading call's output and latency.
- Rerun the port twice more on golden-hard to get a port-versus-port noise floor next to the
  original-versus-original one, and see whether any of the nine diverging cases per set (above)
  diverge every time.

## Changelog

- 2026-10-24: `golden-hard` now runs inside a retrieval scope (see
  `docs/evals/dataset-changelog.md`). The golden-hard runs here searched the whole index, so a
  re-run gives different absolute numbers; the paired differences within each run pair stand.
- 2026-12-18: the `max_completion_tokens` gotcha and the `extra_body` workaround are marked as
  specific to PydanticAI 2.31.1, and the factory fix under "What to try next" as done; the
  recorded runs predate both.
