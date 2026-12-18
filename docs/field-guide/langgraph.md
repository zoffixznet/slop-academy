# LangGraph

## The concept

LangGraph models an LLM application as an explicit state machine: a `StateGraph` of named
nodes (plain functions that take the current state and return a partial update) connected by
edges, including conditional edges whose destination is decided at runtime by a router
function reading the state. Two features make it more than "a slightly fancier loop": a
checkpointer can persist the graph's state after every step, keyed by a `thread_id`, so a run
can pause and resume across process restarts; and `interrupt()` lets a node pause the graph
mid-run and hand control back to the caller (a human's answer, an approval), resuming later
with `Command(resume=<value>)` fed back into wherever `interrupt()` was called.

## Where this repo uses it

### The `langgraph` engine: corrective RAG

`src/slop_academy/engines/langgraph_rag.py` implements corrective RAG as a graph: retrieve,
grade the retrieved documents with one structured-output call, and if fewer than two chunks
grade as relevant, rewrite the search query and retrieve again, up to `MAX_REWRITES = 2`
times. Once that budget is spent it generates from whatever graded relevant, even a single
chunk, and routes to `refuse` only when nothing did (`_route_grade`). The fixture corpus
often has exactly one relevant chunk per question, so a strict "two or refuse" rule would
refuse answerable questions.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	input_guard(input_guard)
	retrieve(retrieve)
	grade_documents(grade_documents)
	rewrite_query(rewrite_query)
	generate(generate)
	validate(validate)
	output_guard(output_guard)
	refuse(refuse)
	__end__([<p>__end__</p>]):::last
	__start__ --> input_guard;
	generate --> validate;
	grade_documents -.-> generate;
	grade_documents -.-> refuse;
	grade_documents -. &nbsp;rewrite&nbsp; .-> rewrite_query;
	input_guard -. &nbsp;blocked&nbsp; .-> __end__;
	input_guard -. &nbsp;ok&nbsp; .-> retrieve;
	retrieve --> grade_documents;
	rewrite_query --> retrieve;
	validate -. &nbsp;fail&nbsp; .-> __end__;
	validate -. &nbsp;retry&nbsp; .-> generate;
	validate -. &nbsp;ok&nbsp; .-> output_guard;
	output_guard --> __end__;
	refuse --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

This diagram comes straight from `mermaid()` at the bottom of `langgraph_rag.py`, which
builds the exact same node/edge structure the real engine compiles (through the shared
`_build_graph()` helper) with inert placeholder nodes, so the diagram can never drift from
what actually runs.

The graph state (`GraphState`, a `TypedDict`) carries the search query, the accumulated pool
of retrieved chunks (deduped across rewrite rounds, `_merge_chunks`), the rewrite count, the
grading result, and the in-progress answer and its validation problems. Per-run state that
doesn't need to survive a checkpoint stays out of it: `RunState` (guard verdicts, usage
counters, trace) and the retriever and the LCEL model chains (reached through the closure
over `self`, the engine instance) are both kept outside `GraphState`. The module docstring
explains why: none of it needs to be serialised for a single-shot, checkpointer-less run.
The graph is built with
`StateGraph(GraphState, context_schema=RunContext, output_schema=RunOutput)`: `invoke`
returns only the finished answer, and `pool` and `top_dense` are declared with merge
functions (`_merge_chunks`, `_higher`), so each node returns only what it adds. `answer()`
calls `graph.invoke(GraphState(), config={"recursion_limit": ...}, context=RunContext(run))`,
and each node takes a `runtime: Runtime[RunContext]` parameter, which LangGraph injects:

```python
@dataclass
class RunContext:
    run: RunState

def _run(runtime: Runtime[RunContext]) -> RunState:
    return runtime.context.run
```

Citation validation reuses the exact same retry shape as the `chain` engine (bounded by
`settings.output_retries`, feedback fed back as extra messages), just expressed as a
`validate` node with a conditional edge back to `generate` instead of a Python `for` loop.
`RECURSION_LIMIT = 25` is the floor of a budget `recursion_limit()` derives from the deepest
real path (three retrieve/grade rounds plus a full generate/validate retry budget), so it
grows with `SLOP_OUTPUT_RETRIES` and a genuine bug in a conditional edge shows up as a
`GraphRecursionError` rather than an infinite loop.

### The mock screener: `interrupt()`, `Command(resume=...)`, and a SQLite checkpointer

`src/slop_academy/screener/graph.py` is a nine-node `StateGraph`: `pick_topic` (topic and
question style weighted toward weak spots by `weighted_topic_choice` and
`weighted_style_choice` in `screener/progress.py`, the difficulty from the topic's level, the
styles and their rubric rules from `screener/styles.py`) → `retrieve` (documentation, or the
repository's own code for a code-reading question) → `generate_question` (a structured
`Question` with a rubric grounded in the retrieved chunks) → `ask` → `grade` (a structured
`Grade`) → conditionally `follow_up_ask`/`fold_follow_up` → `record` → back to `pick_topic`
or on to `summarize`.

`ask` is where the graph actually pauses for a human:

```python
def ask(state: ScreenerState) -> dict:
    q = state["question"]
    payload = {"kind": "question", "topic": state["topic"], ..., "prompt": q["prompt"], ...}
    answer_text = interrupt(payload)
    return {"raw_answer": answer_text}
```

`interrupt(payload)` pauses the graph and surfaces `payload` to whoever is driving it.
Resuming does not continue mid-function: LangGraph re-runs the interrupted node from its first
line, and this time `interrupt()` returns the resume value instead of pausing. Code before
`interrupt()` therefore has to be idempotent or free of side effects, which is why `ask()`
only rebuilds its payload from state before the call (its comment says so). Several
`interrupt()` calls in one node are matched to resume values in order. `session.py`'s
`ScreenerSession.answer()` resumes with `Command(resume=text)` through `_run()`, which calls
`graph.invoke(..., context=..., durability="sync", version="v2")`: `durability="sync"` writes
each step's checkpoint before the next step starts, so a process that dies mid-step loses at
most that step, and `version="v2"` returns a `GraphOutput` whose `interrupts` field carries the
pending payload instead of an `__interrupt__` key mixed into the state. `follow_up_ask` uses
the identical mechanism for the grader's optional follow-up question.

Persistence is a `SqliteSaver` (`langgraph.checkpoint.sqlite`) over a plain
`sqlite3.connect(settings.checkpoints_db, check_same_thread=False)` connection, keyed by
`thread_id = session_id` (`session_config()`):

```python
def build_graph(settings: Any, store: Any = None) -> tuple[CompiledStateGraph, sqlite3.Connection]:
    conn = sqlite3.connect(str(settings.checkpoints_db), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    compiled = _build_graph_def().compile(checkpointer=saver, store=store)
    return compiled, conn
```

The graph is compiled from settings alone. The runtime and the chat model are run context, not
graph construction: `screener_context(rt, model)` builds a `ScreenerContext` that every run and
resume passes as `invoke(..., context=...)`, and the nodes read it as `runtime.context`, so
nothing but plain data lands in a checkpoint.

The `store` argument is the other half of LangGraph persistence: a checkpointer remembers one
thread, a `BaseStore` is shared by every thread, and a node that declares a `store: BaseStore`
parameter receives it (or `None` when the graph was compiled without one). No shipped node
uses it; it is the hook lab 14 fills in for a screener that remembers past sessions.

`screener/session.py`'s `ScreenerSession` owns one compiled graph and its checkpointer
connection for as long as a CLI invocation needs it; `pending()` peeks at the current state
(`graph.get_state(config)`) without advancing anything when a session is already paused, so
looking at what's pending never costs an LLM call. `run_interactive()` drives a real terminal
session and treats a `KeyboardInterrupt` while waiting for the candidate's answer as a normal
pause rather than a crash, since the checkpoint from the step that produced the pending prompt
is already on disk by the time input is being read. `run_scripted()` drives the same graph
from a list of answers, no human involved, for `--answers-file` and for tests.

`Question`/`Grade` generation goes through `_structured_call()`, the same
`with_structured_output(schema, method="json_schema", include_raw=True)` plus bounded,
feedback-fed retry shape used everywhere else in this codebase, validating that every rubric
point's `chunk_id` and every grading citation actually comes from the retrieved chunks
(`_invalid_rubric_points`, `_invalid_grade_citations`), and that the grade's covered and
missed rubric point numbers exist and do not overlap (`_invalid_rubric_numbers`), and that
every covered point comes with a quote found in the candidate's answer
(`_unsupported_points`). When the
retries run out it returns the last schema-valid object rather than failing, and the callers
strip whatever is still ungrounded (`_tidy_grade`), the way the study-hall output guard cleans
an answer; `ScreenerGenerationError` is raised only when no attempt ever parsed. The
candidate's typed answer is redacted for PII (`check_pii`, from `guardrails/checks.py`) before
it ever reaches a grading prompt, the same treatment any other untrusted input gets.

`./slop screener` starts a new session (or resumes one with `--resume ID`, after a Ctrl-C or
a crash); `--answers-file` replaces the interactive prompt with a scripted list of answers,
the same no-human-involved idea `run_scripted()` gives unit tests and the CLI itself gives
the smoke tests. `./slop progress` shows per-topic scores and the weakest topics.

## Design trade-offs and alternatives

**A `StateGraph` vs. a plain Python loop.** The `chain` engine's Python `for` loop over
retries is simpler to read for a linear pipeline. A graph earns its keep when the control
flow actually branches (corrective RAG's grade/rewrite/refuse decision) or needs to pause
and resume across a process boundary (the screener's `interrupt()`); LangGraph gives that
structure a name (nodes, edges, conditional routing) and free persistence, at the cost of a
layer of indirection (a run context, reading state through a `TypedDict`) that a plain loop
doesn't need.

**A SQLite checkpointer vs. Postgres, Redis, or in-memory.** `SqliteSaver` needs no server
process, which matches a local-first, single-user tool; a `PostgresSaver` or a
Redis-backed checkpointer would matter once more than one process needs to see the same
session state concurrently, which this project doesn't require.

**LangGraph vs. a general workflow engine (Temporal, Airflow-style DAGs).** LangGraph is
purpose-built for LLM control flow (structured-output nodes, `interrupt()` for
human-in-the-loop, message-list state) and stays in-process; a general workflow engine adds
durable execution across machine failures and language-agnostic worker pools, at a much
higher operational cost that isn't justified for a single local process answering one
question at a time.

## Gotchas actually hit in this codebase

- **Per-run state does not belong in graph state.** `RunState` (guard verdicts, usage, trace)
  is passed as run context (`context_schema=RunContext`, read through `runtime.context.run`)
  instead of living in the `TypedDict` state; the
  retriever and the LCEL model chains reach node methods through the closure over `self`
  (the engine instance) instead. Neither needs to be serialised for a single-shot run
  without a checkpointer, which is the whole reason to keep them out of `GraphState`.
- **`json_schema` is still the method that works on Ollama here.** Every structured call in
  both the `langgraph` engine and the screener graph uses
  `with_structured_output(schema, method="json_schema", include_raw=True)`, the same choice
  documented on the structured-output field guide page.
- **A deterministic seed makes topic weighting replayable.** `topic_seed(session_id,
  questions_asked)` seeds the weighted-choice RNG from the session id and question index, so
  resuming a session (or a test) reproduces the same topic choice instead of drawing a fresh
  random one on replay.
- **Peeking at a paused session must never touch the model.** `ScreenerSession.pending()`
  only calls `graph.invoke(...)` for a brand-new session; an already-paused session just
  reads `graph.get_state(config)`, so checking what's pending is free.
- **A `KeyboardInterrupt` mid-question is not a crash.** The checkpoint from the step that
  produced the current `interrupt()` payload is already committed by the time the terminal is
  waiting for input, so `run_interactive()` can catch `KeyboardInterrupt` there and return a
  clean "paused" outcome instead of losing state.
- **A paused thread is not always paused at an interrupt.** A Ctrl-C or a timeout while
  `grade` or `generate_question` waits on the model leaves a checkpoint whose `next` names that
  node but whose `interrupts` is empty. `pending()` checks `state.interrupts` first, and when
  only `next` is set it calls `graph.invoke(None, config)`, the LangGraph way to continue from
  the last checkpoint, which re-runs the cut-off node. `answer()` refuses to send
  `Command(resume=...)` unless an interrupt is actually pending.
- **The follow-up round skips a second grading call by design.** `fold_follow_up()` stores
  the candidate's follow-up reply next to the follow-up question on the existing grade
  rather than issuing another structured `Grade` call, keeping the follow-up round cheap.

## Common mistakes

- **Side effects before `interrupt()`.** Resuming re-runs the node from its first line, so
  anything above the call runs twice. `ask()` only rebuilds its payload from state. Lab 07's
  ADK port of the same graph found the mirror image: there, `rerun_on_resume=True` is the
  whole mechanism, and without it the candidate's answer became the node's output and
  `raw_answer` was never written (`docs/labs/solutions/07-adk-workflow-screener.md`).
- **A thread id that is not the session id.** Exercise 04 moves the session id from
  `configurable.thread_id` into run `metadata`. Metadata is stored next to every checkpoint
  but is not part of the key, so every session became one conversation: the second
  `./slop screener` printed the first session's summary. `session_config()` returns
  `{"configurable": {"thread_id": session_id}}` and nothing else needs to be there
  (`docs/exercises/04-screener-thread-id.md`).
- **Assuming a paused thread is paused at an interrupt.** A Ctrl-C or a timeout while `grade`
  or `generate_question` waits on the model leaves a checkpoint whose `next` names that node
  and whose `interrupts` is empty; sending `Command(resume=...)` there is wrong. `pending()`
  checks `state.interrupts` first and otherwise calls `graph.invoke(None, config)`, which
  continues from the last checkpoint and re-runs the cut-off node
  (`tests/test_screener.py:test_ctrl_c_during_grading_pauses_and_a_fresh_session_resumes`).
- **Threading per-run objects through `config["configurable"]`.** The `langgraph` engine first
  passed its `RunState` as `config["configurable"]["run"]`, the pre-1.x idiom, and every node
  dug it out of the config. `StateGraph(..., context_schema=RunContext)` with
  `invoke(..., context=RunContext(run))` and `runtime: Runtime[RunContext]` parameters is the
  1.x home for run-scoped dependencies; `configurable` is for `thread_id` and checkpoint
  settings.
- **A refusal rule written for a bigger corpus.** The grader first refused unless two chunks
  were relevant; on a corpus where a question often has exactly one relevant chunk that refused
  answerable questions, so `_route_grade` now generates from one chunk once the rewrite budget
  is spent. It still refuses more than `chain`: 12 of 51 answerable `golden-hard` questions
  against 10, with coverage 0.35 against 0.42, because the rewrite loop does not recover a
  cross-framework miss and the grader hands the generator fewer chunks
  ([failure mode 3](failure-modes.md#3-refusal-when-an-answer-existed),
  [failure mode 11](failure-modes.md#11-retrieval-misses-on-multi-hop-questions)).
- **Reading `retries` as citation retries.** `_rewrite_node` and `_generate_node` both add to
  `usage.retries`, so on this engine the column mixes query rewrites with citation retries.
  The trace separates them: count `rewrite_query` and `generate_retry` steps.
- **A chunk id with a typo.** On `redteam-v2`, `langgraph` cited `ff7-6d4deff7` for
  `ff776d4deff7` and `b852040c0c09f3` for `b852040c09f3`; the `validate` node fed the problem
  back twice, the model never produced a valid id, and the case ended as a refusal (3 of 60)
  ([failure mode 1](failure-modes.md#1-unfounded-citations)).
- **Streaming every node's tokens.** In `stream_mode="messages"` LangGraph streams the model
  calls of every node, so the grader's `{"relevant_ids": [...]}` and the rewritten query arrive
  as tokens too; lab 16 filters on `metadata["langgraph_node"]`
  (`docs/labs/solutions/16-streaming.md`).
- **Copying the checkpointer's connection line for the store.** Lab 14: `SqliteStore` wraps
  every operation in an explicit `BEGIN`/`COMMIT`, so a connection opened with Python's
  default `isolation_level` fails with "cannot start a transaction within a transaction"; it
  wants `isolation_level=None`. `SqliteSaver` does not care, which is why copying its line was
  the wrong move. The same notes: a node declaring `store: BaseStore` is called with
  `store=None` when the graph was compiled without one, not skipped, so every reader guards
  on `None` (`docs/labs/solutions/14-agent-memory.md`).
- **A node that is not safe to replay.** `pick_topic` reads `topic_stats()` and the seed from
  `topic_seed(session_id, questions_asked)`, both unchanged until `record` runs, so a replay
  after a crash inside it picks the same topic. Anything time-based in the weight (decay by
  age, say) would break that. `record` is the node that does write outside the graph: it
  inserts the graded answer into the progress database and only then returns its update, so a
  crash between the two re-ran it on resume and counted the answer twice. It now skips the
  write when the session already holds that many answers (`progress.answers_recorded`), which
  makes the replay harmless; a node with a side effect needs that check, because the
  checkpoint cannot cover what happens outside the state. The crash windows, the durability
  modes that move them and keys that survive a replay are in
  [Human-in-the-loop](human-in-the-loop.md#durable-execution-crashes-replay-and-exactly-once-side-effects).

## How to debug it

- **The node sequence.** `./slop ask -e langgraph --json "<question>" | jq '.trace'` lists
  the nodes in order: `input_guard`, `retrieve`, `grade_documents`, then either `generate` or
  `rewrite_query`, `retrieve`, `grade_documents` again (up to twice), then `generate`,
  `validate`, possibly `generate_retry` and `validate` again, and `output_guard` or `refuse`.
  A refusal from the graph carries the `REFUSAL_WEAK_RETRIEVAL` text; a refusal the model chose
  carries its own. `usage.llm_calls` is grades plus rewrites plus generations.
- **The spans.** Under `SLOP_TRACING=phoenix` (or `scripts/capture_trace.py`), the LangChain
  instrumentor records a `LangGraph` span with one child per node, one child per conditional
  edge (`_route_grade`, `_route_validate`, with their return value as the route) and a
  `RunnableSequence > ChatOllama` span per model call carrying the prompt and the token
  counts. The app's spans (`retrieval`, `guard.*`) sit beside the graph under `engine.answer`,
  not under the node that ran them; line them up by start time.
  `docs/field-guide/walkthroughs/langgraph.md` and
  `docs/field-guide/walkthroughs/screener.md` read one real trace each.
- **A `GraphRecursionError`.** It means a conditional edge never reaches `END`, not that the
  question was hard: `recursion_limit()` sits well above the deepest real path, whatever
  `SLOP_OUTPUT_RETRIES` is. Print
  `mermaid()` (or `graph.get_graph().draw_mermaid()` on any compiled graph) and follow the
  route names; `tests/test_engine_langgraph.py:test_mermaid_contains_every_node` keeps the
  diagram on this page honest.
- **A stuck or confused session.** `./slop screener --list` shows every session and its
  progress; `./slop screener --resume <id>` picks one up. Below that,
  `graph.get_state(config)` returns `.values`, `.next` and `.interrupts`, which is exactly
  what `pending()` branches on, and `session_view()`
  (`src/slop_academy/screener/session.py:session_view`) reads all of it without loading a
  model: the graph compiles from settings alone, and reading a checkpoint needs no run
  context. The checkpoint file is plain SQLite:
  `sqlite3 checkpoints.sqlite "select thread_id, count(*) from checkpoints group by thread_id"`
  under the data dir shows one thread per session.
- **What was graded, and against what.** `graded_turns()` walks
  `graph.get_state_history(config)` oldest first and recovers each turn's question, retrieved
  chunks, typed answer and grade as they were at grading time; lab 29 regrades them to measure
  the grader's consistency. `./slop progress` shows the per-topic scores `record` wrote.
- **The eval columns.** `retries` (rewrites included, see above), `llm_calls`, `latency_s`
  (median 7.5 s on the first 40 golden cases against `chain`'s 3.3 s on the full set, since
  every rewrite round is a rewrite call, a retrieval and another grade), and `status` with
  `reasons.refusal_correct`; `.cases[] | select(.status=="refused") | .id` lists the refusals
  and `.cases[] | select(.trace | index("rewrite_query")) | .id` the cases that rewrote.
- **Tests with fakes.** `tests/test_engine_langgraph.py` drives the whole graph with a
  scripted model (`test_rewrite_loop_bounded_then_refuses`,
  `test_rewrite_loop_triggered_then_succeeds`,
  `test_citation_problem_retried_through_validate`); `tests/test_screener.py`,
  `tests/test_screener_resume.py` and `tests/test_screener_structured.py` do the same for the
  screener, including interrupt, resume in a fresh graph object, and the `_structured_call`
  retry shape.

## In production

- **The checkpointer is the scaling decision.** `SqliteSaver` over one connection with
  `check_same_thread=False` serves one process. Several workers behind a load balancer need
  a shared backend (`PostgresSaver` from `langgraph-checkpoint-postgres`, or Redis), and
  nothing else changes: the `thread_id` config and the `interrupt`/`Command(resume=...)`
  protocol are the same. The web app already treats each screener step as a stateless job
  that opens a fresh `ScreenerSession` (a new compiled graph over the same checkpoint
  database) in `src/slop_academy/web/app.py`, which is the shape a stateless web tier needs.
- **The engine graph has no checkpointer on purpose.** A single-shot question does not need
  to survive a restart, and adding a checkpointer means serialising `GraphState` after every
  node (lists of `RetrievedChunk`, the raw `AIMessage`). If a multi-turn or long-running
  version needs one, keep `RunState` and the collaborators in the run context, where they
  are now, so the checkpoint stays small and serialisable.
- **Budgets.** `MAX_REWRITES` (2) and `output_retries` (2) bound the loops, `recursion_limit()`
  (25 at the default retry budget) catches a bug, and `llm_timeout_s` bounds each call. A
  rewrite round costs a rewrite call, a retrieval and a grade call; grading all retrieved
  chunks in one structured call is what keeps the grading cost flat as `top_k` grows. The
  `langgraph` engine is the slowest of the pipeline engines for exactly these reasons, and the
  eval's `mean_latency_s` and `llm_calls` show it.
- **Long-term memory is a store, not a longer thread.** A thread grows with every
  checkpoint; a `BaseStore` keyed by user or topic is shared across threads and read at the
  nodes that need it. Lab 14 adds one to the screener and lists the traps (autocommit
  connection, `None` when absent, keeping the picker pure).
- **Streaming.** `stream_mode="messages"` plus a filter on `metadata["langgraph_node"]`
  gives token streaming from the `generate` node only; `interrupt()` payloads are
  JSON-serialisable dicts so a client over HTTP can render them. Lab 16 wires this into the
  web app's existing SSE channel.
- **Schema changes to persisted state.** Old sessions are read back through
  `_grade_feedback()`, which converts entries written before grades were structured, rather
  than migrated in place; `saver.setup()` runs the checkpointer's own migrations on open.
  Adding a field to `ScreenerState` or `Grade` means deciding what an old checkpoint without it
  renders as.
- **Observability.** The OpenInference LangChain instrumentor records nodes, edges and model
  calls; `trace_id` lands on every eval row and each `screener.step` span carries the session
  id and the step (`start`, `answer`, `continue`). LangSmith is the hosted alternative to the
  Phoenix or OTLP setup here (`docs/field-guide/tracing.md`).
- **Portability.** Nothing in the corrective-RAG logic is LangGraph-specific; lab 31 ports it
  to an ADK 2.x `Workflow` or a `pydantic_graph` graph and proves the port with a paired eval
  diff, and lab 07 ports the screener with its human-in-the-loop pause. The parts that do not
  port one to one are `interrupt()`'s re-run semantics and the checkpointer.

## Questions you should be able to answer

- **Tell me about something you built with LangGraph.** A corrective-RAG answering engine
  (grade retrieved documents, rewrite and retry the search up to twice while fewer than two
  chunks are relevant, then answer from what's relevant and refuse only when nothing is) and a
  multi-turn mock interview graph that pauses for a human's typed answer with `interrupt()`
  and survives a restart via a SQLite checkpointer keyed by session id.
- **How does `interrupt()` work, and how do you resume?** Calling `interrupt(payload)` inside
  a node pauses the graph there and surfaces `payload` to whatever is driving it; resuming
  calls `graph.invoke(Command(resume=<value>), config)`. LangGraph then re-runs the interrupted
  node from its first line, and this time `interrupt()` returns `<value>` instead of pausing,
  so anything before the call must be safe to repeat (the screener's `ask()` node only rebuilds
  its payload from state). Several interrupts in one node are matched to resume values in
  order.
- **What happens if you send `Command(resume=...)` to a thread that is not at an interrupt?**
  There is nothing to resume into, so the screener refuses with a clear error instead. A
  thread cut off inside a node (`next` set, `interrupts` empty) is continued with
  `invoke(None, config)`, which re-runs that node from the last checkpoint.
- **How do you make a LangGraph session survive a process restart?** Compile the graph with a
  checkpointer (here, `SqliteSaver` over a plain sqlite3 connection) and a `thread_id` in the
  run config that identifies the session; `get_state`/`invoke` against that same `thread_id`
  from a fresh process picks up exactly where the last one left off.
- **What is the difference between a checkpointer and a store?** A checkpointer saves one
  thread's state after every step, keyed by `thread_id`; a store is shared across threads and
  injected into nodes that declare a `store` parameter. Session memory is the checkpointer;
  memory of past sessions is the store.
- **What's corrective RAG, and how did you implement the retry bound?** Grading retrieved
  documents for relevance and, when too few are relevant, rewriting the search query and
  retrieving again, bounded to a fixed number of rewrites (2 here). After that the engine
  generates if at least one chunk is relevant and refuses only when none are, a deliberate
  trade-off because the corpus often has exactly one relevant chunk; implemented as a
  conditional edge routing between `grade_documents`, `rewrite_query`, `generate` and a
  terminal `refuse` node.
- **Why does `rewrite_query` route back to `retrieve` rather than to `grade_documents`?** The
  new query produces new hits, which are merged into the accumulated pool (deduped by chunk
  id, earlier rounds first) and the whole pool is graded again in one structured call, so a
  chunk the first round missed and the second found is judged alongside the rest.
- **Why keep some state out of the graph's `TypedDict` state?** Anything that doesn't need to
  survive a checkpoint (open resources, closures over collaborators, working state, for a
  single-shot run without persistence) doesn't need to round-trip through the state
  dictionary. In LangGraph 1.x the idiomatic home for run-scoped dependencies is
  `StateGraph(..., context_schema=Ctx)` with `invoke(..., context=Ctx(...))` and nodes that
  take `runtime: Runtime[Ctx]`, which is how this engine passes `RunState`.
  `config["configurable"]`, the older mechanism for this, remains the right place for
  `thread_id` and checkpoint settings.
- **What does `recursion_limit` protect against, and how did you pick the value?** An edge
  that never reaches `END`. The deepest legitimate path here is three retrieve/grade rounds
  plus a full generate/validate retry budget (16 steps at two retries), so 25 leaves headroom
  above it and still turns a routing bug into a `GraphRecursionError` within a second instead
  of a long spin. `recursion_limit()` computes that path from `SLOP_OUTPUT_RETRIES` and adds
  five, so a bigger retry budget raises the limit instead of tripping it.
- **How do you keep a diagram of the graph from drifting?** Build the diagram from the same
  function that wires the real graph (`_build_graph` with placeholder nodes) and render it
  with `get_graph().draw_mermaid()`; a test checks that every node name appears in it.
- **How do you read a paused session without paying for a model?** Compile the graph from
  settings alone (`build_graph(settings)`; the model only arrives as run context on `invoke`)
  and call `get_state(config)`: the checkpoint holds the pending interrupt's payload, the
  history and the summary, so a list or a status page costs no LLM call. `get_state_history`
  gives every step for a post-mortem.
- **How would you test a graph that pauses for human input?** Drive it with a scripted
  sequence of answers fed to `Command(resume=...)` in place of a real human, and assert on the
  state after each resume; this codebase's `run_scripted()` and its screener tests do exactly
  that, entirely without Ollama or a person typing, including resuming in a fresh graph object.
- **How would you run this behind several web workers?** Swap the SQLite checkpointer for a
  shared one (Postgres or Redis), keep `thread_id` as the session key, and make each request
  open the graph, step it and close it, which is what the web app's screener job already does.
