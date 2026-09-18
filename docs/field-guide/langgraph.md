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
times, before giving up and refusing rather than generating from thin context.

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
explains why: none of it needs to be serialised for a single-shot, checkpointer-less run, so
nodes read `RunState` out of `config["configurable"]["run"]` instead:

```python
def _run(config: RunnableConfig) -> RunState:
    return config["configurable"]["run"]
```

Citation validation reuses the exact same retry shape as the `chain` engine (bounded by
`settings.output_retries`, feedback fed back as extra messages), just expressed as a
`validate` node with a conditional edge back to `generate` instead of a Python `for` loop.
`RECURSION_LIMIT = 25` is deliberately generous "over the deepest real path (three
retrieve/grade rounds plus a full generate/validate retry budget)", so a genuine bug in a
conditional edge shows up as a `GraphRecursionError` rather than an infinite loop.

### The mock screener: `interrupt()`, `Command(resume=...)`, and a SQLite checkpointer

`src/slop_academy/screener/graph.py` is a nine-node `StateGraph`: `pick_topic` (weighted
toward weak spots, see `screener/progress.py`) → `retrieve` → `generate_question` (a
structured `Question` with a rubric grounded in the retrieved chunks) → `ask` → `grade` (a
structured `Grade`) → conditionally `follow_up_ask`/`fold_follow_up` → `record` → back to
`pick_topic` or on to `summarize`.

`ask` is where the graph actually pauses for a human:

```python
def ask(state: ScreenerState) -> dict:
    q = state["question"]
    payload = {"kind": "question", "topic": state["topic"], ..., "prompt": q["prompt"], ...}
    answer_text = interrupt(payload)
    return {"raw_answer": answer_text}
```

`interrupt(payload)` pauses the graph and surfaces `payload` to whoever is driving it;
resuming feeds a value back as `answer_text` exactly where the call paused. `session.py`'s
`ScreenerSession.answer()` resumes with `self.graph.invoke(Command(resume=text), config)`.
`follow_up_ask` uses the identical mechanism for the grader's optional follow-up question.

Persistence is a `SqliteSaver` (`langgraph.checkpoint.sqlite`) over a plain
`sqlite3.connect(settings.checkpoints_db, check_same_thread=False)` connection, keyed by
`thread_id = session_id` (`session_config()`):

```python
def build_graph(rt: Runtime, model: Any = None) -> tuple[CompiledStateGraph, sqlite3.Connection]:
    conn = sqlite3.connect(str(settings.checkpoints_db), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    ...
    compiled = _build_graph_def(rt, chat).compile(checkpointer=saver)
    return compiled, conn
```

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
(`_invalid_rubric_points`, `_invalid_grade_citations`). The candidate's typed answer is
redacted for PII (`check_pii`, from `guardrails/checks.py`) before it ever reaches a grading
prompt, the same treatment any other untrusted input gets.

`slop screener` starts a new session (or resumes one with `--resume ID`, after a Ctrl-C or
a crash); `--answers-file` replaces the interactive prompt with a scripted list of answers,
the same no-human-involved idea `run_scripted()` gives unit tests and the CLI itself gives
the smoke tests. `slop progress` shows per-topic scores and the weakest topics. `make
screener` and `make progress` wrap them.

## Design trade-offs and alternatives

**A `StateGraph` vs. a plain Python loop.** The `chain` engine's Python `for` loop over
retries is simpler to read for a linear pipeline. A graph earns its keep when the control
flow actually branches (corrective RAG's grade/rewrite/refuse decision) or needs to pause
and resume across a process boundary (the screener's `interrupt()`); LangGraph gives that
structure a name (nodes, edges, conditional routing) and free persistence, at the cost of a
layer of indirection (`config["configurable"]`, reading state through a `TypedDict`) that a
plain loop doesn't need.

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
  is read through `config["configurable"]["run"]` instead of the `TypedDict` state; the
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
- **The follow-up round skips a second grading call by design.** `fold_follow_up()` folds
  the candidate's follow-up reply directly into the existing grade's feedback text rather
  than issuing another structured `Grade` call, keeping the follow-up round cheap.

## Questions you should be able to answer

- **Tell me about something you built with LangGraph.** A corrective-RAG answering engine
  (grade retrieved documents, rewrite and retry the search up to twice, refuse rather than
  answer from weak context) and a multi-turn mock interview graph that pauses for a human's
  typed answer with `interrupt()` and survives a restart via a SQLite checkpointer keyed by
  session id.
- **How does `interrupt()` work, and how do you resume?** Calling `interrupt(payload)` inside
  a node pauses the graph there and surfaces `payload` to whatever is driving it; resuming
  calls `graph.invoke(Command(resume=<value>), config)`, and execution continues from exactly
  where `interrupt()` was called, with its return value now equal to `<value>`.
- **How do you make a LangGraph session survive a process restart?** Compile the graph with a
  checkpointer (here, `SqliteSaver` over a plain sqlite3 connection) and a `thread_id` in the
  run config that identifies the session; `get_state`/`invoke` against that same `thread_id`
  from a fresh process picks up exactly where the last one left off.
- **What's corrective RAG, and how did you implement the retry bound?** Grading retrieved
  documents for relevance and, when too few are relevant, rewriting the search query and
  retrieving again, bounded to a fixed number of rewrites (2 here) before refusing instead of
  generating from weak context; implemented as a conditional edge routing between
  `grade_documents`, `rewrite_query`, `generate` and a terminal `refuse` node.
- **Why keep some state out of the graph's `TypedDict` state?** Anything that doesn't need to
  survive a checkpoint (open resources, closures over collaborators, working state, for a
  single-shot run without persistence) doesn't need to round-trip through the state
  dictionary; it can be threaded through `config["configurable"]` instead.
- **How would you test a graph that pauses for human input?** Drive it with a scripted
  sequence of answers fed to `Command(resume=...)` in place of a real human, and assert on the
  state after each resume; this codebase's `run_scripted()` and its screener tests do exactly
  that, entirely without Ollama or a person typing.
