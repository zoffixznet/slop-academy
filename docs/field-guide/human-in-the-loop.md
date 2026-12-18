# Human-in-the-loop

## The concept

A human-in-the-loop step pauses a run until a person has typed an answer, approved or
rejected an action, or edited what the model was about to do, then continues with that
input. Every framework answers the same three questions differently, and the whole design
is in the answers: **what pauses** (a node, a tool call, the run), **what persists** while the
run is paused (a checkpoint of the state, an event log, the message history you saved
yourself) and **what re-runs** when it resumes (the interrupted node from its top, nothing,
or a fresh run with the history).

Two shapes cover the installed frameworks. The **interrupt** shape (LangGraph, and
LangChain's agent middleware over it) stops a node, persists the thread in a checkpointer,
and on resume re-executes that node with the resume value returned at the interrupt point.
The **deferred-result** shape (PydanticAI) ends the run with a structured "these calls need
approval" output and expects a new run carrying the message history and the decisions. ADK
2.x sits between: a node yields a request-for-input event, the session's event log is the
persistence, and on resume the runner fast-forwards every node the events show as complete
and re-runs only the one that was waiting, if it was built to be re-run.

## Where this repo uses it

**The screener's typed answer.** The mock screener pauses for the candidate twice per
question at most: `src/slop_academy/screener/graph.py:_build_graph_def.ask` builds a
JSON-serialisable payload from state and calls `interrupt(payload)`
(`langgraph/types.py:interrupt`), and `follow_up_ask` does the same for the grader's optional
follow-up. Persistence is the `SqliteSaver` in `src/slop_academy/screener/graph.py:build_graph`
keyed by `thread_id = session_id` (`src/slop_academy/screener/graph.py:session_config`).
Resumption is `src/slop_academy/screener/session.py:ScreenerSession.answer`, which refuses
unless `graph.get_state(config).interrupts` is non-empty and then calls
`graph.invoke(Command(resume=text), config)` (`langgraph/types.py:Command`).
`src/slop_academy/screener/session.py:ScreenerSession.pending` is the read side: a brand-new
thread is advanced to its first interrupt, a paused one returns the pending payload with no
model call, and a thread whose `next` names a node but whose `interrupts` is empty (a Ctrl-C
or a timeout inside `grade`) is continued with `graph.invoke(None, config)`, which re-runs
the cut-off node. `run_interactive()` treats a `KeyboardInterrupt` while waiting for input as
a normal pause, because the checkpoint that produced the prompt is already on disk;
`run_scripted()` and `./slop screener --answers-file` play the human from a list, which is how
the unit and smoke tests drive it; and the web app's
`src/slop_academy/web/app.py:create_app.screener_job` runs each `start` and `answer` as its
own job that opens a fresh `ScreenerSession` over the same checkpoint file, the shape a
stateless web tier needs.

**What lab 07 builds.** [Lab 07](../labs/07-adk-workflow-screener.md) ports the screener to
an ADK 2.x `Workflow`. The solution notes map the three pieces: the `ask` node returns
`RequestInput(interrupt_id, message, payload)`
(`google/adk/events/request_input.py:RequestInput`) and is built as
`FunctionNode(func=ask, rerun_on_resume=True)`
(`google/adk/workflow/_function_node.py:FunctionNode`); the runner records an
`adk_request_input` function call in the session and ends its event stream; the answer is a
`FunctionResponse` with the same id
(`google/adk/workflow/utils/_workflow_hitl_utils.py:create_request_input_response`) sent as
the next message; on resume the value is in `ctx.resume_inputs[interrupt_id]` and the node
runs again from its top. Durable state is a `SqliteSessionService`
(`google/adk/sessions/sqlite_session_service.py:SqliteSessionService`), the whole screener
session is one invocation paused once per question, and `ResumabilityConfig`
(`google/adk/apps/_configs.py:ResumabilityConfig`) is what allows continuing a run that was
cut off inside a node with no new message. Measured with a deterministic fake, the ADK
version cost about 0.27 s more per three-question session (0.07 s against 0.34 s): a
session-service write per node event, the request-input round trip, and a replay of the event
history on every resume, which is linear in session length where a LangGraph checkpoint is a
snapshot. With the real model the difference was undetectable.

**What lab 15 builds.** [Lab 15](../labs/15-human-in-the-loop-tool-approval.md) puts
`search_docs` behind an approval in every engine, each through its framework's own mechanism:

- LangChain: `HumanInTheLoopMiddleware(interrupt_on={"search_docs": {...}})`
  (`langchain/agents/middleware/human_in_the_loop.py:HumanInTheLoopMiddleware`) interrupts
  before the chosen tool calls with `approve`, `edit` and `reject` decisions; it needs a
  checkpointer and a `thread_id`, which the `lc-agent` engine's per-question graph
  (`src/slop_academy/engines/lc_agent.py:LCAgentEngine._build_agent`) does not pass today,
  and resumes with `Command(resume={"decisions": [...]})`.
- PydanticAI: `requires_approval=True` on the tool ends the run with a `DeferredToolRequests`
  output (`pydantic_ai/_deferred.py:DeferredToolRequests`, the calls awaiting approval);
  the next run takes the message history plus `DeferredToolResults`
  (`pydantic_ai/_deferred.py:DeferredToolResults`, approvals keyed by tool call id, `True` or
  `ToolDenied`), or the `HandleDeferredToolCalls` capability
  (`pydantic_ai/capabilities/deferred_tool_handler.py:HandleDeferredToolCalls`) resolves
  them inline with a handler. `ApprovalRequiredToolset`
  (`pydantic_ai/toolsets/approval_required.py:ApprovalRequiredToolset`) decides per call.
- ADK: `FunctionTool(search_docs, require_confirmation=True)`
  (`google/adk/tools/function_tool.py:FunctionTool`), or a callable deciding per call, or
  `tool_context.request_confirmation(hint=..., payload=...)`
  (`google/adk/agents/context.py:Context.request_confirmation`) from inside the tool; the
  confirmation comes back as a function response named `adk_request_confirmation`, and the
  resumed call sees `tool_context.tool_confirmation`. The feature is experimental and its
  known limitations say `DatabaseSessionService` and `VertexAiSessionService` are not
  supported (`data/corpus/adk/docs/tools-custom/confirmation.md`); the `adk` engine's
  `InMemorySessionService` is fine, a lab 07 port with a persistent service is not. The
  `before_tool_callback` that already short-circuits a bad query by returning a result dict
  (`src/slop_academy/engines/adk/agent.py:build_agent.before_tool_callback`) is the shape a
  denial takes.
- LangGraph and `chain`: retrieval is a node or a runnable, not a tool, so the gate is an
  `interrupt()` in the graph or a check before the call. `langgraph_rag.py` compiles without
  a checkpointer on purpose; `interrupt()` needs one, and an `InMemorySaver`
  (`langgraph/checkpoint/memory/__init__.py:InMemorySaver`) with a per-run `thread_id` is
  enough for a single-shot engine.

The lab's measurement is two diffs: auto-approval must change no quality number, and denial
must end every run as `refused` or `blocked` with a verdict (`check="tool_approval"`) and
never as `error`, so `errored` stays at zero and `--check` stays green.

## Design trade-offs and alternatives

**Re-run vs. fast-forward vs. new run.** LangGraph re-executes the interrupted node from its
first line, so everything above the `interrupt()` must be cheap and side-effect free. ADK
replays the event log to rebuild node state and re-runs only the waiting node, at a cost
that grows with session length. PydanticAI starts a new run with the saved messages, so
nothing is re-executed and the model is asked again after approval, which shows up as one
more call in `mean_llm_calls`. None is free; pick by what you can afford to repeat.

**A checkpointer vs. persisting the messages yourself.** The interrupt shape gives you
persistence for free and ties you to the framework's checkpoint format and `thread_id`
convention; the deferred shape gives you a plain list of messages to store anywhere and
makes you build the "which run is waiting for what" bookkeeping.

**Pause per tool, per call, or per node.** A flag on the tool (`require_confirmation=True`,
`requires_approval=True`, `interrupt_on`) gates every call; a callable decides per call from
the arguments (approve a short query, ask about a long one); an `interrupt()` in a node gates
a step that is not a tool at all. The screener needs the third; tool approval needs one of
the first two.

**Snapshot vs. event log.** A checkpoint is the state at a step and resumes in constant time;
an event log is every step and resumes in time proportional to the session, but it is also
the audit trail an approval flow usually has to keep anyway.

**A scripted human.** Evals and tests cannot wait for a person. One approver interface
(`(tool_name, args) -> decision`) with an auto, a deny and an interactive implementation is
the whole abstraction; everything framework-specific is translating the decision into that
framework's resume shape.

**Edit, not just approve.** An approver that rewrites the arguments (strip PII, shorten the
query, add the topic) is the same mechanism with a different payload; whether an edited query
changes `recall@5` is the lab's stretch measurement.

## Common mistakes

Each of these was made here first; the pointers show the fix.

- **Side effects before `interrupt()`.** Resuming re-runs the node from its first line, so
  anything above the call runs twice. The screener's `ask` node only rebuilds its payload from
  state (its comment says so).
- **Forgetting `rerun_on_resume=True`.** Without it the ADK node is marked complete on resume
  and the candidate's answer becomes the node's output: `ask` never runs again and
  `raw_answer` is never written. The flag is not reachable through the bare-function edge
  syntax, which is why the pausing nodes are explicit `FunctionNode`s
  (`docs/labs/solutions/07-adk-workflow-screener.md`).
- **A pause id per node instead of per question.** A loop that re-visits `ask` with the same
  `interrupt_id` reads question one's answer from `resume_inputs` on question two. The id
  carries the question index (`ask:{index}`).
- **Indexing the resume value as a dict.** `create_request_input_response(id, {"result":
  text})` arrives in `resume_inputs` as the bare text, not the dict; a node that indexes
  `["result"]` fails on the second visit with "string indices must be integers".
- **Assuming a paused thread is paused at an interrupt.** A Ctrl-C or a timeout while `grade`
  or `generate_question` waits on the model leaves a checkpoint whose `next` names that node
  and whose `interrupts` is empty; sending `Command(resume=...)` there is wrong.
  `ScreenerSession.pending` checks `state.interrupts` first and otherwise continues with
  `invoke(None, config)`
  (`tests/test_screener.py:test_ctrl_c_during_grading_pauses_and_a_fresh_session_resumes`).
- **A thread id that is not the session id.** Exercise 04 moved it into run `metadata`, which
  is stored next to every checkpoint but is not part of the key, so every session became one
  conversation (`docs/exercises/04-screener-thread-id.md`). `session_config()` returns
  `{"configurable": {"thread_id": session_id}}` and nothing else needs to be there.
- **Losing the session with the server.** `adk web`'s default `memory://` session service
  forgets every session when the process stops, and a `sqlite:///` URI is relative to the
  directory the server runs in. `make adk-web` keeps the study sessions in memory on purpose;
  a screener needs the file.
- **Treating a denial as an error.** A denied search is not a failure. End the run with
  `run.blocked(...)` or a refusing `Answer` through `run.finish()`
  (`src/slop_academy/engines/common.py:RunState.blocked`), add a verdict, and keep the status
  out of `error`; otherwise `errored` rises, `--check` fails and the diff reads as a
  regression.
- **Mixing ADK confirmation with a persistent session service.** The confirmation feature's
  known limitations exclude `DatabaseSessionService` and `VertexAiSessionService`; a lab 07
  port on a persistent service cannot use it for its tools.
- **Expecting approval to be free in calls.** PydanticAI's deferred flow ends the run and
  starts another, and LangChain's middleware re-enters the model after the decision; watch
  `mean_llm_calls` in the auto-approve diff and report the rise as a finding, not a bug.
- **A payload that cannot leave the process.** `interrupt()` payloads are what the CLI, the
  web app and `adk web` render; a dataclass or a model object in one works in a test and
  fails the moment the payload crosses HTTP. The screener's payload is a plain dict.
- **Peeking with the model loaded.** Showing a pending question must not cost a model call:
  `pending()` only invokes the graph for a brand-new thread, and the ADK driver scans the
  session's events for the last `adk_request_input` call without a matching response.

## How to debug it

- **What the thread is waiting for.** `graph.get_state(config)` returns `.values`, `.next` and
  `.interrupts`, which is exactly what `pending()` branches on; `get_state_history` gives every
  step. `src/slop_academy/screener/session.py:session_view` reads all of it without a model:
  `build_graph(settings)` compiles the graph from settings alone, and `get_state` needs no run
  context. `./slop screener --list` and `./slop screener --resume <id>` are the CLI's view of the
  same.
- **The checkpoint file.** It is plain SQLite under the data directory: one thread per session
  (`select thread_id, count(*) from checkpoints group by thread_id`); a thread with no rows is
  a session that never started, and one `thread_id` for every session is exercise 04.
- **The ADK event log.** A paused ADK session is an `adk_request_input` function call with no
  function response of the same id in the session's events; the next question's payload is
  in the call's `args`. `make adk-web` shows the events, the state deltas and the function
  calls per turn.
- **The spans.** Each screener step runs inside a `screener.step` span carrying the session
  id and the step (`start`, `answer`, `continue`); the resume re-running the interrupted node
  is visible as that node's span appearing again under the `answer` step. The
  [screener walkthrough](walkthroughs/screener.md) reads one session across three traces.
- **The approval diff.** For lab 15, `./slop eval diff <approval-off> <approval-auto>` must read
  "no detectable difference" on every quality row with an empty "Checks that flipped" table;
  `./slop eval diff <approval-off> <approval-deny>` must show every answered case moved to
  refused or blocked in "Status changes" and none to error. `.cases[] | select(.status=="error")
  | .error` finds a denial that was mishandled.
- **Tests with fakes.** `tests/test_screener.py:test_interrupt_then_resume_in_a_fresh_graph_object_continues_the_session`
  pauses after question one, opens a new `ScreenerSession` over the same file, asserts peeking
  costs no model call and that grading happens on the resumed graph;
  `tests/test_screener_resume.py:test_interactive_ctrl_c_saves_and_resume_finishes` does it
  through the CLI. An approval test needs one more scripted model turn for every framework
  that re-asks the model after the decision.

## In production

- **The checkpointer is the scaling decision.** `SqliteSaver` over one connection serves one
  process; several workers need a shared backend (Postgres, Redis) and nothing else changes:
  `thread_id` and the `interrupt`/`Command(resume=...)` protocol are the same. The web app's
  two-job shape (open the graph, step it, close it) is already stateless.
- **Pending approvals expire.** A run paused for a person may never resume. Record when it
  paused, expire it (deny, or cancel the run) after a bound, and make the expiry visible to
  the person who was asked; a queue of forgotten interrupts is also a queue of stale model
  context.
- **Who may approve.** The resume call is an action with consequences (a tool runs, a query
  is edited); authenticate it, authorise it per session, and log the decision with the
  arguments it approved. ADK's event log carries this for free; LangGraph's checkpoint
  carries the state but not who sent `Command(resume=...)`.
- **Resume must be idempotent.** A double-submitted answer is two `Command(resume=...)` calls
  on one thread; the second finds no interrupt and must fail cleanly (the screener raises) or
  be deduplicated by request id at the HTTP layer.
- **Streaming the pause.** Over SSE the pause is an event (`approval`, with the tool name and
  arguments; the screener's `question` payload is the same idea) and the resume is a second
  request; [serving-layer.md](serving-layer.md) describes the job queue it rides on and
  [lab 16](../labs/16-streaming.md) the token stream around it.
- **Persisted state outlives the code.** Adding a field to the payload or the state means
  deciding what an old checkpoint renders as (`_grade_feedback` converts old grade entries
  rather than migrating them); an ADK session's events are read by whatever version of the
  nodes runs next.
- **Cost of resume at scale.** ADK's replay is proportional to session length; a session with
  dozens of pauses pays for all of them on each resume, which is the number to re-measure
  before choosing an event log over a snapshot for long sessions.
- **Vendor servers.** LangGraph Server runs compiled graphs with persistence and exposes the
  interrupt protocol over HTTP; ADK's `api_server` exposes the session and the request-input
  flow the same way. Both are the same primitives this repository drives in-process.

## Durable execution: crashes, replay and exactly-once side effects

An approval pause is a crash the code planned for: the graph saves its state, raises, and
waits. A real crash gives no warning. The kernel's OOM killer, a redeploy or a lost node
sends SIGKILL, and no `finally`, `atexit` hook or last checkpoint write runs. Durable
execution promises that the run continues from its last saved step. It does not promise that
the work between that save and the crash happened once, and a tool with an effect outside the
process (an email, a payment, a ticket) is where that difference costs money.

### What is saved, and when

- **LangGraph saves a checkpoint per superstep,** keyed by the `thread_id` in the config. A
  node's writes are also saved per task as it finishes, so when one of several parallel nodes
  dies, the siblings that finished are not re-run on resume (the "pending writes" in
  `data/corpus/langchain/src/oss/langgraph/checkpointers.mdx`).
- **`durability=` decides when the write happens** (`langgraph/types.py:Durability`, passed
  to `langgraph/pregel/main.py:Pregel.invoke` or `stream`). `"sync"` writes before the next
  step starts; `"async"`, the default, writes while the next step runs; `"exit"` writes only
  when the graph returns, fails or interrupts. A SIGKILL is none of those, so under `"exit"` a
  killed run leaves nothing of itself behind.
- **Resume is `graph.invoke(None, config)` on the same thread.** It re-runs every node of the
  step that had not been saved, from each node's first line. With no checkpoint at all (a
  first run killed under `"exit"`), there is nothing to continue and LangGraph raises
  `langgraph/errors.py:EmptyInputError`; the caller has to start again from the input.
- **The functional API's `@task` saves a task's result when it completes**
  (`langgraph/func/__init__.py:task`), and a resume replays the saved result instead of
  calling the function again. A task that started and did not finish runs again, which is
  why the corpus's "Idempotency" section in `functional-api.mdx` still asks for keys.
- **PydanticAI's durable backends** route model requests and MCP calls through the backend's
  durable steps (`data/corpus/pydantic-ai/docs/durable_execution/overview.md`). Workflow code
  must be deterministic, because recovery replays it against the recorded steps. Under DBOS
  your own tool functions are not wrapped; one that does I/O needs `@DBOS.step` itself.
  DBOS runs inside your process with a SQLite or Postgres system database; Temporal needs a
  server (`temporal server start-dev` for a local one) and a worker process; the backends page
  lists the others and what each needs.

### The three crash windows

Kill a run whose node makes an effect, then resume it. Where the kill lands decides the
outcome.

| Kill lands | What the resume does | The effect |
| --- | --- | --- |
| Inside the node, before the effect | Re-runs the node | Happens once; work before it (model calls) is repeated |
| After the effect, before the step's checkpoint is written | Re-runs the node | Happens twice |
| After the checkpoint is written | Continues from the next step | Happens once |

The middle row is the window. Under `"sync"` it is the rest of the node after the effect.
Under `"async"` it reaches into the start of the next step, until the background write lands,
so a kill there duplicates the effect only some of the time: a crash test has to repeat each
point to see it. Under `"exit"` it reaches to the end of the run. No durability mode closes
it, because no checkpointer can save "the effect happened" in the same instant the effect
happens.

Effects are lost rather than repeated when the run believes an effect happened that did not:
a node that records "sent" before it sends, a write left in a buffer the kill threw away, or a
request handed to a background thread or queue that nothing drains after the restart.

### Idempotency keys that survive a replay

- **Derive the key from what a replay recomputes identically:** the thread id, the step or
  item index, the kind of effect, or a hash of the normalised arguments. A key from `uuid4()`,
  the clock or the model's output is new on every replay (a repeated model call at a
  temperature above zero writes different text), so it deduplicates nothing.
- **Let the receiver keep the key.** An API that takes an `Idempotency-Key` header and
  returns the first result for a repeat, or a unique constraint on the key in your own table,
  closes the window from the other side: the effect and the record that it happened are one
  atomic act there.
- **A check in the caller only picks a failure.** Recording "about to send" before the effect
  and "sent" after it leaves the gap between the two: a resume that skips a recorded intent
  can lose the effect (at most once), and one that re-sends it can repeat it (at least once).
- **An outbox moves the effect out of the node.** The node writes the request into the same
  transaction as its state, and a dispatcher sends it with retries and the key. Delivery is at
  least once and the receiver's check makes it count once.
- **Exactly-once delivery across a crash is not on offer** from LangGraph, Temporal or DBOS.
  Temporal activities and DBOS steps run at least once: a step that made its effect and died
  before its result was recorded runs again. What all of them give you is "effectively once":
  at-least-once execution plus an idempotent receiver.

### Testing it

Raise an exception and the stack unwinds, cleanups run and a checkpointer may get its last
write in, so a test that raises proves less than it seems to. `crash_point()` in
`src/slop_academy/faults.py` sends SIGKILL at a named point when `SLOP_CRASH_AT` names it,
and `SLOP_CRASH_TRACE` lists every point a clean run passes, which is the list of kills to
drive. `src/slop_academy/ledger.py:Ledger` stands in for the remote system (each append is
synced before it returns and nothing is deduplicated), and `src/slop_academy/ledger.py:tally`
counts duplicated, lost and unexpected effects against a clean run. Per kill point, record
the duplicates, the losses, the model calls repeated (the resume pays for them in seconds and
tokens even when the keys keep the effect single) and the resume time; repeat the `"async"`
points. [Lab 15](../labs/15-human-in-the-loop-tool-approval.md) part 2 does this across the
three durability modes, before and after the keys.

## Questions you should be able to answer

- **How does `interrupt()` work, and what happens on resume?** Calling `interrupt(payload)` in
  a node pauses the graph and surfaces the payload to the caller; resuming with
  `Command(resume=value)` re-runs the interrupted node from its first line, and this time
  `interrupt()` returns the value instead of pausing, so code above the call must be safe to
  repeat. Several interrupts in one node are matched to resume values in order.
- **What does the ADK equivalent re-run, and what does that make a rule on both sides?** A
  node built with `rerun_on_resume=True` runs again from its top with the answer in
  `ctx.resume_inputs`; without the flag the answer becomes the node's output. Either way,
  nothing expensive before the pause, because it runs twice.
- **What persists in each version of the screener, where, and keyed by what?** LangGraph: the
  graph state after every node in a SQLite checkpointer keyed by `thread_id = session_id`.
  ADK: every node's events and state deltas in a `SqliteSessionService` keyed by session id,
  with the whole screener session as one invocation paused once per question.
- **What happens if you send `Command(resume=...)` to a thread that is not at an interrupt?**
  There is nothing to resume into; the screener raises a clear error. A thread cut off inside
  a node (`next` set, `interrupts` empty) is continued with `invoke(None, config)`, which
  re-runs that node from the last checkpoint.
- **How does PydanticAI pause for approval without a checkpointer?** The run ends with a
  `DeferredToolRequests` output listing the calls awaiting approval; you persist the message
  history yourself and start a new run with it plus `DeferredToolResults` (approved or
  `ToolDenied` per call id), or resolve the requests inline with the `HandleDeferredToolCalls`
  capability.
- **What does LangChain's `HumanInTheLoopMiddleware` need that the `lc-agent` engine does not
  provide today?** A checkpointer and a `thread_id`: it is LangGraph's interrupt packaged for
  tool calls, and the engine compiles its `create_agent` graph per question with neither.
- **How does ADK's tool confirmation pause, and what are its limits?** The tool (or a
  `require_confirmation` flag on `FunctionTool`) issues a confirmation request; the run pauses
  until a function response named `adk_request_confirmation` arrives, and the resumed call sees
  `tool_confirmation`. It is experimental and does not work with `DatabaseSessionService` or
  `VertexAiSessionService`.
- **Why should a denied tool call end as refused or blocked rather than as an error?** A
  denial is a policy outcome, not a failure of the engine; recording it as `error` raises the
  `errored` rate, fails `--check`, and makes the eval diff read as a regression where the
  behaviour was correct.
- **Which frameworks re-ask the model after an approval, and how would you see it?**
  PydanticAI (a new run) and LangChain (the middleware re-enters the model); `mean_llm_calls`
  in the auto-approve diff reads "B worse by ..." for them while the quality rows read "no
  detectable difference".
- **How do you read a paused session without paying for a model?** Compile the graph from
  settings alone (`build_graph(settings)`, no model, no run context) and call
  `get_state(config)`; on the ADK side, scan the session's events for the last request-input
  call without a matching response. Neither touches the model.
- **How do you test a flow that waits for a person?** Drive it with a scripted sequence of
  answers or decisions fed to the resume call, assert the state after each resume, and resume
  in a fresh graph object (a new session over the same file) to prove the pause survived the
  process; `run_scripted()` and the screener tests do exactly this with no model.
- **What changes to run approvals behind several web workers?** A shared checkpointer or
  session service, an expiry for pending approvals, authentication and an audit record on the
  resume call, idempotent resume (a second answer to the same interrupt must fail cleanly),
  and the pause and resume as two requests over the job queue.
- **What does a crash test with SIGKILL show that raising an exception in a node does not?**
  An exception unwinds the stack, so `finally` blocks, context managers and the graph's own
  error handling run and a checkpoint may still be written; SIGKILL stops the process between
  two instructions with no cleanup, which is what an OOM kill or a lost node does to a run.
- **At which kill points does a resumed LangGraph run repeat a side effect, and how do the
  durability modes move them?** Between the effect and the checkpoint of its step, because the
  resume re-runs the whole node. `"sync"` limits that to the rest of the node, `"async"`
  stretches it into the start of the next step until the background write lands, and
  `"exit"` stretches it to the end of the run.
- **Why does an idempotency key from `uuid4()` or from the model's output not stop duplicates
  on resume?** The replay runs the node again and computes a new key, so the second effect
  looks new to any check; a key has to come from what a replay recomputes identically, such as
  the thread id, the item index and the effect's kind.
- **Where should the duplicate check live for a tool that sends email or charges a card?** In
  the receiver, keyed by an idempotency key it stores atomically with the effect (an
  `Idempotency-Key` header, a unique constraint); a check in the caller leaves a gap between
  its record and the effect, so it can only choose between losing and repeating the effect.
- **What do DBOS and Temporal need to run locally, and do they make a tool's effect
  exactly-once?** DBOS is a library in your process with a SQLite or Postgres system
  database; Temporal needs its server and a worker. Neither makes an effect exactly-once:
  steps and activities run at least once, so the tool still needs a key its receiver checks.
