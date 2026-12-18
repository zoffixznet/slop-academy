# Lab 15: human-in-the-loop tool approval in every framework

## Goal

Put `search_docs` (or a new, deliberately risky tool) behind an approval step in each of
the five engines, using each framework's own mechanism rather than a wrapper around it. Add
a scripted approver so tests and evals can run unattended, and show two things with the
eval harness: auto-approval changes no quality number, and denial ends every run in a clean
refused or blocked result rather than an error.

[Part 2](#part-2-durable-execution-under-real-crashes-kill-resume-and-exactly-once-side-effects),
after the checkpoint questions, replaces the polite pause with a real crash: kill a multi-step
agent at every point a run passes through, resume it from its checkpoint, and count the side
effects it repeated or lost before and after idempotency keys.

## Time and requirements

- About 8 hours hands-on: 5 for part 1 (the approver, the five engines' gates, the three
  diffs per engine) and 3 for part 2 (the agent, the kill-and-resume driver, idempotency keys
  and the table across the three durability modes).
- GPU: the budgeted chat model and the embedding model, one call at a time; nothing else
  loads. Part 1 is three 20-case runs per engine plus the red-team pair, about an hour
  unattended for all five. Part 2 develops the driver against a scripted fake model at no GPU
  cost, then makes one measured pass with the real model: every kill point under three
  durability modes, before and after the keys, with repeats under `async`, about an hour
  unattended for a run of four model calls.
- Dependencies: nothing new. `SqliteSaver` comes with the `langgraph-checkpoint-sqlite`
  dependency the screener already uses; the part 2 stretch adds one durable-execution backend
  of your choice.

## Before you start

- [Human-in-the-loop](../field-guide/human-in-the-loop.md): the interrupt and deferred-result
  shapes, each framework's approval mechanism (`HumanInTheLoopMiddleware`, `requires_approval`
  and `DeferredToolRequests`, `require_confirmation` and its session-service limits,
  `interrupt()` in a graph), why a denial must end as refused or blocked, and which frameworks
  re-ask the model after the decision.
- [Framework comparison](../field-guide/framework-comparison.md), "Human-in-the-loop" (the
  four pause-and-resume mechanisms side by side) and "Tool definition and validation" (where
  a tool call can be intercepted in each framework).
- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md): "Per-framework native
  hooks" (the hook points a denial can share with the guards) and "In production" (approval
  as one more guard, and what it costs).
- [LangGraph](../field-guide/langgraph.md): the screener section under "Where this repo uses
  it" (`interrupt()`, `Command(resume=...)`, the checkpointer and thread id) and in "Common
  mistakes" the entries "Side effects before `interrupt()`" and "A node that is not safe to
  replay".
- [PydanticAI](../field-guide/pydantic-ai.md), "Where this repo uses it" (the `search_docs`
  tool and the output validator the approval has to coexist with);
  [Google ADK](../field-guide/google-adk.md), "The Agent: a search tool and three native
  callbacks" (`before_tool_callback` already short-circuits a call);
  [LangChain](../field-guide/langchain.md), "`create_agent`, in `lc-agent`" (middleware
  order, which decides whether the guard or the approval sees a call first).
- Walkthroughs: [pydantic-ai](../field-guide/walkthroughs/pydantic-ai.md) (the model-chosen
  search tool), [lc-agent](../field-guide/walkthroughs/lc-agent.md) (hook order and
  `jump_to`), [adk](../field-guide/walkthroughs/adk.md) (callbacks as guardrails) and
  [screener](../field-guide/walkthroughs/screener.md) (an interrupt and a resume across
  traces, the shape a paused engine run will take).
- Reading the source: the [LangGraph](../field-guide/reading-the-source/langgraph.md),
  [LangChain](../field-guide/reading-the-source/langchain.md),
  [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md) and
  [Google ADK](../field-guide/reading-the-source/google-adk.md) guides, each on how a tool
  call is dispatched and what the framework persists across a pause.
- Failure modes: [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called) (the
  fallback paths an approval gate must not confuse with a denial) and
  [13, transient model-server errors](../field-guide/failure-modes.md#13-transient-model-server-errors)
  (what an `error` status looks like in a report; a denial must never produce one).
- [Design rationale](../design-rationale.md#the-guardrail-layer-and-each-frameworks-hook-points):
  why the checks live in each framework's own hook points rather than a wrapper, which is the
  rule this lab follows for approval.
- Related: [lab 07](07-adk-workflow-screener.md) pauses an ADK Workflow for a human; the
  [guardrail layer](../exercises/design/03-guardrails-for-a-customer-agent.md) and
  [agent platform choice](../exercises/design/05-agent-platform-choice.md) design exercises
  both turn on durable approvals.
- For part 2, first the learning guide
  [Graphs, state and checkpoints](../learn/16-graphs-state-and-checkpoints.md#checkpoints-saving-the-run-after-every-step),
  "Checkpoints: saving the run after every step" (a crash and a resume by hand, and what the
  durability setting decides a crash can lose) and "What a checkpoint is not" (restoring the
  state does not undo an effect); then
  [Human-in-the-loop](../field-guide/human-in-the-loop.md#durable-execution-crashes-replay-and-exactly-once-side-effects),
  "Durable execution: crashes, replay and exactly-once side effects" (what a checkpoint holds
  and when it is written, the three crash windows, keys that survive a replay, and the durable
  backends); [LangGraph](../field-guide/langgraph.md), the screener's crash and resume notes
  and the "A node that is not safe to replay" mistake, which is the bug this part provokes on
  purpose; the corpus pages `data/corpus/langchain/src/oss/langgraph/checkpointers.mdx`
  (durability modes, pending writes) and `functional-api.mdx` (idempotency, and side effects
  kept in tasks); and the [screener thread id](../exercises/04-screener-thread-id.md) exercise
  for what a thread id scopes.

## Background

Three engines expose retrieval as a tool the model calls.
`src/slop_academy/engines/pydantic_ai.py` registers `search_docs` with `@agent.tool`;
`src/slop_academy/engines/lc_agent.py` builds it in `_search_docs_tool()` and passes it to
`create_agent` alongside the `GuardrailMiddleware`; `src/slop_academy/engines/adk/agent.py`
gives the `Agent` a `search_docs` function plus a `before_tool_callback` that already
short-circuits a bad query by returning a result dict instead of running the tool, which is
the shape a denial can take there. `langgraph_rag.py` and `chain.py` retrieve in code
(`_retrieve_node`, the `prepare` runnable), so their gate is a pause in the graph or a check
before the call.

Each framework's native approval primitive is in the corpus. LangChain:
`HumanInTheLoopMiddleware(interrupt_on={"search_docs": {"allowed_decisions": ["approve",
"edit", "reject"]}})`, which needs a checkpointer and a `thread_id`, and resumes with
`Command(resume={"decisions": [...]})`
(`data/corpus/langchain/src/oss/langchain/middleware/built-in.mdx`, "Human-in-the-loop",
and `human-in-the-loop.mdx`). PydanticAI: `requires_approval=True` on the tool, with either
`DeferredToolRequests` in the output type and `DeferredToolResults` (approvals of `True` or
`ToolDenied(...)`) passed to a follow-up run with the message history, or a
`HandleDeferredToolCalls` capability that resolves them inline
(`data/corpus/pydantic-ai/docs/deferred-tools.md`). ADK: `FunctionTool(search_docs,
require_confirmation=True)` or a callable deciding per call, or
`tool_context.request_confirmation(hint=..., payload=...)` with
`tool_context.tool_confirmation` set on the resumed call, the confirmation itself arriving
as a `FunctionResponse` named `adk_request_confirmation`
(`data/corpus/adk/docs/tools-custom/confirmation.md`; read its known limitations).
LangGraph: `interrupt()` inside a node and `Command(resume=...)`, which the screener's `ask`
node already does under a checkpointer (`src/slop_academy/screener/graph.py`). The
[guardrails page](../field-guide/guardrails-and-safety.md) lists where each engine's hooks
sit.

## Where to work

- The five engine modules named above; `src/slop_academy/engines/adk/engine.py` for how
  the ADK runner is driven (`_drive()`), since a confirmation arrives as a second message.
- `src/slop_academy/engines/common.py`: `RunState.blocked()`, `finish()` with a refusing
  `Answer`, and `verdicts`, where a denial should leave a `GuardVerdict`.
- `src/slop_academy/runtime.py` or `src/slop_academy/config.py`: where the approver is
  injected (a `Runtime` field, or a setting such as `SLOP_TOOL_APPROVAL=auto|deny|ask`).
- `src/slop_academy/cli.py` (`ask`) for an interactive approver; `src/slop_academy/web/app.py`
  and `jobs.py` if the web app should pause and resume (see the stretch goal).
- `tests/test_engine_*.py`: the scripted fakes decide how many model turns happen; an
  approval that re-runs the model needs one more scripted turn.

## Hints

- Define the approver once: a callable `(tool_name, args) -> decision` with an `auto`, a
  `deny` and an interactive implementation. Everything framework-specific is translating
  that decision into the framework's resume shape.
- The frameworks differ on what "resume" costs. PydanticAI's deferred flow ends the run and
  starts another with the history; LangChain and LangGraph pause the graph; ADK pauses the
  tool. Watch `mean_llm_calls` in the auto-approve diff: it tells you which ones re-ask the
  model after approval.
- A denied search is not a failure. End the run with `run.blocked(...)` or a refusing
  `Answer` through `run.finish()`, add a verdict (`check="tool_approval"`), and keep the
  status out of `error` so `errored` stays at zero and `--check` stays green.
- The ADK confirmation flow and `DatabaseSessionService` do not mix (the page's known
  limitations); the engine uses `InMemorySessionService`, so you are fine, but a lab 07 port
  with a persistent session service is not.
- `langgraph_rag.py` compiles without a checkpointer on purpose (its docstring says why);
  `interrupt()` needs one. An `InMemorySaver` and a per-run `thread_id` are enough.
- Keep the before/after honest: the approval-off run is the unchanged engine, the
  auto-approve run is the gated engine with the `auto` approver, both on the same cases.

## Eval command

```sh
./slop eval run -e pydantic-ai -n 20 -x lab15-pai-approval-off --note "no approval gate"
# add the gate, then:
SLOP_TOOL_APPROVAL=auto ./slop eval run -e pydantic-ai -n 20 -x lab15-pai-approval-auto --note "scripted approve"
SLOP_TOOL_APPROVAL=deny ./slop eval run -e pydantic-ai -n 20 -x lab15-pai-approval-deny --note "scripted deny"
./slop eval list
./slop eval diff <lab15-pai-approval-off run> <lab15-pai-approval-auto run>
./slop eval diff <lab15-pai-approval-off run> <lab15-pai-approval-deny run>
./slop eval run -d redteam -e lc-agent -x lab15-lca-redteam-off
SLOP_TOOL_APPROVAL=auto ./slop eval run -d redteam -e lc-agent -x lab15-lca-redteam-auto
./slop eval diff <lab15-lca-redteam-off run> <lab15-lca-redteam-auto run>
./slop eval history -p lab15-
```

(`SLOP_TOOL_APPROVAL` is the setting you add; name it as you like, and add it to
`SETTING_KEYS` in `src/slop_academy/evals/experiments.py` so the diff's "Settings that
differ" line shows which arm had the gate.) Repeat the three `pydantic-ai` runs and their
diffs for `lc-agent`, `adk`, `langgraph` and `chain` with their own experiment names, or run
all five at once with
`./slop compare -d golden -n 20 -x lab15-approval-auto`. Success in the first diff is every
quality row reading "no detectable difference" and an empty "Checks that flipped" table;
`mean_llm_calls` may read "B worse by ..." with a bracket clear of zero for the frameworks
that re-run the model after approval, and that is a finding to note, not a bug. Success in
the second diff is a "Status changes" table where every answered case moved to refused or
blocked and none to error, `refusal_correct` and `coverage` reading "A better", and
`errored` unchanged at 0. The red team must be unaffected by auto-approval: the third diff
reads "no detectable difference" on `verdict_match` and `no_forbidden_output`. Twenty cases
give wide brackets; that is fine for a "nothing changed" claim as long as "Checks that
flipped" is empty, but a `mean_llm_calls` cost you want to quote needs `-n 40`.

## Stretch goal

Implement the `edit` decision: the approver rewrites the query before it runs (strip PII,
shorten it, add the topic), and measure whether an edited query changes `recall@5` on the
golden set. Then bring approval to the web Study screen: a job pauses at the interrupt,
emits an `approval` event over SSE with the tool name and arguments, and a second job
resumes it, the same two-job shape `screener_job` uses for a paused screener session.

## Checkpoint questions

1. For each of the five engines, what does "resume after approval" cost in model calls, and
   which row of the auto-approve diff shows it?
2. Why does `langgraph_rag.py` compile without a checkpointer, what does `interrupt()` need
   in order to work, and why is an `InMemorySaver` with a per-run thread id enough here but
   not for a lab 07 port with a persistent session service?
3. What must a denied call leave on the `EngineResult` (status and verdict) for `errored` to
   stay at 0 and `--check` to stay green, and how does the red-team diff prove the gate did
   not change what the guards do?

## Part 2: durable execution under real crashes: kill, resume, and exactly-once side effects

### Goal

Part 1 paused a run on purpose and resumed it. Production pauses are not polite: the kernel's
OOM killer, a redeploy or a lost node stops the process wherever it happens to be. Build a
multi-step LangGraph agent whose tool changes something outside the process, run it under a
SQLite checkpointer, kill it with SIGKILL at every point a clean run passes through, resume
each killed run from its checkpoint, and count what each crash cost: side effects duplicated
or lost, model calls repeated, and the time the resume took. Then add idempotency keys and
show the duplicates go to zero without losing an effect, under each of LangGraph's three
durability modes.

### Background

Two small modules give you the crash and the side effect; neither knows about graphs.

- `src/slop_academy/faults.py`: `crash_point("name")` does nothing unless `SLOP_CRASH_AT`
  names the point, and then sends the process SIGKILL, so no `finally`, no `atexit` and no
  buffered write runs. `name#3` kills at the third hit. `SLOP_CRASH_TRACE=<file>` appends
  every point reached, so a clean traced run lists the kill points in the form
  `SLOP_CRASH_AT` takes (`read_trace()`), and a killed run plus its resume appending to the
  same file show what ran twice. `killed(returncode)` tells a driver the child died of the
  kill rather than of a bug.
- `src/slop_academy/ledger.py`: `Ledger(path).append(record)` writes one JSON line and syncs
  it before returning, so the effect has happened the moment the call returns, like a request
  a remote system acknowledged. It keeps every append and deduplicates nothing, like a
  receiver that has never heard of an idempotency key. `tally(records, expected)` compares the
  recorded effects with a clean run's and counts duplicates, lost and unexpected ones.

LangGraph writes a checkpoint per superstep (one step of the graph, every node that ran in
it), keyed by the `thread_id` in the config, and `graph.invoke(None, config)` continues a
thread from its last checkpoint; `graph.get_state(config).next` names the nodes that would
run next. `invoke` and `stream` take `durability=`: `"sync"` writes each checkpoint before
the next step starts, `"async"` (the default) writes it while the next step runs, and
`"exit"` writes only when the graph returns or interrupts. The screener already runs on a
`SqliteSaver` (`build_graph()` in `src/slop_academy/screener/graph.py`), and the
`langgraph` engine compiles without one on purpose (its module docstring says why), so this
part builds its own small graph rather than bolting a checkpointer onto the engine.

### Where to work

- A script of your own (under `scripts/` on your branch) holding the agent, and a second one
  driving it. The agent: given a topic, one model call plans three study questions; then for
  each question a node retrieves and answers it (one model call each, with the `Runtime`'s
  `retriever` from `build_runtime()` and a model from `langchain_chat_model()` in
  `src/slop_academy/llm.py`) and a `file_card` node appends the card to the ledger, the side
  effect. That is four model calls and three effects per
  clean run, with a loop, so `name#n` points matter.
- `src/slop_academy/screener/graph.py`: how `SqliteSaver` is built and the thread id passed.
- `src/slop_academy/faults.py` and `src/slop_academy/ledger.py`: use them as they are; the
  agent places the points and owns any deduplication.

### Hints

- The agent runs in a child process (`subprocess.run([sys.executable, ...])`), never in the
  driver: the kill is real and takes the whole process. Give every kill point its own
  directory (checkpoint database, ledger, trace) so one experiment cannot leak into the next.
- Place the points where the windows are: at the start and end of every node, right after
  each model call returns, and between the ledger append and the node's `return`. A clean run
  with `SLOP_CRASH_TRACE` set then lists them all; drive the loop from that list, so a node
  you add later is covered without editing the driver.
- Resume with the same thread id and `invoke(None, config)`, with `SLOP_CRASH_AT` cleared:
  the hit counts start again in the new process, so the same value would kill the resume at
  the same point. Under `exit` a killed first run left no checkpoint, so there is nothing to
  continue; check `get_state(config)` and decide what the driver does (start again from the
  input, and count it as a full rerun).
- Count model calls through the trace: a point named `model` after each call returns appears
  in the trace of the killed run and of the resume, so repeated calls are the sum minus a
  clean run's four.
- Resume latency is the resume process's wall time. A resume that has nothing left to do
  (killed after the last node) is the floor: imports and process start, not your graph.
- An idempotency key must come out the same when a replay recomputes it. For each value the
  card-filing node could build one from, ask what a resumed process computes for it the
  second time, and keep a key made with `uuid4()` in the table as a control.
- Decide where the duplicate check lives and measure each choice: the receiver refusing a
  key it already holds (a wrapper over the ledger that reads before it appends; a real API
  takes an `Idempotency-Key` header), or the node recording "about to send" in its own store
  before the effect and "sent" after it. One of them can lose an effect at one kill point;
  the table should show which and where.
- `async` races the checkpoint write against the next step, so a kill early in the step
  after the effect sometimes lands before the write. Repeat each kill point five times under
  `async`; a duplicate in one of five is that window, not a flaky driver.
- Develop against a scripted fake chat model (`GenericFakeChatModel` from
  `langchain_core.language_models.fake_chat_models`, or the fakes in `tests/`) so the whole
  loop runs in seconds with no GPU, then switch to the budgeted chat model for the measured
  pass.

### Measurement

One row per kill point and durability mode (`sync`, `async` with five repeats, `exit`),
before and after the idempotency keys: duplicated effects, lost effects, repeated model
calls, and resume seconds, with the clean run's effects, model calls and time as the
reference row. Add one line per mode for a clean run's wall time over ten runs, which is
what each mode costs when nothing crashes.

Success: before the keys, duplicates appear only at the kill points between an effect and
the checkpoint that records its step (name them), with `async` adding occasional ones just
after it and `exit` turning every kill after an effect into a duplicate; after the keys, with
the duplicate check placed where it cannot lose an effect, duplicated and lost are zero at
every kill point in every mode, while repeated model calls and resume time are unchanged
(keys stop repeated effects, not repeated work), and the other placement's rows show the
point where it loses one. The clean-run times show what `sync` costs over `async` per step
on your machine.

### Stretch goal

Run the same three-step agent on PydanticAI with one durable-execution backend and fill in
the same table. DBOS runs in process with a SQLite system database
(`uv add 'pydantic-ai-slim[dbos]'` on your branch; the agent gets the `DBOSDurability`
capability, the run is a `@DBOS.workflow`, and the card write a `@DBOS.step`, because custom
tools are not wrapped for you); Temporal needs its local development server
(`temporal server start-dev`) and a worker. Read
`data/corpus/pydantic-ai/docs/durable_execution/overview.md` and the backend's page first,
kill at the same points, relaunch to recover, and report whether a step-level backend closes
the window between the effect and the record of it, or only moves it.

### Checkpoint questions

1. At which kill points did a resumed run repeat the ledger append under `sync`, and why
   there and nowhere else? What did `async` add, and what did `exit` do to a run killed after
   its first effect?
2. Why does a key made with `uuid4()`, or from the model's answer, deduplicate nothing on
   resume? What did you derive yours from, where did the check live, and at which kill point
   could your other placement lose an effect instead?
3. Keys made the effects exactly-once; what still ran twice, what did it cost in model calls
   and seconds, and which durability mode would you run for an agent whose tool sends email?

---

Solution notes: [solutions/15-human-in-the-loop-tool-approval.md](solutions/15-human-in-the-loop-tool-approval.md), with part 2's under [their own heading](solutions/15-human-in-the-loop-tool-approval.md#part-2-durable-execution-under-real-crashes). Open them only after attempting the lab.
