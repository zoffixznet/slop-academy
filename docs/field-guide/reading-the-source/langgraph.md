# Reading the source: LangGraph

Read against `langgraph==1.2.11`, `langgraph-checkpoint==4.2.0` and
`langgraph-checkpoint-sqlite==3.1.1`. Every path below is relative to the virtualenv's
site-packages directory:

```sh
uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'
```

`langgraph` is a namespace package: the core library, the checkpoint savers and the prebuilt
agents are separate distributions that all install under `langgraph/`.

## The model to hold while reading

`StateGraph` is a builder. `compile()` turns it into a `Pregel` object, and from then on there
are no "nodes and edges" any more, only **channels** (one per state key, plus a hidden channel
per edge and branch) and **nodes subscribed to channels**. Execution is bulk synchronous: in
each superstep, every node whose trigger channels changed since it last ran is a task; the
tasks run concurrently against a frozen view of the channels; their writes are applied all at
once at the end of the step; a checkpoint is saved; repeat until no node is triggered. Writes
from step N are only visible in step N+1. Almost every surprising LangGraph behavior (the
"can receive only one value per step" error, an interrupted node re-running from its first
line, parallel branches not seeing each other's updates) falls out of that loop.

## Reading order

1. `langgraph/graph/state.py`, `StateGraph` up to `compile()`.
   The builder. `add_node` infers the node's input schema from its type hints, `add_edge`
   with a list of start keys creates a join (a `NamedBarrierValue` channel waits for all of
   them), `add_conditional_edges` stores a `BranchSpec`. Then read `CompiledStateGraph`:
   `attach_node`, `attach_edge` and `attach_branch` are where the graph becomes channels and
   subscriptions. Look at `_get_updates` inside `attach_node`: it is why a node may return a
   dict, a `Command`, or a list of either, and why keys outside the state are silently
   dropped. `_get_channels` and `_is_field_binop` show how `Annotated[list, operator.add]`
   becomes a reducer channel.
2. `langgraph/channels/base.py`, then `langgraph/channels/last_value.py` and
   `langgraph/channels/binop.py`.
   A channel is a tiny state machine: `update(values)` receives every write made to it in
   one step, `get()` returns the current value, `checkpoint()` and `from_checkpoint()`
   serialise it. `LastValue.update` raises `InvalidUpdateError` when it receives more than one
   value in a step; `BinaryOperatorAggregate` folds them with your reducer instead. This is
   the whole story behind "use an Annotated key to handle multiple values".
3. `langgraph/graph/_branch.py`.
   `BranchSpec`: how a router's return value (a string, a list, a `Send`) is mapped through
   `path_map` into writes on the destination nodes' trigger channels. Note that the router
   runs as part of the source node's writes, not as a node of its own.
4. `langgraph/pregel/main.py`, class `Pregel`, method `stream()`.
   Skip the overloads and argument plumbing (`_defaults`) and find `while loop.tick():`. That
   block is the engine: `loop.tick()` plans the step, `runner.tick()` executes it and yields
   stream output as tasks finish, `loop.after_tick()` commits it. `invoke()` is `stream()`
   with the output collected. Also read the exit handling below the loop: `out_of_steps`
   becomes `GraphRecursionError`. The limit counts supersteps, not node calls: the loop's
   `__enter__` sets `self.stop = self.step + recursion_limit + 1` and `tick` stops once
   `self.step > self.stop`. `get_state` and `update_state` live in the same class.
5. `langgraph/pregel/_loop.py`, `PregelLoop.tick`, `after_tick`, `_first`,
   `_put_checkpoint`.
   `_first` handles the input: a fresh input, a `Command(resume=...)`, or `None` meaning
   "continue from the checkpoint". `tick` calls `prepare_next_tasks`, applies pending writes
   left over from an interrupted step (`_reapply_writes_to_succeeded_nodes`), and raises
   `GraphInterrupt` for `interrupt_before`. `after_tick` calls `apply_writes`, emits `values`
   output, saves the checkpoint, and handles `interrupt_after`. `SyncPregelLoop.__enter__`
   shows where the checkpoint is loaded (`checkpointer.get_tuple`). The `durability` mode
   (`"sync"`, `"async"`, `"exit"`, defined in `langgraph/types.py`) decides whether
   `_put_checkpoint` blocks the next step.
6. `langgraph/pregel/_algo.py`, `prepare_next_tasks`, `prepare_single_task`,
   `apply_writes`, `_scratchpad`.
   The scheduler. A PULL task is a node whose trigger channels have a newer version than the
   one recorded in `versions_seen` for that node; a PUSH task comes from a `Send` written to
   the `__pregel_tasks` channel (the `TASKS` constant in `langgraph/_internal/_constants.py`). Task ids are deterministic hashes of the checkpoint id, the
   step and the node path, which is what lets a resumed run match pending writes to the same
   task. `apply_writes` sorts tasks by path before applying, so the order of reducer
   application does not depend on which task finished first. `_scratchpad` collects the
   resume values for a task.
7. `langgraph/types.py`, `interrupt()`, `Command`, `Send`, `RetryPolicy`, `StateSnapshot`.
   Read `interrupt()` line by line: it asks the task's scratchpad for a resume value by
   position (`interrupt_counter`), returns it if one exists, and otherwise raises
   `GraphInterrupt`. There is no continuation and no saved stack: on resume the node runs
   again from its first line and earlier `interrupt()` calls return their recorded answers in
   order. Then `RetryPolicy` (defaults: 3 attempts, exponential backoff with jitter).
8. `langgraph/errors.py` and `langgraph/_internal/_retry.py`.
   `GraphBubbleUp` is the base of everything that is control flow rather than failure
   (`GraphInterrupt`, `ParentCommand`, `GraphDrained`). `default_retry_on` retries
   connection errors and 5xx responses, and refuses to retry `ValueError`, `TypeError`,
   `LookupError` and the other "this is a bug" exceptions.
9. `langgraph/pregel/_runner.py`, `PregelRunner.tick` and `commit`, then
   `langgraph/pregel/_retry.py`, `run_with_retry`.
   How tasks run concurrently (a thread pool for sync nodes, tasks on the loop for async), how
   the first real exception cancels the siblings, and what `commit` does with each outcome:
   a successful task's writes are saved as pending writes immediately, an interrupted task
   saves its interrupt, a failed task saves its error. This is why a parallel step in which
   one branch interrupts does not re-run the branches that already finished.
10. `langgraph/checkpoint/base/__init__.py`, `Checkpoint`, `CheckpointTuple`,
    `BaseCheckpointSaver`.
    The persisted shape: `channel_values`, `channel_versions`, `versions_seen` (per node, the
    channel versions it has consumed) plus pending writes stored separately. A saver has four
    jobs: `get_tuple`, `list`, `put`, `put_writes`. Then
    `langgraph/checkpoint/sqlite/__init__.py`, `SqliteSaver`, for a concrete implementation in
    about 600 lines (the docstring says it is for light synchronous use; the async variant is
    `langgraph/checkpoint/sqlite/aio.py`).
11. `langgraph/runtime.py`, `Runtime` and `get_runtime`.
    Where `context=` passed to `invoke()` ends up, together with the store and the stream
    writer. Compare this with putting run-scoped objects in the state, which would get
    checkpointed.
12. Optional: `langgraph/pregel/_messages.py`, `StreamMessagesHandler`.
    `stream_mode="messages"` is implemented as a LangChain callback handler that listens to
    chat-model token callbacks inside nodes; that is why only models invoked through LangChain
    runnables stream tokens. `langgraph/prebuilt/tool_node.py` (`ToolNode`) is worth a skim
    for which tool errors become `ToolMessage`s (by default, `_default_handle_tool_errors`
    only converts invalid-argument errors and re-raises the rest).

## How to read it

Put a breakpoint on `PregelLoop.tick` and `PregelLoop.after_tick` and run the screener graph
in a test (`tests/test_screener.py` drives it with a fake model). Print `self.step`,
`list(self.tasks)` and `self.checkpoint["versions_seen"]` at each stop. Then do the same for a
resume: the first tick after `Command(resume=...)` is where pending writes and the resume
value come back in.

## Where this repo meets it

- `src/slop_academy/engines/langgraph_rag.py`: a cycle (`rewrite_query -> retrieve`) and a
  retry edge (`validate -> generate`) bounded by a `recursion_limit` set from the retry
  budget, and `context_schema` with `Runtime[RunContext]` to keep the per-run object out of
  the checkpointed state.
- `src/slop_academy/screener/graph.py`: `interrupt()` in the ask nodes, `SqliteSaver` keyed by
  `thread_id`, an append reducer on `history`, the model and runtime passed as run context
  (`Runtime[ScreenerContext]`), and resume with `Command(resume=answer)`;
  `src/slop_academy/screener/session.py` invokes with `durability="sync"` and `version="v2"`.
  Everything the guide says about re-running the node from its first line applies to the work
  done before each `interrupt()` call there.
- The [LangGraph page](../langgraph.md) explains both graphs from the application side.

## Questions to answer after reading

1. Two parallel nodes both return `{"notes": [...]}` and the state declares
   `notes: list[str]` without a reducer. Which function raises, in which phase of the step,
   and why does it not happen when the same nodes run one after the other?
2. A node calls an LLM, then `interrupt()`, then another LLM. How many times does the first
   LLM call run across one pause and resume, and what would you change so it runs once?
   (Hint: what does the scratchpad store, and what does it not.)
3. In a superstep with three tasks, one raises `GraphInterrupt` after the other two
   finished. Trace what `PregelRunner.commit` and the next `PregelLoop.tick` do with the two
   finished tasks' writes.
4. With `durability="exit"`, what is lost if the process dies in step 4 of a 6-step run,
   compared with `"async"`? Which line in `stream()` makes `"sync"` different from
   `"async"`?
5. `recursion_limit=10` and a graph with a three-node cycle: how many times can the cycle
   run, and where in the source is the comparison made?
