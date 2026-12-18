# Multi-agent orchestration

## The concept

A multi-agent system is several model calls with explicit control flow between them, where
each call has its own prompt, tools and job. The patterns are few. A **supervisor** (also
called a planner or router) decides what to do with a request: split it into sub-tasks, pick
a specialist, or answer itself. **Fan-out** runs several workers on the sub-tasks, in parallel
or in sequence, and **fan-in** (a join, a reducer, a synthesis step) merges what they produced
into one answer. A **hand-off** transfers the whole conversation from one agent to another
and keeps it there, so control follows the user instead of returning to a planner. An
**agent-as-tool** nests one agent inside another's tool list, so the outer model decides when
to call it and sees only its final text.

Three things decide whether any of this works. **Shared state**: what the workers can read
and write, and how concurrent writes merge (LangGraph gives a state key a reducer; an ADK
`Workflow` passes each node's output along its edges and joins them; PydanticAI passes a
dependencies object and the message history). **Cost**: every agent is at least one more
model call, and a synthesis step sees a prompt several times larger than one retrieval,
re-sent on every validation retry. **Measurement**: a second search can raise coverage on
its own, so the experiment has to separate "more retrieval" from "better decomposition".

## Where this repo uses it

No shipped engine is multi-agent. What ships are single-agent orchestrations that the
multi-agent labs extend, and the plumbing every orchestration has to end in.

**The graphs to extend.** `src/slop_academy/engines/langgraph_rag.py:LangGraphEngine` is a
`StateGraph` with conditional edges (grade, rewrite, generate, validate); its
`src/slop_academy/engines/langgraph_rag.py:_build_graph` helper, `_validate_node`,
`_output_guard_node` and `_route_validate` are reused as the tail of any new graph, and
`src/slop_academy/engines/langgraph_rag.py:RunContext` is how per-run state reaches nodes
without being serialised. `src/slop_academy/engines/adk/agent.py:build_workflow` is the ADK
2.x equivalent: function nodes, `Event(route=...)` branches, and a `validate` node that routes
back into the agent. The screener graph (`src/slop_academy/screener/graph.py:_build_graph_def`)
shows the same primitives with a checkpointer and an interrupt.

**The contract every orchestration ends in.** `src/slop_academy/engines/common.py:RunState`
carries the guard decisions, the usage counters and the step trace: `guard_input()`,
`set_retrieved()` (the context guard; its first call also fixes `first_retrieval`, the list
the retrieval metrics score), `step()` (the names that become the row's `trace`), and
`finish()`, `blocked()` or `schema_failure()`. `src/slop_academy/engines/base.py:REGISTRY`
maps an engine name to `module:Class`; one entry makes a new engine a choice for `./slop ask`,
`./slop eval run` and `./slop compare`, and `ENGINE_NOTES` in `src/slop_academy/web/app.py` wants
a line per engine for the web chips.

**The dataset that measures it.** `evals/datasets/coverage.yaml` holds six broad questions
whose key points sit on three or more pages, so one top-k search rarely sees them all;
`coverage` (the judge's fraction of key points found) is the metric, `recall@5` the retrieval
side of the same story, and `mean_llm_calls` and `mean_latency_s` the price. Failure mode 11
([retrieval misses on multi-hop questions](failure-modes.md#11-retrieval-misses-on-multi-hop-questions))
is the problem the fan-out addresses: on `golden-hard`'s 15 multi-hop cases the top 5 held
both sources for 3, one for 8, none for 4, and the `langgraph` rewrite loop did not recover
them.

**What lab 13 builds.** [Lab 13](../labs/13-multi-agent-orchestration.md) adds the same
orchestration twice: a supervisor that decomposes the question into at most three
sub-questions with one structured call, one model-free worker per sub-question (a search plus
the context guard), a fan-in that interleaves the searches by rank, dedupes by chunk id and
caps the pool, and the ordinary answer prompt over the pool followed by the existing validate,
retry and output-guard tail. In LangGraph the conditional edge after the planner returns
`Send` objects (`langgraph/types.py:Send`), one per worker with the worker's own small state,
and the workers write into a key declared with a reducer (`Annotated[list, operator.add]`).
In ADK the fan-out width is fixed by the edge list (a tuple of targets fans out), each worker
feeds a `JoinNode` (`google/adk/workflow/_join_node.py:JoinNode`), and a worker with no
sub-question returns an empty finding so the join always has every predecessor's output. The
solution notes report, on the coverage set, coverage 0.41 to 0.79 for the LangGraph version
against `chain` and 0.45 to 0.67 for the ADK version, faithfulness up with it, `recall@5`
identical by design (the first search is the original question), `mean_llm_calls` from 1.75 to
about 3.3, input tokens per case from 3.1k to 8.3k, and `citations ok` down because a small
model paraphrases more with twelve chunks to quote from.

**What lab 31 builds.** [Lab 31](../labs/31-framework-migration.md) is orchestration in the
other direction: the same corrective-RAG graph ported to an ADK `Workflow` or a
`pydantic_graph` graph, with a paired diff proving it is a migration and not a rewrite. The
"Path changes" table of `./slop eval diff` (`src/slop_academy/evals/report.py:diff_results`)
lists every case whose step path differs, which is a behavioural diff of the two graphs when
the port names its steps the way the original names its nodes.

**The frameworks' own primitives, as installed.** LangGraph: `Send` for map-reduce fan-out,
`Command(goto=...)` (`langgraph/types.py:Command`) for a hand-off from inside a node, the
`max_concurrency` entry of the run config (read in `langgraph/pregel/_executor.py`) for how
many `Send` tasks of one super-step run at once. ADK 2.x: `Workflow`
(`google/adk/workflow/_workflow.py:Workflow`) with tuple fan-out and `JoinNode`, a variable
number of workers through `Context.run_node` (`google/adk/agents/context.py:Context.run_node`,
the `dynamic.md` page of the ADK corpus), and from 1.x the `SequentialAgent`, `ParallelAgent`
and `LoopAgent` (`google/adk/agents/parallel_agent.py:ParallelAgent`), `AgentTool`
(`google/adk/tools/agent_tool.py:AgentTool`) for agent-as-tool, `transfer_to_agent`
(`google/adk/tools/transfer_to_agent_tool.py:transfer_to_agent`) for LLM-driven hand-offs and
`RemoteA2aAgent` (`google/adk/a2a/agent/_remote_a2a_agent.py:RemoteA2aAgent`) for a worker that
lives in another process or organisation. PydanticAI: delegation is a tool that calls another
agent's `run` with `ctx.usage` so the calls are counted once, programmatic hand-off is plain
code between runs, and `pydantic_graph` is the explicit state machine. LangChain's
`multi-agent` pages in the corpus (`data/corpus/langchain/src/oss/langchain/multi-agent/`)
describe subagents, routers and hand-offs over `create_agent`.

## Design trade-offs and alternatives

**Decomposition vs. more queries.** A supervisor that writes sub-questions is lab 23's
multi-query retrieval with a planner in front. The lab 13 measurement found that golden
questions the planner left whole (one sub-question) still gained coverage: the second search
of a reworded question adds chunks the first missed. Before paying for a planner call, run the
cheaper control (search a paraphrase, fuse, answer) and see how much of the gain it keeps.

**Model-free workers vs. grading workers.** A worker that only searches costs no model call;
grading each worker's hits with one `DocGrade` call (the `langgraph` grader) buys precision at
up to one call per worker. `mean_llm_calls` prices it: two calls for plan and synthesis
against up to five.

**Parallel in the graph vs. parallel on the server.** `Send` tasks and ADK fan-outs are real
parallelism in the graph, but on a single local model server the requests queue, and
`RunState` is not built for concurrent writers. `max_concurrency: 1` keeps the fan-out honest
(one task per worker, visible as `worker` steps) while the workers run one at a time; the gain
from removing it belongs to a server that batches requests.

**Fixed-width vs. dynamic fan-out.** Three ADK worker nodes routed every time make the join's
predecessor set static and the graph easy to draw; the price is idle node activations on
one-part questions. The dynamic form (`@node` and `ctx.run_node`) runs exactly as many
workers as there are sub-questions at the cost of a graph that cannot be drawn in advance.

**Supervisor vs. hand-off.** A supervisor keeps control and sees every worker's output; a
hand-off (`Command(goto=...)`, `transfer_to_agent`) moves the conversation to a specialist and
leaves it there, which suits a support flow with distinct phases and suits a retrieval
question badly, where the parts have to be merged.

**Pool size vs. the context window.** Four searches at `top_k` 5 are twenty chunks of up to
`chunk_size` characters, about 6k tokens before the system prompt, against a default
`num_ctx` of 8192. Capping the pool (twelve in the solution) is a context-engineering decision
([lab 35](../labs/35-context-engineering.md)), and `peak_input_tokens` on every eval row is
the number to watch.

**Orchestration vs. a better single retrieval.** A larger `top_k`, metadata routing
([lab 24](../labs/24-metadata-filters-and-source-routing.md)) or graph-neighbourhood
expansion ([lab 28](../labs/28-graphrag-lite.md)) attack the same multi-hop miss without a
second model call. The coverage diff against `chain` is the same experiment for all of them.

## Common mistakes

Each of these was made in the lab solutions or shows up in the recorded runs; the pointers
show where to look.

- **Typing a worker on the graph state.** A `Send` payload is the worker's whole state: a
  worker declared on the graph's `TypedDict` sees only `{"index", "sub_question"}` at run
  time. Give the worker its own `WorkerState`; its return value still merges into the graph
  state through the reducer, which is the point of the pattern
  (`docs/labs/solutions/13-multi-agent-orchestration.md`).
- **Returning a key the state schema does not declare.** A reused node (the input guard
  returns `query`) fails inside a new graph unless the new state declares every key any node
  returns, even keys only one node reads.
- **Three closures with one name.** ADK `FunctionNode` names default to the function's
  `__name__`, so three worker closures all called `worker` are three nodes with one name.
  Pass `name="worker_1"` and so on (`google/adk/workflow/_function_node.py:FunctionNode`).
- **A join predecessor that returns nothing.** Every predecessor of a `JoinNode` must finish
  with an output, and the predecessor set is static. A worker that returns `None` for a
  missing sub-question leaves the join waiting forever; return an empty dict instead. The ADK
  docs warn about the first half of this.
- **Reading the orchestration's gain off the wrong retrieval.** `hit@5`, `recall@5` and `MRR`
  score `first_retrieval`, the first `set_retrieved()` call
  (`src/slop_academy/evals/evaluators.py:ranked_sources`). Keep the original question as the
  first search and the retrieval rows become a control (identical on both sides, so the
  coverage gain came from the fan-out); set `run.first_retrieval` to the pooled context and
  they measure what synthesis saw instead. Either is defensible; mixing them in one diff is
  not.
- **A pool bigger than the model's discipline.** With twelve chunks in the prompt the 4B model
  cited `bb3e9f4` for a twelve-character chunk id and paraphrased quotes it presented as
  verbatim ([failure mode 1](failure-modes.md#1-unfounded-citations),
  [failure mode 2](failure-modes.md#2-paraphrased-quotes)). Retries went from 9 to 15 and 17
  over twelve cases, each one a full synthesis call over the pool, which is where the extra
  input tokens and latency went.
- **Comparing two planners as if they split alike.** The same planner prompt, constrained to
  a JSON schema in LangGraph and parsed from free text in ADK, split 20 of 40 golden questions
  on one side and 31 on the other. More searches, more coverage. Count the `worker` steps per
  case before attributing a quality difference to the framework.
- **A synthesizer with no schema enforcement.** The ADK synthesizer is prompted for JSON and
  validated by hand (the `adk` engine's choice), and a long three-part answer is where its
  JSON breaks: one coverage case and one golden case ended as errors after the retries
  ([failure mode 6](failure-modes.md#6-malformed-structured-output-after-retries)).
- **Six cases.** The shipped coverage set is six questions; the solution added six more before
  trusting a verdict, because six cannot separate anything but a huge effect. Both runs of a
  diff must use the same dataset version or the diff pairs only shared ids.
- **A unit test whose sub-question proves nothing.** On the fixture corpus the sub-question's
  hit must be a chunk the base search does not return, or the test passes without the
  fan-out doing anything. Assert the premise in the test.
- **Removing `max_concurrency` and reading the latency.** On one local model the request queue,
  not the graph, decides; parallel workers then measure the queue.

## How to debug it

- **The step path.** `./slop ask -e <engine> --json "<question>" | jq '.trace'` lists the nodes
  in order: for the LangGraph version `input_guard`, `plan`, one `worker` per sub-question,
  `synthesize`, `generate`, `validate`, then `output_guard` or a `generate_retry` round. The
  number of `worker` steps per case is the first thing to compare between two engines.
- **The pool the model saw.** `retrieved` on the result (and `retrieved_ids` on an eval row)
  is the pooled context after the guard; `first_retrieval` is the first search. A chunk that
  is in `retrieved` but not cited is a synthesis problem; a key point whose chunk is in neither
  is a planning or retrieval problem.
- **The spans.** Under `SLOP_TRACING=phoenix` the LangChain instrumentor records each `Send`
  task as its own node run under the `LangGraph` span, and the ADK instrumentor records
  `agent_run [planner]` and `agent_run [synthesizer]` with a `call_llm` child each; the app's
  `retrieval` and `guard.context` spans appear once per worker. [tracing.md](tracing.md)
  explains how to read the tree and where the time went.
- **The eval columns.** `coverage` is the target, `recall@5` the control, `mean_llm_calls`
  and `mean_latency_s` the price, `input_tokens` and `peak_input_tokens` per row the pool's
  size, and the `citations` verdict reasons per case ("removed N quote(s) not found verbatim")
  the discipline cost. `.cases[] | select(.trace | index("worker")) | .id` finds the cases
  that fanned out; `.cases[] | select(.status=="error") | .error` the JSON failures.
- **The paired diff.** `./slop eval diff <chain run> <orchestrated run>` on the coverage set
  should read "B better by ..." on `coverage` with both ends of the bracket above zero and
  "B worse by ..." on the cost rows; a diff that shows only the cost side means the pool
  never reached the synthesis prompt. The "Path changes" table lists every case whose step
  path differs.
- **The diagram.** `graph.get_graph().draw_mermaid()` on the compiled LangGraph (the `mermaid()`
  pattern in `src/slop_academy/engines/langgraph_rag.py:mermaid`) shows the fan-out edge as a
  dotted branch to the worker and the join as the worker's edge into synthesis; `make adk-web`
  shows an ADK workflow's node activations per turn.
- **Tests with fakes.** Script the model as the `langgraph` and `adk` tests do
  (`tests/fakes.py:FakeStructuredChat`, `tests/test_engine_adk.py:ScriptedAdkModel`): a plan
  reply then an answer reply, then assert two model calls, the trace, that a chunk the base
  search misses is in the pool and cited, and that idle workers still let the join fire.

## In production

- **Real parallelism needs a server that batches.** Against Ollama the workers queue; against
  a server that batches requests (or a cloud provider) the fan-out's latency drops to the
  slowest worker. Raise `max_concurrency` only then, and make per-run state safe for
  concurrent writers first (`RunState` is not).
- **Budget tokens, not just calls.** The pool is re-sent on every validation retry, so the
  synthesis step's input tokens multiply by the retries. [Lab 32](../labs/32-cost-model.md)'s
  cost model prices a run; a per-run token budget belongs next to the call caps
  (`recursion_limit()` in the `langgraph` engine, `RunConfig(max_llm_calls=...)` in ADK).
- **Partial failure.** A worker that times out or errors must not hang the join: ADK's
  `RetryConfig` on a `FunctionNode` (`google/adk/workflow/_retry_config.py:RetryConfig`) and
  LangGraph's `RetryPolicy` (`langgraph/types.py:RetryPolicy`) retry a node; a worker that
  still fails should return an empty finding so synthesis runs on what the others found.
- **Durability.** With a checkpointer, LangGraph persists state after each super-step, so a
  crash between fan-out and fan-in resumes at the join instead of re-planning; the ADK session
  service keeps every node's events. Lab 13's engines compile without one, like the engine
  they extend, because a single question does not need to survive a restart.
- **Workers across a boundary.** A worker that belongs to another team or runs on other
  hardware is a remote agent: ADK's `RemoteA2aAgent` consumes one through its agent card, and
  the ADK corpus's A2A introduction lists when a local sub-agent is the better choice (same
  process, same trust boundary, no need for discovery). [tool-protocols.md](tool-protocols.md)
  covers the protocols.
- **Guardrails per worker.** The context guard runs inside each worker's `set_retrieved()`,
  so an injected chunk in one worker's hits is dropped before the pool is formed and its
  verdict lands on the run. A remote worker's output is untrusted input and needs the same
  check (`src/slop_academy/guardrails/policy.py:Guardrails.check_context`).
- **Observability.** One `engine.answer` span with one child per worker, and `trace_id` on
  every eval row, is enough to see which worker was slow or empty; the fan-out's cost is
  invisible in the summary table and obvious in one trace.
- **Evaluate the path.** The trajectory dataset (`evals/datasets/trajectories.yaml`,
  [lab 36](../labs/36-trajectory-evals.md)) scores the searches a run made against the ones
  a sensible run would make; for an orchestrator the `worker` steps and their queries are
  the trajectory.

## Questions you should be able to answer

- **What is the difference between a supervisor, a hand-off and an agent-as-tool?** A
  supervisor decides and keeps control, seeing every worker's output and merging it; a
  hand-off transfers the conversation to another agent and leaves it there; an agent-as-tool
  nests an agent in another's tool list, so the outer model decides when to call it and sees
  only its final text.
- **How does fan-out work in LangGraph, and how do the workers' results get merged?** A
  conditional edge returns a list of `Send(node, state)` objects, one task per worker, each
  with its own small state; every worker writes into a state key declared with a reducer
  (`Annotated[list, operator.add]`), and the node after the workers runs once, after all
  tasks of the super-step, over the merged list.
- **How does fan-out work in an ADK 2.x Workflow?** An edge whose target is a tuple of nodes
  fans out to all of them; each worker's edge into a `JoinNode` makes the join wait for every
  predecessor's output and pass them on as one dict keyed by node name. The width is fixed by
  the edge list; `ctx.run_node` is the dynamic alternative.
- **Why does the first search stay the original question in the lab solution?** So that
  `hit@5`, `recall@5` and `MRR`, which score the first `set_retrieved()` call, are identical
  on both sides of the diff. The retrieval rows become a control: when they read "no
  detectable difference" and `coverage` reads "B better", the fan-out caused the gain.
- **What did the orchestration cost on the coverage set, and where did the cost go?** Model
  calls went from 1.75 to about 3.3 per case and input tokens from 3.1k to 8.3k; the pool of
  up to twelve chunks is re-sent on every validation retry, and retries rose because a small
  model paraphrases more with more chunks to quote from, so `citations ok` fell.
- **Why run the workers one at a time?** On a single local model server the requests queue
  anyway, and `RunState` is not safe for concurrent writers; `max_concurrency: 1` keeps the
  fan-out real in the trace while the latency measures the graph rather than the queue.
- **What breaks if a `JoinNode` predecessor returns `None`?** The join waits for an output
  from every predecessor and never fires, so the run hangs. A worker with no sub-question
  returns an empty finding instead, which also keeps the join's predecessor set static.
- **How would you tell "the decomposition helped" from "a second search helped"?** Run the
  control: replace the planner with a paraphrase of the question, fuse the two searches and
  answer. If most of the coverage gain survives, the second search did the work, and lab 23's
  multi-query retrieval is the cheaper design.
- **Why did the two framework versions split questions differently with the same prompt?**
  The LangGraph planner was constrained to a JSON schema through `with_structured_output` and
  the ADK planner wrote free text parsed by hand; the same 4B model produced one sub-question
  for half the golden questions under the schema and two or three for three quarters of them
  in free text.
- **Where does the context guard run in a fan-out, and why does that matter?** Inside every
  worker's `set_retrieved()`, before the pool is formed, so an injected chunk in one worker's
  hits is dropped and its verdict recorded; a remote worker's output needs the same treatment
  because it is untrusted input to the synthesis prompt.
- **How do you prove a port of the graph behaves the same?** A paired `./slop eval diff` on
  `golden-hard` and `golden` whose quality rows and `mean_llm_calls` read "no detectable
  difference", whose "Path changes" table is no longer than the original-versus-rerun noise
  floor, and the original's unit tests rewritten against the port's fake with the same
  assertions.
- **What would you change to run the fan-out behind a web tier?** Keep the engine single-shot
  (no checkpointer) and let the job queue serialise runs against one model server; add a
  checkpointer only if a run must survive a restart between fan-out and fan-in, and move
  per-run state out of the engine object if workers ever run concurrently.
