# Lab 36: trajectory evals: score the path, not just the answer

## Goal

Score the sequence of tool calls and decisions a tool-calling engine made against an expected
trajectory, next to the answer scores the golden sets already give. Build a trajectory
evaluator for `lc-agent`, `pydantic-ai` and `adk` on the committed trajectory set, run the
same comparison through ADK's own `TrajectoryEvaluator`, and show where the two disagree and
why. Then use the trajectory scores to find a run that got the answer right by a bad path,
and one that took a good path to a wrong answer.

## Before you start

- [Judge statistics](../field-guide/judge-statistics.md): "Trajectories" in "The concept"
  and in "Where this repo uses it" (the dataset, the matcher and each engine's trail), "What
  labs 19, 22, 29, 30 and 36 add", "Trajectory matching strictness" in "Trade-offs and
  alternatives", and the entry "Exact query matching in trajectories" in "Common mistakes".
- [LLM evals](../field-guide/evals.md): "Evaluators" for how a score leaves an evaluator and
  lands on a row, and in "Common mistakes" the entry "Scoring retrieval on the merged list"
  (the same trap for tool calls: score each call, not the union).
- [Google ADK](../field-guide/google-adk.md): "The Agent: a search tool and three native
  callbacks" and "The Workflow: guard, retrieve, run the agent, validate, retry or finalize",
  for why the `adk` engine's first retrieval is not in its `tool_log`.
- [Framework comparison](../field-guide/framework-comparison.md): "Tool definition and
  validation" and "Eval support".
- The [lc-agent](../field-guide/walkthroughs/lc-agent.md), [pydantic-ai](../field-guide/walkthroughs/pydantic-ai.md)
  and [adk](../field-guide/walkthroughs/adk.md) walkthroughs: each one's tool calls are a
  real trajectory with the engine's own kind of trail.
- Reading guides: [Google ADK](../field-guide/reading-the-source/google-adk.md), item 9
  (how function calls become events, which is what an `Invocation` records), and
  [pydantic-evals](../field-guide/reading-the-source/pydantic-evals.md), item 8 (`SpanTree`,
  the library's own way to assert on a run's calls; question 4 is this lab's question).
- Failure mode [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called): the
  engines that answered without searching, and the fallback that hides it from the answer
  scores.
- [Exercise 08](../exercises/08-tool-schema.md): a tool schema no argument can satisfy,
  which a trajectory score catches on every case.
- [Design exercise 02](../exercises/design/02-evals-as-a-ci-gate.md): deterministic
  trajectory checks are the cheap half of a gate.
- Design rationale: [the shared Engine interface](../design-rationale.md#the-shared-engine-interface)
  (`tool_log` and `trace` as the fields every engine fills the same way) and
  [pydantic-evals with intervals and paired diffs](../design-rationale.md#pydantic-evals-with-intervals-and-paired-diffs).
- Related labs: [26](26-tool-calling-reliability.md) asks a narrower question about the
  same logs; [13](13-multi-agent-orchestration.md) and
  [15](15-human-in-the-loop-tool-approval.md) produce longer trajectories worth scoring.

## Background

Every `EngineResult` carries `tool_log`, the tool calls the model made in order (`ToolCall` in
`src/slop_academy/schemas.py`: `tool`, `args`, a `status` of `ok` or `rejected` with its `reason`,
`hits` for how many chunks came back, and `by`, which is `engine` for a search an engine ran on
the model's behalf), and `trace`, the
steps the engine took (`input_guard`, `agent_turn`, `fallback_search`, `structure_answer`,
`output_guard` and so on). Eval rows store both, so a finished run can be scored again
without re-running it. `run_tool_calls()` in `src/slop_academy/evals/trajectories.py` reads a
run's calls from a result or a stored row and drops the engine's own searches by default.

`evals/datasets/trajectories.yaml` is a 24-case golden set whose cases also carry a
`trajectory`: the expected `search_docs` calls (each matched by tool name and by at least one
term from `query_any` appearing in the query), a `match` mode, a `max_tool_calls` past which
calls are waste, and the expected `outcome` (answered, refused, or blocked before any tool
call). Its dataset card explains the five kinds of case. `load_dataset()` ignores the
trajectory, so `slop eval run -d trajectories` runs the file like any golden set;
`load_trajectories()` reads it back with the trajectories checked.

ADK has trajectory scoring built in. `TrajectoryEvaluator`
(`google.adk.evaluation.trajectory_evaluator`) compares the tool calls of each `Invocation`
(`google.adk.evaluation.eval_case`, calls under `intermediate_data.tool_uses` as
`google.genai.types.FunctionCall`) with the expected ones, scoring 1.0 on a match and 0.0
otherwise. `ToolTrajectoryCriterion` (`google.adk.evaluation.eval_metrics`) sets
`match_type` (`EXACT`, the default, `IN_ORDER` or `ANY_ORDER`) and `ignore_args`. The
criterion is documented on the evaluation criteria page of the ADK corpus (trajectory case
`ts-06` asks about it; golden case `adk-07` covers ADK evaluation in general), and `adk eval`
runs a whole evalset against an agent module. The [ADK field guide](../field-guide/google-adk.md) covers the
engine's Workflow.

The engines do not leave the same kind of trail. The `adk` engine's Workflow runs a
retrieval node with the question before the model gets a turn (`build_workflow` in
`src/slop_academy/engines/adk/agent.py`), so its `tool_log` holds only follow-up searches.
`lc-agent` searches on the model's behalf when the model never did (`fallback_search`,
`by: engine`). PydanticAI records rejected queries with status `rejected`; its own
fallback search, when the model never searched, leaves a `fallback_search` step in `trace` and
no `tool_log` entry. `chain` and
`langgraph` make no tool calls at all; `langgraph`'s decisions are its `trace` (grade,
rewrite, retrieve again).

## Where to work

- A new module next to `src/slop_academy/evals/trajectories.py` (a `trajectory_scoring.py`):
  a function that scores one run against one `ExpectedTrajectory` and returns the parts
  separately (the expected calls matched under the case's `match` mode, calls over
  `max_tool_calls`, rejected calls, the outcome), and one that scores a stored run directory.
- Either an evaluator in `src/slop_academy/evals/evaluators.py` that `run_eval` uses when the
  dataset has trajectories, or a `slop eval trajectory <run>` command in
  `src/slop_academy/cli.py` that scores a finished run. The second needs no new runs to
  iterate on the scorer.
- An adapter from a row's `tool_log` to ADK `Invocation` objects for the comparison with
  `TrajectoryEvaluator`.
- Tests with hand-built rows: one per match mode, a blocked case that called a tool anyway, a
  run over `max_tool_calls`, and an engine search that must not count.

## Hints

- Score the parts separately before combining them. "Called the right tool with a relevant
  query", "did not call more than needed", "ended the right way" and "never called a tool
  when it should have been blocked" fail for different reasons, and a single number hides
  which one moved.
- Run ADK's evaluator with the same expected calls and compare its verdict with yours case by
  case. Free-text queries never match exactly, so `ignore_args=False` fails nearly every case;
  with `ignore_args=True` it only checks tool names. Read what `IN_ORDER` and `ANY_ORDER` do
  with an empty expected list, and decide what that means for the blocked cases.
- Decide what the `adk` engine's retrieval node is. Counting it as an implicit first search
  with the question as its query makes the engines comparable; scoring only the model's own
  calls measures something else. Either is defensible; say which one your table uses.
- The expected trajectories were written by hand, not recorded from runs. Before trusting a
  low score, read a few failing rows: some will be a bad run and some a bad expectation (a
  `query_any` list that misses a reasonable phrasing). Fix expectations in a new file, not in
  the committed one, so earlier scores stay comparable.
- Pair the trajectory score with the answer scores per case. The interesting cells are the
  off-diagonal ones: right answer by a wasteful or lucky path, and right path to a wrong
  answer. Lab 26 (tool-calling reliability) asks a narrower question about the same logs.
- Trajectories are deterministic to score, so they make good regression checks. A change to
  a system prompt that leaves `coverage` flat but doubles the searches per question shows up
  here first.

## Eval command

```sh
slop eval run -e lc-agent -d trajectories -x lab36-lc
slop eval run -e pydantic-ai -d trajectories -x lab36-pai
slop eval run -e adk -d trajectories -x lab36-adk
slop eval trajectory <lab36-lc run>
slop eval trajectory <lab36-lc run> --adk --match in_order
slop eval history -p lab36-
```

(`slop eval trajectory` and its options are what you add, or the equivalent evaluator inside
the eval run.) Success is a table per engine with the share of cases whose expected calls
matched, the mean calls over `max_tool_calls`, the outcome accuracy, and the blocked cases
that reached a tool (which should be zero), each with an interval over cases; the case-by-case
comparison with ADK's `TrajectoryEvaluator` and a sentence on every disagreement; and the
two off-diagonal examples with their rows.

## Stretch goal

Add multi-turn trajectories: a short conversation per case (a question, then a follow-up
that depends on the first answer) scored per turn, which is what ADK's `Invocation` list
models. Then try an LLM-judged trajectory check (ADK's `rubric_based_tool_use_quality_v1`
describes the idea) against your deterministic one on the same runs, and measure how often
the judge agrees.

## Checkpoint questions

1. Which engine's first search never appears in `tool_log`, which engine's searches can carry
   `by: engine`, and what does each choice about them do to a cross-engine comparison?
2. With `ignore_args=True`, what does ADK's `IN_ORDER` match actually check for a `tc-` case,
   and why does your scorer need `query_any` to say more?
3. Give one way a run scores high on the answer and low on the trajectory, and one the other
   way round. Which of the two would you block in CI, and why?

---

Solution notes: [solutions/36-trajectory-evals.md](solutions/36-trajectory-evals.md). Open them only after attempting the lab.
