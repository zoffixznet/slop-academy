# Lab 36: trajectory evals: score the path, not just the answer

## Goal

Score the sequence of tool calls and decisions a tool-calling engine made against an expected
trajectory, next to the answer scores the golden sets already give. Build a trajectory
evaluator for `lc-agent`, `pydantic-ai` and `adk` on the committed trajectory set, run the
same comparison through ADK's own `TrajectoryEvaluator`, and show where the two disagree and
why. Then use the trajectory scores to find a run that got the answer right by a bad path,
and one that took a good path to a wrong answer.

[Part 2](#part-2-repeated-trial-reliability-passk-per-case-flake-rate-and-gating-on-repeats),
after the checkpoint questions, runs every case five times and asks the question a single run
cannot answer: how often does each engine do the right thing twice in a row?

## Time and requirements

- About 5 hours hands-on: 3 for part 1 (the scorer, the ADK adapter, the case-by-case
  comparison and the two off-diagonal examples) and 2 for part 2 (pass^k, the flake rate, the
  variance split, the re-decided comparison and the gate).
- GPU: the budgeted chat model, which is also the judge, one call at a time, plus the
  embedding model for retrieval; nothing else loads. Part 1 is three runs of the 24-case set,
  each a few minutes with the judge. Part 2 repeats the set five times per engine, about 45
  minutes unattended for the three engines with the judge, plus a short control run at
  temperature 0 without it. The scoring itself reads stored rows and needs no GPU.
- Dependencies: nothing new. ADK's evaluation modules come with the `google-adk` dependency.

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
- For part 2: [Judge statistics](../field-guide/judge-statistics.md), "Repeated trials:
  pass@k, pass^k and flaky cases" (the estimators, the flake rate, the variance split and why
  the bootstrap still resamples cases), and in [the CLI reference](../cli.md#slop-eval-run)
  the paragraph on `--repeat`. [Lab 19](19-judge-statistics.md)'s same-config reruns and
  [lab 62](62-tool-calling-benchmark.md)'s repeats at temperature 0 are the two earlier
  looks at run-to-run noise.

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
trajectory, so `./slop eval run -d trajectories` runs the file like any golden set;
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
  dataset has trajectories, or a `./slop eval trajectory <run>` command in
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
./slop eval run -e lc-agent -d trajectories -x lab36-lc
./slop eval run -e pydantic-ai -d trajectories -x lab36-pai
./slop eval run -e adk -d trajectories -x lab36-adk
./slop eval trajectory <lab36-lc run>
./slop eval trajectory <lab36-lc run> --adk --match in_order
./slop eval history -p lab36-
```

(`./slop eval trajectory` and its options are what you add, or the equivalent evaluator inside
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

## Part 2: repeated-trial reliability: pass^k, per-case flake rate, and gating on repeats

### Goal

Part 1 scored each case once. The engines sample, so the same case can take another path on
the next run, and a user who asks twice meets both. Run the trajectory set five times per
tool-calling engine at the default temperature with no fixed seed, and report per engine:

- pass@1 and pass^k for k = 1 to 5, each with an interval over cases, for three definitions
  of a passing trial (below);
- the per-case flake rate, and the share of cases whose trials disagreed;
- the variance of a trial's outcome split into within-case (the same case, different tries)
  and between-case (some cases are harder than others);
- one paired difference you reported from single runs, decided again with the repeats;
- what one extra repeat costs in GPU minutes, and a gate that runs each case k times and says
  what it fails on.

### Background

pass@k is the chance that at least one of k independent tries passes, the number for picking
the best of k. pass^k, from the τ-bench paper, is the chance that all k pass, the number for
an agent a user runs once per request and expects to work every time. Both are per case,
averaged over cases. At p = 0.75 on every case, pass^10 is about 0.056; a set where three
cases in four always pass and the rest never do has the same pass@1 and a pass^10 of 0.75.
The field-guide section in "Before you start" has the estimators, the flake rate and the
variance split.

`./slop eval run --repeat N` (`run_eval(repeats=N)` in `src/slop_academy/evals/runner.py`) runs
every selected case N times and keeps one row per trial, with `repeat` from 1 to N and
`repeats` on the run. The trials go pass by pass: every case once, then every case again. The
summary averages each case's trials before it averages over cases (`aggregate()`), so its
intervals are still over the 24 cases, and `trials_by_case()` in
`src/slop_academy/evals/report.py` groups a run's rows by case. `./slop eval diff` pairs two
repeated runs by each case's mean over its trials and lists flips for first trials only. A
repeated run gets its own baseline entry (`/r5` at the end of the key). Nothing in the
repository computes pass^k, a flake rate, the variance split or a gate on repeats: those are
this part.

Know which source of variation you are measuring. Every engine sends `SLOP_TEMPERATURE` (0.1
by default) and no seed, and Ollama picks a fresh random seed for a request that sends none,
so two trials can differ. At temperature 0 decoding is greedy and trials differ far less;
[lab 62](62-tool-calling-benchmark.md)'s single calls were byte-identical at temperature 0
with a fixed seed. `SLOP_TEMPERATURE` also sets the judge's temperature, so a pass that depends on
`coverage` mixes the engine's noise with the judge's. `path_ok` from part 1 and
`refusal_correct` are mechanical: their variation is the engine's alone. An answer cache, if
you installed one in an earlier lab, turns every trial after the first into a hit; check that
`cache_hit` is false on every row.

### Where to work

- Your scorer from part 1 (`trajectory_scoring.py`): score every trial row, then group the
  scores by case with `trials_by_case()`. A function that takes each case's passes c out of
  n trials and returns pass^k and pass@k for k = 1 to n, with a bootstrap interval over cases
  (`bootstrap_mean()` over the per-case estimates, never over trials).
- The flake rate per case, the share of flaky cases with its n, and the variance split, in
  the same module.
- An option on your `./slop eval trajectory` command (`--passk`) that prints the table for a
  repeated run, and a gate option that exits 7 like `./slop eval run --check` when the rule you
  choose fails.
- Tests with hand-built trial rows: a case that always passes, one that never does, one that
  passes 3 of 5 (work its pass^2 and pass^5 out by hand first), a crashed trial, and a
  single-run report, which is a repeated run with n = 1.

### Hints

- Decide what a passing trial is before you look at a number, and keep three: `path_ok`
  (judge-free), `refusal_correct` (mechanical), and path plus answer (`path_ok` and part 1's
  answer verdict). The first two vary only with the engine; the third with the judge too.
- Estimate pass^k per case from the pass counts and average over cases. The pooled pass rate
  raised to the k-th power assumes every case is equally flaky and understates pass^k when
  the failures sit on a few cases. Plot both curves: the gap between them is the between-case
  variance showing.
- Interval over cases, always: bootstrap the per-case estimates, never the trials. 24 cases
  times 5 trials is still 24 pieces of evidence about which cases are hard.
- The share of cases that flipped at least once grows with the number of trials, so never
  report it without n; the mean flake rate does not grow with n.
- Read the variance split as a decision. Within dominating says the engine is unreliable on
  cases it can do, and more trials per case is the measurement. Between dominating says it is
  reliable about what it can and cannot do, and more cases (or a better engine) is.
- Part 1's choice about the `adk` engine's retrieval node matters more here. Counted as a
  first search, the Workflow decides most of the path and the engine looks stable; scored on
  model calls only, you measure the model. Report pass^k under both, as part 1's table did.
- Run a control before you trust a flake rate: one engine at `SLOP_TEMPERATURE=0` with
  `--repeat 3` and no judge. Its flake rate is the floor that sampling does not explain (a
  timeout, a crashed trial, numerical differences on the GPU). Then, if you have the time,
  one engine at a higher temperature such as 0.7, also without the judge since the setting
  moves the judge too, to see how fast pass^k falls when the model samples more.
- A single repeated run gives you an A/A comparison for free: pair trial 1 against trial 2 of
  the same run. Its paired interval is the noise floor every single-run "better" was read
  against.
- To re-decide a difference, take one you reported from single runs (part 1's pydantic-ai
  against lc-agent on `path_ok`, or a "better" from an earlier lab you can rerun on this
  set) and pair the per-case pass rates of the two repeated runs, then their per-case pass^5.
  A difference survives when its interval still excludes zero. Say which reading changed and
  why.
- The cost of the gate is the cost of the set times k. `duration_s` divided by `repeats`, or
  the sum of `latency_s` over the rows of one `repeat`, is the GPU time of one more trial per
  case. With `--no-judge` the trajectory criteria cost less, and only the third needs a judge.
- A gate on repeats has two jobs: fail on a drop in the per-case pass rates whose paired
  interval excludes zero (what `--check` does for single runs), and catch new flakiness that
  leaves the mean where it was, which pass^k at k = 3 does and pass@1 does not. Decide what
  happens to a case already known to be flaky (a quarantine list with an owner, not a silent
  skip), and never re-run only the failures until they pass: that turns pass^k into pass@k.

### Measurement

```sh
./slop eval run -e lc-agent -d trajectories --repeat 5 -x lab36-rep-lc
./slop eval run -e pydantic-ai -d trajectories --repeat 5 -x lab36-rep-pai
./slop eval run -e adk -d trajectories --repeat 5 -x lab36-rep-adk
SLOP_TEMPERATURE=0 ./slop eval run -e lc-agent -d trajectories --repeat 3 --no-judge -x lab36-rep-lc-t0
./slop eval trajectory <lab36-rep-lc run> --passk
./slop eval trajectory <lab36-rep-pai run> --passk --against <lab36-rep-lc run>
./slop eval diff <lab36-rep-lc run> <lab36-rep-pai run>
./slop eval history -p lab36-rep-
```

(`--passk`, the gate and repeated runs in `--against` are what you add.) Success is, per
engine and per pass definition, pass@1 and pass^2 to pass^5 with intervals over cases next to
(pass@1)^k; the mean flake rate and the flaky share with n; the within and between parts of
the variance; the temperature-0 control's flake rate; the re-decided difference with its
single-run and repeated intervals and a sentence on whether it survived; the GPU minutes per
extra repeat; and the gate's rule with one run it passes and one it fails.

### Stretch goal

Separate the judge's share. For the path-plus-answer definition, re-judge every stored trial
row once more with nothing changed (the re-judging approach from labs 19 and 22) and subtract
the judge's test-retest disagreement from the within-case variance: what is left is the
engine's. Then take the simulator from [lab 37](37-simulated-users.md), pin the simulated
user's model calls (temperature 0 and a fixed seed on the simulator only), and repeat a
handful of simulated screener sessions five times, so the only sampling left is the
screener's. Report pass^k for "the session's mean grade lands in the persona's score band"
and compare its within-case share with the trajectory set's.

### Checkpoint questions

1. A case passes 3 of 5 trials. What are its pass@1, pass^2 and pass^5 estimates, and why is
   pass^5 zero rather than 0.6^5?
2. Which source of variation does each of your three pass definitions measure, and what does
   the temperature-0 control tell you about each?
3. Did the single-run difference you re-decided survive five trials per case? Which part of
   the variance decided it, and what would you gate on in CI?

---

Solution notes: [solutions/36-trajectory-evals.md](solutions/36-trajectory-evals.md). Open them only after attempting the lab.
