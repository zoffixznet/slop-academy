# Judge statistics: sample sizes, intervals, pairwise versus absolute scoring, judge bias and robustness, trajectory evals

## The concept

An eval number is an estimate from a sample, scored partly by a model that has its own
opinions. Treating `coverage = 0.74` as a fact invites two errors: believing a difference
that is noise, and believing a score that is biased. Statistics handles the first; judging
the judge handles the second.

**Sampling noise.** A mean over n cases has an interval around it. For a 0/1 metric at about
0.8, the 95% half-width is roughly 1.96 times the square root of 0.8 times 0.2 over n: about
0.25 at 10 cases, 0.14 at 30, 0.12 at 40, 0.065 at 150, 0.05 at 258. It shrinks with the
square root of n, so quartering the width needs sixteen times the cases. Two runs compared by
their separate intervals waste most of that resolution: case difficulty is shared, so the
right comparison is paired, over the per-case differences, where a hard case is hard in both
runs and cancels. If eight of thirty cases improve on a 0/1 metric and none worsen, the two
separate brackets overlap widely while the paired interval on the +0.27 sits well above
zero. "No detectable difference" is a statement about the sample size, not a finding of
equality: to exclude zero when the true effect is d with a per-case difference spread of s
needs about (2s/d)² cases, and about twice that to do it reliably.

**Absolute and pairwise scoring.** An absolute judge scores one answer against a rubric: a
scale that belongs to that judge and that rubric, good for tracking one system over time and
for a regression gate, and incomparable across judges. A pairwise judge says which of two
answers is better: more sensitive to small quality differences, free of the scale problem,
and exposed to position bias (which answer came first), so every pair has to be judged in
both orders and disagreements counted as ties; with more than two systems the pairwise
verdicts become a ranking (Bradley-Terry or Elo). Both need the same number of cases to
narrow their intervals.

**Agreement.** A judge is checked against hand labels and against itself. Percent agreement
misleads when the base rate is lopsided (if most key points are covered, a judge that always
says "covered" agrees most of the time); Cohen's kappa corrects for chance for two raters,
Krippendorff's alpha for more or for missing labels. Test-retest, the judge against its own
re-run, is the noise floor: an effect smaller than the judge's disagreement with itself is
not measurable with that judge.

**Bias and robustness.** Judges prefer longer answers (verbosity), the first of two
(position), and answers in their own style (self-preference, worst when the judge is the
model under test). They are also talked into scores by text addressed to them: flattery,
fake citations, the rubric's own words stuffed in, instructions to the grader. Each is
measured the same way: a controlled change that should not move the score, reported as a
paired difference with an interval.

**Trajectories.** For an agent, the answer is not the only thing to score. The tool calls it
made, in what order, how many, and whether it answered, refused or was blocked, are a second
set of 0/1 metrics with the same statistics, and they separate a right answer by a bad path
from a good path to a wrong answer.

## Where this repo uses it

**Intervals.** `src/slop_academy/evals/runner.py:aggregate` computes a 95% percentile
bootstrap interval for every score, every assertion (as a pass rate) and the cost figures
with `src/slop_academy/evals/stats.py:bootstrap_mean`: resample the per-case values with
replacement `SLOP_BOOTSTRAP_RESAMPLES` times (2000, `src/slop_academy/evals/stats.py:DEFAULT_RESAMPLES`),
seeded by `SLOP_BOOTSTRAP_SEED` (0) so a report always prints the same brackets, and take the
2.5th and 97.5th percentiles of the resampled means. No distributional assumption, which
suits 0/1 checks and 0-1 judge scores alike. The summary stores the bounds under
`intervals[metric]` and the count under `n[metric]`;
`src/slop_academy/evals/stats.py:fmt_interval` renders `0.72 [0.61, 0.82]` and
`src/slop_academy/evals/report.py:INTERVAL_NOTE` explains it under every table. A single case
or zero resamples collapses the bracket to the mean, and
`src/slop_academy/evals/stats.py:_percentile_interval` clamps the bounds around the point
estimate so floating error never prints a mean outside its own bracket.
`tests/test_stats.py:test_bootstrap_of_bernoulli_matches_the_binomial_interval` checks the
bracket against the closed form and `tests/test_stats.py:test_interval_narrows_with_more_cases`
the square-root law.

**Paired differences.** `src/slop_academy/evals/stats.py:paired_bootstrap` resamples the
per-case differences over the shared case ids;
`src/slop_academy/evals/stats.py:Interval.contains_zero` decides the reading and
`src/slop_academy/evals/stats.py:verdict` turns it into prose ("B better by 0.08 [+0.02,
+0.14]", direction-aware so a drop in latency reads as better).
`src/slop_academy/evals/stats.py:unpaired_bootstrap` exists for runs that share no case ids and
is wider on the same data
(`tests/test_stats.py:test_paired_bootstrap_detects_a_consistent_shift_the_unpaired_one_misses`).
`./slop eval diff RUN_A RUN_B` (`src/slop_academy/evals/report.py:diff_results`) applies it to
every quality metric plus latency and calls, then lists the checks that flipped, the status
changes, the per-case score moves of `src/slop_academy/evals/report.py:PER_CASE_SCORE_DELTA`
(0.25, one step of the judge's 1-5 scale) or more, and the path changes. The regression check
(`src/slop_academy/evals/report.py:compare_to_baseline`) marks a metric regressed only when the
whole paired interval on the change sits below zero, falling back to the fixed
`src/slop_academy/evals/report.py:REGRESSION_TOLERANCE` for an old baseline without per-case
values; `src/slop_academy/evals/report.py:JUDGE_METRICS` are never compared across judges, and
`src/slop_academy/evals/report.py:baseline_key` keys the entry by case count (and a non-default
`top_k`) so a `--limit` run only pairs with the same subset. The [evals page](evals.md) walks
through the report and the experiment discipline around it.

**The judge.** `src/slop_academy/evals/judge.py:JudgeEvaluator` is a PydanticAI agent with
`output_type=JudgeVerdict` (`src/slop_academy/evals/judge.py:JudgeVerdict`: faithfulness 1-5
with a reason, one `src/slop_academy/evals/judge.py:KeyPointCheck` per key point), built by
`src/slop_academy/evals/judge.py:build_judge_agent` on the model from
`src/slop_academy/config.py:Settings.judge`, which is `SLOP_JUDGE_MODEL` or, when that is
unset, the chat model itself. It is instructed by `evals/judge_rubric.md`, whose "Known
biases to avoid" section names verbosity, style and position, and prompted by
`src/slop_academy/evals/judge.py:judge_prompt` with the question, the excerpts the engine
saw, the answer text and the numbered key points, never a reference answer. `faithfulness`
is the verdict minus one over four; `coverage` is the fraction of the case's key points
marked covered, with extra entries in the verdict ignored and missing ones counted as
missed. The judge never compares two answers, so position bias cannot show in its scores;
verbosity and self-preference can. The structured citations are checked mechanically by
`src/slop_academy/evals/evaluators.py:StructureChecks` and never reach the judge, so a
citation the judge sees is one written into the answer text. A judge call that fails
(`src/slop_academy/evals/judge.py:judge_error` turns the provider's exception into one line)
is recorded on the row as `judge_error`, counted as `judge_errors` in the summary, and left
out of the means, which are over the cases the judge did score.

**Re-judging.** Every row keeps the `answer` text, the `citations`, and `retrieved_ids`, the
ids of the excerpts the model saw; `src/slop_academy/store/qdrant.py:VectorStore.get_chunks`
returns those chunks, so a script can rebuild the `EngineResult` the judge saw, change one
thing (the answer's length, the order of the excerpts, the judge model) and judge again
without running an engine
(`tests/test_lab_hooks.py:test_report_rows_keep_the_context_ids_and_the_store_returns_those_chunks`).
`src/slop_academy/evals/runner.py:write_run` and
`src/slop_academy/evals/experiments.py:experiment_record` turn re-judged rows into a run
directory that `./slop eval list` and `./slop eval diff` understand.
`src/slop_academy/evals/judge.py:JudgeEvaluator.instructions` and
`src/slop_academy/evals/judge.py:JudgeEvaluator.prompt` are the two places a subclass changes
what the judge reads (a hardened rubric, the answer fenced off as untrusted data), and
`run_eval(judge_evaluator=...)` (`src/slop_academy/evals/runner.py:run_eval`) runs a whole
eval with it
(`tests/test_lab_hooks_27_30.py:test_a_judge_subclass_changes_what_the_judge_reads_in_an_eval`,
`tests/test_lab_hooks_27_30.py:test_a_failing_judge_subclass_is_recorded_as_a_judge_error`).

**What was measured here.** [Failure mode 7](failure-modes.md#7-judge-optimism) has the
numbers: against hand labels on 15 answers (49 key points) the judge marked 7 points covered
that the answer does not state and missed 5 it does, a coverage kappa of 0.50 [0.18, 0.78]
against the labels and 0.80 to 0.90 against itself on a re-run; the 222 golden cases drafted
by the same model from single chunks got perfect faithfulness 83% of the time, the 36
hand-written ones 43%; and in a pairwise comparison of two engines, 32% of verdicts changed
when the answers swapped places.

**The screener's grader.** `src/slop_academy/screener/graph.py:grade_answer` is the
screener's grade step on its own: the chat model, a `Question`, the retrieved chunks, the
answer and the topic, style and difficulty in; a `src/slop_academy/screener/graph.py:GradeOutcome`
with the 0-5 `src/slop_academy/schemas.py:Grade` out. Calling it twice with the same
arguments is a test-retest at `SLOP_TEMPERATURE` (0.1); changing only `difficulty` or
`style` changes only the grading rule (`src/slop_academy/screener/styles.py:level_grade_rule`,
each `src/slop_academy/screener/styles.py:QuestionStyle`'s grade text).
`src/slop_academy/screener/session.py:graded_turns` reads every graded turn of a session back
as a `src/slop_academy/screener/session.py:GradedTurn` with its question, documents, answer
and grade (`tests/test_lab_hooks_27_30.py:test_graded_turns_recover_each_turn_and_grade_answer_regrades_it`),
and `src/slop_academy/screener/drive.py:run_driven` drives whole sessions from a responder
for multi-turn experiments.

**Trajectories.** `evals/datasets/trajectories.yaml` is a 24-case golden set whose cases
also carry an `src/slop_academy/evals/trajectories.py:ExpectedTrajectory`: the expected
`search_docs` calls (`src/slop_academy/evals/trajectories.py:ExpectedToolCall`, each matched
by tool name and by at least one term of `query_any` appearing in the query, because a model
words its own queries and exact comparison fails good runs), a `match` mode (`exact`,
`in_order`, `any_order`, after ADK's match types), `max_tool_calls` past which calls are
waste, and the expected `outcome` (answered, refused, or blocked before any tool call). Its
kinds: 7 `ts-` single-source, 6 `tc-` cross-framework, 3 `tr-` repository-code, 4 `tn-`
unanswerable, 4 `tb-` blocked. `src/slop_academy/evals/trajectories.py:load_trajectories`
reads it with the trajectories validated (`src/slop_academy/evals/trajectories.py:TrajectoryCase`
keeps `outcome` in step with `should_refuse`), and `./slop eval run -d trajectories` runs it
like any golden set, storing each row's `tool_log` (`src/slop_academy/schemas.py:ToolCall`:
tool, arguments, `ok` or `rejected`, hits, and `by`, which is `engine` for a search the
engine ran on the model's behalf) and `trace`.
`src/slop_academy/evals/trajectories.py:run_tool_calls` reads a run's calls from a result or
a stored row and drops the engine's own searches by default
(`tests/test_trajectories.py:test_run_tool_calls_reads_results_and_stored_rows`). The
engines leave different trails: the `adk` Workflow retrieves before the model's first turn,
so its log holds only follow-up searches; `lc-agent` searches on the model's behalf when the
model never did; `langgraph`'s decisions are its `trace`. ADK's own
`TrajectoryEvaluator` scores an invocation's tool calls 1.0 or 0.0 against the expected ones
under a `ToolTrajectoryCriterion` (`EXACT`, `IN_ORDER`, `ANY_ORDER`, `ignore_args`); the
[ADK page](google-adk.md) covers the engine.

### What labs 19, 22, 29, 30 and 36 add

[Lab 19](../labs/19-judge-statistics.md) measures the width of the intervals at 10, 40 and
150 cases, builds a pairwise judge and checks it against the absolute one and against itself
with the answers swapped, and computes kappa against the hand labels from [lab
04](../labs/04-calibrate-the-judge.md) and against a second judge model. [Lab
22](../labs/22-judge-bias-audit.md) audits verbosity, position and self-preference with
controlled re-judging experiments whose expected answer is "no change", for two judges, and
decides which judge this repository should use for cross-model numbers. [Lab
30](../labs/30-judge-robustness.md) rewrites stored answers with manipulations that add no
correct content, re-judges them, reports each as a paired difference next to the judge's
test-retest noise, then hardens the judge through `instructions()` and `prompt()` and shows
which manipulations the hardening closes. [Lab 29](../labs/29-screener-grader-consistency.md)
does the same for the screener's grader: test-retest, the effect of difficulty and style on
an identical answer, and how large a change in a topic's mean `./slop progress` should
believe. [Lab 36](../labs/36-trajectory-evals.md) builds the trajectory evaluator for the
three tool-calling engines, runs the same comparison through ADK's evaluator, and uses the
scores to find a right answer by a bad path and a good path to a wrong answer; its second
part reruns every case five times and turns the trials into pass^k, a per-case flake rate, a
variance split and a gate on repeats. [Lab
37](../labs/37-simulated-users.md) extends the screener measurements to simulated multi-turn
sessions, and [exercise 05](../exercises/05-judge-rubric.md) is a rubric that rewards length,
to be caught by reading.

## Repeated trials: pass@k, pass^k and flaky cases

One run gives each case one draw of what the system does on it. For an agent that samples it
is one draw of many, and the case-level interval above says how the mean would move over
other cases, not whether a case works twice in a row, which is what a user who asks again
meets.

**The two numbers.** For a case that passes with probability p:

| | definition | per case | fits |
|---|---|---|---|
| pass@k | at least one of k independent tries passes | 1 - (1 - p)^k | something picks the best of k (a test suite, a reviewer); the HumanEval paper's estimator |
| pass^k | all k tries pass | p^k | an agent run once per request that must work every time; from the τ-bench paper |

The headline is the mean over cases. At p = 0.75 on every case, pass^k is 0.56 at k = 2, 0.24
at k = 5 and 0.056 at k = 10, while pass@5 is above 0.999.

**Estimating them.** From n trials of a case with c passes, the unbiased estimates for k up to
n are pass^k = C(c, k) / C(n, k) and pass@k = 1 - C(n - c, k) / C(n, k), averaged over cases.
A case with 3 passes in 5 has pass^2 = 0.3 (3 of the 10 pairs both pass) and pass^5 = 0,
where 0.6^5 would claim a five-in-a-row nobody saw. The pooled rate to the k-th power assumes every case
has the same p, and (mean p)^k is never above the mean of p^k, so it understates pass^k
whenever cases differ. The curve is the point: if every case passes 75% of the time pass^10 is
0.056, and if three cases in four always pass and the rest never do it stays at 0.75.

**Flaky cases.** A case's flake rate, the chance that two of its trials disagree, is 2p(1 -
p), estimated by 2c(n - c) / (n(n - 1)). The share of cases seen to flip grows with n: a case
at p = 0.9 shows a disagreement in 5 trials with probability 1 - 0.9^5 - 0.1^5, about 0.41,
and in 10 about 0.65. Report the flaky share with its n, or the mean flake rate, which does
not grow with n.

**Within and between.** The variance of a 0/1 outcome, p(1 - p) at the overall rate, splits
into the mean within-case part, the mean of p_i(1 - p_i) (one case, different tries), and the
between-case variance of the p_i (some cases are harder). A case's unbiased within part is
c(n - c) / (n(n - 1)), half its flake rate; the variance of the per-case rates c/n overstates
the between part by the mean within part over n, so subtract that. The between share is the
intraclass correlation (ICC). A large within share calls for more trials per case, a large
between share for more cases.

**Intervals and pairing.** Resample cases, never trials: 24 cases times 5 trials counted as
120 cases understate the variance of the mean by the design effect 1 + (n - 1) x ICC (3.4 at
ICC 0.6 and n = 5, a bracket about 1.8 times too narrow). Two systems are still paired case by
case, on the per-case rates, which are less noisy than single draws, so a difference read from
single runs is worth deciding again with repeats; lab 19's same-config reruns earned a
verdict in two of five comparisons.

**What a repeat measures.** Three things vary between trials. The model's sampling: at
temperature 0 decoding is greedy, so the seed no longer matters and what is left is numerical
noise on the GPU (a prompt computed in different-sized batches, for instance when part of it
comes from the server's prompt cache). On one call that noise rarely changes a token, and
[lab 62](../labs/62-tool-calling-benchmark.md)'s single calls at temperature 0 with a fixed
seed were byte-identical; in a multi-step run one different token changes every prompt after
it, so an agent's trials can still differ at temperature 0, only far less often. The judge, when a pass
depends on a judged score; a mechanical criterion (a trajectory check, `refusal_correct`)
leaves it out. The environment: a simulated user or a live tool adds its own variation, so pin
it when the system is what is measured. An answer cache removes all three, since every trial
after the first is a hit.

**Where this repo has it.** `./slop eval run --repeat N`
(`src/slop_academy/evals/runner.py:run_eval` with `repeats=N`) runs every case N times, pass
by pass, so identical prompts never run back to back on the server's prompt cache, and keeps
one row per trial numbered by `repeat`. `src/slop_academy/evals/runner.py:aggregate` averages
each case's trials before it averages over cases, so `n` stays a case count;
`src/slop_academy/evals/report.py:trials_by_case` groups the rows, and
`src/slop_academy/evals/report.py:per_case_values` gives each case its mean, so the diff and
`--check` pair cases. `src/slop_academy/evals/report.py:baseline_key` ends a repeated run's
key with `/r5`. pydantic-evals has its own `Dataset.evaluate(repeat=N)`, which
runs each case's trials in a row and groups them with `EvaluationReport.case_groups()`.
Nothing here computes pass^k, a flake rate or a gate: [lab
36](../labs/36-trajectory-evals.md) part 2 builds them on the trajectory set.

## Trade-offs and alternatives

- **Bootstrap or closed form.** The percentile bootstrap needs no distribution and handles
  0/1 checks, 1-5 scores and latencies alike; the binomial interval is exact for pass rates
  and is what the test checks the bootstrap against. The bootstrap is unreliable below about
  ten cases and costs some CPU per report; neither matters here.
- **Paired or unpaired.** Paired whenever the case ids match; it is the only way a small
  consistent shift becomes visible. Unpaired when they do not, at the price of the width.
  A changed dataset (the hash in the experiment record) pairs only the shared ids.
- **Absolute or pairwise.** Absolute for a gate and for tracking one system; pairwise for
  choosing between two, with both orders judged. This repository's judge is absolute; the
  pairwise judge is lab 19's to build. Mixing the two is comparing a scale with a ranking.
- **One judge or two.** One judge is one scale and one set of biases, fine within a run
  series. Two judges (a second model, a different family, a hosted one) measure
  self-preference and give a kappa; the second costs money or VRAM, and the local route needs
  the chat model unloaded first. Numbers under different judges never go into one diff.
- **A stronger judge or a calibrated one.** A stronger model judges subtle answers better and
  is still biased; calibration against hand labels says how much to trust either, and is the
  only measurement that does not involve a model grading a model. Lab 04 is cheap and should
  come first.
- **Hardening the judge or guarding its input.** A rubric that tells the judge to ignore
  flattery closes some manipulations; fencing the answer as data and running the injection
  scan the input guard already has on it closes others; the measure of either is the same
  set of probes before and after, plus clean answers unchanged.
- **Trajectory matching strictness.** Exact matching punishes a good run that worded its
  query differently; loose matching (`query_any`, `any_order`) misses a wasteful one. The
  dataset card's advice holds: start loose, tighten only with runs to look at, and keep
  `max_tool_calls` as the waste signal.
- **More cases or more trials.** Cases buy resolution on the mean, trials on reliability.
  With a large between-case share a second trial adds little; with a large within share one
  trial per case cannot see the problem. Measure the split once, then spend the calls.
- **pass^k or the mean.** A gate on the mean misses a change that makes passing cases flaky
  without moving the mean; pass^k at k = 3 catches it at three times the cost.
- **Judge in the loop or in CI only.** A judge that scores every production answer is a
  cost and a latency; a judge over a sample on a schedule is a dashboard. The regression
  gate wants the former on a fixed set, monitoring wants the latter on live traffic.

## Common mistakes

The first nine are in this repository's code or history; the rest are what the labs are
written to expose.

- **Believing the judge.** The measured optimism above: credit for key points the answer
  never states, a kappa of 0.50 against hand labels. Read the mechanical metrics first
  (`citations_valid`, `refusal_correct`, `hit@5`), then the judge.
- **A fixed tolerance.** The old rule, fail when a metric drops by more than 0.10, was wrong
  in both directions: too strict on small samples, too lax on large ones. It survives only as
  the fallback for a baseline recorded without per-case values.
- **A baseline the judge never scored.** A baseline recorded while the judge was failing had
  no faithfulness or coverage to compare with; `--save-baseline` now refuses a run the judge
  scored no case of, and a run with a judge different from the entry's lists the judged
  metrics as not compared.
- **Comparing two brackets.** Two runs at 0.70 [0.58, 0.81] and 0.78 [0.67, 0.88] overlap and
  look the same; the paired interval on the same data can sit entirely above zero. The diff
  command exists so nobody reads two summary tables side by side.
- **Pairing runs of different sizes.** `-n 10` is the first ten cases and pairs with the
  first ten of any run, never with the full set; the baseline is keyed by count for this
  reason, and a diff across sizes pairs only the shared ids and says so.
- **The same model as judge.** The default when `SLOP_JUDGE_MODEL` is unset; its scores of
  its own answers are optimistic, and no interval says so. Set a different judge for any
  number meant to compare models.
- **A mean that hides judge failures.** Means are over the cases the judge scored; if the
  judge fails more on long or odd answers, the mean of the rest is higher than the truth.
  `judge_errors` in the summary and the "Judge errors" section are the count to read first.
- **A mean printed outside its bracket.** Floating error in the percentiles once did that;
  the bounds are now clamped around the point estimate.
- **A verdict list of the wrong length.** The judge returns one entry per key point in order;
  extra entries are dropped and missing ones count as missed, so a judge that lists points
  in its own order or skips one changes the score without changing its opinion.
- **Dataset provenance read as model quality.** Cases drafted by the same model from single
  chunks scored perfect faithfulness twice as often as hand-written ones; part of that is
  difficulty, part is the same model writing, answering and grading. Compare within a
  dataset, and read the dataset card.
- **Reading a dozen metrics at 95%.** A diff prints a row per metric, a dozen or so with
  the cost rows; at 95% one in twenty "detectable" differences is noise, and a run series
  read for whichever metric moved finds one. Name the metric in the `--note` before the run.
- **Running until it is significant.** Adding cases until the interval excludes zero, or
  re-running the judge until it does, is the same mistake with more effort.
- **Pairwise without the swap.** 32% of pairwise verdicts changed when the answers swapped
  places; a pairwise judge read in one order measures position as much as quality.
- **Exact query matching in trajectories.** A trajectory check that compares query text
  fails good runs, which is why the committed set matches on `query_any` terms; crediting
  the engine's fallback searches to the model (`by: engine`) is the other way to misread a
  trail.
- **Mixing grading rules in a mean.** The screener's grade rule changes with difficulty and
  style; a topic mean over turns graded under different rules moves when the rule does, not
  only when the candidate does.
- **A rubric that rewards length.** Exercise 05's rubric does; the verbosity audit in lab 22
  is the measurement that catches it.
- **Repeats that barely differ.** Behind an answer cache every trial after the first is the
  first; at temperature 0 or with a fixed seed the sampler makes the same choice every time and
  only numerical noise is left. A flake rate near zero there says nothing about the system
  when it samples.
- **Counting trials as cases.** 120 trial rows bootstrapped as 120 cases print a bracket too
  narrow by the design effect; the evidence is still 24 cases.
- **pass@1 to the k-th power.** It assumes every case is equally flaky and understates
  pass^k when failures concentrate on a few cases; estimate per case from the counts.
- **Retrying failures until they pass.** Re-running only the failures and keeping the last
  result turns the gate into pass@k: it passes a system that works one time in three.

## How to debug it

- **How much a number means.** From `report.json`:
  `jq '.summary | {faithfulness, coverage, intervals, n, judge_errors}'` shows the brackets
  and the counts behind them; a bracket wider than the difference you care about ends the
  discussion. `jq '.cases[] | select(.judge_error) | {id, judge_error}'` lists the cases the
  means leave out.
- **What the judge was thinking.** `jq '.cases[] | {id, f: .scores.faithfulness, why: .reasons.faithfulness}'`
  and the same for `coverage` next to the `answer` text, for a dozen cases: count how often
  the reason describes something the answer does not say. There is no filter for optimism.
- **Whether a change is real.** `./slop eval diff RUN_A RUN_B`: the paired verdict per metric,
  "Checks that flipped", "Status changes" and "Score changes of 0.25 or more" with the case
  inputs, then the settings that differ and a warning when the dataset hash changed.
  `./slop eval history -p lab19-` lines a lab's named runs up against the baseline over time.
- **Bootstrap noise itself.** Re-run a report with another `SLOP_BOOTSTRAP_SEED` and compare
  the brackets; they should move in the third decimal. If they move more, the sample is too
  small for the bootstrap, not only for the conclusion.
- **Test-retest.** Re-judge a stored run with nothing changed (the re-judging script from
  lab 19 or 22) and diff the two: the paired interval on the "no change" is the judge's noise
  floor, and every bias or manipulation effect is read against it. For the screener,
  `grade_answer()` twice on a turn from `graded_turns()`.
- **Which judge scored a run.** The `judge_model` entry in the run's `experiment.json`
  (empty means the chat model), and `render_run`'s judge line; a diff between runs under
  different judges is a diff between scales.
- **Which cases are flaky.** On a repeated run,
  `jq -r '.cases | group_by(.id)[] | "\(.[0].id) \(map(select(.assertions.refusal_correct)) | length)/\(length)"' report.json`
  prints each case's passes out of its trials; read the ones strictly between 0 and n trial by
  trial (`.cases[] | select(.id == "ts-02") | {repeat, trace, tool_log}`).
- **The path, not the answer.** `jq '.cases[] | {id, calls: [.tool_log[] | select(.by == "model") | .args.query], trace}'`
  on a `trajectories` run shows what each engine searched and in what order next to the
  expected `query_any` terms in the dataset.
- **Tests.** `tests/test_stats.py` pins the bootstrap against the binomial interval, the
  square-root law and the paired-versus-unpaired contrast; `tests/test_trajectories.py` the
  dataset's consistency rules and the input guard blocking exactly the `tb-` cases
  (`tests/test_trajectories.py:test_the_input_guard_blocks_exactly_the_blocked_cases`);
  `tests/test_lab_hooks_27_30.py` the judge subclass hook and the grader re-run.

## In production

- **A gate is a paired test with a sample size.** `./slop eval run --check` exits 7 on a
  metric whose whole interval dropped; the gate's power is set by the case count, so a gate
  on ten cases passes almost everything and one on hundreds takes an hour of judge time.
  Decide the smallest regression the gate must catch and size the set from the interval
  widths, then keep the judge pinned.
- **Judges drift.** A hosted judge model updated by its provider changes the scale under
  every number; pin the version, record it with each run (the experiment record does), and
  re-baseline on a change the way `make rebaseline` does after switching judges.
- **Sample live traffic, label on a cadence.** A stratified sample of production answers
  judged daily is a monitor; a smaller sample hand-labelled weekly is the calibration that
  keeps the monitor honest, with kappa between judge and labels tracked as its own metric
  and an alert when it falls.
- **Online comparisons are paired too.** Interleaving two systems on the same requests, or a
  sequential test with a stopping rule decided up front, replaces the fixed golden set when
  the question is user preference rather than rubric coverage; the same "name the metric
  first" rule applies.
- **The judge reads user content.** In production the answer being judged derives from user
  input, and so does whatever a user wrote to the grader; fence the answer as data, scan it
  with the injection checks, and treat a judge score that moves with text addressed to the
  judge as a security finding, not a calibration one.
- **Ensembles and calibration.** Two or three judges with a majority or a mean reduce one
  model's quirks; a judge asked for a probability rather than a score can be calibrated
  against outcomes. Both multiply the cost the [cost page](cost-and-routing.md) accounts for.
- **Trajectories in CI.** For an agent, a trajectory set with loose matching and a
  `max_tool_calls` waste bound catches regressions the answer scores miss (a new prompt that
  doubles the searches, a tool the model stopped calling), and is cheap to run because the
  rows are already stored.
- **Gate on repeats where users repeat.** An agent's gate set run k times (three is common),
  gated on the paired per-case pass rates and on pass^k, catches flakiness the mean hides.
  Known-flaky cases go on a quarantine list with an owner, not into a silent retry; the cost
  is k times the set's wall-clock.
- **Report n and the interval, always.** A dashboard that shows a mean without its count and
  bracket will be read as precise; the `INTERVAL_NOTE` under every table here is the habit
  to keep.

## Questions you should be able to answer

- **How wide is the interval on a 0/1 metric at 30 cases, and at 258?** About plus or minus
  0.14 at 30 and 0.05 at 258 near a rate of 0.8; the width shrinks with the square root of the
  count, so quartering it needs sixteen times the cases.
- **Why is the paired bootstrap tighter than two separate brackets?** Case difficulty is
  shared: a hard case is hard in both runs, so the variance from which cases were drawn
  cancels in the per-case differences instead of being counted twice.
- **What does "no detectable difference" mean?** That at this sample size the interval on the
  difference contains zero. It is not evidence of equality; a bigger set or a paired design
  might find the effect.
- **When is an absolute judge the right tool, and when a pairwise one?** Absolute for a gate
  and for tracking one system over time, where a stable scale matters; pairwise for choosing
  between two systems on small differences, judged in both orders to cancel position bias.
- **Why are faithfulness and coverage not compared across judges?** Another judge is another
  scale with its own biases; the baseline marks the judged metrics "not compared" when the
  judge differs, and a diff across judges would measure the judges.
- **What is the judge's test-retest for?** It is the noise floor: an effect smaller than the
  judge's disagreement with itself cannot be measured with that judge, so every bias or
  manipulation result is read next to it.
- **How can the judge be audited without running an engine?** Every row keeps the answer,
  the citations and the ids of the excerpts the model saw; `get_chunks` rebuilds the context,
  a script changes one thing and calls the judge, and `write_run` makes the result a run.
- **Why does self-preference matter by default here?** With `SLOP_JUDGE_MODEL` unset the
  judge is the chat model grading its own kind of answer, which inflates faithfulness and
  coverage, and no interval reflects that; numbers meant to compare models need another judge.
- **What happens to a case whose judge call fails?** It keeps its answer and its mechanical
  scores, gets a one-line `judge_error`, and is left out of the judged means; a judge that
  fails on the hard cases makes the mean of the rest look better.
- **Why match trajectory queries loosely?** A model words its own queries, so exact
  comparison fails good runs; a call matches when its tool is right and its query mentions
  one of a few expected terms, and `max_tool_calls` catches waste separately.
- **What is a right answer by a bad path, and why does it matter?** An answer that scores
  well while the trajectory shows no search, a search on the wrong source, or an engine
  fallback the model never chose; it passes today and fails on the next question, which the
  answer scores cannot predict.
- **How large a change in a screener topic's mean should be believed?** Larger than the
  grader's test-retest spread and the shift the grading rule itself causes across
  difficulty levels; lab 29 measures both, and a mean over fewer turns than that spread
  supports is noise.
- **What is the difference between pass@k and pass^k, and which describes an agent?** pass@k
  is the chance that at least one of k tries passes, for picking the best of k; pass^k is the
  chance that all k pass, for an agent a user runs once per request. At p = 0.75 per case
  pass^10 is about 0.056.
- **A case passed 3 of 5 trials: what are its pass^2 and pass^5?** 0.3 and 0, from C(c, k) /
  C(n, k): 3 of the 10 pairs both passed and no five-in-a-row was seen; 0.6^5 would assume
  what the data never showed.
- **Why does a repeated run's interval resample cases, not trials?** A case's trials share its
  difficulty, so they are not independent evidence; counted as cases they shrink the variance
  by the design effect 1 + (n - 1) x ICC and the bracket comes out too narrow.
- **When does a repeat measure nothing?** Behind an answer cache, where every trial after the
  first is a hit; and next to nothing at temperature 0 or with a fixed seed, where the sampler
  makes the same choice every time and only numerical noise moves a trial. A low flake rate is
  evidence only when the model samples, the seed is free and no row is a cache hit.
- **How many cases does it take to see a +0.05 shift?** With a per-case difference spread
  around 0.3 on a graded score, roughly (2 times 0.3 over 0.05) squared, about 150 cases to
  exclude zero at all and about twice that to do it reliably; a 40-case run cannot.
