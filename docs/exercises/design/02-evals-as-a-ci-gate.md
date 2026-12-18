# Design 02: Evals as a CI gate

Everyone agrees evals should run in CI. The design question is which ones, on what hardware,
against which baseline, with what statistics, and who is allowed to move the baseline. A gate
that blocks on noise gets disabled within a month; one that never blocks is decoration.

## The prompt

> Your team ships changes to a RAG assistant several times a day: prompt edits, chunking and
> retrieval settings, guardrail patterns, model upgrades, framework version bumps. Twice this
> quarter a regression reached users: once the refusal rate doubled after a prompt change,
> once a citation check started accepting quotes that were not in the source. Design the eval
> gate: what runs on every pull request, what runs nightly, what blocks a merge, how the
> baseline is maintained, and how a release is traced back to the eval run that approved it.

**Constraints.**

- Pull-request CI must finish in 15 minutes of wall-clock time, and the CI runners have no
  GPU. A self-hosted runner on the team's one GPU box exists but can run one job at a time.
- A hosted model may be called from CI (the datasets contain no customer data) with a spend
  cap of 20 USD a day across all pull requests; there are about 20 pull requests a day.
- The datasets: 300 golden cases (questions with expected sources and key points, including
  40 that must be refused), 100 red-team cases (60 attacks, 40 benign look-alikes). A full
  judged run of the golden set takes about 40 minutes on the GPU box.
- The LLM judge is nondeterministic, and the model under test is a local model that the
  cloud runners cannot run.
- The gate must block real regressions and must not block a healthy change more than about
  one time in twenty.
- A release must be traceable to the commit, the dataset versions, the settings and the eval
  run that approved it. A model or provider upgrade needs an explicit approval step.

## What a good answer must cover

- Tiers by cost and determinism: unit tests with fakes on every push; evals that need no
  model (retrieval metrics against a built index, guard verdicts on the red-team inputs,
  structure checks) on every pull request; a judged subset on the GPU runner when the change
  touches prompts, engines or guardrails; the full judged set nightly on the main branch; a
  dedicated run for a model or provider change.
- What "regressed" means: a paired comparison over shared case ids against a baseline that
  stores per-case values, with a bootstrap interval that must exclude zero on the downside,
  rather than a fixed tolerance on the means; plus two conditions that count regardless, a
  rise in errored cases and a metric the baseline has that the run could not compute.
- Sample size and detectability: what a 40-case subset can and cannot detect, why the pull
  request tier blocks only on deterministic and large effects, and why judged metrics on a
  small subset are advisory until the nightly run.
- Baseline policy: the key includes engine, dataset, case count and top-k so a subset run is
  only compared with its own subset; the baseline is written only from the nightly run on the
  main branch, never from a run whose judge scored nothing, and the update is a reviewable
  commit; cost metrics (latency, call counts) stay out because they depend on hardware.
- Dataset discipline: every run records a content hash of each dataset; when the hash
  changed, only shared case ids are paired and the run says so; adding cases changes the
  baseline key, so the gate must fail loudly ("compared nothing") rather than pass silently.
- Judge handling: the judge pinned separately from the model under test, its test-retest
  agreement measured once so the team knows the ceiling, self-preference named when judge and
  model are the same, and a judge change treated like a model change (rebaseline).
- The spend arithmetic for the hosted judge against the 20 USD cap, and the wall-clock
  arithmetic for the GPU tier against the 15-minute limit.
- The audit trail: an experiment record per run (commit, dirty flag, effective settings,
  dataset versions, judge model) stored with the report and attached to the release.
- The flake policy: what happens when a gate fails and the author reruns, and why rerunning
  until green defeats the interval.
- Who can override, how an override is recorded, and how the two historical regressions
  (refusal rate, lenient citation check) would each have been caught by which tier.

## Trade-offs a strong candidate names

- Speed against coverage: the 15-minute tier cannot run the model under test, so it measures
  the stages that do not need it (retrieval, guard input checks, schema), and the full
  picture waits for the nightly run.
- A hosted judge in CI against the local judge on the GPU box: the hosted one is available
  and parallel but costs money and differs from the judge that produced the baseline.
- Deterministic metrics against judged ones: `hit@5`, citations valid and refusal correct are
  exact and cheap; faithfulness and coverage are what users care about and are noisy and
  optimistic.
- Blocking against advisory: every metric that blocks adds a chance of a false block; a gate
  with five blocking metrics at 95% intervals blocks a healthy change more often than one in
  twenty unless the effect-size bar or the metric set is chosen with that in mind.
- A fixed tolerance against intervals: a 0.10 tolerance is simple and wrong in both
  directions, too strict at small n and too lax at large n.
- Small fast subsets against large slow sets: a consistent 0.03 shift is detectable with a
  paired test on 250 cases and invisible on 40.
- Baseline freshness against stability: auto-updating on every green nightly run tracks
  slow drift without anyone noticing; manual updates go stale and start blocking everything.
- The same model writing, answering and judging: on this repository's recorded runs,
  synthetic cases got perfect faithfulness 83% of the time and hand-written ones 43%, and the
  judge marked 7 of 49 hand-checked key points covered that the answer never stated.
- Rerun-on-failure as a flake policy: convenient, and a way to select for lucky samples.
- Running evals in the same pipeline as tests (one green check) against a separate workflow
  (clearer ownership, easier to make advisory).

## How this repository's design relates

The repository already has the pieces of the gate and uses them by hand; the exercise is to
put them on a schedule with a policy. [Evals](../../field-guide/evals.md) explains the
mechanics and the [design rationale](../../design-rationale.md) gives the reason for intervals
and paired diffs.

- **The regression check.** `src/slop_academy/evals/report.py:regressions` returns one line
  per regressed metric and `src/slop_academy/evals/report.py:compare_to_baseline` decides what
  regressed: a paired bootstrap over per-case values whose interval sits entirely below zero,
  a metric the run could not compute, or a rise in errored cases. The fallbacks for old
  baselines without per-case values (the baseline mean above the run's interval, then
  `src/slop_academy/evals/report.py:REGRESSION_TOLERANCE`) are the fixed-tolerance design the
  exercise asks you to argue against. `./slop eval run --check` exits 7 on a regression, and
  exits with an error, not a pass, when no baseline entry matches.
- **The statistics.** `src/slop_academy/evals/stats.py:paired_bootstrap` pairs case ids so
  case difficulty cancels; `src/slop_academy/evals/stats.py:bootstrap_mean` gives every
  aggregate its seeded interval; `src/slop_academy/evals/stats.py:verdict` turns an interval
  into words. `tests/test_stats.py:test_paired_bootstrap_detects_a_consistent_shift_the_unpaired_one_misses`
  is the argument for pairing as a test.
- **The baseline.** `src/slop_academy/evals/report.py:baseline_key` builds
  `<engine>/<dataset>/<cases>[/k<top_k>]`, so a `-n 40` run is only ever compared with a
  40-case entry; `src/slop_academy/evals/report.py:baseline_entry` stores per-case values;
  `src/slop_academy/evals/report.py:update_baseline` writes `evals/baseline.json`, and
  `src/slop_academy/cli.py:refuse_baseline_from_broken_judge` refuses to overwrite an entry
  with a run whose judge scored nothing. `src/slop_academy/evals/report.py:COST_KEYS` are kept
  out of the baseline because they depend on the machine. `make rebaseline` is the manual
  version of the nightly job.
- **The audit record.** `src/slop_academy/evals/experiments.py:experiment_record` captures
  the name, note, git state (`src/slop_academy/evals/experiments.py:git_state`, with a dirty
  flag), the settings that change what a run measures
  (`src/slop_academy/evals/experiments.py:SETTING_KEYS`) and each dataset's content hash
  (`src/slop_academy/evals/experiments.py:dataset_version`); `./slop eval diff` lists the
  settings that differ and warns when the dataset changed.
- **The tiers that need no model.** `./slop eval run --retrieval-only` uses
  `src/slop_academy/evals/runner.py:_run_retrieval_only` and costs only query embeddings;
  `src/slop_academy/evals/evaluators.py:RetrievalMetrics`,
  `src/slop_academy/evals/evaluators.py:StructureChecks` and
  `src/slop_academy/evals/evaluators.py:RefusalCorrect` are deterministic. The guard input
  checks are plain functions (`src/slop_academy/guardrails/checks.py:check_injection`) and can
  be run over the red-team inputs without an engine; `tests/test_guardrails.py` already does
  that with fakes.
- **The judge.** `src/slop_academy/evals/judge.py:build_judge_agent` is configured from
  `SLOP_JUDGE_MODEL`, separately from the model under test;
  `src/slop_academy/evals/judge.py:JudgeEvaluator` scores faithfulness and coverage against
  the excerpts and key points. The [failure-modes catalogue](../../field-guide/failure-modes.md)
  has the judge's measured agreement with hand labels (kappa 0.50 on coverage, 0.80 to 0.90
  against itself) and the 32% of pairwise verdicts that flipped with position.
- **What CI does today.** `.github/workflows/ci.yml` runs `make lint` and `make test` (fakes
  only, no network) and builds the image; [deploying](../../deploying.md) says plainly that
  smoke tests and evals are not run in CI because they need Ollama and GPU-sized time. The
  exercise is the design that changes that sentence.
- **The two historical regressions.** A doubled refusal rate is what
  `src/slop_academy/evals/evaluators.py:RefusalCorrect` catches on the golden set, and a
  citation check that accepts the opposite claim is
  [exercise 03](../03-citation-normaliser.md), whose offline check is a unit test; both
  should land in the first tier.

Labs [04](../../labs/04-calibrate-the-judge.md),
[19](../../labs/19-judge-statistics.md) and
[22](../../labs/22-judge-bias-audit.md) are where the judge's numbers in the solution come
from; lab [11](../../labs/11-ragas-or-deepeval.md) runs an external harness beside this one.

The [solution note](solutions/02-evals-as-a-ci-gate.md) has one worked gate with the spend
and wall-clock arithmetic. Write yours first.
