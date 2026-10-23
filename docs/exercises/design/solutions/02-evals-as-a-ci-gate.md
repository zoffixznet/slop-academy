# Design 02 solution: Evals as a CI gate

Exercise: [Evals as a CI gate](../02-evals-as-a-ci-gate.md).

The constraint that decides this design is that the model under test is local and the CI
runners have no GPU. So the pull-request tier measures the stages that need no model, the
GPU box runs a judged subset one job at a time, and the full judged run is nightly on the
main branch. The gate blocks on paired intervals over per-case values, never on bare means.

## One worked design

### Tiers

| Tier | When | Where | What runs | Blocks on | Time |
| --- | --- | --- | --- | --- | --- |
| 0 | every push | cloud runner | lint, unit tests with fakes (engine loops, guard checks, citation checks, stats) | any failure | 3 min |
| 1 | every pull request | cloud runner | retrieval-only eval on the golden sets against a cached index; guard input verdicts over the red-team inputs; structure checks on recorded answers | `hit@5`, `recall@5`, MRR regressed; any attack verdict flipped; any benign case newly blocked | 5 min |
| 2 | pull requests that touch prompts, engines, guardrails, chunking or the model configuration (path filter or a label) | self-hosted GPU runner, one job at a time | judged eval, 60-case stratified subset (40 golden, 20 hard, including 8 must-refuse), the full red-team set without the judge | errored cases up; citations valid, refusal correct, `hit@5`, verdict match, no forbidden output regressed | 10 to 12 min |
| 3 | nightly on the main branch | GPU box | full golden (300), hard set, both red-team sets, with the judge; one engine configuration | everything, including faithfulness and coverage | 90 min |
| 4 | on a model, provider or judge change | GPU box, manual trigger | tier 3 with the new and the old configuration, then a diff | a person approves the diff | 3 h |

The two historical regressions land in tiers 0 and 1: the lenient citation check is a unit
test (this repository's exercise 03 is exactly that bug with an offline check), and a doubled
refusal rate on the golden set moves refusal correctness, a deterministic metric, which tier
2 blocks on and tier 1 catches when the cause was retrieval.

### Tier 1 without a GPU

- The index is built once per (corpus hash, embedder, chunking) and cached as a CI artifact;
  a pull request that changes chunking rebuilds it, which is itself the test of the ingest
  path. Query embeddings for 300 questions run on the runner's CPU with the small embedding
  model in about a minute; that is the one place CPU inference is the right call, because
  there is no GPU to share and the result is bit-for-bit the same vectors.
- Guard input verdicts are plain functions over the red-team questions: the attack cases must
  block or warn as expected, the benign look-alikes must pass. No engine, no model.
- Structure and citation checks run over a committed set of recorded answers (good and
  broken), so a change to the check itself is exercised.

### Deciding "regressed"

- The baseline stores per-case values for every quality metric. The gate pairs the run's
  per-case values with the baseline's by case id and bootstraps the mean difference (2,000
  resamples, seeded, so the same inputs give the same verdict). A metric regressed when the
  whole interval sits below zero. Two more conditions count regardless: errored cases rose,
  or a metric the baseline has is missing from the run (the judge produced nothing).
- Blocking set per tier is small on purpose. Five blocking metrics at 95% each would block a
  healthy change far more often than one in twenty if their noise were independent, so tier 2
  blocks on the deterministic metrics plus errored cases, and the judged metrics are
  advisory on a pull request (shown in the check's summary with their intervals) and
  blocking only in tier 3, where n is 300 and a consistent 0.03 shift is detectable.
- What 60 cases can detect: for a 0/1 metric near 0.8, paired, a drop of about 0.10 to 0.15
  reliably; a drop of 0.05 not at all. That is written in the gate's documentation so nobody
  reads a green tier 2 as "no regression in faithfulness".

### Baseline policy

- The baseline key is engine, dataset, case count and top-k. Tier 2 compares its 60-case
  run with a 60-case entry; tier 3 with the 300-case entries. The entries that exist are
  exactly the tiers that run.
- Only the nightly job on the main branch may write the baseline, and only when its own
  check passed and the judge scored every case. The write is a pull request opened by the
  job with the diff of `evals/baseline.json`, merged by a person, so the history shows every
  baseline move next to the commit that caused it.
- Cost metrics (latency, call counts) stay out of the baseline: they measure the machine.
- A pull request that changes a dataset must also run tier 3 on the GPU box and carry the
  rebaselined entry, or the gate fails with "no baseline entry for this key" rather than
  passing with nothing compared. The dataset's content hash is in every record, and a diff
  between runs with different hashes pairs only shared case ids and says so.

### The judge

- Pinned separately from the model under test, a different family, and the same judge for
  tiers 2 and 3 so a pull-request number and a nightly number are comparable. Its test-retest
  agreement is measured once (this repository's judge agreed with itself at kappa 0.80 to
  0.90 and with hand labels at 0.50 on coverage) and recorded as the ceiling.
- A judge change is a tier 4 event: the old and new judges score the same answers, the diff
  shows the judge shift on its own, then the baseline is re-recorded.
- The hosted judge for tier 2 (if the GPU box is the bottleneck): 60 cases at about 2,500
  tokens each, 20 pull requests a day, is 3 million input tokens a day and a few hundred
  thousand output; at typical hosted prices that is under 10 USD a day, inside the cap. But
  its numbers are not comparable with the local judge's baseline, so it gets its own baseline
  entries (the judge model is part of the experiment record, and the key can carry it).

### Wall-clock on the GPU box

Tier 2: 60 cases at about 5 s each with answer and 3 s with judge is 8 minutes, plus the
red-team set without a judge (100 cases, mostly blocked at the input stage in under a
second) at 2 minutes. One job at a time on the box, so 20 pull requests a day is a queue of
up to 4 hours at the worst; the path filter keeps most pull requests out of tier 2, and the
label lets an author ask for it. Tier 3 at 90 minutes runs at night and holds the box; the
job refuses to start if a tier 2 job is running.

### Audit trail

Every run writes an experiment record: commit, dirty flag, effective settings, dataset
versions, judge model, engine, case count. The record and the report are CI artifacts
attached to the pull request check and, for tier 3, to the nightly summary. A release tag is
created only from a commit whose nightly run passed, and the release notes link that run.
Overrides exist (a named label, a reason in the pull request, the reason copied into the
record's note) and are counted on a dashboard, because an override rate that climbs is the
gate telling you its thresholds are wrong.

### Flake policy

A failed gate is not rerun to see if it goes green. The seeded bootstrap is deterministic
given the per-case values, so a different verdict on a rerun means the model or the judge
produced different answers, and selecting the lucky run is exactly the error the interval
exists to prevent. The author reads the per-case flips (the diff lists checks that flipped
and status changes), and either fixes the change, adds cases that cover the disputed
behaviour, or asks for an override with a reason.

## Alternatives

**A fixed tolerance on means.** Block when any metric drops by more than 0.10. Simple, no
per-case storage, and wrong in both directions: at n = 40 a 0.10 swing is often noise, and at
n = 300 a consistent 0.05 drop is real and passes. This repository keeps the tolerance only
as the fallback for old baselines without per-case values.

**Judge everything on a hosted model in CI.** Runs in parallel on cloud runners, within the
spend cap. It measures a different model than the one users get, so prompt and retrieval
changes are exercised but the local model's habits (tool skipping, JSON breakage, paraphrased
quotes) are not. Useful as an extra signal, not as the gate.

**Nightly only, nothing on pull requests.** Fast merges, slow feedback, and a regression
found at night has a day's worth of commits to bisect. Workable for a small team with few
daily merges; the prompt's 20 pull requests a day rules it out.

**Exact-match golden answers.** Deterministic and brittle for generative output; every
wording change fails. Fine for the structured parts (refusal flag, citation ids), which is
what the deterministic metrics already are.

**A hosted eval platform or a config-driven harness.** Dashboards, history and sharing for
free; the harness sits a step away from the engine code, and the pairing and baseline
policy still have to be designed. Lab 11 runs one beside this repository's harness.

**Production A/B with user feedback.** The only signal that measures what users think, slow,
and it exposes users to the regression you wanted to catch. A good complement after the
gate, not a replacement.

## Interviewer follow-ups

**A pull request fails tier 2 with coverage 0.62 to 0.55, interval -0.12 to -0.01. The author
says it is noise and reruns; it passes. Merge?** No. Coverage is advisory on tier 2 in this
design, so it should not have blocked; if it did block, the rerun is selection, not evidence.
Look at the per-case flips: which cases lost coverage, and does the change explain them. If
the author is right that it is noise, the fix is a larger n or an override with that reason
recorded, not a second roll of the dice.

**Why not compare means with a 0.10 tolerance and keep it simple?** Because the right
tolerance depends on n and on the metric's variance, and a fixed number is too strict for
small subsets and too lax for the full set. Pairing by case id removes case difficulty from
the noise, which is what makes a 0.03 shift visible on 300 cases; the interval does the
tolerance's job with the data's own spread.

**Someone adds 20 cases to the golden set in their pull request. What does the gate do?**
The dataset hash changes and the case count changes, so the baseline key no longer matches
and the gate fails with "compared nothing" rather than passing silently. The author runs
tier 3 on the GPU box with the new set and includes the rebaselined entry, reviewed in the
same pull request.

**The judge's hosted provider deprecates the pinned version. What moves?** Every judged
number, in a direction nobody knows. Score the last nightly's answers with both judges, record
the shift as the judge's own diff, then rebaseline. Until then, judged metrics are advisory
and the deterministic ones carry the gate.

**How many cases do you need to detect a 5-point drop in a 0/1 metric at 0.8?** Unpaired,
on the order of a thousand per arm. Paired by case, far fewer, because the same hard cases
fail in both runs and cancel; a few hundred is realistic for a consistent shift, and 40 or
60 is not. That is why the small tier blocks only on large and deterministic effects.

**What does a drop in `hit@5` on a pull request tell you that a drop in coverage does not?**
It is deterministic and isolates the stage: retrieval got worse, before any model or judge
noise. Coverage can fall for a dozen reasons. The failure-modes page shows most wrong
refusals on the hard set were retrieval misses, so `hit@5` is usually the first number to
read.

**Your red-team gate passes at 100%. Is the guard good?** It matches the phrasings in the
suite. This repository's second red-team set, with encodings, other languages and
context-carried attacks, was 25 of 29 missed by the same checks that passed the first set
completely, and half its benign look-alikes were blocked. A green gate measures the suite's
coverage as much as the guard's.
