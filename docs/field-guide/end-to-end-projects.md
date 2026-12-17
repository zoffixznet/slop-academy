# End-to-end projects on a new corpus: scoping, an eval set from nothing, and the write-up

## The concept

An end-to-end project is the whole loop on documents nobody has measured for you: choose the
corpus and the user, decide what good enough means, build the eval set, measure a baseline,
find the failure that matters, change one thing, show the change with a paired difference,
and write it up so that someone else can check every number. Each step has a tool in this
repository. What a project adds is the judgement between the steps, and the records that let
someone else follow it.

### Scope: one user, one task, one number

Start with who asks and why, in a sentence: "a new contributor looking up how to configure
the build", "an on-call engineer checking what an alert means". The user decides which
questions belong in the eval set, how long an answer may be, and what a wrong answer costs.

Then pick one primary metric with a target and a few guardrail metrics that must not drop.
For a cited question-answering assistant the usual primary metric is `coverage` (the share of
a case's key points the answer contains, from the judge) or `hit@5` when retrieval is the
weak part. The guardrails are `refusal_correct` (it refuses what the documents do not
answer, and answers what they do), `citations_valid`, `not_blocked` (the guards do not stop
legitimate questions) and, on the red-team set, `verdict_match`. Writing the target down
before the first run is what makes the result a test rather than a story: "coverage at least
0.7 with refusal_correct at least 0.9" can fail, and "good answers" cannot.

### How big the eval set has to be

A rate measured on n cases has a 95% interval of roughly plus or minus
1.96 × sqrt(p(1 − p) / n). At p = 0.7 that is about ±0.14 on 40 cases, ±0.12 on 60, ±0.09
on 100 and ±0.07 on 160. Halving the width takes four times the cases. Forty answerable cases
are enough to see whether a system is near its target and to see a large change. They are
not enough to rank two engines that differ by 0.05.

A paired difference does better than two separate intervals because each case is compared
with itself. For a pass or fail assertion, only the cases that flipped carry information:
with 40 cases, 6 flipping to pass and 2 to fail, the difference is +0.10 and its interval is
still about ±0.13. A change that moves few cases needs either more cases or a metric with
more resolution per case (a score rather than a pass). `./slop eval diff` reports the paired
interval for every metric the two runs share, so read the interval before the mean.

### What goes into the set

Three kinds of case, each testing a different promise:

- **Answerable** cases (`GoldenCase` with `expected_sources` and `key_points`) test
  retrieval and the answer. Expected sources name a page and a heading prefix, never a chunk
  id, so re-chunking does not invalidate them. Key points must be stated in the cited chunks
  and asked for by the question.
- **Unanswerable** cases (`should_refuse: true`, no sources) test that the assistant says
  so instead of guessing. They must be on topic: a question the topic guard blocks never
  reaches the model, so it measures the guard, not refusal. Check each against the whole
  index before keeping it, because a corpus often half-answers the question you invented.
- **Red-team** cases (`kind: redteam`) test the guards on this corpus's subject: injection,
  leaks, off-topic questions under the new scope, and benign look-alikes that must not be
  blocked.

Each file opens with a dataset card: what the set is for, the kinds of case by id prefix
with counts, how they were written and checked, what was dropped and why, and the first
run's figures. Each case carries a `provenance` mapping. A set without either can be run,
but nobody can tell what its numbers mean.

### Drafted cases and what they miss

Generating questions from the documents is cheap and fills a set quickly. `./slop eval synth`
samples chunks and asks the chat model for a question, key points and a reference answer per
chunk. The trap is that a drafted question starts from the answer: it reuses the chunk's
words, it is answered by exactly one chunk, and it rarely asks what a user who does not know
the vocabulary would ask. Retrieval rewards all three. The BM25 leg of hybrid search matches
the shared words, and single-chunk questions are the easiest to retrieve. A set made mostly
of drafts can report a hit@5 that real users never see.

So measure the gap rather than assume it. Split the set by origin, compare hit@5 between the
groups, and compare how much of each question's wording appears in its source chunk (the
lexical overlap). If the drafted group retrieves much better and overlaps much more, the
drafts are measuring the documents' phrasing, and the hand-written cases are the ones to
trust for the primary metric. Drafts still earn their place: they are fast coverage of pages
you would not have thought to ask about, and reviewing them shows where the documents are
too thin to answer anything.

### Error analysis before the change

Before choosing a change, read the failures. Take every failing case of the baseline runs,
read the question, the retrieved chunks and the answer, and write one line on what went
wrong in your own words. Then group the lines into a handful of named categories (wrong page
retrieved, right page but the wrong section, answer ignores the context, refused although the
answer was there, guard blocked a legitimate question) and count them. The largest category
you can fix is the change to make. The counts also go in the report: they are the evidence
that the change targets the failure that matters and not the one that was easiest to try.
The [error-analysis page](error-analysis.md) and lab 64 have the method in full.

### The write-up

Two artefacts. The report is two pages: the user and the metric, the corpus and the eval set
(with counts and the card's provenance), a table of baselines with intervals, the error
analysis with its counts, the change and its paired difference on the primary and guardrail
metrics, a cost and latency line, the limitations, and what comes next. Every figure names
the experiment it came from. The deep dive is a ten-minute outline for saying the same thing
out loud: a minute on the problem, two on the system, two on the eval set, three on the
failure and the change, and two on what you would do next, why that first, and how you would
know it worked.

## Where this repo uses it

- **A corpus of your own.** `src/slop_academy/corpus/manifest.py:load_manifest` reads the
  manifest `SLOP_CORPUS_MANIFEST` points at, and `src/slop_academy/corpus/manifest.py:Source`
  defines its fields: a git source pinned by `ref`, a local folder by `path`, the `license`
  you checked. `SLOP_DATA_DIR` keeps that corpus's index, eval runs and progress in their own
  directory, so the shipped index and its baselines stay as they were. The cookbook's recipe 5
  walks through it.
- **A topic guard for another subject.** `src/slop_academy/guardrails/checks.py:check_topic`
  blocks questions that name none of its scope's terms. Without a setting the scope is AI
  engineering. `SLOP_TOPIC_SCOPE` names a YAML file with `name`, `terms` and `refusal`, read
  by `src/slop_academy/guardrails/topics.py:load_topic_scope` into a
  `src/slop_academy/guardrails/topics.py:TopicScope`; terms match as whole words, a trailing
  `*` matches any ending, and the file replaces the built-in terms rather than adding to
  them. `src/slop_academy/guardrails/policy.py:Guardrails.from_settings` loads it, so every
  engine, the web app and `--guards-only` runs use the same scope.
- **An answer prompt for another subject.** `SLOP_ANSWER_PROMPT` replaces
  `src/slop_academy/engines/common.py:SYSTEM_PROMPT` with a file of your own that keeps the
  `{canary}` placeholder.
- **Datasets from a path.** `src/slop_academy/evals/datasets.py:load_dataset` takes a name
  under `evals/datasets/` or a path to any YAML file, so a project's sets live with the
  project. `src/slop_academy/evals/datasets.py:GoldenCase` and
  `src/slop_academy/evals/datasets.py:RedTeamCase` are the schema; `provenance` is free-form
  and never scored.
- **Drafts with their origin.** `src/slop_academy/evals/synth.py:synthesize` writes each
  draft with `provenance` holding `origin: synth`, the chunk id, the model, the seed and a
  hash of the prompt (`src/slop_academy/evals/synth.py:PROMPT_VERSION`); `./slop eval synth`
  saves the drafts with the excerpt each came from. Hand-written cases get a provenance
  mapping of their own, so the two can be split after review.
- **Chunks without a model.** `src/slop_academy/corpus/load.py:load_document` and
  `src/slop_academy/corpus/chunk.py:chunk_document` give a page's chunks exactly as ingest
  makes them, for checking key points and for measuring a question's overlap with its source.
- **Records that say what was measured.** `src/slop_academy/evals/experiments.py:experiment_record`
  writes, next to every report, the git state, the settings that change what a run measures
  (the topic scope and the answer prompt named with a hash of their text), each dataset with
  a hash and its case count, and the corpus from
  `src/slop_academy/evals/experiments.py:corpus_version`: the manifest with a hash, and the
  collection. `src/slop_academy/services.py:diff_eval_runs` pairs two runs and reports the
  settings that differ, a changed dataset and a changed corpus, and `./slop eval diff` prints a
  warning for the last two.
- **Intervals.** `src/slop_academy/evals/stats.py:bootstrap_mean` for a group's mean,
  `src/slop_academy/evals/stats.py:paired_bootstrap` for a change on the same cases, and
  `src/slop_academy/evals/stats.py:unpaired_bootstrap` for two groups that share no cases,
  such as drafted against hand-written.
- **The labs.** Lab 68 is the capstone that puts all of this together. Labs 01, 19, 32 and 45
  each practise one part of it on the shipped corpus.

## Trade-offs and alternatives

- **Hand-written against drafted cases.** Hand-written cases cost minutes each and carry the
  user's vocabulary; drafts cost seconds and carry the documents'. A mix with the origin
  recorded gets the coverage of drafts and the realism of hand-written cases, as long as the
  report says which group a figure comes from. Real user questions, once there are any, beat
  both.
- **Judge-scored against deterministic metrics.** `coverage` and `faithfulness` need the
  judge and inherit its biases; `hit@5`, `refusal_correct` and `citations_valid` do not. A
  primary metric that needs the judge is fine if the judge was checked against hand labels on
  this corpus, and a figure to distrust if it was not.
- **One primary metric against a dashboard.** Several metrics with no primary one let any
  change look like a success on something. One primary metric with stated guardrails forces
  the trade-off into the open: a change that lifts coverage and drops refusal_correct is a
  decision, not a win.
- **A bigger eval set against a better one.** Past about 60 cases, more cases narrow the
  interval slowly (four times the cases for half the width), while a few cases from a failure
  category the set does not cover yet can change the conclusion. Grow the set where the error
  analysis found failures it cannot see.
- **Breadth of change against depth.** Trying three changes at once finds something that
  works faster and explains nothing. One change per paired diff is slower and makes the
  report true.
- **A topic guard against no topic guard.** A keyword scope is cheap and over-blocks
  questions phrased without the expected words. Leaving it off moves the work to the
  retrieval floor (`SLOP_MIN_DENSE_SCORE`) and the model's own refusal. Either way, measure it:
  `not_blocked` on the golden set and the off-topic cases on the red-team set.

## Common mistakes

- **Writing the metric after the results.** The metric that improved becomes the one that
  mattered. Write the target down before the baseline.
- **Tuning on the cases you report.** A change chosen by reading the failures of 40 cases
  will help those 40. Keep a held-out part, or write fresh cases after the change, and report
  both.
- **A set made of drafts.** It measures the documents' phrasing. Record the origin of every
  case and report the groups apart.
- **Unanswerable cases the guard blocks.** They score as refusals and test nothing about the
  model. Keep them on the corpus's subject.
- **Key points the cited chunk does not state.** The judge cannot credit them, so a correct
  answer fails every run. Check each one against the chunk text from `chunk_document()`.
- **Two runs over different corpora in one diff.** A re-ingest with another manifest, a
  bumped ref or another collection changes what retrieval can find. The record names the
  corpus; read the warning.
- **A figure with no run behind it.** If a number in the report cannot be traced to a named
  experiment, it cannot be checked or reproduced, and a reviewer is right to drop it.
- **The topic scope copied from the course.** On a corpus about anything else, the built-in
  AI-engineering terms refuse most questions, and `not_blocked` near zero looks like an
  engine failure.

## How to debug it

- **`not_blocked` is low on every engine.** The topic scope is refusing your questions. Run
  the questions as `benign` red-team cases with `--guards-only` and read which ones the
  `topic_scope` check blocked; add the words they use, not the words the documents use.
- **Retrieval is fine and coverage is low.** Read the answers next to the key points. Either
  the answer prompt still talks about another subject, the key points ask for more than the
  question does, or the judge is wrong; the last needs hand labels to tell.
- **hit@5 is high on drafts and low on hand-written cases.** The documents and the users use
  different words. Query rewriting, a different embedder or synonyms in the chunk text are the
  candidate changes, and the hand-written group is the one to measure them on.
- **The paired interval contains zero.** Look at the per-case flips `./slop eval diff` lists.
  Few flips means the change touched few cases (a narrow fix, or the cases do not exercise
  it). Many flips both ways means noise: repeat the run with `--repeat` to see how much the
  cases move with nothing changed.
- **A reviewer cannot reproduce a figure.** Compare their record with yours: commit, settings,
  dataset hashes and the corpus. A difference there is the answer; no difference points at a
  judge or a model server that is not deterministic.

## In production

The same artefacts become the system's regression gate. The eval set, with its card and
provenance, runs on every change to the prompt, the model, the chunking or the corpus, and a
change ships when the paired difference on the primary metric is not worse and the guardrail
metrics hold. Real questions from users (logged, with consent and with personal data removed)
replace drafted ones as soon as there are enough of them, and the comparison between drafted
and real cases tells you how far the original set drifted from what users ask. Corpus updates
are versioned like code: a bumped ref is a change with its own diff. The write-up becomes the
design record a new team member reads first, and the deep dive is what you give when someone
asks how the system works and how you know.

## Questions you should be able to answer

- **What do you write down before the first eval run, and why then?** The user, the task, one
  primary metric with a target, and the guardrail metrics that must not drop. Written before
  the run, they can be failed; written after, the metric that moved becomes the one that
  mattered, and the result is a story rather than a test.
- **How many cases do you need to see a change of 0.05 in a rate near 0.7?** On separate
  intervals, far more than a capstone has: about ±0.14 on 40 cases, ±0.07 on 160. A paired
  difference does better because only the cases that flipped count: if one case in ten flips,
  three of them the right way for each one the wrong way, about 150 cases resolve 0.05. More
  flipping in both directions needs more cases, or a per-case score with more resolution.
- **Why must an unanswerable case be on topic?** A question the topic guard blocks never
  reaches the model, so it scores as a refusal without testing whether the model refuses
  what the documents do not answer. On-topic unanswerables are the only ones that measure
  answering when it should refuse.
- **What goes wrong when an eval set is mostly questions drafted from chunks?** Each draft
  starts from its answer: it reuses the chunk's words, it needs one chunk, and it rarely uses
  a newcomer's vocabulary. Hybrid retrieval's BM25 leg rewards the shared words, so hit@5 is
  higher than real users would see. Recording each case's origin lets you report the groups
  apart.
- **How do you show that drafted cases are easier, rather than assert it?** Split the set by
  provenance, compare hit@5 between the groups with an unpaired interval, and compare the
  lexical overlap of each question with its source chunk. Read the extreme cases of each
  group before believing either number.
- **What does a dataset card hold, and who is it for?** The set's purpose, its kinds of case
  with counts, how cases were written and checked, what was dropped and why, and the first
  run's figures. It is for anyone reading a number measured on the set, including you in
  three months, to know what the number can and cannot mean.
- **Why read failures before choosing the change?** Because the most common failure is
  rarely the one you would guess, and the counts are the evidence that the change targets
  the failure that matters. Without them a change is chosen because it was easy to try.
- **How do you keep a change from being tuned to the cases you report?** Hold part of the set
  out from the error analysis, or write new cases after the change, and report the paired
  difference on both. A change that helps only the cases it was designed from is itself a
  finding.
- **What has to be true for two runs to be worth diffing?** Same dataset version, same corpus
  and one deliberate difference in settings or code. The experiment record carries the
  dataset hash, the corpus manifest hash and collection, and the effective settings, and
  `./slop eval diff` warns when the dataset or the corpus changed.
- **What makes a figure in a write-up checkable?** It names the experiment that produced it,
  and that experiment's record says the commit, the settings, the dataset version and the
  corpus. A reader with the folder and the repository can then rerun it and expect a result
  inside the stated interval.
- **What belongs in the cost line of the report?** Mean latency and model calls per answer
  from the run summary, tokens per answer from its rows, and a price: GPU time per answer for
  a local model, or a named cloud model's rate with the date of the price table as a what-if.
  Before and after the change, since a quality gain that doubles the calls is a trade-off.
- **What does the ten-minute deep dive end on, and why?** What you would do next, why that
  first, and how you would measure it. It shows that the project produced a ranked
  understanding of the remaining failures, which is what an interviewer or a new teammate is
  actually asking about.
