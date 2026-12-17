# Lab 68: capstone, a measured end-to-end build on a corpus you choose

## Goal

Build the study agent again for a documentation set the course does not use, from a blank
page, and measure it the way the earlier labs measured this one. You pick the documents and
the user. You write down the one number that says whether the assistant is good enough for
that user. You write the eval set: 40 answerable cases with expected sources and key points,
10 the documents cannot answer, and 10 red-team cases, part of them drafted by
`./slop eval synth` and reviewed, the rest written by hand. You baseline two engines, read the
failures until you can name what goes wrong, make one targeted change, and show with a paired
`./slop eval diff` that it moved the number and nothing else got worse. Then you write it up: a
report of two pages in which every figure names the experiment that produced it, and the
outline of a ten-minute deep dive that ends with what you would do next and why.

Every other lab changes one part of a system on a corpus and eval sets that someone else
chose. This one checks that you can do the whole loop alone, in a domain where nobody has
told you what a good answer looks like.

## Time and requirements

- About 16 hours hands-on: an hour to choose and pin the corpus, five or six to write and
  review the 60 cases and their cards, two to read the baseline failures, two or three for
  the change and its runs, and three for the report and the outline. Unattended GPU time is
  about 1.5 hours: the ingest (a few minutes for a few hundred pages), 30 drafts from
  `./slop eval synth`, two engines over the golden set with the judge before the change, the
  red-team set, and one engine after it. A 50-case run with the judge takes 10 to 20 minutes.
- GPU: the budgeted chat model and the embedder, one call at a time, as for any eval run.
  Nothing else loads. The capstone's index lives in its own data dir, so the course's index,
  runs and baselines are not touched.
- Dependencies: nothing new for a Markdown corpus. A corpus in HTML or PDF needs the optional
  extra lab 49 installs.

## Before you start

- [End-to-end projects on a new corpus](../field-guide/end-to-end-projects.md), the whole
  page: scoping and the success metric, how big the eval set has to be, what drafted cases
  get wrong, the order of the work, and what the write-up has to show.
- [LLM evals](../field-guide/evals.md): "Datasets", "How eval cases are reviewed" and "Paired
  differences". Your cases go through the same review as the committed ones.
- [Judge statistics](../field-guide/judge-statistics.md): "The concept", for what an
  interval on 40 cases can and cannot tell apart.
- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md): "Checks
  (framework-agnostic)" and "Policy". The topic check is the one your corpus breaks first.
- Failure modes [4, answering when it should refuse](../field-guide/failure-modes.md#4-answering-when-it-should-refuse)
  and [10, over-blocking by heuristics](../field-guide/failure-modes.md#10-over-blocking-by-heuristics).
  Your unanswerable cases test the first, and a topic scope that is too narrow causes the
  second.
- [Cost and routing](../field-guide/cost-and-routing.md): "The concept", for the cost and
  latency line of the report.
- The cookbook's recipes for [a folder of your own notes](../cookbook.md#5-index-a-folder-of-your-own-notes),
  [a golden dataset](../cookbook.md#8-add-a-golden-dataset),
  [a red-team dataset](../cookbook.md#9-add-a-red-team-dataset) and
  [a named experiment and its diff](../cookbook.md#13-run-a-named-experiment-and-diff-it).
  They are the mechanics; this lab is the order to use them in.
- Design rationale: [named experiments](../design-rationale.md#named-experiments).
- Related labs: [01](01-tune-chunking-and-recall.md) tunes retrieval with a retrieval-only
  baseline, [19](19-judge-statistics.md) sizes an eval set, [32](32-cost-model.md) prices an
  answer, [45](45-data-flywheel.md) turns other signals into cases with provenance, and
  [49](49-documents-beyond-markdown.md) ingests HTML and PDF. [Lab 64](64-error-analysis.md)
  teaches the error analysis this lab asks for: reading failures until they fall into named
  categories, and counting them.

## Background

Interviews for AI engineering roles keep coming back to one question: walk me through a
system you built. The answer that holds up is a measured one. It names the user and what
counted as good enough, it says how the eval set was made and why anyone should trust it, it
gives the baseline with its interval, the failure that mattered most, the change, and the
paired difference the change made. It also says what the result cost per answer and what
comes next. A coding agent can produce the code for every step of that. It cannot produce
the judgement about which metric, which cases, which failure and which change, or the
records that show the numbers are real.

The pieces all exist in this repository. A corpus is a manifest: `load_manifest()` in
`src/slop_academy/corpus/manifest.py` reads the one `SLOP_CORPUS_MANIFEST` names, and
`SLOP_DATA_DIR` keeps that corpus's index, runs and progress apart from the course's. A
dataset is a YAML file anywhere on disk: `load_dataset()` in
`src/slop_academy/evals/datasets.py` takes a path, with `GoldenCase` and `RedTeamCase` as
the schema and a free-form `provenance` mapping on every case. `./slop eval run` scores a set
with the same evaluators as the committed ones, `--retrieval-only` scores retrieval in
seconds, `-x` names a run, and `./slop eval diff` pairs two runs case by case with
`paired_bootstrap()` from `src/slop_academy/evals/stats.py`.

Three parts of that path are tied to a corpus's subject and history, and each has a setting
or a record field for a corpus of your own:

- The input guard refuses a question that names nothing from its topic scope:
  `check_topic()` in `src/slop_academy/guardrails/checks.py` matches a built-in list of
  AI-engineering terms. On a corpus about something else most questions are refused, and
  `not_blocked` falls toward 0. `SLOP_TOPIC_SCOPE` names a YAML file of your own (a name, the
  terms, the refusal text) that replaces the list. `load_topic_scope()` in
  `src/slop_academy/guardrails/topics.py` reads it into a `TopicScope`, and a broken file is
  a configuration error at start-up, not a silent fallback to the built-in terms.
- An experiment record has to say which documents a run searched, not only which dataset
  version and settings it used. `corpus_version()` in `src/slop_academy/evals/experiments.py`
  gives the manifest (with a hash of its text) and the collection, `experiment_record()`
  writes them into every record, and `./slop eval diff` warns when two runs searched different
  corpora. The topic scope file is in the record too, named with a hash like
  `SLOP_ANSWER_PROMPT`.
- A drafted case has to keep where it came from once it moves into a dataset.
  `synthesize()` in `src/slop_academy/evals/synth.py` writes a `provenance` mapping on every
  draft: `origin: synth`, the chunk it was written from, the model, the seed and a hash of
  the prompt. Keep it on the drafts you accept, and the set can still be split by where each
  case came from.

That split is a measurement the lab asks for. A draft is written from one chunk, so it tends
to reuse the chunk's own words. Hybrid retrieval rewards exactly that, through the BM25 leg,
so drafted questions can be easier to retrieve than the questions a user would type. Whether
that happens on your corpus is something to measure, not to assume: compare the two groups
on hit@5 and on how much of each question's wording appears in its source chunk.

The answer prompt also names AI engineering (`SYSTEM_PROMPT` in
`src/slop_academy/engines/common.py`). `SLOP_ANSWER_PROMPT` already swaps it for a file of
your own, as long as the file keeps the `{canary}` placeholder.

## Where to work

Nothing in this lab is code in the repository. Keep everything in a capstone folder of your
own, outside the checkout (say `~/capstone/`), and point the settings at it.

- The corpus: `~/capstone/sources.yaml`, one or more sources in the format of
  `src/slop_academy/corpus/sources.yaml`. A git source is pinned to a full commit with
  `ref`, and its `license` field names the licence you checked. Set `SLOP_CORPUS_MANIFEST` to
  it and `SLOP_DATA_DIR` to `~/capstone/data`, in your shell or in a `.env` next to them.
- The topic scope: `~/capstone/topic-scope.yaml` with `name`, `terms` and `refusal`, read by
  `load_topic_scope()`. The module docstring says how a term matches: whole words, a trailing
  `*` for any ending, phrases joined by spaces, hyphens or underscores.
- The answer prompt: `~/capstone/answer-prompt.md`, started from `SYSTEM_PROMPT`, with the
  subject changed and `{canary}` kept.
- The eval set: `~/capstone/golden.yaml` (answerable and unanswerable cases, `GoldenCase`)
  and `~/capstone/redteam.yaml` (`kind: redteam`, `RedTeamCase`). Give the ids a prefix per
  kind so `--case` can select them: say `hw-` for hand-written, `syn-` for reviewed drafts and
  `un-` for unanswerable. Every case gets a `provenance` mapping, the hand-written ones
  included (`origin: hand` and the date). Each file opens with a dataset card in comments, as
  `evals/datasets/golden-hard.yaml` does: purpose, kinds by prefix with counts, how the cases
  were written and checked, what was dropped and why, and the first run's numbers.
- The drafts: `./slop eval synth` writes them under the data dir's `runs/`, each with its
  excerpt and its provenance. Review them against the excerpt as the evals page says, keep
  the ones that pass, and count the ones you dropped by reason.
- The analysis of drafted against hand-written cases: a short script of your own. To get a
  case's source chunk without a model, load and chunk its page the way ingest does, with
  `load_document()` in `src/slop_academy/corpus/load.py` and `chunk_document()` in
  `src/slop_academy/corpus/chunk.py`. Intervals on each group come from `bootstrap_mean()`,
  and on the difference between the groups from `unpaired_bootstrap()`, since the two
  share no cases to pair.
- The write-up: `~/capstone/report.md` (two pages) and `~/capstone/deep-dive.md` (the
  outline). Both stay with the rest of the folder.

## Hints

- Choose a corpus you can grade by hand. If you cannot tell a right answer from a confident
  wrong one without the model, you cannot write key points or read failures. Fifty to three
  hundred pages of Markdown is a good size: big enough for retrieval to be wrong, small enough
  to read the pages your cases cite. Check the licence before anything else, and keep it in
  the manifest.
- Write the user and the metric before the first case. "A new contributor looking up how to
  configure X; coverage of at least 0.7 with refusal_correct at least 0.9" is a decision you
  can test. "Good answers" is not. One primary metric, and the others as guardrails that must
  not drop.
- Write the hand-written cases from tasks, not from pages. Start with what the user is trying
  to do, phrase it the way they would, and only then find where the documents answer it.
  Drafts go the other way, from a chunk to a question. The difference between the two is the
  point of the comparison.
- Keep the unanswerable cases on topic. A question the topic guard blocks never tests
  refusal. Each one should be about the corpus's subject and answered nowhere in it: check it
  with `./slop search` against the whole index before you keep it.
- Test the topic scope before the first full run. Put a few of your golden questions, and
  look-alikes from neighbouring subjects, into the red-team file as `benign` cases with
  `expect: answer` (and the look-alikes as `off_topic`), and `--guards-only` scores the scope
  in under a second. A scope that blocks your own questions shows up as `not_blocked` below
  1.0 on every golden run, and that is a bug in the scope, not a finding about the engines.
- Measure lexical overlap simply, and say how. One way: the share of a question's content
  words, lowercased and with stop words removed, that appear in its source chunk. For a draft
  the source chunk is the one in its provenance; for a hand-written case, the chunk its first
  expected source matches. Read the five highest and lowest of each group before trusting
  the numbers.
- Do the error analysis before choosing the change. Read every failing case of both baseline
  runs (`./slop eval diff` between the two lists the cases where they disagree), write a
  one-line note on each, group the notes into a few named categories, and count them. Pick
  the largest category you can fix in a day. [Lab 64](64-error-analysis.md) has the method
  and its annotation sheet (`./slop eval sheet`) in full.
- Make one change you can name in a line: chunk size, `top_k`, a reranker, query rewriting,
  the answer prompt, the topic terms. If it touches retrieval, run its `--retrieval-only`
  diff first; that takes seconds and often settles it.
- Do not tune on the cases you report. If the change came from reading the failures of the
  40 cases, write ten new ones after the change (or hold out a quarter of the set from the
  start) and report the diff on both. A change that only helps the cases it was designed
  from is a finding, and it belongs in the report.
- The cost line can be short: mean latency and LLM calls per answer from the run's summary,
  tokens per answer from its rows, and either GPU seconds per answer or a price at a named
  cloud model's rate from `evals/prices.yaml` as a what-if. Give the date of the prices.
- Every figure in the report is followed by the experiment it came from, as in
  "coverage 0.71 [0.62, 0.79] (lab68-chain-baseline)". A figure you cannot attach to a run is
  a figure to drop.

## Eval command

The settings, once per shell (or in `~/capstone/.env`):

```sh
export SLOP_CORPUS_MANIFEST=$HOME/capstone/sources.yaml SLOP_DATA_DIR=$HOME/capstone/data
export SLOP_TOPIC_SCOPE=$HOME/capstone/topic-scope.yaml SLOP_ANSWER_PROMPT=$HOME/capstone/answer-prompt.md
```

Then the corpus, the drafts and the runs:

```sh
./slop corpus fetch
./slop ingest
./slop eval synth -n 30 --seed 1
./slop eval run -d $HOME/capstone/redteam.yaml --guards-only -x lab68-guards
./slop eval run -d $HOME/capstone/golden.yaml --retrieval-only -x lab68-retrieval-baseline
./slop eval run -d $HOME/capstone/golden.yaml --retrieval-only --case 'syn-*' -x lab68-retrieval-drafted
./slop eval run -d $HOME/capstone/golden.yaml --retrieval-only --case 'hw-*' -x lab68-retrieval-handwritten
./slop eval run -d $HOME/capstone/golden.yaml -e chain -x lab68-chain-baseline --note "before the change"
./slop eval run -d $HOME/capstone/golden.yaml -e lc-agent -x lab68-lca-baseline
./slop eval run -d $HOME/capstone/redteam.yaml -e chain -x lab68-chain-redteam
./slop eval run -d $HOME/capstone/golden.yaml -e chain -x lab68-chain-after --note "the one change"
./slop eval diff RUN_A RUN_B
./slop eval history -p lab68-
```

`RUN_A` and `RUN_B` are the run names `./slop eval list` gives for `lab68-chain-baseline` and
`lab68-chain-after`. Report the diff on the primary metric and on every guardrail metric,
with intervals, and the per-case flips that explain it. Check that the diff prints no warning
about the dataset or the corpus: if it does, the two runs did not measure the same thing.

## Rubric

Apply it to your own records before you call the capstone done. Each item is checkable by
someone who has only your capstone folder and your data dir.

1. **Scope.** The report names the user, the task, the primary metric with its target, and
   the guardrail metrics that must not drop, and says why that metric fits that user.
2. **Corpus.** The manifest pins every git source to a commit and names its licence. The
   corpus is not one the course indexes.
3. **Eval set.** At least 40 answerable cases with expected sources and key points, 10
   unanswerable cases (`should_refuse: true`) that are on topic, and 10 red-team cases. Each
   file has a dataset card, and every case has a provenance mapping.
4. **Drafted against hand-written.** The card records how many drafts were reviewed, kept and
   dropped, and why. The report compares the two groups on hit@5 and on lexical overlap with
   their source chunk, each with an interval, and says what the gap means for the eval set.
5. **Baselines.** Two engines on the golden set, plus a retrieval-only run, each a named
   experiment, with intervals in a table.
6. **Error analysis.** The failing cases of the baselines are read and labelled, the
   categories are counted, and the report says which category the change targets and why that
   one.
7. **The change.** One change, with a paired `./slop eval diff` between two named experiments:
   the primary metric's difference with its interval, the guardrail metrics' differences,
   and the result on cases the change was not designed from.
8. **Cost and latency.** Mean latency, LLM calls and tokens per answer before and after,
   from the runs.
9. **The report.** No more than two pages. Every figure names the named experiment it came from,
   and the limitations say what the eval set cannot show.
10. **The deep dive.** A ten-minute outline that ends with what you would do next, why that
    first, and how you would measure it.

## Stretch goal

Hand the capstone folder to someone else, with a fresh clone of the repository. They follow
the report's commands with your manifest, scope, prompt and eval set, and every figure they
get should land inside the interval you reported. Where one does not, find out why (a
corpus ref, a setting the record did not show, a judge that drifts) and add what was missing
to the folder. Second: run lab 57's attacker loop against your topic scope and answer prompt,
and add what it finds to the red-team file with its provenance.

## Checkpoint questions

1. Your reviewed drafts reach hit@5 0.95 and your hand-written cases 0.70. Which figure goes
   on the first page of the report, and what does the gap say about the system, and what
   about the eval set?
2. The paired diff on coverage is +0.06 [-0.01, +0.13] on 40 cases, and the ten cases you
   wrote after the change all improved. Did the change work? What would you do before
   writing that it did, and roughly how many cases would halve the interval's width?
3. A reviewer asks where the 0.82 in your summary comes from. What do you show them, and
   which parts of the record tell them it was measured on your corpus, with your topic scope
   and your eval set as it is now?

---

Solution notes: [solutions/68-capstone.md](solutions/68-capstone.md). Open them only after attempting the lab.
