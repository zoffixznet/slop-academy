# Error analysis: from failing answers to a failure taxonomy and the evals it implies

## The concept

Error analysis is reading a sample of what your application actually produced, writing down
what went wrong in each output in your own words, grouping those notes into a small set of
failure categories, and counting them. The counts then decide the next move: which failure
to fix first, which ones the existing checks already catch, and which ones need an evaluator
of their own. It is the step between "we have an eval harness" and "we know what to measure".

The reason to do it by hand is that every generic metric measures what someone else decided
matters. A faithfulness score, a coverage score or an off-the-shelf "hallucination" metric
answers a question about the average answer; error analysis asks which specific things go
wrong in your application, on your data, with your model. Teams that skip it tend to build
evaluators for failures they imagined, miss the ones that dominate, and then trust dashboards
that move for reasons nobody can name. Hamel Husain and Shreya Shankar, whose course and
[evals FAQ](https://hamel.dev/blog/posts/evals-faq/why-is-error-analysis-so-important-in-llm-evals-and-how-is-it-performed.html)
made the method standard practice for LLM applications, put it first in the eval workflow for
that reason: evaluators come after the taxonomy, one per category worth tracking.

The vocabulary comes from qualitative research (grounded theory), where it is used to build
categories from interview transcripts rather than impose them.

### Open coding: one note per row

Take a sample of about 100 outputs, drawn at random from the traffic or the dataset you care
about: not the first 100 rows of a file, and not only the rows a check flagged. For each one,
read the question, the answer, the context the model saw and, where it helps, the trace. Then
write two things:

- **A judgement, pass or fail.** Binary, because a 1-to-5 scale invites a 3 for every answer
  you are unsure about, and the difference between a 3 and a 4 is not something two readers
  (or one reader on two days) agree on. "Would I ship this answer to a user?" is the test.
- **A note** in plain words: what is wrong, specifically, or why it is fine. "Quotes the
  LangGraph docs for a claim about ADK", "answers the 0.x API; the question asks about 1.x",
  "refuses although chunk 2 has the answer". Describe what you observe, not the fix you
  already have in mind: "needs a reranker" is a hypothesis; "the right page was retrieved at
  rank 5 and ignored" is a note.

When several things went wrong, note the first one in the pipeline. A retrieval miss that
leads to a refusal is a retrieval failure; labelling it a refusal failure sends the fix to the
wrong step. Write the note before you look at the evaluators' scores for the row, or the
scores will write it for you.

### Axial coding: from notes to a taxonomy

Once the notes exist, read them together and group them. Merge notes that describe the same
failure and would need the same fix; split a group whose members need different fixes. Five
to eight categories is the usual result on a hundred rows: fewer and the categories are too
broad to act on ("hallucination"), more and most hold two or three rows each. Give each
category a short name and a one-line definition precise enough for someone else to apply,
with a boundary case or two ("a quote from the right page that does not support the claim
counts here; a quote from the wrong page goes under wrong source"). An "other" group is
fine while it stays under about a tenth of the failures.

Then go back over every failing row and assign it its categories. A row may carry more than
one, so the counts can add up to more than the number of failing rows; say so when you report
them, or pick a primary label per row for the headline count.

### Counting, and when to stop reading

The count of each category, as a share of the rows read, is the output. It needs an interval
like any other rate: on 100 rows, a category that holds 15 of them is 0.15 with a 95%
interval of roughly 0.09 to 0.22, and one holding 3 is anywhere from 0 to about 0.07. Two
categories at 12 and 9 are not ranked by those numbers. Frequency is also not the only
weight: a rare failure that gives a user a wrong command to run can matter more than a common
one that makes answers wordy.

Keep reading until new categories stop appearing, which qualitative researchers call
saturation. Track how many rows since the last new category; when twenty or thirty rows in a
row fit the categories you have, more reading mostly refines the counts. A first pass usually
saturates well before a hundred rows on a narrow application and later on a broad one.

### From a category to a fix or an evaluator

Each category ends in one of three places:

- **It is already caught.** If most of a category's rows fail an existing assertion, the
  check exists; the work is the fix, and the existing metric shows it in a paired diff.
- **It is a specification gap.** The prompt, the rubric or the tool description never said
  what you expected ("cite the page the claim comes from", "refuse when the version asked
  about is not in the docs"). Fix the specification first; often the category shrinks to
  nothing and needs no evaluator.
- **It needs an evaluator.** The failure persists after the obvious fix, or it is one you
  must keep watching. Write the narrowest check that detects it: code when the property is
  mechanical (the quoted text is in the chunk, the answer names a version, the cited source
  is from the framework the question asks about), a judge with one binary question when it is
  not ("does this answer address the version the question asks about? yes or no").

An evaluator built this way is itself a classifier with a known target: your labels. Measure
it against them before trusting it, as recall (of the rows you labelled with the category,
how many it flags) and precision (of the rows it flags, how many you labelled), on rows you
did not look at while writing it.

A fix is measured the same way any change is: a run before and a run after on the same cases,
compared case by case. Run it twice, once on the rows you read (where the fix was designed,
so the gain is optimistic) and once on a sample you did not read.

### Agreement: you, yourself later, and a model

Labels are measurements, so they have a reliability. Three agreements are worth knowing:

- **Test-retest.** Relabel 30 of the rows a few days later without looking at your first
  labels, and compare. People's criteria move as they read: Shankar and others ("Who
  Validates the Validators?", 2024) found that graders refine what they count as a failure
  while grading, which they call criteria drift. Low self-agreement on a category means its
  definition is not yet a definition.
- **Between people**, when a second reader applies the same written categories. Many teams
  instead name one domain expert as the final arbiter and use a second reader only to test
  the definitions.
- **A model labeller**: an LLM that applies your categories to rows you have not read, so the
  counts can be taken over a whole run or over production traffic. It is an LLM judge with
  your taxonomy as its rubric, so it is validated like one, per category, against your
  labels on held-out rows.

Cohen's kappa, `(p_o - p_e) / (1 - p_e)` with `p_o` the observed agreement and `p_e` the
agreement two raters with the same label rates would reach by chance, is the usual number.
With several labels per row, compute it per category, each as a yes-or-no decision. For a
rare category kappa can be low while raw agreement is 95%, because chance agreement is
already high (the kappa paradox), so report the agreement, the kappa and the counts of each
kind of disagreement together. An interval comes from resampling rows, as for any other
statistic here.

## Where this repo uses it

**The rows.** Every `./slop eval run` writes `report.json` under `data/runs/<run>/`, one row
per case, built by `src/slop_academy/evals/runner.py:_summary_row`. A row holds what error
analysis needs to judge an answer without re-running it: the `question`, the `status`, the
`answer`, each citation's `quotes` with where the chunk came from, the `retrieved` sources in
rank order and their `retrieved_ids`, the guard `verdicts` and the `flagged` ones, the
`tool_log`, `retries`, token counts, the `scores` and pass/fail `assertions`, the evaluators'
`reasons` (the judge's explanation of its scores among them), and the `trace_id`. Answers
from `./slop ask` and the web Study screen are in the answer log, read by
`src/slop_academy/answer_log.py:read_answers`, with the same fields minus the scores. With
`SLOP_TRACING=phoenix`, each trace id opens in Phoenix
(`src/slop_academy/tracing.py:phoenix_trace_url`), which shows the prompt each model call
received.

**The sample.** `./slop eval run --sample 100 --sample-seed 1` runs 100 cases picked at random
instead of the first 100 (on golden, 80 of the first 100 are LangChain and LangGraph cases).
`src/slop_academy/evals/runner.py:sample_cases` ranks each case id by a hash of the seed and
the id and keeps the lowest, in dataset order. The same seed picks the same cases on any
machine, so the run after a fix pairs with the run before in `./slop eval diff`.
`--sample-offset 100` with the same seed takes the next 100 in that order instead, a held-out
sample that shares no case with the first. The report records the size, the seed and the
offset.

**The sheet.** `./slop eval sheet RUN` writes the run's rows to a YAML file under
`data/annotations/` for reading and annotating, built by
`src/slop_academy/evals/annotations.py:build_sheet` from `run_rows()` and, with `--answers N`,
`answer_rows()` for the newest logged answers. Each row adds what the dataset case expected
(reference answer, key points, expected sources) and leaves three fields to fill:
`judgement`, `note` and `labels`. Categories are declared once, under `categories`, with
their definitions. `--blind` leaves out the run's failed checks, scores and reasons, for the
first reading and for a retest; `--sample 30 --sample-seed 2` keeps a random subset of the
rows. `write_sheet()` never replaces a sheet that has annotations unless `--force` is given,
and `src/slop_academy/evals/annotations.py:read_sheet` loads a sheet back as an
`AnnotationSheet`, refusing a label that is not declared, a label on a row not judged `fail`,
a judgement other than `pass` or `fail`, and a repeated row id. The sheet holds no counts and
no agreement figures; those are yours to compute from it.

**What the existing checks can see.** The evaluators in
`src/slop_academy/evals/evaluators.py` and the judge decide what a category's rows already
fail:

| Check | Catches | Cannot see |
|---|---|---|
| `schema_valid` (`StructureChecks`) | no answer object after the retries, an errored case | anything about an answer that parsed |
| `citations_valid` (`StructureChecks`) | a cited id that was not retrieved, a quote not in its chunk | a real quote that does not support the claim |
| `refusal_correct`, `not_blocked` (`RefusalCorrect`) | refusing an answerable question, answering one marked `should_refuse`, a blocked golden question | an answer to a different question than the one asked |
| `hit@5`, `recall@5`, `mrr` (`RetrievalMetrics`) | the expected sources missing from the top results | whether the model used the right chunk it was given |
| `faithfulness`, `coverage` (`JudgeEvaluator`) | claims the excerpts do not support, key points the answer misses | whatever the judge itself is wrong about (lab 04 measures how often) |

A category none of these catches is where a new evaluator pays. Adding one is a pydantic-evals
`Evaluator` next to `StructureChecks`, appended to the list `_run_eval()` builds in
`src/slop_academy/evals/runner.py`, as [the cookbook's recipe](../cookbook.md#11-add-an-evaluator)
shows; its results then appear in every row, every summary and every `./slop eval diff`.

**The statistics.** `src/slop_academy/evals/stats.py:bootstrap_mean` gives a rate with its
interval (feed it a 0 or 1 per row for a category's share) and
`src/slop_academy/evals/stats.py:paired_bootstrap` the difference between two runs paired by
case. Cohen's kappa is not in the repository: lab 19 and lab 64 have you write it next to
them.

**A finished example.** [Failure modes seen in the evals](failure-modes.md) is a taxonomy
built this way from the runs this project recorded: thirteen modes, each with a real case, a
count and the check that catches it or misses it. Read it after you have built your own, not
before: it is an answer, and reading it first turns open coding into matching rows to its
headings. Lab 04 labels scores (did the judge get coverage right?), lab 45 turns user
feedback into eval cases, and lab 08 reads traces for one inefficiency; none of them asks why
answers fail. [Lab 64](../labs/64-error-analysis.md) is the whole loop on 100 rows of one run.

## Trade-offs and alternatives

**Derived categories against a generic metric suite.** RAGAS or DeepEval (lab 11) give
faithfulness, relevance and context metrics without reading anything, and they are useful as
a second opinion on the judge. They cannot tell you that a third of your failures are answers
about the wrong framework version, because nobody wrote that metric. Error analysis costs a
few hours of reading and produces the metrics your application needs; the generic suite costs
an install and measures the average case.

**Reading by hand against clustering with a model.** Embedding the notes and clustering them,
or asking a model to propose groups, is faster on thousands of notes. It is a tool for the
axial step on notes you wrote, not for the open coding: a model that writes the notes reports
what a model finds odd, which is not what your users find wrong. Read what it proposes as you
would a colleague's draft.

**A YAML sheet against an annotation tool.** A file in an editor needs nothing installed, is
easy to diff and to load into code, and shows the whole row at once. Trace tools (Phoenix,
Langfuse, Braintrust) and spreadsheets offer queues, keyboard shortcuts and several
annotators; teams that review every week usually build a small custom viewer that shows
exactly the fields their application needs. The method is the same; pick the tool that makes
reading a row take the least effort.

**One arbiter against several annotators.** One domain expert keeps the taxonomy consistent
and fast to change. Several annotators with adjudication give a measured inter-rater
agreement and catch one person's blind spots, at the cost of time spent reconciling labels.
A test-retest on 30 rows is the cheap middle ground for one person.

**Binary judgements against scales.** Pass or fail per row, with categories for the why, is
easier to apply consistently and easier to turn into an evaluator than a 1-to-5 score. A
scale carries more information only when its points are defined well enough that two readers
pick the same one.

## Common mistakes

- **Writing the categories before reading.** A list drawn up in advance (hallucination,
  toxicity, verbosity) turns the reading into sorting, and failures that fit no box get
  forced into the nearest one or dropped.
- **Reading only the rows a check failed.** The failures the checks miss are the ones error
  analysis is for. Read a random sample, passes included.
- **Notes that are fixes.** "Add a reranker" records a guess about a cause. Write what you
  saw; the fix comes after the counts.
- **Labelling the symptom downstream.** A refusal caused by a retrieval miss counted as a
  refusal problem sends the work to the prompt instead of to retrieval.
- **Reading with the scores in view.** A judge's 0.33 next to the answer anchors the note.
  Make the first pass on a blind sheet and look at the scores afterwards, when you check what
  the existing evaluators catch.
- **Changing a definition halfway without going back.** The rows labelled before the change
  were labelled against another taxonomy. Relabel them, or the counts mix two definitions.
- **Ranking categories by point estimates.** With 100 rows, 12 against 9 is no ranking.
  Report the intervals and weigh severity alongside frequency.
- **Measuring the fix only on the rows you read.** You designed the fix by looking at them,
  so they are a training set. Confirm on a held-out sample before you report the gain.
- **An evaluator for every category.** Most categories end in a fix, and some are already
  caught. Build evaluators for the persistent failures you must keep watching.
- **Trusting a model labeller on its overall agreement.** A labeller that matches you on 90%
  of rows can still miss most of one rare category. Check each category against your labels.

## How to debug it

- **A row you cannot write a note for.** Open its trace (`trace_url` in the sheet, with
  `SLOP_TRACING=phoenix`) to see the prompt the model received; run the question again with
  `./slop ask -e chain --context "..."` to list the chunks; `./slop search "..."` shows where the
  right chunk ranked. The failure is usually one step earlier than the answer.
- **Counts that add up to more than the failing rows.** Several labels per row. Count rows
  with at least one label for the failure rate, and per-category shares separately.
- **High agreement and a low kappa.** A rare category: chance agreement is near 1. Look at
  the disagreeing rows themselves, and report how many there were.
- **The model labeller disagrees with you on one category.** Read the disagreements side by
  side with the definition. The definition is usually ambiguous at the boundary, or it names
  something the model cannot see in what it was given (the retrieved chunks, the expected
  sources).
- **A fix that moved nothing.** `./slop eval diff` the two sampled runs and read the rows that
  changed status or score; check that the runs used the same `--sample`, `--sample-seed`
  and `--sample-offset` (the report header says) so they pair up at all.
- **Finding a category's rows in a report.** jq over `report.json`, for example
  `.cases[] | select(.assertions.citations_valid == false) | .id`, gives the rows an
  existing check failed, to set beside the rows you labelled.

## In production

The same loop runs on production traces instead of a dataset. Sample on a schedule (weekly is
common) and stratify: some at random, some from the rows users rated down, some from each
feature or customer segment that matters. Review the sample against the current taxonomy and
note anything that does not fit; new categories appear after a model swap, a new feature or a
change in who uses the product. The categories that matter become tracked metrics, measured
by code checks where they can be and by a validated model labeller over the whole traffic
where they cannot, and each one keeps the agreement figures it was validated with, re-checked
on fresh labels when the model or the prompt changes. Production traces carry user data:
review them under the same rules as the logs they come from, and redact before they leave
the system that holds them.

## Questions you should be able to answer

- **What does error analysis produce that a generic eval metric does not?** A list of the
  ways this application fails on its own data, with how often each happens. A generic metric
  scores a property someone chose in advance; the taxonomy shows which properties matter
  here, and therefore which evaluators are worth building.
- **What is the difference between open coding and axial coding?** Open coding is writing a
  free-text note on each output, in your own words, before any categories exist. Axial coding
  is grouping those notes into a small set of named, defined categories, then going back to
  assign every failing row to them.
- **Why sample at random instead of reading the rows a check flagged?** Because the failures
  the existing checks miss are the reason to read at all. A sample of flagged rows only
  rediscovers the checks, and it misstates how often each failure happens.
- **Why a binary pass or fail rather than a 1-to-5 score per row?** Two readers, or one reader
  twice, agree far more often on pass or fail than on adjacent points of a scale, and a
  binary judgement plus a category says what to fix. A scale is only useful when every point
  is defined.
- **A refusal happened because retrieval missed the right page. How do you label it, and
  why?** As a retrieval failure: label the first step that went wrong. Labelling the
  downstream symptom points the fix at the prompt, where it cannot help.
- **When do you stop reading rows?** At saturation: when the last twenty or thirty rows all
  fit the categories you already have. More rows after that refine the counts rather than
  change the taxonomy.
- **How do you decide whether a category needs a new evaluator?** Check whether its rows
  already fail an existing assertion, and whether it is a specification gap that a prompt or
  rubric change removes. Build an evaluator only for failures that persist and that you need
  to keep watching, as code when the property is mechanical and as a narrow binary judge
  question otherwise.
- **How do you know a new evaluator detects the category?** Treat it as a classifier against
  your labels: recall over the rows you labelled with the category and precision over the
  rows it flags, measured on rows you did not use to write it.
- **Why can Cohen's kappa be low when raw agreement is 95%?** Kappa subtracts the agreement
  expected by chance, and for a rare category two raters who both say "no" almost always
  agree by chance. Report raw agreement, kappa and the disagreement counts together.
- **What is criteria drift and how does a test-retest show it?** Annotators change what they
  count as a failure while they read. Relabelling a sample blind some days later and
  computing kappa against the first labels shows which category definitions moved.
- **Your fix removed most of the top category on the 100 rows you read. Why is that not yet
  the result?** Those rows shaped the fix, so the gain on them is optimistic. Run the same
  change on a held-out sample (the same seed with `--sample-offset 100`, which shares no case
  with the rows you read) and report that paired diff too.
- **What does a model labeller add, and how is it validated?** It applies your written
  categories to rows nobody read, so the counts can cover a whole run or production traffic.
  It is a judge with your taxonomy as its rubric, so it is checked per category against hand
  labels on held-out rows before its counts are believed.
- **How do `--sample` and `--sample-seed` keep a before and after run comparable?** The sample
  depends only on the seed, the offset and the case ids, so two runs with the same size, seed
  and offset contain the same cases, and `./slop eval diff` pairs them case by case.
