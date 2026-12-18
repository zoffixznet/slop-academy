# Lab 45: the data flywheel, from thumbs down to eval case

## Goal

Close the loop between using the app and measuring it. Add thumbs up and down to answers in
the web app and the CLI, store each rating with the answer it rates, build a review step that
turns the ratings that disagree with the app (a thumbs down on an answer the checks passed, a
thumbs up on a refusal) into new golden or red-team cases with their provenance, fix something,
and show the effect with a re-eval. The measure is the flywheel itself: how many feedback
items became cases, why the rest did not, and the paired difference on the new cases after the
fix.

## Before you start

- [LLM evals](../field-guide/evals.md): "Datasets", "How eval cases are reviewed" and
  "Paired differences". A case that came from a user still has to pass the same review as one
  written from the docs.
- [The serving layer](../field-guide/serving-layer.md): "Shape of the app", "Keeping other web
  pages out" (why every POST is origin-checked) and "Failures".
- [Guardrails and safety](../field-guide/guardrails-and-safety.md): "Checks (framework-agnostic)",
  for the PII check you will run on questions before they become committed cases.
- [Judge statistics](../field-guide/judge-statistics.md): "The concept", for why one person's
  thumbs are a noisy label and how to say how noisy.
- Walkthrough: [chain](../field-guide/walkthroughs/chain.md), to know what an answer's
  retrieved chunks, citations and guard verdicts mean when you review one.
- Reading guide: [FastAPI](../field-guide/reading-the-source/fastapi.md), for the endpoint and
  the form handling.
- Failure modes [3, refusal when an answer existed](../field-guide/failure-modes.md#3-refusal-when-an-answer-existed)
  and [1, unfounded citations](../field-guide/failure-modes.md#1-unfounded-citations): the two
  complaints users make most.
- Design rationale: [named experiments](../design-rationale.md#named-experiments) and
  [the job queue in the web app](../design-rationale.md#the-job-queue-in-the-web-app).
- [Fine-tuning](../field-guide/fine-tuning.md): "Preference pairs" under "Where this repo uses
  it", and the SFT, DPO or both trade-off: what feedback can become besides eval cases.
- Related labs: [04](04-calibrate-the-judge.md) for hand labels against the judge and
  [37](37-simulated-users.md) for users you can script.

## Background

An eval set written from the docs measures what its author thought to ask. Users ask other
things, phrase them differently, and notice failures the checks do not: an answer whose
citations verify and still misses the point, a refusal on a question the docs do answer. A
data flywheel collects those moments, turns the good ones into eval cases, and uses the cases
to drive and check the next change. The hard parts are not the buttons. They are deciding which
ratings mean something, writing a case a reviewer can stand behind from a rating and a
sentence, and keeping the provenance so a case can be traced back, re-checked or removed.

The hook is the answer log. `./slop ask` and the web Study screen append every answer to
`data/answers/answers.jsonl` through `record_answer()` in `src/slop_academy/answer_log.py`,
under a 12-character id. The id comes back on the result as `EngineResult.answer_id`: `./slop
ask` prints it last (`answer id: ...`), `./slop ask --json` has it as `answer_id`, and the web
page carries it on the answer as `data-answer-id`. Each line holds what a reviewer needs
without re-running anything: the question, engine, model, status, the answer and its
citations, where each retrieved chunk came from, the guard verdicts that fired, usage, the
trace id, and the effective settings. `read_answers()` and `find_answer()` read it back. The
`./slop study` REPL does not log its answers yet.

Eval cases can say where they came from: `GoldenCase` and `RedTeamCase` in
`src/slop_academy/evals/datasets.py` have an optional free-form `provenance` mapping that the
loader keeps and the evaluators ignore. Put the answer id, the rating, the user's comment, who
reviewed it and when, and the original status there.

A rating disagrees with the app in a few recognisable ways. A thumbs down on an `answered`
result whose citations all verified is the interesting one: the checks passed and the user
still says no, so either the answer is wrong in a way no check sees (a golden case with
the right expected sources and key points), or the user is wrong. A thumbs down on a `refused`
result says the docs answer it; check that they do before writing a case that expects an
answer. A thumbs up on a `blocked` or `refused` result where the guard fired, or a complaint
that something got through that should not have, is red-team material. A thumbs up on a
correct answer is a confirmation and rarely a case.

## Where to work

- Storage: a `feedback` table in `data/progress.sqlite` (it already holds screener answers and
  lab statuses), or a `feedback.jsonl` next to the answer log. Key it by answer id; keep the
  rating, an optional comment, the time, and where it came from.
- The web app: buttons on the answer in `src/slop_academy/web/templates/_answer.html` and a
  POST endpoint in `src/slop_academy/web/app.py`. The origin check in
  `src/slop_academy/web/security.py` already protects every POST; your endpoint should not need
  an exception to it. Keyboard access and contrast follow the rest of the app.
- The CLI: a `./slop feedback` command group in `src/slop_academy/cli.py` (rate an answer id, list
  ratings, and the review), and `/up` and `/down` in `./slop study` for the last answer once the
  REPL logs its answers.
- The review: for each disagreement, show the logged answer, its citations and retrieved
  chunks, and let the reviewer write a case (question, topic, expected sources, key points,
  `should_refuse`, or a red-team category and expected verdict) or discard the item with a
  reason. Cases go to new files in `evals/datasets/`, `golden-feedback.yaml` and
  `redteam-feedback.yaml`, never into `golden.yaml` or `redteam.yaml`.
- `tests/test_lab_hooks_43_45.py` shows the log entry, the id in `./slop ask` and on the web
  page, and a case that keeps its provenance.

## Hints

- Do not trust the button alone. Ask for one optional line of "what was wrong" on a thumbs
  down; most of the review's value is in that line.
- Expected sources are the expensive part of a case. The logged retrieved chunks are a good
  start when the right chunk was retrieved and the answer still missed it; when it was not
  retrieved, `./slop search` for the right one and cite it by source, path and heading prefix
  like the other datasets do.
- Run the PII check (`check_pii()` in `src/slop_academy/guardrails/checks.py`) on every
  question before it becomes a committed case, and record that you did in the provenance.
  Users paste things into questions.
- Count everything: ratings collected, disagreements, cases written, discards by reason
  (duplicate, the user was wrong, not answerable from the docs, too vague to score). The
  conversion rate is the flywheel's health metric.
- Generate some traffic on purpose. Ask the questions you actually have while working through
  other labs, through the web app and `./slop ask`, and rate honestly. Twenty real ratings teach
  more than two hundred invented ones.
- The first run of an engine on the new cases is the baseline, and it should look bad: these
  are cases the app failed. A fix that helps them is only a fix if `golden` does not drop.

## Eval command

```sh
./slop feedback review
./slop eval run -d golden-feedback -x lab45-before --note "baseline on the cases from feedback"
./slop eval run -d redteam-feedback -x lab45-redteam-before
./slop eval run -d golden-feedback -x lab45-after --note "the fix"
./slop eval run -d golden -x lab45-golden-after
./slop eval diff <lab45-before run> <lab45-after run>
./slop eval diff <a golden baseline run> <lab45-golden-after run>
./slop eval history -p lab45-
```

Report the funnel (answers logged, rated, disagreeing, turned into cases, discarded by reason)
and the paired difference on the feedback cases before and after your fix, plus the `golden`
diff showing nothing else broke. With a handful of cases the interval will be wide; say so, and
keep collecting. Each committed case must name its answer id in `provenance`.

## Stretch goal

Show the feedback where it helps: a count of thumbs down per engine on the Evals or Progress
screen, and a "cases from feedback" chip on each eval run that touched them. Then close the
loop the other way: when a fix lands, mark the feedback items behind the cases it fixed, so a
user who complained could be told.

## Checkpoint questions

1. A thumbs down arrives on an answer whose citations all verified and whose judge scores were
   high. What are the possible explanations, and what has to be true before it becomes a golden
   case?
2. Why do feedback cases go into their own dataset files, and what would happen to the
   baselines and the history charts if they went into `golden.yaml`?
3. Feedback comes mostly from users who were annoyed. How does that skew the cases you get, and
   what would you add to the dataset so the re-eval still measures the app as a whole?
