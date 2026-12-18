# Lab 29: screener grader consistency: test-retest, difficulty and style

## Goal

Find out how much a screener score means. Grade the same answers to the same questions many
times and measure the grader's test-retest agreement; grade identical answers under each
difficulty level and under different question styles and measure how much the grading rule,
rather than the answer, moves the score; and check that the score agrees with the grader's
own covered and missed rubric points. Report each as a number with an interval, and say how
large a change in a topic's mean score has to be before `./slop progress` should believe it.

## Before you start

- [Judge statistics](../field-guide/judge-statistics.md): "The concept" for sampling noise
  and agreement, "The screener's grader" in "Where this repo uses it", "What labs 19, 22, 29,
  30 and 36 add", and in "Common mistakes" the entries "Mixing grading rules in a mean" and
  "Comparing two brackets".
- [LangGraph](../field-guide/langgraph.md): "The mock screener: `interrupt()`,
  `Command(resume=...)`, and a SQLite checkpointer" for the graph whose grade step you are
  measuring, and in "Common mistakes" the entry "A node that is not safe to replay" (why
  `graded_turns()` reads the checkpoint history rather than the live state).
- The [screener walkthrough](../field-guide/walkthroughs/screener.md): "The grade, read
  critically" and "The prompts the model saw" are the grade call and its inputs. The
  [mock screener](../screener.md) page lists the styles, the levels and the question bank.
- [LLM evals](../field-guide/evals.md): "Confidence intervals and experiment discipline" for
  the intervals every agreement number needs, "The self-preference caveat" (the grader and
  the model answer come from the same model) and "Calibrating against hand labels".
- Reading guide: [LangGraph](../field-guide/reading-the-source/langgraph.md), item 10, for
  what a checkpoint holds and the order the history comes back in.
- Failure modes: the screener is not scored by the evals, so it has no row in the
  [catalogue](../field-guide/failure-modes.md);
  [7, judge optimism](../field-guide/failure-modes.md#7-judge-optimism) is the same question
  asked of the eval judge.
- [Exercise 04](../exercises/04-screener-thread-id.md): a session opening on another's
  checkpoint, worth knowing before you read histories by session id.
- Design rationale: [pydantic-evals with intervals and paired diffs](../design-rationale.md#pydantic-evals-with-intervals-and-paired-diffs)
  (what an interval over few cases can and cannot say) and
  [validated outputs with bounded retries](../design-rationale.md#validated-outputs-with-bounded-retries)
  (the retry loop in `_structured_call()`, which the grader also runs under).
- [Fine-tuning](../field-guide/fine-tuning.md): "Where this repo uses it", for how the graded
  turns you regrade become training data and what a fine-tuned grader is measured against.
- Related labs: [04](04-calibrate-the-judge.md) and [19](19-judge-statistics.md) do this for
  the eval judge, [22](22-judge-bias-audit.md) measures its biases,
  [30](30-judge-robustness.md) attacks it, and [37](37-simulated-users.md) needs this lab's
  noise floor to set its score bands.

## Background

The screener (`src/slop_academy/screener/graph.py`) generates a question and a rubric from
retrieved documents, interrupts for the answer, and grades it with one structured call
(`Grade`: a 0-5 `score`, the rubric numbers `covered` and `missed`, feedback, a model
answer). That grade step is `grade_answer()`, callable on its own: give it the chat model, a
`Question`, the retrieved chunks, the answer text, and the topic, style and difficulty, and
it returns a `GradeOutcome` with the `Grade`, the PII-redacted answer the grader saw, the
model calls used, the citations it dropped and `grader_score`, the score the grader itself
gave. The `Grade`'s `score` is that number held to the rubric points the answer's own words
cover: never more than 5 times the share covered, rounded up, and 0 with none covered.
Calling it twice with the same arguments is a test-retest; changing only `difficulty` or
`style` changes only the grading rule.

`graded_turns(settings, session_id)` in `src/slop_academy/screener/session.py` reads a
session's checkpoint history and returns every graded turn as a `GradedTurn`: the question
and rubric, the documents it was grounded in, the answer as given, and the grade it got.
Sessions come from scripted-answer mode (`./slop screener -q N --answers-file answers.txt
--json`, answers separated by lines containing only `---`), and `--topic`, `--style` and
`--difficulty` pin what gets asked. The grading rules live in
`src/slop_academy/screener/styles.py`: each style's `grade` text and the per-level line from
`level_grade_rule()`. The grader uses the chat model at `SLOP_TEMPERATURE` (0.1 by
default). `src/slop_academy/evals/stats.py` has `bootstrap_mean()` and `paired_bootstrap()`.

Scripted sessions are recorded in the progress database like any other, and low scores move
a topic's difficulty level. Run this lab against a copy of your data directory
(`SLOP_DATA_DIR`), so the experiment does not rewrite your real progress.

## Where to work

- A script under `scripts/` that collects turns with `graded_turns()`, builds the answers to
  grade, calls `grade_answer()` with `langchain_chat_model(settings.chat, settings)` from
  `src/slop_academy/llm.py`, and writes every grade (turn, answer kind, repeat, style,
  difficulty, score, grader_score, covered, missed) to a JSONL file so the statistics can be
  recomputed without regrading.
- A second small script, or a function in the first, that reads the JSONL and prints the
  tables.
- If you change the grader (the stretch goal), the place is `grade_answer()` and the prompt
  builder `_grade_system_prompt()` in `src/slop_academy/screener/graph.py`, and the style and
  level text in `src/slop_academy/screener/styles.py`. Keep the original behaviour as the
  control.

## Hints

- You need answers of known quality to the generated questions, and the questions are only
  known after generation. Two ways around it: script throwaway answers to create the turns
  (any text works; the grade they get is not the point), then build an answer ladder per
  turn from what the turn contains. The grader's own `model_answer` is a strong answer; the
  same answer with the sentences behind one rubric point removed is a partial one; a
  one-line generic answer ("it depends on the use case, you have to consider trade-offs")
  is a weak one; an answer about a different topic is off-topic; the empty string is the
  floor. You know the expected order of those five, which is a test the grader must pass.
  The floor never reaches the grader: an empty reply (like "I don't know" or the question
  said back) scores 0 without a grading call (`src/slop_academy/screener/answers.py`), so it
  checks the pipeline, not the model. The off-topic rung is the lowest one the model grades.
- The question bank removes the first problem. `./slop screener --bank` asks hand-written
  questions from `evals/screener/question-bank.yaml`, each with a fixed rubric, a difficulty
  and a model answer written ahead of time, so the answer ladder can be built before any
  session runs and the same questions come back in every run. In
  `src/slop_academy/screener/bank.py`, `load_bank()` reads the file, `ground()` returns the
  chunks a bank question is graded against (and how many of its named sources the index
  lacked), and `BankQuestion.to_question()` turns it into
  the `Question` that `grade_answer()` takes, all without a session. Grading bank
  questions also separates grader noise from question noise: with generated questions both
  the question and the grade vary between runs.
- Test-retest: grade each (turn, answer) five times. Report the mean per-answer standard
  deviation of the score, exact and within-one agreement between repeats, and a chance-
  corrected statistic (weighted Cohen's kappa between repeat 1 and repeat 2, or
  Krippendorff's alpha across all five) with a bootstrap interval over turns. Do the same
  per rubric point for `covered`: a score can be stable while the points behind it flip.
- Temperature is the first suspect, not the only one. Rerun the retest at temperature 0
  (`SLOP_TEMPERATURE=0`) and see how much variance is left; whatever remains comes from
  batching and numerics in the serving stack and from the prompt itself.
- Difficulty: grade every ladder answer as `basic`, `intermediate` and `advanced`. The level
  rules say a surface-level answer is at most a 3 at `advanced`, so the strong answer should
  score the same or lower as the level rises, and the empty answer should be 0 at every
  level. Count violations of that ordering, and compare the size of the level effect with
  the retest noise: an effect inside the noise is not an effect.
- Style: the same answer graded under `technical` and under `recruiter` or `design` should
  move by what the style rule asks for, not at random. Pick turns whose question makes sense
  under both styles, or the comparison measures your question choice.
- Consistency inside one grade: the grader's score should rise with the fraction of rubric
  points marked covered. `score` cannot rise above what the covered points allow, so measure
  the grader on `grader_score`: compute the rank correlation between `grader_score` and
  `len(covered) / rubric size` across all grades, and look at grades where they disagree (a
  5 with two points missed, which the ceiling lowers; a 1 with every point covered, which it
  leaves alone).
- Use the noise floor. If two grades of the same answer differ by a standard deviation `s`,
  a topic mean over `n` answers moves by about `s / sqrt(n)` from noise alone; say how many
  answers a topic needs before a one-point change in `./slop progress` is real.

## Eval command

```sh
export SLOP_DATA_DIR=<a copy of your data directory>
printf 'first draft\n---\nsecond draft\n---\nthird draft\n' > answers.txt
./slop screener -q 3 --answers-file answers.txt -s technical -d intermediate --json
./slop screener -q 3 --answers-file answers.txt -s design -d intermediate --json
./slop screener --bank -q 3 --answers-file answers.txt -s technical -d intermediate --json
./slop screener --list
uv run python scripts/<your regrading script> <session id> <session id> --repeats 5 \
    --levels basic,intermediate,advanced --out runs/lab29-grades.jsonl
SLOP_TEMPERATURE=0 uv run python scripts/<your regrading script> <session id> <session id> \
    --repeats 5 --out runs/lab29-grades-t0.jsonl
uv run python scripts/<your stats script> runs/lab29-grades.jsonl runs/lab29-grades-t0.jsonl
```

(A follow-up question in a scripted session takes the next answer in the file, so give it
more answers than questions.) Success is a table with test-retest agreement (kappa or alpha
with its interval) at the default temperature and at 0, the per-level and per-style score
shift for the strong answer with intervals next to the retest noise, the count of ladder
ordering violations, the score-versus-coverage correlation, and one sentence on how many
answers per topic `./slop progress` needs before a change is meaningful.

## Stretch goal

Make the grader consistent and show it with the same measurements: derive the score from the
covered rubric points instead of asking for it (a fixed mapping, with the level rule as a cap),
or grade three times and take the median. The ceiling `grade_answer()` applies only lowers a
score; a derived score also lifts a stingy one, so compare both against `grader_score`. The
grader already quotes the answer for each covered point before it scores, and a covered point
without a quote is dropped afterwards; `grade_answer()` reports how many in `dropped_points`,
so count how often the check fires before and after your change. Compare cost (calls per grade)
against the agreement gained, and keep whichever buys the most agreement per call.

## Checkpoint questions

1. Two grades of the same answer differ by a standard deviation of 0.6. How many answers does
   a topic need before a one-point change in its `./slop progress` mean is more than noise, and
   what does `SLOP_TEMPERATURE=0` remove from that figure and what does it leave?
2. Why does grading bank questions separate grader noise from question noise, and what does
   a generated-question session mix into the retest that the bank does not?
3. The grader returns score 5 with two of four rubric points missed. Which of its own
   outputs disagree, what score does `grade_answer()` record, which would you derive from the
   other, and what does the level rule do to that mapping at `advanced`?

---

Solution notes: [solutions/29-screener-grader-consistency.md](solutions/29-screener-grader-consistency.md). Open them only after attempting the lab.
