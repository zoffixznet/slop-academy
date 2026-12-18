# The mock screener

`./slop screener` (and the Screener screen in the web app) runs a practice interview: it picks a
topic and a question style, retrieves material for the topic, writes a question with a rubric
grounded in that material, grades your typed answer against the rubric, and records the score.
This page explains what it asks, how each kind of question is graded, how the grade is kept to
what you actually wrote, and how difficulty adapts to your answers.

## Topics

| Topic | What it covers | Code-reading questions usually come from |
|---|---|---|
| `langchain` | LCEL runnables, prompts, chat models, `with_structured_output`, `create_agent` | `src/slop_academy/engines/chain.py`, `src/slop_academy/engines/lc_agent.py` |
| `langgraph` | `StateGraph`, conditional edges, `interrupt()`, checkpointers | `src/slop_academy/engines/langgraph_rag.py`, `src/slop_academy/screener/graph.py` |
| `pydantic-ai` | agents, tools, dependency injection, output validators | `src/slop_academy/engines/pydantic_ai.py` |
| `adk` | Google ADK agents, callbacks, tools, Workflow graphs | `src/slop_academy/engines/adk/` |
| `rag` | chunking, hybrid search, reciprocal rank fusion, vector stores | `src/slop_academy/store/retriever.py`, `src/slop_academy/corpus/chunk.py` |
| `evals` | golden sets, LLM-as-judge, retrieval metrics | `src/slop_academy/evals/` |
| `structured-output` | schemas, validation retries, grounded citations | `src/slop_academy/citations.py`, the engines' retry loops |
| `guardrails` | prompt injection, PII redaction, canary tokens, output checks | `src/slop_academy/guardrails/` |
| `tracing` | OpenTelemetry spans, OpenInference, Phoenix, reading a trace | `src/slop_academy/tracing.py` |
| `vram` | VRAM budgets, KV cache, `num_ctx`, quantization, offload | `src/slop_academy/vram.py` |
| `mcp` | Model Context Protocol servers, clients, tools, transports | (none: no code-reading questions) |
| `multi-agent` | supervisors, subagents, handoffs, fan-out | (none) |
| `agent-memory` | short-term state, long-term stores, checkpointers | `src/slop_academy/screener/graph.py` |
| `streaming` | token and event streams, server-sent events | `src/slop_academy/engines/base.py`, `src/slop_academy/web/app.py` |
| `production` | timeouts, retries, error handling, token and cost tracking | `src/slop_academy/llm.py`, `src/slop_academy/web/jobs.py` |
| `judge-statistics` | sample sizes, bootstrap intervals, paired comparisons | `src/slop_academy/evals/stats.py` |

The topic bank lives in `src/slop_academy/screener/topics.py`. Each topic has a retrieval
query for documentation questions and, where the repository has its own implementation, a
second query made of identifiers for code-reading questions. Topics you have never been asked,
and topics with a low mean score, come up more often.

## Question styles

Each style has its own instructions for writing the question, for what its 3 to 5 rubric points
should name, and for how the grader judges an answer. They live in
`src/slop_academy/screener/styles.py`.

Every style but code-reading asks about the concept, the way an interviewer would, so its
question is written from concept material only: the framework documentation, the
[learning guides](learn/README.md), and the field guide's concept, trade-off and production
sections. The repository's own source code, its other pages and the field guide's "Where this
repo uses it" sections are left out, and so is any passage that names a repository path, a
`./slop` command, a setting, a lab, or a part of the study application (its engines, its
study agent, its search tool). The framework documentation, the field guide and the learning
guides are searched separately, and a passage much less similar to the topic than the best
match is dropped, so a topic the frameworks say nothing about is asked from the field guide
alone. When your index holds no concept material for a topic (a
partial ingest), the question is written from an ordinary search instead, still without source
code.

### recruiter

A conversational "tell me about a time you used..." question.

- **Rubric:** the specific mechanism used, why it was chosen, one trade-off or limitation, how
  the result was checked.
- **Grading:** concreteness (a real, specific example rather than marketing language), correct
  terminology, awareness of trade-offs. Skipping implementation detail is not penalized.

### technical

A direct question about how the technology works.

- **Rubric:** the facts a correct answer states: API or concept names, behavior, key
  conditions or defaults.
- **Grading:** correctness against the documentation. A wrong API name, wrong behavior or a
  missing key mechanism lowers the score.

### debugging

A short scenario of a misbehaving system with one piece of evidence (a log line, an error, a
trace with span names and timings, a metric that moved), then "what went wrong, and how would
you confirm and fix it?"

- **Rubric:** the root cause, the evidence that points to it, the fix, how to verify the fix.
- **Grading:** the answer has to reason from the evidence given. A different cause that is
  also consistent with the evidence, with a way to tell the two apart, earns most of the
  credit. A list of guesses without reasoning earns little.
- **How to answer:** name the most likely cause first and the clue that points to it, then the
  fix, then the check (a test, a metric, a trace to compare) that proves it worked.

### design

"Design Y under these constraints", with two or three explicit constraints (a VRAM or memory
budget, a latency target, a cost limit, an offline requirement, an accuracy bar).

- **Rubric:** the core components, how each constraint is met, the main trade-off accepted,
  how the design would be measured.
- **Grading:** judged against the stated constraints; ignoring or violating one loses most of
  the credit for it. There is no single right design: a different design that meets the
  constraints and names its trade-offs gets full credit.
- **How to answer:** restate the constraints, sketch the components, go through the
  constraints one by one, name what you gave up, and say what you would measure.

### code-reading

A question about a real function or class in this repository: what it does in a specific
case, why a branch is there, what happens on an edge case, what would break if it changed.

- **Grounding:** the question is written from the repository's own Python source, retrieved
  through the `repo` corpus source (chunked per function and class with line ranges). The
  question ends with a `Code:` line giving the file, line range and qualified name, so you can
  open the code. It needs the repository ingested (`./slop ingest` indexes it by default); when
  no code is indexed for the topic, the question falls back to a technical one (or, right after
  a technical question, to another documentation style).
- **Rubric:** the behaviors of that code a correct answer describes: control flow, the values
  or conditions that matter, the edge case asked about.
- **Grading:** against the code, not general knowledge. Describing behavior the code does not
  have, or missing the branch the question asks about, lowers the score.

## Difficulty

Every question is asked at one of three levels, and the grader is told which:

| Level | Question | What a 5 needs |
|---|---|---|
| `basic` | one core concept a newcomer must know | a short, correct answer covering the core idea |
| `intermediate` | how two parts interact, or one trade-off | the mechanism and at least one trade-off or interaction |
| `advanced` | failure modes, edge cases, behavior under load or error | precise mechanisms, the edge case and the reasoning; a correct but surface-level answer scores 3 at most |

By default (`--difficulty auto`) each topic has its own level, which starts at `intermediate`
and moves with your answers:

- two answers in a row scoring 4 or 5, at the topic's level or above, move it up one level;
- two answers in a row scoring 0 or 1, at the topic's level or below, move it down one level;
- a score of 2 or 3 resets both streaks, so one lucky or unlucky answer never moves the level.

`./slop progress` shows each topic's current level next to its scores, and a second table with
attempts and mean score per question style. `./slop progress --json` has the same data under
`levels` and `styles`.

## How an answer is graded

The grader is a language model, and a grader can be generous in ways that have nothing to do
with your answer. Four checks keep the score about what you wrote.

- **A reply that does not attempt the question scores 0 without a grading call.** That is an
  empty reply; "I don't know" in any of its forms ("idk", "no idea", "not sure", "dunno",
  "pass", "skip", "I give up", "never heard of it", "let me google that", "ask someone else",
  "no clue mate", in any case and with any punctuation; a word that is filler only in such a
  phrase, like "learned" in "I haven't learned this", still counts in "learned sparse
  vectors"); the question said back, even with a word swapped, misspelt or added (most of the
  question's words and next to nothing of your own, unless a word you added is a term from the
  rubric or the reference documents: the question said back in a sentence that ends in "BM25"
  is an answer); or a reply too short to cover anything:
  nothing the question did not already say, or a single word that is not a term of the subject.
  Two words are enough when one of them is yours ("cosine similarity" answers a question about
  similarity metrics), and one is enough when it is a term from the rubric or the reference
  documents the question is graded against ("BM25" to a question about keyword ranking
  functions). The feedback still shows what a strong answer covers and the sources it comes
  from (for a bank question, its hand-written model answer), so you know what to read before
  the topic comes back. "I don't know, but I think it..." followed by an attempt is graded as
  usual: a guess can earn credit.
- **The grader sees your answer on its own.** It arrives in a message of its own, between
  `<candidate_answer>` tags, apart from the rubric and the reference documents, and the grader
  is told that only those words count.
- **Every covered point needs a quote from your answer.** For each rubric point it counts as
  covered, the grade has to quote the words of your answer that cover it. A quote that is not
  in your answer (compared ignoring case, whitespace and punctuation), or that holds nothing
  but a phrase lifted from the question, does not count. Neither does a quote of all or nearly
  all of an answer longer than 20 words, unless it shares a word with the rubric point that the
  question did not already use: quoted whole, a long answer would count for every point alike,
  so the grader has to point at the part that covers each one. A shorter answer (one sentence,
  or "cosine similarity") can be quoted whole. A grade with a quote that does not count is sent
  back to the grader to fix, and a point still without a quote after the retries is moved to
  missed. The feedback names the points that were not counted.
- **The score follows the points covered.** It is never more than 5 times the share of rubric
  points still covered, rounded up: one point of three allows a 2, four of five a 4, all of
  them a 5, and an answer with no covered point scores 0. That holds whether the grader marked
  the other points missed itself or the quote check dropped them. Below that ceiling the
  grader's own score stands, so a complete answer the level rule holds to 3 stays a 3.

Each covered point is shown with the words it was credited for (`you said: "..."` in the
terminal, "You said:" in the web app), so you can check the grader's reading of your answer
yourself.

## Choosing what to practice

```bash
./slop screener                                        # everything, weighted toward weak spots
./slop screener --style debugging --style design       # only these styles
./slop screener --topic tracing --topic vram -q 5      # only these topics
./slop screener --style code-reading --difficulty advanced
./slop screener -q 2 --answers-file answers.txt --json # scripted answers, separated by ---
```

Your first session (no graded answer in your progress yet) starts at the basics: `basic`
technical questions on the four Level 1 topics, `rag`, `evals`, `structured-output` and
`guardrails`, and the screener says so when it starts. Whatever you choose yourself is kept:
`--topic`, `--style` or a fixed `--difficulty` replaces the matching default, and a scripted run
(`--answers-file`) gets exactly the options it was given. The web app opens a first session the
same way. From the second session on, nothing is filled in for you.

Within a session, the style changes from one question to the next (styles you have answered
less often, or less well, come up more). A session's restrictions are saved with it, so
`./slop screener --resume ID` keeps them. The web API takes the same options when starting a
session: `POST /api/screener/sessions` with `{"questions": 3, "topics": [...], "styles":
[...], "difficulty": "auto"}`, plus `"questions_from": "bank"` (or `"generate"`) to choose
where questions come from; without it the `SLOP_SCREENER_QUESTIONS` setting decides.

## The question bank

By default every question is written by the model from freshly retrieved material, so no two
sessions ask quite the same thing, but a question is only as good as the model that wrote it.
`evals/screener/question-bank.yaml` is the alternative: over 180 hand-written questions, at least
ten for each of the 16 topics, in all five styles and at all three difficulties, each with 3 to
5 rubric points, a difficulty and a model answer. Every field-guide page and every lab from 13
on grounds at least one of them, so a bank session also quizzes what those pages and labs
teach.

```bash
./slop screener --bank                                 # draw every question from the bank
./slop screener --bank --topic mcp --topic multi-agent # bank questions on these topics only
SLOP_SCREENER_QUESTIONS=bank ./slop screener           # make the bank the default
./slop screener --generate                             # generated questions, whatever the setting
```

`--bank` keeps everything else the same: topic and style weighting toward weak spots, the
session restrictions, difficulty, grading, follow-ups, progress and `--resume`. What changes:

- **No question-writing call.** The question and its rubric come from the file, so a bank
  question costs one model call (the grade) instead of two.
- **Difficulty is the question's own.** With `--difficulty auto` the screener asks for the
  topic's current level and takes the closest bank question; the level recorded in your
  progress is the one the question was written for.
- **No repeats until the bank runs out.** Within a topic and style the screener prefers the
  question you have answered least often (it counts your past answers to the same text in the
  progress database) and never repeats a question inside one session while another is left.
- **Grounding comes from the index.** Each question names its documents the way eval cases do
  (a corpus source, a path and a heading prefix, or a qualified name for code). Those chunks
  are looked up in your index and shown to the grader, plus the model answer as one more
  reference document. A document missing from your index (an older or partial ingest) is
  replaced by an ordinary search on the question, so re-run `./slop ingest` after updating the
  checkout to get the exact grounding.
- **The model answer in the feedback is the hand-written one**, not the grader's.

The bank is a plain YAML file, and `SLOP_QUESTION_BANK=/path/to/bank.yaml` points the screener
at your own. The format is documented at the top of the shipped file. The loader validates
every question when a bank session starts and names the question with the problem: unknown
topic, style or difficulty, fewer than 3 or more than 5 rubric points, a rubric point citing a
source that does not exist, duplicate ids, or a code-reading question without a Python source
named in its prompt. Fixed questions are also what lab 29 needs: the same question asked again
is a direct test of how consistently the grader scores it.

## Older sessions and progress data

Progress databases and saved sessions from before question styles and difficulty existed keep
working. The progress database gains its new columns the first time it is opened. Answers with
no recorded difficulty count as `intermediate` when the topic levels are worked out, and
sessions saved without restrictions draw from every topic and style when resumed. Sessions
saved before the question bank existed keep generating their questions.
