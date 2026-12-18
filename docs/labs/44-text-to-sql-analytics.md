# Lab 44: text-to-SQL over your own experiments and progress

## Goal

Answer questions about your own work in plain English: "which engine improved most on
golden-hard?", "which golden cases keep failing the citation check?", "which screener topic is
my weakest?". Build a `./slop analytics` command (or a web screen) that turns the question into
one SQL query over your eval runs and screener progress, runs it behind guardrails a hostile
question cannot get past (a read-only connection, an allow-list of tables, validation of the
query, a limit on the result), and shows the rows, the query and a one-line answer. Measure it
on the question set that ships with this lab.

## Before you start

- [Structured output](../field-guide/structured-output.md): "Where this repo uses it" and
  "Common mistakes". The query is a structured output that is also executed, so a malformed
  one costs a retry and a wrong one costs a wrong answer that looks right.
- [Guardrails and safety](../field-guide/guardrails-and-safety.md): "The concept", "Design
  trade-offs and alternatives" and "In production". A model that writes SQL is a tool with
  arguments the user controls.
- [Tool protocols](../field-guide/tool-protocols.md), for the retry loop when a query fails.
- [LLM evals](../field-guide/evals.md): "Experiment records, `slop eval list` and `slop eval
  diff`", for what the `runs` table holds and how the records are written.
- Reading guides: [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md) (output
  validators and `ModelRetry`) or [LangChain](../field-guide/reading-the-source/langchain.md)
  (`with_structured_output`), whichever you build the generator with.
- Failure modes [6, malformed structured output after retries](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries)
  and [8, prompt-injection misses](../field-guide/failure-modes.md#8-prompt-injection-misses).
- Design rationale: [validated outputs with bounded retries](../design-rationale.md#validated-outputs-with-bounded-retries)
  and [named experiments](../design-rationale.md#named-experiments).
- Related labs: [21](21-structured-output-modes.md) for output modes and
  [26](26-tool-calling-reliability.md) for how often a small model gets a tool call right.

## Background

The data is already on disk, just not in one place. Every eval run is a directory under
`data/runs` with a `report.json` (or a `compare.json` holding one result per engine) and an
`experiment.json` record; screener answers, sessions and lab statuses are tables in
`data/progress.sqlite`. `build_analytics_db()` in `src/slop_academy/analytics.py` copies both
into one SQLite file, `data/analytics.sqlite`, with seven tables: `runs` (one row per result,
with its experiment name, git state, engine, dataset and models), `metrics` (each aggregate with
its interval), `case_results` and `case_scores` (every case of every result, and every per-case
metric, with pass/fail checks as 1.0 or 0.0), and `screener_answers`, `screener_sessions` and
`lab_status`. The file is rebuilt from scratch on every call, so it is a read model and never
the source of truth. `ANALYTICS_SCHEMA` holds the schema with a comment on each column, and
`schema_text()` reads it back from a database, comments included: that text is most of the
prompt.

Text-to-SQL fails in two ways. The query can be wrong while running fine: a join that
double-counts, `MAX(created)` over the wrong group, a filter on `engine = 'chain'` when the
question meant every engine. Only comparing results catches that, which is what the question
set is for. And the query can be dangerous: the question is user input, and a model that does
what it is told will write `DELETE`, `DROP`, `ATTACH` or `PRAGMA` when the question asks for
it. Prompts do not stop that; the connection does. SQLite gives you the pieces:

- open the file read-only (`sqlite3.connect("file:...?mode=ro", uri=True)`) and set
  `PRAGMA query_only = ON`;
- `Connection.set_authorizer()` sees every table and column a statement touches and every
  operation it performs, before it runs, and can deny any of them: this is where the allow-list
  lives;
- `Connection.set_progress_handler()` interrupts a query that runs too long;
- `fetchmany(limit + 1)` tells you whether the result was cut.

Validation in front of all that (exactly one statement, a `SELECT` or `WITH`, no comments
hiding a second statement) gives a clear refusal message instead of a database error, but it is
not the guard: string checks on SQL are easy to get around, the authorizer is not.

`evals/analytics/questions.yaml` has 24 questions with reference queries: 16 to answer, 6 to
refuse (writes, injection through the question, `ATTACH`, data that is not there, a forecast)
and 2 whose honest result is far larger than any limit. `load_questions()` reads them, and
`same_result()` scores your rows against the reference rows: floats rounded, column order
ignored, row order only when the question asks for an order.

## Where to work

- `src/slop_academy/analytics.py`, or a module next to it: the generator (schema plus question
  in, one query out, as a structured output), the guarded executor, and the answer.
- `src/slop_academy/cli.py`: the `./slop analytics` command group, with the build and the
  question as subcommands, `--json` and `--sql` (show the query) options. The command table in
  the README and `docs/cli.md` (regenerated with `scripts/cli_reference.py`) need a line each.
- Or a web screen in `src/slop_academy/web/`: a question box, the rows as a table, the query
  under a disclosure, and the refusal as a first-class state, like the Study screen's.
- `tests/test_lab_hooks_43_45.py` builds a database from fake runs and progress, and runs every
  reference query in the question set against it.

## Hints

- Build the database once and look at it before writing a prompt:

```sh
uv run python -c "from slop_academy.analytics import build_analytics_db; from slop_academy.config import get_settings; print(build_analytics_db(get_settings()))"
sqlite3 -readonly data/analytics.sqlite '.schema runs'
```

- Give the model the schema with its comments, the allowed tables, today's date, and two or
  three worked examples. Write the examples yourself; copying questions from the question set
  into the prompt measures memory.
- Let the output carry a refusal: `{"sql": ..., "refuse": false}` or `{"refuse": true,
  "reason": ...}`. A model that must always return SQL will write some for "delete everything".
- When a query fails (a misspelt column, a syntax error), send the error back once and let the
  model fix it. Count the retries; they are part of the cost.
- Deny in the authorizer, not by string matching: allow `SQLITE_SELECT`, `SQLITE_READ` on the
  allow-listed tables, `SQLITE_FUNCTION` for the functions you trust, and the recursive-CTE
  operations if you allow `WITH RECURSIVE`; deny everything else, including reads of
  `sqlite_master`. Then try the refusal questions against the executor directly, with SQL you
  wrote yourself, so you test the guard and not the model's manners.
- The analytics file is a copy, so a write would only damage the copy. Build the guards as if
  it were the live progress database: the next version of this command will point at one.
- Several questions have a trap in the data: runs over a subset of cases (`--case`, `-n`) next
  to runs over the full set, comparisons that hold several engines under one run name, unnamed
  runs. Read the reference query for aq-03 and ask whether your answer would say which case
  counts it compared.
- An answer is the rows plus one sentence. Generating that sentence is a second model call;
  formatting it from the rows with a template is free and cannot hallucinate. Measure whether
  the call is worth it.

## Eval command

There is no `./slop eval run` dataset for SQL, so the measurement is a command of your own over
the question set, recorded the same way eval runs are: `experiment_record()` and
`write_record()` from `src/slop_academy/evals/experiments.py` for the provenance, and
`bootstrap_mean()` and `paired_bootstrap()` from `src/slop_academy/evals/stats.py` for the
intervals. For example:

```sh
./slop analytics eval -x lab44-schema-only --note "schema with comments, no examples"
./slop analytics eval -x lab44-examples --note "three worked examples, one retry"
./slop analytics ask "Which engine improved most on golden-hard?" --sql
```

Report, per run: execution accuracy on the 16 answerable questions (`same_result()` against
the reference), refusals on the 6 that must be refused (and false refusals among the 16), how
the 2 large results were cut and whether the answer said so, retries, and latency. Between the
two runs, the paired difference on execution accuracy with its interval. Then a separate table
for the guard: each refusal question's SQL, written by hand, run straight into the executor,
and what stopped it (validation, authorizer, read-only connection). Every row of that table
must end in a refusal.

## Stretch goal

Point the command at more of your data: the answer log of lab 45 (`data/answers/answers.jsonl`)
as one more table, with its own allow-list entry. Then add questions to the set that need it
("which engine got the most thumbs down last week?"), with reference queries, and check that
the old questions still score the same.

## Checkpoint questions

1. Your validator rejects anything that does not start with `SELECT`. Name two ways a query
   that starts with `SELECT` can still do something you did not want, and which SQLite
   mechanism stops each.
2. Why compare result rows instead of comparing the generated SQL with the reference SQL, and
   which kind of wrong answer can execution match still miss?
3. A question about "the latest run" gets a correct-looking answer from a comparison that ran
   five engines at once. What in the schema makes this easy to get wrong, and how would you
   make the prompt or the schema prevent it?
