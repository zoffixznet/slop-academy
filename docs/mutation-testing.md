# Mutation testing

Line coverage says a test ran a line. It does not say a test would notice if the line were
wrong. Mutation testing checks that: [mutmut](https://github.com/boxed/mutmut) (pinned in the dev
dependencies, runs offline) makes hundreds of small edits to the code, one at a time (`<` becomes
`<=`, `"utf-8"` becomes `None`, a keyword argument disappears, `+=` becomes `=`), and runs the
tests that cover the edited function against each one. A mutant the tests fail on is *killed*. A
mutant they pass on *survived*: either the tests have a gap there, or the edit changes nothing
anyone could observe (an *equivalent* mutant).

```bash
make mutate                                   # the whole default scope, one module at a time
make mutate MUTATE='slop_academy.citations.*' # one module
uv run mutmut show slop_academy.citations.x_normalise_quote__mutmut_6   # what a mutant changed
uv run python scripts/mutation_score.py --survivors                     # scores again, no rerun
```

Results stay in `mutants/` (gitignored) and the full log in `build/mutmut.log`. Expect the
default scope to take around an hour with two workers, most of it in the screener graph, the
screener session and `explain`; narrow it with `MUTATE` while working on one module.

## Scope

The framework-neutral core (the code whose behaviour is the course's subject and that has no
model, network or vector store in it), plus the code around it whose logic is this project's
own rather than a framework's: the engine base class, the screener graph and session, the eval
runner, corpus loading and ingest, `./slop explain` and the web app's job queue. Those run
against fakes, an in-memory Qdrant and small trees on disk, so their mutants are as cheap to
check as the core's. The engine subclasses, the web routes and the CLI are thin wiring over a
framework, covered by behaviour tests, and are not mutated.

| File | What is mutated |
|---|---|
| `src/slop_academy/guardrails/checks.py`, `src/slop_academy/guardrails/policy.py` | every input, context and output check, PII redaction, the pipeline, its spans and log events |
| `src/slop_academy/corpus/chunk.py` | the markdown, Python and plain-text chunkers |
| `src/slop_academy/citations.py` | quote normalisation and citation verification |
| `src/slop_academy/evals/evaluators.py` | retrieval metrics (hit@k, recall@k, MRR), structure, refusal and red-team checks |
| `src/slop_academy/store/retriever.py` | reciprocal rank fusion and the source filter only (`rrf_fuse`, `fuse_results`, `source_filter`); the search methods need Qdrant and encoders |
| `src/slop_academy/evals/stats.py` | bootstrap intervals, paired and unpaired differences, the plain-language verdict |
| `src/slop_academy/evals/report.py` | the regression check only (`compare_to_baseline`, `regressions`, `baseline_key`, `per_case_values`); the rest renders tables |
| `src/slop_academy/vram.py` | the VRAM estimator, the Ollama collector and the preflight check |
| `src/slop_academy/evals/experiments.py`, `src/slop_academy/evals/history.py` | experiment records, git state, dataset versions, the history view |
| `src/slop_academy/screener/bank.py` | the question-bank loader, question choice and grounding |
| `src/slop_academy/engines/base.py` | the engine registry and the `answer()` wrapping every engine gets (span, cache, model name) |
| `src/slop_academy/screener/graph.py` | the nodes, their log events and interrupts, grading, the structured-output retry loop, the feedback entry |
| `src/slop_academy/screener/session.py` | session options, the grade and prompt objects read back from checkpoints, the text the CLI prints |
| `src/slop_academy/evals/runner.py` | case rows, aggregates, case selection, the poisoned retriever, the files a run writes |
| `src/slop_academy/corpus/manifest.py`, `fetch.py`, `load.py` | source URLs, fetching with git, file listing, globbing and docs-toolchain clean-up |
| `src/slop_academy/store/ingest.py` | what changed, what is embedded, the report, timings and the rebuild refusal |
| `src/slop_academy/explain.py` | target parsing, symbol lookup, related code, the prompt, citations narrowed to lines |
| `src/slop_academy/web/jobs.py` | the job queue: positions, cancellation, timeouts, progress events, the worker thread |

A mutant only counts as killed by the core's own unit and property tests (the list is
`pytest_add_cli_args_test_selection` in `pyproject.toml`): a gap that some engine or web test
happens to cover is still a gap in the module's tests. One test is left out of mutant runs:
the check that every source the shipped question bank names exists reads the whole checkout
through the corpus loader, which made every loader mutant take a minute; the loader's own tests
cover the same code on small trees.

## Memory and time limits

A mutant can turn a bounded loop into an endless one. In the chunker, `while start < len(lines)`
mutated to `<=` yields empty windows forever, and the caller collects them into a list, so one
worker process grows until something stops it. With the mutmut default of one worker per CPU
that is enough to exhaust the memory of a desktop. `make mutate` therefore:

- runs one mutmut call per module, with `MUTATE_WORKERS` (2) mutants at a time;
- gives every process an address-space limit of `MUTATE_PROC_KB` (about 3 GB), so a runaway
  mutant fails with `MemoryError` or hits its CPU limit and counts as caught; one BLAS thread and
  two malloc arenas per process keep the address space that idle threads reserve small;
- puts each module run in a systemd user scope with `MemoryMax=MUTATE_MEMORY` (6G) and no swap,
  when `systemd-run --user` is available, as a ceiling for the whole run;
- limits each mutant to `(clean run time of its tests + 2 s) x 5 x 2` CPU seconds
  (`timeout_multiplier` and `timeout_constant` in `pyproject.toml`), and each module run to
  `MUTATE_TIMEOUT` (2400) seconds of wall time, after which the score covers the mutants reached;
- never runs mutants under pytest-xdist (`-p no:xdist`): mutmut already runs mutants in
  parallel, and a test process that forks its own workers multiplies the memory.

Raise `MUTATE_WORKERS` on a machine with memory to spare; keep the caps.

## Results: the core

Score = caught / (caught + survived). "Before" is the unit suite as it was before the
mutation-targeted tests were written; "after" adds `tests/test_mutation_*.py`.

| Module | Mutants | Before | After |
|---|---:|---:|---:|
| `guardrails.checks` | 610 | 82.8% | 98.0% |
| `guardrails.policy` | 331 | 57.1% | 99.7% |
| `corpus.chunk` | 274 | 91.2% | 98.9% |
| `citations` | 114 | 77.2% | 97.4% |
| `evals.evaluators` | 230 | 54.8% | 99.1% |
| `store.retriever` (fusion, filter) | 64 | 53.1% | 100.0% |
| `evals.stats` | 235 | 86.0% | 95.3% |
| `evals.report` (regression check) | 308 | 63.3% | 98.7% |
| `vram` | 357 | 75.4% | 97.5% |
| `evals.experiments` | 201 | 61.2% | 96.5% |
| `evals.history` | 347 | 86.7% | 99.4% |
| `screener.bank` | 317 | 82.0% | 97.5% |
| **total** | **3388** | **75.0%** | **98.2%** |

What the surviving mutants had in common, and what the new tests pin:

- **Messages and reasons.** Guard verdict reasons, citation retry messages, question-bank
  validation errors, the regression check's verdict text: the existing tests matched a prefix or
  a substring, so the rest of the message (often the part a model or a reader acts on) could
  change freely. The new tests compare whole strings.
- **Observability.** The `guard.input`, `guard.output` and `guard.context` spans and their
  attributes, the `guard` and `vram.preflight` log events and the classifier's fallback log line
  were not read back by any core test. A mutant could drop an attribute (`kept`, `dropped`,
  `blocked`) or rename a span and nothing failed.
- **Boundaries.** Exactly the minimum chunk size, exactly the context-injection threshold, exactly
  ten validation errors, the percentiles behind a given confidence.
- **Fallbacks nobody exercised.** A model without a size in `/api/tags`, a loaded model without
  a name, a missing progress database (which `sqlite3.connect` would otherwise create), git
  missing from `PATH`, a dataset file with bytes that are not UTF-8, a history row without a
  dataset or engine.
- **Accumulators.** History ordering survived `+=` becoming `=` (counting only the last engine's
  runs of each dataset), because in the existing fixture every engine had a single run.

No defect in the product code turned up: every killed survivor was a missing assertion, not
wrong behaviour.

## Mutants left alive in the core

Each one with the reason it stays:

| Mutant | Change | Why it stays |
|---|---|---|
| `citations.x_normalise_quote__mutmut_6`, `_7`, `_9` | adds `X` to the characters stripped from a quote | equivalent: the text is case-folded first, so it never contains `X` |
| `corpus.chunk.x__first_line__mutmut_7` | drops the `None` default of `getattr(node, "decorator_list")` | equivalent: only function and class nodes reach it, and they always have the attribute |
| `corpus.chunk.x_chunk_document__mutmut_2` | default overlap 150 becomes 151 | near-equivalent: the splitter overlaps whole pieces, so one character only matters for a contrived split |
| `corpus.chunk.x_chunk_markdown__mutmut_5` | drops `strip_headers=True` | equivalent: it is the splitter's default |
| `evals.evaluators.x_verdict_matches__mutmut_2`, `_3` | the `"error"` early return never matches | equivalent: no expectation maps `"error"` to a match anyway |
| `evals.experiments.x_dataset_version__mutmut_20`, `_23` | `decode("utf-8")` becomes `decode()` / `"UTF-8"` | equivalent: same codec |
| `evals.experiments.x_read_record__mutmut_6`, `_8`, `x_write_record__mutmut_4`, `_6`, `_17` | `encoding="utf-8"` becomes the locale default or `"UTF-8"` | equivalent on a UTF-8 locale; the locale encoding is resolved in C and cannot be faked from a test |
| `screener.bank.x_load_bank__mutmut_5`, `_7` | the same, for the bank file | as above |
| `evals.history.x__at_k__mutmut_2` | replaces `@5` even when the key does not end in it | equivalent: no history metric has `@5` anywhere else |
| `evals.history.x_lab_number__mutmut_4` | matches `"XXXX"` instead of `""` | equivalent: neither is a lab name |
| `evals.report.x_compare_to_baseline__mutmut_137`, `_146` | pairs per-case values when one side is empty | equivalent: the paired bootstrap returns nothing without shared cases |
| `evals.report.x_compare_to_baseline__mutmut_93`, `_96` | a different initial `verdict` / `regressed` | equivalent: every branch overwrites both |
| `evals.stats.x_bootstrap_mean__mutmut_29`, `x_unpaired_bootstrap__mutmut_38`, `_48` | `integers(0, n)` becomes `integers(n)` | equivalent: `low` defaults to 0 |
| `evals.stats.x_bootstrap_mean__mutmut_4`, `_6`, `x_unpaired_bootstrap__mutmut_6`, `_8`, `_11`, `_13` | drops `dtype=float` | equivalent: the means are floats whatever the numeric input |
| `evals.stats.x_verdict__mutmut_12`, `_14` | `> 0` becomes `>= 0` for the direction | equivalent: a zero mean always lies inside its interval, which returns earlier |
| `guardrails.checks.x__redact_cards__mutmut_24` | stops at 20 digits instead of 19 | equivalent: a 20-digit stretch fails the Luhn length check |
| `guardrails.checks.x_luhn_ok__mutmut_20`, `_26` | `n > 9` becomes `n >= 9`; `total += n` becomes `-=` | equivalent: a doubled digit is never 9, and `-t % 10 == 0` exactly when `t % 10 == 0` |
| `guardrails.checks.x_redact_pii__mutmut_3` to `_8` | the optional `validate` callback | unreachable: no caller passes a validator |
| `guardrails.checks.x_check_injection__mutmut_38` | the separator between warn labels | equivalent: a warning is a score of exactly 1, so it has one label |
| `guardrails.checks.x_scan_injection__mutmut_7`, `_12` | replaces quoted or fenced text with `XX XX` instead of a space | equivalent: no injection pattern matches `XX` |
| `guardrails.policy.xǁGuardrailsǁ_check_input__mutmut_1` | default `topic_scope=False` on the private helper | equivalent: the public `check_input` always passes it |
| `screener.bank.x__describe__mutmut_3`, `_16`, `_30`, `_33` | guards around error locations | equivalent: pydantic only reports question indexes that exist, under a list |
| `screener.bank.x_asked_counts__mutmut_7`, `_8` | SQL keywords in another case | equivalent: SQL keywords and SQLite identifiers are case-insensitive |
| `vram.x_build_report__mutmut_14` | a nameless loaded model is labelled `XXXX:latest` instead of `:latest` | cosmetic: only the label of a model Ollama reported without a name |
| `vram.x_estimate_model__mutmut_9`, `_11`, `_14` | another default for a missing architecture | equivalent: no metadata key starts with any of them |
| `vram.x_estimate_model__mutmut_60`, `_62` | the `if heads` guard | equivalent: `heads` defaults to 1, never 0 |
| `vram.x_kv_bytes_per_element__mutmut_12`, `_13` | another default KV cache type | equivalent: an unknown type falls back to 2 bytes, the same as `f16` |
| `vram.x_parse_num_ctx__mutmut_11` | searches `"XXXX"` instead of `""` | equivalent: neither contains `num_ctx` |

## Results: the code around the core

Measured the same way. "Before" is the suite before the tests in `tests/test_mutation_engines.py`,
`_graph.py`, `_session.py`, `_runner.py`, `_corpus.py`, `_ingest.py`, `_explain.py` and
`_jobs.py` were written.

| Module | Mutants | Before | After |
|---|---:|---:|---:|
| `engines.base` | 41 | 51.2% | 100.0% |
| `screener.graph` | 1552 | 71.7% | 94.1% |
| `screener.session` | 772 | 77.2% | 98.1% |
| `evals.runner` | 777 | 63.2% | 96.3% |
| `corpus.manifest` | 82 | 76.8% | 93.9% |
| `corpus.fetch` | 229 | 73.8% | 97.8% |
| `corpus.load` | 443 | 70.2% | 95.5% |
| `store.ingest` | 158 | 66.5% | 100.0% |
| `explain` | 1199 | 72.1% | 91.6% |
| `web.jobs` | 301 | 69.8% | 97.3% |
| **total** | **5554** | **71.0%** | **95.1%** |

What the surviving mutants had in common here:

- **Log events and spans, again.** Every screener node writes an event (`screener.pick_topic`,
  `screener.retrieve`, `screener.grade`, ...) that the web app forwards to the page as progress,
  and `ingest`, `explain` and the engine wrapper each write one more. Tests checked that a session
  or a run finished, not what it reported on the way. The new tests compare whole events.
- **Paths only an older or rarer input takes.** Grades stored before rubric points were
  numbered, a follow-up on the second question rather than the first, a fetched (git) source
  read from the corpus directory rather than a local one, a file with bytes that are not UTF-8,
  a Makefile target found by its line rather than a heading, a job cancelled while it waits
  behind another.
- **Counters that only differ from 1 when something happens twice.** `report.updated += 1` and
  `report.removed += 1` in ingest, the number of errored rows in an eval summary, the queue
  position of the third job: every existing fixture changed, removed or queued exactly one
  thing.
- **Retry loops.** The screener's and `explain`'s structured-output retries were tested for the
  happy path; what the model is told after a schema failure (the raw output it gave, the error
  cut to 300 characters) and which grade citations are dropped afterwards were not.
- **Configured values that matched the defaults.** The eval runner ignored nothing, but a test
  could not have told: the fixture settings used the default bootstrap resamples and seed.

No defect in the product code turned up in this round either: every killed survivor was a
missing assertion.

## Mutants left alive around the core

Grouped by reason; `mutmut show <name>` prints any one of them.

| Mutants | Why they stay |
|---|---|
| `screener.graph.x__question_system_prompt__*` (14), `x__grade_system_prompt__*` (13) | prompt wording: whether a reworded prompt grades as well is a question for the grader-consistency lab and a smoke run, and a test that copies the text only freezes it |
| `screener.graph.x__build_graph_def__mutmut_18`, `_494`, `_499`, `_618`, `_621`, `_745`, `x__feedback_entry__mutmut_12`, `_14`, `screener.session.x_graded_turns__mutmut_27`, `_29`, `_32`, `_69`, `_71`, `xǁScreenerSessionǁpending__mutmut_27`, `_28`, `_30`, `_31` | equivalent: a session's state always holds `questions_asked`, `history` and `retrieved`, and every reader also falls back to the same empty value, so either side of the pair can change alone |
| `screener.graph.x__build_graph_def__mutmut_6`, `_8`, `_29` to `_40`, `_56`, `_60`, `_70`, `_73`, `_82`, `_87`, `_88`, `_248`, `_255` | not pinned for bank sessions: the seeded draw, the no-repeat style rule, the wanted difficulty, the usage counts and the hit count in the log are pinned for generated questions and in the question bank's own tests, but not through a bank session in the graph |
| `screener.graph.x__build_graph_def__mutmut_179`, `_182`, `_194`, `_310`, `_332`, `_333` | the code-reading fallback: equivalent where `fallback_style` is always set by the pick before it, otherwise which other style the fallback draws and the style the log line reports after it; low risk |
| `screener.graph.x__build_graph_def__mutmut_279`, `_281`, `_285`, `_298`, `_300` | retrieval arguments (`k`, the topic's source filter) that the fixture index, with a handful of chunks per source, answers the same way |
| `screener.graph.x__build_graph_def__mutmut_438` to `_450` | how a code-reading question that already names its file is recognised; equivalent for paths without a second `:` |
| `screener.graph.x__build_graph_def__mutmut_815` to `_857` | `add_node(fn)` without a name: LangGraph names the node after the function, which has the same name |
| `screener.graph.x__build_graph_def__mutmut_13`, `_536`, `_753` | unreachable or equivalent: a bank with nothing for the session (the options are checked against the bank before a session starts), a retry count equal to the setting's default, a mean over an empty history |
| `screener.graph.x__build_graph_def__mutmut_366` | the topic name in the question-writing prompt; prompt wording, as above |
| `screener.graph.x__feedback_entry__mutmut_118` to `_173`, `x__tidy_grade__mutmut_19`, `_21`, `x_grade_answer__mutmut_10`, `_61` | the arguments passed on to the note-cleaning helpers (`scrub_chunk_ids`, `split_notes`), which only change the result for grader notes that name chunk ids or repeat the follow-up question; low risk |
| `screener.session.x__grade_feedback__mutmut_109`, `_111`, `x_render_prompt__mutmut_11`, `x_render_summary__mutmut_6`, `x_session_options__mutmut_49`, `_80` | equivalent: `None` where `False` is passed, a list that is still empty when it is replaced, and the separators of messages no valid option combination can produce |
| `evals.runner.x__run_retrieval_only__mutmut_*` (8), `x_run_eval__mutmut_106`, `_108`, `_110` | the name, concurrency and progress arguments of the pydantic-evals run: rows are sorted back into case order and the name is not reported |
| `evals.runner.x_run_eval__mutmut_131`, `_174`, `_176`, `_179`, `x_aggregate__mutmut_78` | equivalent: every evaluator result has a `reason`, every row's id is in the case order, and the test data's lower bound is 0, which rounds the same at any precision |
| `evals.runner.x_write_run__mutmut_*` (7), `x_write_compare__mutmut_*` (6), `corpus.manifest.x_load_manifest__mutmut_5`, `_7`, `corpus.load.x__read_document__mutmut_2`, `_4`, `_7`, `x_git_listed_files__mutmut_33`, `_36` | `encoding="utf-8"` becoming the locale default or `"UTF-8"`, as in the core; `write_run`'s refusal to write outside the runs directory is unreachable because the name is slugged first |
| `corpus.load.x_git_listed_files__mutmut_9` to `_28`, `corpus.fetch.x__git__mutmut_7`, `_13`, `x_fetch_source__mutmut_102` to `_105` | equivalent: `check=True` raises an error the same handler catches, timeouts no test run comes near, and `rmtree` of a directory that is always there |
| `corpus.load.x__glob_re__mutmut_24`, `x_clean_mintlify__mutmut_2`, `_4`, `_24`, `x_clean_mkdocs__mutmut_28`, `_55`, `_64`, `x_iter_source_files__mutmut_21`, `x_split_frontmatter__mutmut_9`, `corpus.manifest.xǁSourceǁurl_for__mutmut_8`, `_25`, `_34` | equivalent: `None` for `False`, a skipped character after `**/` that is always `/`, separators of lines that are split again, a dedup set git never needs, an index page whose path is empty either way |
| `explain.x_explain__mutmut_*` (57) | the context budget arithmetic (`used`, `TARGET_CHARS`, `CONTEXT_CHARS`), the search for related chunks (`k`, the source filter, the class `self` refers to) and the ranks and scores handed to the output guard: the test project is a few hundred lines in one source, so it never fills the budget and every search finds the same chunks; trimming itself is covered |
| `explain.x_find_callers__mutmut_*` (7), `x_find_definitions__mutmut_*` (13), `x_quote_lines__mutmut_*` (7), `x_referenced_names__mutmut_41`, `_43`, `_45` | equivalent: a sort key that only repeats the natural order, the replacement text for a removed definition line, a limit the slice after the loop enforces again, a loop range that only widens the search past the line it already found |
| `explain.x__citations__mutmut_*` (4), `x__file_lines__mutmut_6`, `_13`, `x__last_part__mutmut_4`, `_7`, `x__receiver_fits__mutmut_3`, `x_find_symbol__mutmut_56`, `x_format_excerpts__mutmut_*` (4), `x_parse_target__mutmut_8`, `x_python_definitions__mutmut_15`, `x_select_target__mutmut_23`, `x_user_prompt__mutmut_9` | equivalent or low risk: local sources ignore the corpus directory, headings with one dot, receivers without an `X`, attribute escaping of text with no quote in it, a placeholder that is overwritten, and two citations of different spans with the same quote |
| `web.jobs.xǁJobManagerǁ_run_one__mutmut_11`, `xǁJobManagerǁposition__mutmut_11`, `_15`, `xǁJobManagerǁshutdown__mutmut_1`, `_14`, `_16`, `xǁJobManagerǁ_run__mutmut_6`, `x_fix_command__mutmut_8` | equivalent: the progress handler on the root logger still sees the app's events, a waiting job is always in the order list, `join()` on a worker that stops within its wait, and a hint with no backticks either way |
