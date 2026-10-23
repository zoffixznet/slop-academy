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
default scope to take around a quarter of an hour with two workers.

## Scope

Only the framework-neutral core: the code whose behaviour is the course's subject and that has
no model, network or vector store in it. Engines, the web app and the CLI are covered by
behaviour tests against fakes and are not worth mutating.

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

A mutant only counts as killed by the core's own unit and property tests (the list is
`pytest_add_cli_args_test_selection` in `pyproject.toml`): a gap that some engine or web test
happens to cover is still a gap in the module's tests.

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

## Results

Score = caught / (caught + survived). "Before" is the unit suite as it was before the
mutation-targeted tests were written; "after" adds `tests/test_mutation_*.py`.

| Module | Mutants | Before | After |
|---|---:|---:|---:|
| `guardrails.checks` | 610 | 82.8% | 98.0% |
| `guardrails.policy` | 331 | 57.1% | 99.7% |
| `corpus.chunk` | 274 | 91.2% | 98.9% |
| `citations` | 96 | 78.1% | 96.9% |
| `evals.evaluators` | 230 | 54.8% | 99.1% |
| `store.retriever` (fusion, filter) | 64 | 53.1% | 100.0% |
| `evals.stats` | 235 | 86.0% | 95.3% |
| `evals.report` (regression check) | 308 | 63.3% | 98.7% |
| `vram` | 357 | 75.4% | 97.5% |
| `evals.experiments` | 201 | 61.2% | 96.5% |
| `evals.history` | 347 | 86.7% | 99.4% |
| `screener.bank` | 317 | 82.0% | 97.5% |
| **total** | **3370** | **75.0%** | **98.2%** |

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

## Mutants left alive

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
