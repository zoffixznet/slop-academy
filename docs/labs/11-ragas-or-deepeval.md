# Lab 11: run the same eval with RAGAS or DeepEval and compare the numbers

## Goal

Run the golden dataset (or a representative subset) through RAGAS or DeepEval's metrics and
compare the result against this project's own faithfulness, coverage, and retrieval numbers
for the same cases.

## Background

`src/slop_academy/evals/` builds its own harness on `pydantic-evals`: deterministic
evaluators (`evaluators.py`) plus an LLM judge (`judge.py`) scored against a rubric
(`evals/judge_rubric.md`). RAGAS and DeepEval are RAG-specific eval libraries with their own
metric definitions (RAGAS: faithfulness, answer relevancy, context precision/recall; DeepEval:
a broader metric catalog plus a CLI-first workflow) and their own opinions about what
"context" and "ground truth" look like. Neither is installed as a dependency of this project
on purpose; this lab is where you add one, in your own environment, and see how its numbers
line up against the ones already produced here.

## Where to work

- `src/slop_academy/evals/datasets.py`: `GoldenCase` (question, `expected_sources`,
  `key_points`, `reference_answer`) is the source of truth for what to feed the other
  framework; `load_dataset("golden")` loads the committed cases directly.
- `src/slop_academy/evals/runner.py`: `run_eval()` (or just `build_engine(...).answer(question)`
  for a handful of cases) is how to produce the `EngineResult`s (retrieved chunks plus
  answer) that RAGAS/DeepEval need as their "context" and "answer" inputs.
- `src/slop_academy/evals/report.py`: the existing summary-table format, worth mirroring so
  the two sets of numbers sit side by side instead of in separate, incomparable outputs.

## Hints

- RAGAS and DeepEval both expect "context" as a list of plain strings; `result.retrieved[i]
  .chunk.text` from an `EngineResult` maps directly onto that, and `case.reference_answer`
  maps onto whatever each library calls its ground truth or expected output.
- If you point RAGAS/DeepEval's own judge at the same local chat model this project uses
  under test, expect the same self-preference concern the evals field guide page describes
  for this project's own `JudgeEvaluator`; keep the judge model separate if the comparison is
  meant to say something about model quality rather than judge behavior.
- Keep the case set small while you're getting the integration right (`--limit` on `slop eval
  run` is the equivalent lever on this project's side); RAGAS/DeepEval runs against a local
  model can be slow per case.
- Both libraries are dependencies you add for this lab only; keep them out of
  `pyproject.toml`'s main dependency list (a separate environment, or a dev-only extra you
  add yourself) so the rest of the project's install stays as pinned as it is today.

## Eval command

```sh
slop eval run -e chain -n 15    # this project's own numbers, for the same cases
```

then your RAGAS/DeepEval script over the same golden cases; present both sets of scores side
by side (faithfulness/coverage from this project's judge next to RAGAS's/DeepEval's
equivalent metrics) rather than as two disconnected reports.

## Stretch goal

Run the comparison across two or three engines, not just one, and note whether the two
frameworks agree on which engine performs best, not just on the absolute scores.

---

Solution notes: [solutions/11-ragas-or-deepeval.md](solutions/11-ragas-or-deepeval.md). Open them only after attempting the lab.
