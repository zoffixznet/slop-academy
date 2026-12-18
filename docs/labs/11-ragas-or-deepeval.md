# Lab 11: run the same eval with RAGAS or DeepEval and compare the numbers

## Goal

Run the golden dataset (or a representative subset) through RAGAS or DeepEval's metrics and
compare the result against this project's own faithfulness, coverage, and retrieval numbers
for the same cases.

## Before you start

- [LLM evals](../field-guide/evals.md): "Where this repo uses it" (what each column is and
  which are judged), "How to read the report", "The self-preference caveat", "Calibrating
  against hand labels", and in "Common mistakes" the entries "Trusting judge scores across
  judges", "Reading faithfulness as correctness" and "Comparing runs over different cases".
  Every one of them is a way this comparison goes wrong.
- `evals/judge_rubric.md`: the rubric this project's judge grades against. The other library
  has its own prompt; the comparison is between the two.
- [Reading the source](../field-guide/reading-the-source/pydantic-evals.md): how the harness
  records cases, scores and failures, so you know what a run directory holds before you
  export it.
- Failure modes: [7, judge optimism](../field-guide/failure-modes.md#7-judge-optimism) (the
  judge credited 7 of 49 hand-checked key points the answer never stated) and
  [1, unfounded citations](../field-guide/failure-modes.md#1-unfounded-citations) (a valid
  citation to a chunk that does not answer the question, which a faithfulness metric scores as
  faithful). Both are places where two judges can disagree for good reasons.
- [Design rationale](../design-rationale.md#pydantic-evals-with-intervals-and-paired-diffs):
  why the harness is built on pydantic-evals with its own evaluators rather than on a RAG eval
  library, and [mechanically checked citations](../design-rationale.md#mechanically-checked-citations):
  what is checked without a judge here.
- Related labs: [04](04-calibrate-the-judge.md) checks the judge against hand labels,
  [19](19-judge-statistics.md) asks how many cases a verdict needs, and
  [22](22-judge-bias-audit.md) measures position, verbosity and self-preference. This lab asks
  whether a different metric definition agrees at all.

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
  `key_points`, `reference_answer`, `should_refuse`) is the source of truth for what to feed
  the other framework; `load_dataset("golden")` loads the committed cases directly.
- `src/slop_academy/evals/runner.py`: `run_eval()` (or just
  `build_engine(name, rt).answer(question)` from `src/slop_academy/engines/base.py` for a
  handful of cases) is how to produce the `EngineResult`s (retrieved chunks plus answer) that
  RAGAS/DeepEval need as their "context" and "answer" inputs.
- `src/slop_academy/evals/report.py`: the existing summary-table format, worth mirroring so
  the two sets of numbers sit side by side instead of in separate, incomparable outputs.

## Extension points that exist

- A finished run already holds most of what the other library needs. Each row of
  `report.json` (`_summary_row()` in `src/slop_academy/evals/runner.py`) carries `question`,
  `answer`, `status`, `retrieved` (locators in `source:locator` form), `retrieved_ids`,
  `scores`, `assertions` and `reasons` (the judge's per-key-point verdicts). What it does not
  hold is the chunk text; `Runtime.retriever.search()` returns the same chunks for an engine
  that searches once, which the export can check against `retrieved`.
- `src/slop_academy/evals/judge.py`: `JudgeEvaluator`, `judge_prompt()`, `load_rubric()` and
  `JudgeVerdict` (a `KeyPointCheck` per key point plus a faithfulness score) show exactly what
  this project's judge is asked; `build_judge_agent(model)` takes any model, and
  `Settings.judge_model` (`SLOP_JUDGE_MODEL`, `provider:model`) selects it independently of
  the chat model. `langchain_chat_model()` in `src/slop_academy/llm.py` builds the same local
  model as a LangChain chat model, which is what RAGAS takes as a judge.
- `src/slop_academy/evals/evaluators.py`: `recall_at_k()`, `first_relevant_rank()` and
  `ranked_sources()` are how retrieval is scored deterministically against a labelled page.
  The other library's context metrics ask a judge instead; this is the row where the methods
  differ most.
- `src/slop_academy/evals/stats.py`: `bootstrap_mean()`, `paired_bootstrap()`,
  `fmt_interval()` and `verdict()` put an interval on any per-case list, so the other
  library's scores get the same `mean [lo, hi]` as this project's columns, and a per-case
  agreement gets an interval too. `per_case_values()` in `src/slop_academy/evals/report.py`
  reads a metric's per-case values back out of a run.
- `Settings.bootstrap_resamples` and `bootstrap_seed` (`src/slop_academy/config.py`) make
  the intervals reproducible; use the same values on both sides.
- `scripts/` is where one-off tools live (`scripts/capture_trace.py` is the pattern); a
  `scripts/lab11_*.py` does not exist yet. `pyproject.toml` pins a specific LangChain line, and
  the other library may pin another; the place for a dependency the app
  itself does not need is the `dev` dependency group, or a separate environment.
- `./slop eval run --case` selects cases by id (globs work), so the exact cases you scored
  elsewhere can be re-run here, and `./slop eval history -p lab11-` charts every run you name
  after this lab.

## Hints

- RAGAS and DeepEval both expect "context" as a list of plain strings; `result.retrieved[i]
  .chunk.text` from an `EngineResult` maps directly onto that, and `case.reference_answer`
  maps onto whatever each library calls its ground truth or expected output.
- If you point RAGAS/DeepEval's own judge at the same local chat model this project uses
  under test, expect the same self-preference concern the evals field guide page describes
  for this project's own `JudgeEvaluator`; keep the judge model separate if the comparison is
  meant to say something about model quality rather than judge behavior.
- Keep the case set small while you're getting the integration right (`--limit` on `./slop eval
  run` is the equivalent lever on this project's side); RAGAS/DeepEval runs against a local
  model can be slow per case.
- Both libraries are dependencies you add for this lab only; keep them out of
  `pyproject.toml`'s main dependency list (a separate environment, or the `dev` dependency
  group) so the rest of the project's install stays as pinned as it is today.
- Score the same answers, not a second run. Exporting a finished run's rows and scoring them
  elsewhere means a disagreement is between judges and metric definitions, not between two
  samples of a nondeterministic model.
- Pair the metrics before you compare them: faithfulness with faithfulness, coverage with
  whatever the library scores against the reference, `recall@5` and MRR with the context
  metrics. Write down what each one asks; two metrics with the same name can ask different
  questions.
- Refusals and errors have no judge score here; drop them from the pairing on both sides or
  the means are over different cases.

## Eval command

```sh
./slop eval run -e chain -n 15 -x lab11-chain-n15 --note "project-side numbers for the comparison"
```

then your RAGAS/DeepEval script over the same 15 cases, scoring the answers from that run's
`report.json`; present both sets of scores side by side (faithfulness/coverage from this
project's judge next to RAGAS's/DeepEval's equivalent metrics), each as `mean [lo, hi]` from
`bootstrap_mean()`, rather than as two disconnected reports. Add a per-case agreement
column (how often the two judges land on the same side of a threshold) with its own
interval, and read the cases where they disagree most; that is where the finding is.

Success is a table where every row names what each metric asks, the two columns carry
intervals computed the same way, and the disagreements are explained case by case (a
paraphrased quote the project's citation check dropped, a key point the judge credited that
the answer never stated, a multi-hop case where `recall@5` and a judged context recall part
ways). `./slop eval history -p lab11-` keeps the project-side runs comparable as you repeat
this on more cases or another engine.

## Stretch goal

Run the comparison across two or three engines, not just one
(`-x lab11-<engine>-n15` for each), and note whether the two frameworks agree on which
engine performs best, not just on the absolute scores. The hard set
(`-d golden-hard --case 'hm-*'`) is where a judged context recall and the deterministic
`recall@5` disagree most, since both chunks of a multi-hop case have to be found.

## Checkpoint questions

1. Which of this project's columns are judged and which are deterministic, which metric of
   the other library sits next to each, and why is the retrieval row the one where the two
   methods differ in kind rather than in prompt?
2. Why score the same answers twice rather than run the other library's own pipeline, and
   what does a disagreement mean under each design?
3. What is wrong with reading a 0.93 faithfulness from one judge against a 0.73 from another
   as "the second engine is worse", and what would make the two numbers comparable?

---

Solution notes: [solutions/11-ragas-or-deepeval.md](solutions/11-ragas-or-deepeval.md). Open them only after attempting the lab.
