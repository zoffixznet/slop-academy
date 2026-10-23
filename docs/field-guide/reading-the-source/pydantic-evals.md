# Reading the source: pydantic-evals

Read against `pydantic-evals==2.31.1`. Paths are relative to site-packages
(`uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`). At about
nine thousand lines it is the one framework here you can read completely in an evening, and
it is worth doing: every eval harness has to make the same decisions (what a case is, how a
failure is recorded, how scores aggregate), and seeing them made explicitly makes it easier
to judge a harness's numbers, including this repo's.

## The model to hold while reading

A `Dataset` is a list of `Case`s (inputs, optional expected output, metadata) plus
evaluators. `evaluate(task)` runs the task once per case (times `repeat`), concurrently up to
`max_concurrency`, inside an OpenTelemetry span whose subtree is captured, then runs every
evaluator on an `EvaluatorContext` (inputs, output, expected output, metadata, duration,
the captured span tree, and attributes and metrics the task recorded). An evaluator returns
a `bool` (an assertion), a number (a score), a string (a label), an `EvaluationReason`
wrapping one of those, or a dict of named results. Everything ends in an `EvaluationReport`
of `ReportCase`s and `ReportCaseFailure`s. Nothing in it is statistical: averages are plain
means over cases, with no intervals.

## Reading order

1. `pydantic_evals/dataset.py`, `Case` and `Dataset.__init__`, then `Dataset.evaluate`.
   `evaluate` is the harness: `_build_tasks_to_run` (cases times `repeat`), an
   `anyio.Semaphore` for `max_concurrency`, the experiment span, and `task_group_gather`
   over the cases. Note the parameters `retry_task`, `retry_evaluators` and `lifecycle`.
   `evaluate_sync` runs the same coroutine to completion for callers without an event
   loop.
2. `pydantic_evals/dataset.py`, `_run_task` and `_run_task_and_evaluators`.
   `_run_task` wraps the task in `context_subtree()` so every span the task emits is
   captured, measures duration with `perf_counter`, and applies `retry_task` through
   PydanticAI's tenacity wrapper. `_run_task_and_evaluators` builds the `EvaluatorContext`,
   runs all evaluators concurrently, and converts any task exception into a
   `ReportCaseFailure` (the run continues; the case is reported as failed, not scored zero).
   Read `_group_evaluator_outputs_by_type`: assertions, scores and labels are separated by
   the value's type, and `bool` is checked before `int` because `True` is an `int` in
   Python.
3. `pydantic_evals/evaluators/evaluator.py`, `Evaluator`, `EvaluationReason`,
   `EvaluationResult`, `EvaluatorFailure`.
   The evaluator contract (`evaluate` may be sync or async), how an evaluator's name is
   derived, and, in `pydantic_evals/evaluators/_base.py`, `as_spec()` (how an evaluator is
   serialised into a dataset file with its constructor arguments).
4. `pydantic_evals/evaluators/_run_evaluator.py`, `run_evaluator` and `_convert_to_mapping`.
   An evaluator that raises becomes an `EvaluatorFailure` instead of failing the case, and
   an evaluator that returns the wrong type is an error, not a silent zero. A scalar return
   value is named after the evaluator; a dict return value gives one result per key.
5. `pydantic_evals/evaluators/context.py`, `EvaluatorContext`.
   What an evaluator can see. `span_tree` raises if span capture was not possible (no
   OpenTelemetry SDK configured), which is why a span-based evaluator can fail while the
   others pass.
6. `pydantic_evals/evaluators/common.py`.
   The built-ins: `Equals`, `EqualsExpected`, `Contains`, `IsInstance`, `MaxDuration`,
   `HasMatchingSpan`, and `LLMJudge` / `GEval`. Read `LLMJudge` closely: by default it
   produces an assertion (pass/fail with a reason) and no score, it does not see the input or
   the expected output unless `include_input` / `include_expected_output` are set, and it
   picks one of four judge functions accordingly.
7. `pydantic_evals/evaluators/llm_as_a_judge.py`.
   The judge itself is a PydanticAI `Agent` with `output_type=GradingOutput` (`reason`,
   `pass`, `score`) and a fixed system prompt. `_build_prompt` shows how the rubric, input,
   output and expected output are laid out in XML-like sections. `_default_model` is a cloud
   OpenAI model, so an `LLMJudge` without `model=` needs an OpenAI key;
   `set_default_judge_model` changes that globally. `judge_g_eval` is the G-Eval variant.
8. `pydantic_evals/otel/span_tree.py`, `SpanTree`, `SpanNode`, `SpanQuery`.
   A small query language over the captured spans (`name_equals`, `has_attributes`,
   `some_child_has`, `min_duration`, ...). This is how you assert on behavior ("the
   retriever was called at most twice", "no tool call took longer than 2s") rather than on
   output.
9. `pydantic_evals/reporting/__init__.py`, `EvaluationReport`, `ReportCase`,
   `ReportCaseAggregate.average`, and `render(baseline=...)`.
   `average` is where the numbers in a report come from: means over cases of each score,
   and assertion pass rates. `render`/`print` with a `baseline` produce a diff table, but
   it compares means only; deciding whether a difference is real is left to you.
10. `pydantic_evals/lifecycle.py`, `CaseLifecycle`.
    Per-case `setup`, `prepare_context` (enrich the context before evaluators run) and
    `teardown`. Useful for fixtures such as a temporary index per case.
11. `pydantic_evals/generation.py`, `generate_dataset`.
    Synthetic case generation: the dataset's JSON schema goes into the prompt, the agent
    returns plain text (`output_type=str`, with a comment explaining why not structured
    output), and the text is parsed and validated afterwards. Compare its prompt and
    validation with `src/slop_academy/evals/synth.py`.

## How to read it

Build a three-case `Dataset` in a scratch script with one evaluator returning a `bool`, one
returning `{"a": 0.5, "b": EvaluationReason(True, reason="...")}`, and one that raises. Make
the task raise for one case. Print the report and `report.cases[0].assertions`,
`.scores` and `.labels`, and `report.failures`, and check each against what you predicted
from items 2 and 4.

## Where this repo meets it

- `src/slop_academy/evals/runner.py`: builds a `Dataset` of `Case(name=..., inputs=CaseInput(...),
  metadata=case)` per run (the inputs carry the case id, the question and any planted
  document, so two cases with the same question stay apart) and calls
  `evaluate_sync(task, max_concurrency=1, ...)`; the concurrency of one keeps model work inside
  the VRAM budget. The retrieval-only run passes the bare question as `inputs`.
- `src/slop_academy/evals/evaluators.py`: retrieval metrics and deterministic checks as
  `Evaluator` subclasses returning dicts of `EvaluationReason`s.
- `src/slop_academy/evals/judge.py`: the repo's own LLM judge as an `Evaluator`, built on a
  PydanticAI agent like `LLMJudge` but with a rubric file and a local model.
- `src/slop_academy/evals/stats.py`: the bootstrap intervals and paired comparisons that
  pydantic-evals' reports leave out.
- The [LLM evals page](../evals.md) explains the metrics and how to read a report.

## Questions to answer after reading

1. An evaluator returns `1` for a pass and `0` for a fail. Is that recorded as an assertion
   or a score, and how does that change the report's averages compared with returning
   `True`/`False`?
2. The task raises for 3 of 40 cases. What does `report.averages()` average over, and how
   would a careless comparison between two runs with different failure counts mislead you?
3. With `repeat=3` and `max_concurrency=2`, how many task invocations run and how many at
   once? Where would you add a per-case retry for flaky model calls, and why is retrying the
   task different from retrying the evaluators?
4. You want to fail any case where the agent called `search_docs` more than three times.
   Write the `HasMatchingSpan` query or custom evaluator, and name the condition under which
   it errors instead of failing.
5. `LLMJudge(rubric=...)` with no other arguments: what does the judge see, what kind of
   result does it produce, and which model does it call?
