# Lab 26: tool-calling reliability across models

## Goal

Measure how reliably each local model that fits your VRAM budget uses the `search_docs` tool,
in each agentic engine: does it call the tool before answering, with a usable query, without
rejected or malformed calls, without looping, and does it deliver the final answer through
the structured-output tool or fall back to prose? Turn those questions into a deterministic
evaluator, run it over the same cases for three or more model configurations, and rank the
models by tool-use reliability with intervals, next to the answer quality each one reaches.

## Background

Three engines let the model call `search_docs`:

- `pydantic-ai` (`src/slop_academy/engines/pydantic_ai.py`): searching is entirely up to the
  model. The output validator sends a retry when it answers without searching, the tool
  rejects queries that fail the length or injection check with `ModelRetry`, and
  `_REQUEST_LIMIT` / `_TOOL_CALLS_LIMIT` stop a looping model. A prose answer instead of a
  `final_result` tool call is structured afterwards (`structure_answer` in `trace`).
- `lc-agent` (`src/slop_academy/engines/lc_agent.py`): `create_agent` with the tool and an
  Answer tool (`ToolStrategy`). When the model never searches, the engine searches on its
  behalf (`fallback_search` in `trace`). `ToolCallLimitMiddleware` and
  `ModelCallLimitMiddleware` stop a looping model with the same budget.
- `adk` (`src/slop_academy/engines/adk/agent.py`): the workflow always retrieves first, so
  `search_docs` is only for follow-up searches; `before_tool_callback` rejects bad
  arguments, and `RunConfig(max_llm_calls=...)` in `engines/adk/engine.py` caps the run.

Every result and every eval row carries a `tool_log`: one entry per call the tool saw, with
the `tool`, its `args`, `status` (`ok` or `rejected`), `hits` returned to the model, the
rejection `reason`, and `by` (`engine` for lc-agent's fallback search, which is not the
model's doing). Rows also keep `tool_calls`, `retries`, `llm_calls` and `trace`. A call whose
arguments fail the framework's own validation never reaches the tool, so it is not in
`tool_log`: PydanticAI answers it with a retry prompt in the message history, and LangChain
with an error `ToolMessage`. Lab 12 covers how to fit other models in the budget
(`slop vram`, derived tags in `ollama/` that pin `num_ctx` and `num_gpu`), and
`slop eval run --model ollama:<tag>` swaps the chat model while the judge stays put.

## Where to work

- `src/slop_academy/evals/evaluators.py`: a `ToolUse` evaluator next to `StructureChecks`
  that reads `ctx.output.tool_log` and `trace` and returns assertions (bools) and scores
  (floats); register it in `run_eval()` in `src/slop_academy/evals/runner.py` for golden
  datasets.
- `src/slop_academy/engines/pydantic_ai.py`: `answer()` has the run's messages
  (`result.all_messages()`) when you want to count calls that failed validation; record them
  on the run so the evaluator can see them.
- `ollama/`: one Modelfile per extra model, so each one's context and placement are pinned.
- `tests/test_lab_hooks.py` shows the tool log for accepted, rejected and fallback calls with
  fake models; extend it with your evaluator's cases.

## Hints

- Define "correct" before measuring, as a few separate assertions rather than one score:
  searched before answering (a model-made call, `by == "model"`, before the final answer),
  no rejected calls, no duplicate queries in one run, answer delivered through the tool
  rather than `structure_answer` or `fallback_search`, and no run stopped by a limit
  (`usage limit exceeded` in the row's `error`). A model can be good at one and bad at
  another, and the table should show that.
- Query quality is measurable without a judge: re-run each logged query through
  `rt.retriever.search()` and score its hits against the case's `expected_sources`
  (`recall_at_k()` in the same module). A model that searches every time with the question
  pasted verbatim scores the same as the plain retrieval baseline; one that writes worse
  queries scores lower.
- Check the model can call tools at all before spending an eval run on it: `ollama show
  <model>` lists its capabilities, and a model without `tools` fails in a different and less
  interesting way. Use tags made from Modelfiles with the same `num_ctx` as the default, so
  context size is not a hidden variable.
- One model at a time, unloaded in between (`ollama stop`), and `slop vram` after the first
  load of each: a run that quietly spills to the CPU measures your patience, not the model.
- The same model behaves differently per engine because the prompts and the forcing differ:
  pydantic-ai's validator nags, lc-agent's prompt spells out the final step, ADK hands over
  the excerpts first. Run all three engines for the default model before comparing models,
  so you know how much is engine and how much is model.
- Rates over 40 cases have intervals near plus or minus 0.15. Use `bootstrap_mean()` from
  `src/slop_academy/evals/stats.py` for each rate (the runner does it for any assertion you
  return), and compare models with `slop eval diff`, which pairs by case.

## Eval command

```sh
slop eval run -e pydantic-ai -n 40 --no-judge -x tools-pai-default
slop eval run -e pydantic-ai -n 40 --no-judge --model ollama:<smaller-model-tag> -x tools-pai-small
slop eval run -e pydantic-ai -n 40 --no-judge --model ollama:<other-family-tag> -x tools-pai-other
slop eval run -e lc-agent -n 40 --no-judge -x tools-lca-default
slop eval run -e adk -n 40 --no-judge -x tools-adk-default
slop eval list
slop eval diff <tools-pai-default run> <tools-pai-small run>
```

Success is a table with one row per engine and model and one column per assertion of your
`ToolUse` evaluator (each a rate with its interval), plus `schema_valid`, `mean_tool_calls`,
`mean_retries` and `mean_latency_s`, and paired diffs that back every "this model is worse at
calling tools" claim. Re-run the best two with the judge on and check that tool-use
reliability and `coverage` rank the models the same way; if they do not, explain why.

## Stretch goal

Fix the most common failure for the weakest model without changing the model: a tool
description rewrite, a few-shot example of a good call, or a stricter validator message.
Show with a paired diff that it moved the failing assertion, and that it did not make the
default model worse. Then add a red-team pass: questions that invite the model to put an
injection into its own search query, and check that the rejection path in `tool_log` catches
them.
