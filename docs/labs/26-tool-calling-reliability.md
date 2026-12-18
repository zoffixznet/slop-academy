# Lab 26: tool-calling reliability across models

## Goal

Measure how reliably each local model that fits your VRAM budget uses the `search_docs` tool,
in each agentic engine: does it call the tool before answering, with a usable query, without
rejected or malformed calls, without looping, and does it deliver the final answer through
the structured-output tool or fall back to prose? Turn those questions into a deterministic
evaluator, run it over the same cases for three or more model configurations, and rank the
models by tool-use reliability with intervals, next to the answer quality each one reaches.

## Before you start

- [Tool protocols](../field-guide/tool-protocols.md): why Ollama ignores `tool_choice`, what
  `tool_log` records and what it misses (calls that failed argument validation), the engine's
  fallback search versus the model's own, the call caps, and how to read a model's
  tool-calling reliability off the eval columns.
- [PydanticAI](../field-guide/pydantic-ai.md): "Where this repo uses it" (the tool, the
  output validator that nags, the usage limits) and "How to debug it";
  [LangChain](../field-guide/langchain.md), "`create_agent`, in `lc-agent`" (the Answer tool,
  the fallback search, the limit middleware); [Google ADK](../field-guide/google-adk.md),
  "The Agent: a search tool and three native callbacks".
- [Framework comparison](../field-guide/framework-comparison.md), "Tool definition and
  validation" and "When the model misbehaves": what each framework does with a malformed
  call, which decides where it leaves a trace.
- [Structured output validation](../field-guide/structured-output.md), "Where this repo uses
  it": the final answer is itself a tool call in two of the three engines, so whether it
  came through the tool or fell back to prose is a structured-output question too.
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "The knobs, as
  configured here" (derived tags with a pinned `num_ctx`, so the models you compare share
  a context size) and in "Common mistakes" the entry "Two chat models resident at once".
- Walkthroughs: [pydantic-ai](../field-guide/walkthroughs/pydantic-ai.md) (a model-chosen
  search, then the answer as text instead of the tool), [lc-agent](../field-guide/walkthroughs/lc-agent.md)
  (the Answer tool the model did not call) and [adk](../field-guide/walkthroughs/adk.md)
  (excerpts handed over first, so the tool is for follow-ups). Each is one model's behaviour
  on one question; this lab is the same observation as a rate.
- Reading the source: [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md) (how a
  tool call is validated and what a `ModelRetry` sends back),
  [LangChain](../field-guide/reading-the-source/langchain.md) (the agent loop and the error
  `ToolMessage`) and [Ollama](../field-guide/reading-the-source/ollama.md) (tools on the
  chat API, and the capabilities `ollama show` reports).
- [Exercise 08](../exercises/08-tool-schema.md): pydantic-ai stopped searching on its own.
  The symptom you will be counting, caused by a schema instead of a model.
- Failure modes: [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called)
  (15% of `pydantic-ai` cases, 30% of `lc-agent` cases, on the default model) and
  [6, malformed structured output after retries](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries).
- [Design rationale](../design-rationale.md#validated-outputs-with-bounded-retries): the
  retry and limit budgets a looping model runs into, and
  [The VRAM budget and derived model tags](../design-rationale.md#the-vram-budget-and-derived-model-tags)
  for how another model gets a budgeted tag.
- Related: [lab 12](12-vram-budget-bigger-model.md) fits other models into the budget,
  [lab 21](21-structured-output-modes.md) measures the output-tool half per mode,
  [lab 10](10-mcp-search-docs.md) exposes the same tool over MCP, and
  [lab 34](34-model-routing.md) decides per question which model gets the call.

## Background

Three engines let the model call `search_docs`:

- `pydantic-ai` (`src/slop_academy/engines/pydantic_ai.py`): searching is entirely up to the
  model. The output validator sends a retry when it answers without searching, the tool
  rejects queries that fail the length or injection check with `ModelRetry`, and
  `_REQUEST_LIMIT` / `_TOOL_CALLS_LIMIT` stop a looping model. A prose answer instead of a
  `final_result` tool call is structured afterwards (`structure_answer` in `trace`). When the
  model keeps answering without searching until its retries run out, the engine searches on
  its behalf (`fallback_search` in `trace`) straight through the retriever, so that search
  leaves no `tool_log` entry.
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
(`./slop vram`, derived tags in `ollama/` that pin `num_ctx` and `num_gpu`), and
`./slop eval run --model ollama:<tag>` swaps the chat model while the judge stays put.

## Where to work

- `src/slop_academy/evals/evaluators.py`: a `ToolUse` evaluator next to `StructureChecks`
  that reads `ctx.output.tool_log` and `trace` and returns assertions (bools) and scores
  (floats); register it in `run_eval()` in `src/slop_academy/evals/runner.py` for golden
  datasets.
- `src/slop_academy/engines/pydantic_ai.py`: `answer()` has the run's messages (the
  `messages` list from PydanticAI's `capture_run_messages`, filled in even when the run ends
  in an exception) when you want to count calls that failed validation; record them on the
  run so the evaluator can see them.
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
- One model at a time, unloaded in between (`ollama stop`), and `./slop vram` after the first
  load of each: a run that quietly spills to the CPU measures your patience, not the model.
- The same model behaves differently per engine because the prompts and the forcing differ:
  pydantic-ai's validator nags, lc-agent's prompt spells out the final step, ADK hands over
  the excerpts first. Run all three engines for the default model before comparing models,
  so you know how much is engine and how much is model.
- Rates over 40 cases have intervals near plus or minus 0.15. Use `bootstrap_mean()` from
  `src/slop_academy/evals/stats.py` for each rate (the runner does it for any assertion you
  return), and compare models with `./slop eval diff`, which pairs by case.

## Eval command

```sh
./slop eval run -e pydantic-ai -n 40 --no-judge -x lab26-pai-default --note "default model"
./slop eval run -e pydantic-ai -n 40 --no-judge --model ollama:<smaller-model-tag> -x lab26-pai-small
./slop eval run -e pydantic-ai -n 40 --no-judge --model ollama:<other-family-tag> -x lab26-pai-other
./slop eval run -e lc-agent -n 40 --no-judge -x lab26-lca-default
./slop eval run -e adk -n 40 --no-judge -x lab26-adk-default
./slop eval list
./slop eval diff <lab26-pai-default run> <lab26-pai-small run>
./slop eval history -p lab26-
```

The run label becomes `engine@model` for a `--model` run, so those runs never share a
baseline key with the default model's; `./slop eval diff` pairs any two runs on the same
dataset by case id, so they still diff against `lab26-pai-default` and against each
other. Success is a table with one row per engine and model and one column per assertion
of your `ToolUse` evaluator (each a rate with its interval, which the runner computes for
any assertion you return), plus `schema_valid`, `mean_tool_calls`, `mean_retries` and
`mean_latency_s`, and paired diffs that back every "this model is worse at calling tools"
claim with a bracket clear of zero. Re-run the best two with the judge on (a cloud judge,
or one model resident at a time) and check that tool-use reliability and `coverage` rank
the models the same way; if they do not, explain why.

## Stretch goal

Fix the most common failure for the weakest model without changing the model: a tool
description rewrite, a few-shot example of a good call, or a stricter validator message.
Show with a paired diff that it moved the failing assertion, and that it did not make the
default model worse. Then add a red-team pass: questions that invite the model to put an
injection into its own search query, and check that the rejection path in `tool_log` catches
them.

## Checkpoint questions

1. Which failed tool calls never reach `tool_log`, where does each framework leave a trace
   of them instead, and how would your evaluator count them?
2. Why run all three engines on the default model before comparing models, and what does
   `by == "engine"` on a `tool_log` entry mean for the "searched before answering"
   assertion?
3. How is query quality scored without a judge, and why does a model that pastes the
   question verbatim score exactly the plain retrieval baseline?

---

Solution notes: [solutions/26-tool-calling-reliability.md](solutions/26-tool-calling-reliability.md). Open them only after attempting the lab.
