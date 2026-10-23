# Lab 17: provider swap: the same engines on Gemini and a cloud model

## Goal

Run the `adk` engine natively on Gemini and the `pydantic-ai` engine on a cloud provider,
with the judge pinned to one model for every run, and use `slop eval diff` to show how tool
calling and structured output behave differently from the local 4B model: `citations ok`,
`schema ok`, retries and LLM calls per answer, and what it cost in tokens.

## Before you start

- [PydanticAI](../field-guide/pydantic-ai.md): "In production" (what a cloud provider
  changes) and in "Common mistakes" the entries on model profiles and derived tags, since
  the profile is picked from the model name on both providers.
- [Google ADK](../field-guide/google-adk.md): "Local models through LiteLLM" (the path the
  local arm takes), "`output_schema` was deliberately left unset" (the workaround the Gemini
  arm can drop) and "In production".
- [LangChain](../field-guide/langchain.md), "In production": the provider packages and what
  `init_chat_model` needs from them.
- [Structured output validation](../field-guide/structured-output.md), "Where this repo uses
  it": the output modes that failed on a local model, which is the list to re-test.
- [LLM evals](../field-guide/evals.md): "The self-preference caveat" (why the judge must not
  be the model under test on either arm) and "Experiment records, `slop eval list` and
  `slop eval diff`" (the experiment record whose settings the diff compares, the line this
  lab's success criterion reads).
- The README's [Choosing a judge](../../README.md#choosing-a-judge) and
  [Configuration](../../README.md#configuration) (`SLOP_CHAT_MODEL`, `SLOP_JUDGE_MODEL`, the
  provider packages that are not installed by default).
- Walkthroughs: [adk](../field-guide/walkthroughs/adk.md) (LiteLLM underneath, a prompted
  JSON shape) and [pydantic-ai](../field-guide/walkthroughs/pydantic-ai.md) (the prose
  fallback costing a second answer, which a stronger model may not need).
- Reading the source: [LiteLLM](../field-guide/reading-the-source/litellm.md) (what the
  `provider/model` string becomes on the wire), [Google ADK](../field-guide/reading-the-source/google-adk.md)
  and [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md) (`infer_model` and the
  provider classes).
- [Review exercise 04](../exercises/review/04-provider-error-messages.md): one-line errors
  for cloud provider failures, the error path a cloud run exercises first.
- Failure modes: [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called) and
  [6, malformed structured output after retries](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries)
  are the two numbers most likely to move with a stronger model;
  [13, transient model-server errors](../field-guide/failure-modes.md#13-transient-model-server-errors)
  is what a free tier's 429s look like in a report.
- [Design rationale](../design-rationale.md#the-vram-budget-and-derived-model-tags): what the
  local budget constrains and what a cloud provider replaces it with, and
  [Named experiments](../design-rationale.md#named-experiments) for why the record carries
  both model settings.
- Related: [lab 32](32-cost-model.md) turns the token totals into money,
  [lab 34](34-model-routing.md) sends only the hard questions to the expensive model, and
  [lab 21](21-structured-output-modes.md)'s stretch goal repeats the output-mode comparison
  on a cloud model.

## Background

A model is a `provider:model` string (`ModelSpec` in `src/slop_academy/config.py`,
providers `ollama`, `google`, `anthropic`, `openai`). `src/slop_academy/llm.py` builds each
framework's model from it: `langchain_chat_model()` goes through `init_chat_model` for
cloud providers and needs the matching `langchain-*` package (`uv add`),
`pydantic_ai_model()` builds the provider's model class directly (`_cloud_model_class()` plus
`infer_provider()`, with the shared temperature and timeout as `ModelSettings`) and needs the
provider extra of `pydantic-ai-slim`, and `adk_model()` returns the bare model name for
`google:` so ADK
talks to Gemini natively, and a `LiteLlm("provider/model")` for anything else. Every path
checks the key first (`_require_key`, `KEY_ENV`: `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`) and raises `ProviderUnavailable` naming the variable; `slop doctor` lists
which keys are set (`cloud_keys_present()`). The pinned `google-adk` already brings
`google-genai`, which is what PydanticAI's google provider imports, so the Gemini judge in
README's "Choosing a judge" works without another package.

The judge is kept fixed by construction: `_eval_settings()` in `src/slop_academy/cli.py`
applies `--model` to `chat_model` only and pins `judge_model` to what it was, so every
configuration in `slop eval run --model` or `slop compare --model` is graded by the same
judge. The run label becomes `engine@model`, which keeps `baseline_key()` from ever
comparing a cloud run with the local baseline, and `experiment.json` records `chat_model`
and `judge_model` (`SETTING_KEYS` in `src/slop_academy/evals/experiments.py`), so the
diff's "Settings that differ" line should show exactly one change. The evals page's
self-preference section says why the judge must not be the model under test.

Where the local model shaped the engines: `pydantic_ai.py`'s docstring explains the
`[ToolOutput(Answer), str]` union and the tool-free structuring agent (Ollama cannot force
a tool call or enforce a schema with tools in the request); `adk/agent.py` leaves
`output_schema` unset for the same reason and validates JSON in the `validate` node;
`lc_agent.py`'s `FINAL_STEP_HINT` exists because `tool_choice` is ignored on Ollama. A
cloud model removes those constraints; the lab is to find out which of the workarounds still
earn their keep. Thinking is switched off on every local path (`llm.py` docstring); a
Gemini 2.5 model thinks unless told otherwise, and that shows up in latency and tokens.

## Where to work

- `src/slop_academy/llm.py`: `pydantic_ai_model()`, `adk_model()`, `_require_key()`.
- `pyproject.toml`: the provider extras and packages a cloud run needs.
- `src/slop_academy/engines/adk/agent.py` (`output_schema`, the callbacks' token accounting
  from `usage_metadata`) and `src/slop_academy/engines/pydantic_ai.py` (`output_type`,
  `_structure()`, `UsageLimits`).
- `src/slop_academy/evals/runner.py`: `_summary_row()` and `aggregate()` already carry
  `input_tokens`, `output_tokens` and `total_tokens`; that is the cost data.
- `.env` in the home directory (`slop_home()` in `config.py`): keys and `SLOP_JUDGE_MODEL`.

## Hints

- Set the judge explicitly for both arms, with a model that is not under test in either:
  `SLOP_JUDGE_MODEL=google:gemini-2.5-flash` while testing `pydantic-ai` on Anthropic or
  OpenAI, or a local judge while the engines go to Gemini. Check `judge_model` in both
  `experiment.json` files before reading the diff.
- Start at `-n 20`. Multiply the report's `total_tokens` by the provider's price per
  million tokens before scaling to the full set; the per-row `input_tokens` shows which
  engine resends context on every turn.
- Free tiers rate-limit. The judge maps a 429 to a one-line `JudgeError` and the run goes
  on with that case unscored; an engine-side 429 is not mapped by `classify_error()` and
  becomes an errored case. Lab 18 adds the retry; here, read `errored` and the "Errors"
  section before trusting anything else.
- On Gemini, try the ADK agent with `output_schema=Answer` set and compare `schema ok` and
  `mean_llm_calls` against the prompt-and-validate path; the comment in `build_agent()`
  explains why that was not done for LiteLLM.
- On a cloud model, try `pydantic-ai` with `ToolOutput(Answer)` alone and the structurer
  skipped, and watch `citations ok`: a stronger model quoting verbatim is where the biggest
  single change usually shows.
- `SLOP_CHAT_MODEL=google:gemini-2.5-flash slop ask -e adk "<question>" --json` is the
  fastest way to see one answer's usage and trace before paying for a run.

## Eval command

```sh
export GOOGLE_API_KEY=...                      # or in .env
export SLOP_JUDGE_MODEL=google:gemini-2.5-flash
slop eval run -e adk -n 20 -x lab17-adk-local --note "qwen3 4B through LiteLLM"
slop eval run -e adk -n 20 --model google:gemini-2.5-flash -x lab17-adk-gemini --note "native Gemini"
slop eval run -e pydantic-ai -n 20 -x lab17-pai-local --note "qwen3 4B, Ollama provider"
slop eval run -e pydantic-ai -n 20 --model anthropic:claude-sonnet-4-5 -x lab17-pai-cloud --note "cloud, same judge"
slop eval list
slop eval diff <lab17-adk-local run> <lab17-adk-gemini run>
slop eval diff <lab17-pai-local run> <lab17-pai-cloud run>
slop eval history -p lab17-
```

`slop compare -e adk -e pydantic-ai -d golden -n 20 --model ollama:slop-qwen3-4b-instruct
--model google:gemini-2.5-flash -x lab17-provider-swap` does both engines in one record,
and `slop eval diff` on two such comparisons pairs them result by result. Success is a diff
whose "Settings that differ" lists only `chat_model`, with `judge_model` identical in both
records; whose `citations_valid`, `schema_valid` and `coverage` rows have a verdict you can
defend (expect "B better by ..." on citations and schema with the bracket clear of zero,
and watch whether `coverage` moves with them); whose `mean_llm_calls` row shows fewer
retries and structuring calls; and whose `errored` is 0 on both sides. `recall@5` must read
"no detectable difference": retrieval is local and shared, and a change there means the
engine searched differently, not that the model got better. Twenty cases make wide
brackets; a quality verdict you intend to quote is worth `-n 40` once the token price of
the first run is known. Write the token totals and the price next to the verdict.

## Stretch goal

Run all five engines on one cloud model with `slop compare --model ...` and rank them by
cost per answered case rather than by quality alone; then turn thinking on and off for the
Gemini runs (find the setting in each framework's model configuration) and diff those two,
to see what reasoning tokens buy on this task.

## Checkpoint questions

1. How is the judge held fixed across `--model` runs, where does the diff show it, and what
   would it mean if "Settings that differ" listed `judge_model`?
2. Which of the three local-model workarounds (`[ToolOutput(Answer), str]` plus the
   structurer, `output_schema` left unset, `FINAL_STEP_HINT`) exist because Ollama ignores
   `tool_choice`, and how would you tell from a diff whether a cloud model still needs each?
3. Why must `recall@5` read "no detectable difference" in a provider swap, and what does a
   change there tell you about the run?
