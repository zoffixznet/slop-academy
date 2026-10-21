# Lab 17: provider swap: the same engines on Gemini and a cloud model

## Goal

Run the `adk` engine natively on Gemini and the `pydantic-ai` engine on a cloud provider,
with the judge pinned to one model for every run, and use `slop eval diff` to show how tool
calling and structured output behave differently from the local 4B model: `citations ok`,
`schema ok`, retries and LLM calls per answer, and what it cost in tokens.

## Background

A model is a `provider:model` string (`ModelSpec` in `src/slop_academy/config.py`,
providers `ollama`, `google`, `anthropic`, `openai`). `src/slop_academy/llm.py` builds each
framework's model from it: `langchain_chat_model()` goes through `init_chat_model` for
cloud providers and needs the matching `langchain-*` package (`uv add`),
`pydantic_ai_model()` calls `infer_model("google:...")` and needs the provider extra of
`pydantic-ai-slim`, and `adk_model()` returns the bare model name for `google:` so ADK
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
slop eval run -e adk -n 20 -x adk-local --note "qwen3 4B through LiteLLM"
slop eval run -e adk -n 20 --model google:gemini-2.5-flash -x adk-gemini --note "native Gemini"
slop eval run -e pydantic-ai -n 20 -x pai-local --note "qwen3 4B, Ollama provider"
slop eval run -e pydantic-ai -n 20 --model anthropic:claude-sonnet-4-5 -x pai-cloud --note "cloud, same judge"
slop eval list
slop eval diff <adk-local run> <adk-gemini run>
slop eval diff <pai-local run> <pai-cloud run>
```

`slop compare -e adk -e pydantic-ai -d golden -n 20 --model ollama:slop-qwen3-4b-instruct
--model google:gemini-2.5-flash -x provider-swap` does both engines in one record. Success
is a diff whose "Settings that differ" lists only `chat_model`, with `judge_model`
identical in both records; whose `citations_valid`, `schema_valid` and `coverage` rows have
a verdict you can defend (expect "B better" on citations and schema, and watch whether
`coverage` moves with them); whose `mean_llm_calls` row shows fewer retries and structuring
calls; and whose `errored` is 0 on both sides. `recall@5` must read "no detectable
difference": retrieval is local and shared, and a change there means the engine searched
differently, not that the model got better. Write the token totals and the price next to
the verdict.

## Stretch goal

Run all five engines on one cloud model with `slop compare --model ...` and rank them by
cost per answered case rather than by quality alone; then turn thinking on and off for the
Gemini runs (find the setting in each framework's model configuration) and diff those two,
to see what reasoning tokens buy on this task.
