# Lab 12: fit a bigger model into the VRAM budget

## Goal

Compare several ways of fitting a larger chat model's quality into a fixed VRAM budget: a
bigger model with partial GPU offload, the smaller model fully resident on GPU, a reduced
context window, and KV-cache quantization. Measure VRAM, tokens/s, CPU load, and answer
quality, and write down which trade you'd actually make.

## Before you start

- [Running local models on a VRAM budget](../field-guide/vram-budget.md): all of it. "The
  concept" and "Where this repo uses it" for the estimate and the preflight, "The knobs and
  their trade-offs", "Measuring the trade-off: a worked example" (the shape of the numbers you
  are about to reproduce), and in "Common mistakes" the entries "Two chat models resident at
  once", "A bigger model that thinks", "Quoting the estimate as the measurement", "Setting an
  option on a path that drops it" and "Applying `SLOP_NUM_CTX` to every model in the plan".
  "How to debug it" says which command shows each problem.
- The README's [Sharing the GPU with other applications](../../README.md#sharing-the-gpu-with-other-applications)
  (the knobs in order of preference and which API path honours which setting) and
  [Choosing a judge](../../README.md#choosing-a-judge) (why a judged comparison of two chat
  models needs a judge that is not one of them).
- [Reading the source](../field-guide/reading-the-source/ollama.md): the Ollama HTTP API as
  the installed clients use it, `/api/ps` and `/api/show`, `think`, `keep_alive` and `num_ctx`,
  and what the `/v1` layer drops; then the [LiteLLM](../field-guide/reading-the-source/litellm.md)
  guide for the ADK path.
- [Exercise 06](../exercises/06-vram-kv-estimate.md): the estimate says it fits, the GPU
  disagrees. Doing it first teaches you to distrust the estimate in the right way.
- Failure modes: [12, latency outliers](../field-guide/failure-modes.md#12-latency-outliers)
  (a partially offloaded model moves the whole latency distribution, not just the tail) and
  [6, malformed structured output](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries)
  (what a thinking model's reasoning does to a JSON answer when thinking is not switched off).
- [Design rationale](../design-rationale.md#the-vram-budget-and-derived-model-tags): why the
  app uses derived tags with pinned `num_ctx` and `num_gpu` instead of per-request options.
- [Inference serving](../field-guide/inference-serving.md): "The concept" (why one stream is
  memory-bound, and the KV-cache arithmetic) and "The three servers".
- Related labs: [34](34-model-routing.md) routes easy questions to the small model and hard
  ones to a larger one, and [32](32-cost-model.md) turns tokens and time into money. Both
  start from the numbers this lab produces.

## Background

The [VRAM budget field guide page](../field-guide/vram-budget.md) walks through where VRAM
goes and the knobs available; read it first. This project defaults to `qwen3:4b-instruct`
fully resident on GPU specifically because it fits the configured budget without any offload.
A larger model (`qwen3:8b`) doesn't fit fully within the same budget, but partial layer
offload, a smaller context window, or KV-cache quantization are all ways to trade something
else for the room it needs.

## Where to work

- `ollama/*.Modelfile`: the pattern for a derived, budgeted model tag (`FROM <model>`,
  `PARAMETER num_ctx ...`, `PARAMETER num_gpu ...`); a new Modelfile for a partial-offload
  `qwen3:8b` variant and a reduced-context variant of the existing chat model both follow
  this same shape.
- `src/slop_academy/config.py`: `chat_model`, `num_ctx`, `vram_budget_mb`, `vram_strict`.
- `src/slop_academy/vram.py`: `estimate_model()`/`collect()`/`build_report()`, what `./slop
  vram` uses to compare a configuration's estimate against what's actually loaded.
- `src/slop_academy/cli.py`: `vram` command, and `compare`'s `--model` option (repeatable),
  for measuring quality across configurations.

## Extension points that exist

- `ollama/README.md` and the three committed Modelfiles: `make models` runs `ollama create`
  for each file, and the tag is the file name. A lab variant is the same file with one line
  changed, created under its own name, so the defaults are untouched.
- `DERIVED_TAG_BASES` in `src/slop_academy/llm.py` maps each derived tag to its `FROM` model.
  PydanticAI picks its model profile (schema handling, streaming quirks) from the model name,
  and the judge goes through the same path, so a derived tag with no entry is profiled as an
  unknown model; the PydanticAI page's "Common mistakes" has the entry. `profile_model_name()`
  (with `cpu_base()` from `src/slop_academy/config.py` for the `-cpu` variants) is the lookup;
  a unit test fails when the Modelfiles and the map disagree, which is the signal that a new
  tag needs an entry.
- Thinking is off on every path in `src/slop_academy/llm.py` (`reasoning=False` on
  `ChatOllama`, `openai_reasoning_effort="none"` for PydanticAI, `think=False` through
  LiteLLM). `qwen3:8b` is a thinking model; without those the answers start with a reasoning
  block and the structured parsing breaks.
- `src/slop_academy/vram.py`: `ModelEstimate` (`estimate_mb`, `offloaded`), `VramReport`
  (`estimate_mb`, `loaded_mb`, `problems`), `estimate_model()`, `configured_models()` (the
  plan: chat, judge, embedding, guard), `build_report()`, `collect()` (the estimate next to
  `/api/ps`), `preflight()` (what `ask`, `ingest`, `eval` and the screener run first) and
  `kv_bytes_per_element()`, which reads `OLLAMA_KV_CACHE_TYPE` from the environment.
  `tests/test_vram.py` and `tests/test_property_vram.py` pin the arithmetic.
- Settings in `src/slop_academy/config.py`: `chat_model` and `judge_model` (`provider:model`,
  `SLOP_CHAT_MODEL` and `SLOP_JUDGE_MODEL`), `num_ctx` (`SLOP_NUM_CTX`, applied to the chat
  model only), `vram_budget_mb`, `vram_strict` (refuse instead of warn when over budget),
  `ollama_keep_alive` (`SLOP_OLLAMA_KEEP_ALIVE`; the `/v1` path the `pydantic-ai` engine and
  the judge use takes no keep-alive and follows the server's `OLLAMA_KEEP_ALIVE` instead) and
  `ollama_device`.
- CLI: `./slop vram --json` for the estimate and what is loaded; `--model` on `./slop eval run`
  and `./slop compare` (repeatable on `compare`, which unloads each model before loading the
  next) overrides the chat model and never the judge; `--no-judge` scores schema, citations,
  refusal and retrieval only; `./slop doctor` checks that a tag exists.
- Eval rows: `latency_s`, `output_tokens` and `input_tokens` per case give tokens per second
  per answer; the `Models` table in `report.md` records which model answered, and the baseline
  key includes the `--model`, so a `--check` on a variant needs its own entry.

## Hints

- Create each variant as its own derived Ollama tag (`ollama create <name> -f
  <file>`, the same mechanism `make models` uses for the committed Modelfiles) so each
  configuration is addressable by name (`ollama:<name>`) without touching the defaults.
- `./slop vram` compares the *configured* estimate against what's *actually loaded*
  (`/api/ps`'s `size_vram`); run it right after loading each variant (a single `./slop ask`
  is enough to load the model) to see both numbers and whether anything reports as offloaded
  to system RAM (`ModelEstimate.offloaded`).
- Measure generation speed with a fixed prompt and repeated runs, not a single call: local
  model latency varies enough between runs that one measurement is not a comparison.
  Watching CPU utilization during the same run (whatever your OS's usual tool is) is what
  distinguishes "slower but still GPU-bound" from "CPU-bound," which the VRAM budget page's
  worked example numbers illustrate.
- KV-cache quantization needs both `OLLAMA_KV_CACHE_TYPE` (`q8_0` or `q4_0`) and
  `OLLAMA_FLASH_ATTENTION=1` set on the Ollama server, not just on the client side; `./slop
  vram`'s estimate already accounts for this through `kv_bytes_per_element()` reading
  `OLLAMA_KV_CACHE_TYPE` from the environment, so a mismatch between what the server is
  actually doing and what you measure is worth double-checking there first.
- Never have two chat models resident at once. `SLOP_OLLAMA_KEEP_ALIVE=0` unloads after each
  call on the paths that honour it, and a local judge loads next to the model under test on
  every judged case, which is why the judged comparison below uses a cloud judge.
- Separate load time from generation time. A run with `keep_alive` 0 reloads the model on
  every call, so its `latency_s` is not generation speed; one warm `./slop ask` before the
  measurement, or a run with the model resident, is.

## Eval command

One named run per configuration, without the judge, so that nothing but the model under test
is resident:

```sh
SLOP_OLLAMA_KEEP_ALIVE=0 ./slop eval run -e chain -n 10 --no-judge --model ollama:slop-qwen3-4b-instruct -x lab12-4b-default --note "4B, num_ctx 8192, fully resident"
SLOP_OLLAMA_KEEP_ALIVE=0 ./slop eval run -e chain -n 10 --no-judge --model ollama:<your-reduced-context-tag> -x lab12-4b-ctx4096 --note "4B, num_ctx 4096"
SLOP_OLLAMA_KEEP_ALIVE=0 ./slop eval run -e chain -n 10 --no-judge --model ollama:<your-partial-offload-qwen3-8b-tag> -x lab12-8b-offload --note "8B, partial offload"
./slop eval list
./slop eval diff <lab12-4b-default run> <lab12-4b-ctx4096 run>
./slop eval diff <lab12-4b-default run> <lab12-8b-offload run>
./slop eval history -p lab12-
```

Each diff pairs the variant against the default on the same cases: `citations ok`, `refusal
ok`, `LLM calls` and `latency s` with intervals, and the checks that flipped. On ten cases
the intervals are wide; a citation gain that clears zero is worth a `-n 40` rerun before you
decide anything, and `-d golden-hard` is where a bigger model's extra capacity shows first
(the multi-hop and cross-framework questions the 4B model refuses or mis-cites).

For a judged comparison, keep the judge off the GPU:

```sh
SLOP_JUDGE_MODEL=google:gemini-2.5-flash \
./slop compare --engine chain --dataset golden --limit 10 -x lab12-judged \
    --model ollama:slop-qwen3-4b-instruct \
    --model ollama:<your-partial-offload-qwen3-8b-tag> \
    --model ollama:<your-reduced-context-tag>
```

`./slop compare` unloads each chat model before loading the next, but a local judge would load
next to the model under test on every judged case, so two chat models would be resident at
once. Use a cloud judge as above (see "Choosing a judge" in the README), or add `--no-judge`
and compare retrieval, refusal and latency only.

Compare the summary table's `faithful`/`coverage`/`mean_latency_s` columns across
configurations, alongside your own VRAM (`./slop vram --json` while each variant is loaded)
and tokens/s measurements for each. Write the result as one table per configuration: VRAM
estimated and measured, whether anything is offloaded, tokens per second from repeated warm
calls, CPU load, and the paired quality and latency differences against the default with
their intervals. Then the sentence the goal asks for: which trade, for which use.

## Stretch goal

Try KV-cache quantization on the fully-GPU-resident 4B model and measure how much extra
context window it buys within the same VRAM ceiling, rather than using the freed VRAM for a
bigger model at all.

## Checkpoint questions

1. Why do `./slop vram`'s estimate and `/api/ps`'s `size_vram` disagree for a partially
   offloaded model, where is the rest of the model, and which of the two numbers is the budget
   check about?
2. Why must two chat models never be resident during a comparison, which setting unloads a
   model and on which API paths, and why does a local judge break the rule on every judged
   case?
3. What does a new derived tag need in `src/slop_academy/llm.py` and why, and what goes wrong
   for the `pydantic-ai` engine and for the judge when it is missing? What else goes wrong when
   the base model thinks?

---

Solution notes: [solutions/12-vram-budget-bigger-model.md](solutions/12-vram-budget-bigger-model.md). Open them only after attempting the lab.
