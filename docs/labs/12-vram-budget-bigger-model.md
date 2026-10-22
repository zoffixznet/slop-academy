# Lab 12: fit a bigger model into the VRAM budget

## Goal

Compare several ways of fitting a larger chat model's quality into a fixed VRAM budget: a
bigger model with partial GPU offload, the smaller model fully resident on GPU, a reduced
context window, and KV-cache quantization. Measure VRAM, tokens/s, CPU load, and answer
quality, and write down which trade you'd actually make.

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
- `src/slop_academy/vram.py`: `estimate_model()`/`collect()`/`build_report()`, what `slop
  vram` uses to compare a configuration's estimate against what's actually loaded.
- `src/slop_academy/cli.py`: `vram` command, and `compare`'s `--model` option (repeatable),
  for measuring quality across configurations.

## Hints

- Create each variant as its own derived Ollama tag (`ollama create <name> -f
  <file>`, the same mechanism `make models` uses for the committed Modelfiles) so each
  configuration is addressable by name (`ollama:<name>`) without touching the defaults.
- `slop vram` compares the *configured* estimate against what's *actually loaded*
  (`/api/ps`'s `size_vram`); run it right after loading each variant (a single `slop ask`
  is enough to load the model) to see both numbers and whether anything reports as offloaded
  to system RAM (`ModelEstimate.offloaded`).
- Measure generation speed with a fixed prompt and repeated runs, not a single call: local
  model latency varies enough between runs that one measurement is not a comparison.
  Watching CPU utilization during the same run (whatever your OS's usual tool is) is what
  distinguishes "slower but still GPU-bound" from "CPU-bound," which the VRAM budget page's
  worked example numbers illustrate.
- KV-cache quantization needs both `OLLAMA_KV_CACHE_TYPE` (`q8_0` or `q4_0`) and
  `OLLAMA_FLASH_ATTENTION=1` set on the Ollama server, not just on the client side; `slop
  vram`'s estimate already accounts for this through `kv_bytes_per_element()` reading
  `OLLAMA_KV_CACHE_TYPE` from the environment, so a mismatch between what the server is
  actually doing and what you measure is worth double-checking there first.

## Eval command

```sh
SLOP_JUDGE_MODEL=google:gemini-2.5-flash \
slop compare --engine chain --dataset golden --limit 10 \
    --model ollama:slop-qwen3-4b-instruct \
    --model ollama:<your-partial-offload-qwen3-8b-tag> \
    --model ollama:<your-reduced-context-tag>
```

`slop compare` unloads each chat model before loading the next, but a local judge would load
next to the model under test on every judged case, so two chat models would be resident at
once. Use a cloud judge as above (see "Choosing a judge" in the README), or add `--no-judge`
and compare retrieval, refusal and latency only.

Compare the summary table's `faithful`/`coverage`/`mean_latency_s` columns across
configurations, alongside your own VRAM (`slop vram`) and tokens/s measurements for each.

## Stretch goal

Try KV-cache quantization on the fully-GPU-resident 4B model and measure how much extra
context window it buys within the same VRAM ceiling, rather than using the freed VRAM for a
bigger model at all.

---

Solution notes: [solutions/12-vram-budget-bigger-model.md](solutions/12-vram-budget-bigger-model.md). Open them only after attempting the lab.
