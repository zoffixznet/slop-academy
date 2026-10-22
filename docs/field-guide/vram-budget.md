# Running local models on a VRAM budget

## The concept

A GPU that also does other work (a display, a speech-to-text service, another application
that keeps its own model resident) doesn't belong entirely to your LLM stack. "Pick a smaller
model" is the easy answer and sometimes not an option: the model that best fits a task might
still be the model that doesn't fit the card. Treat VRAM as a fixed budget instead, and pick
models and settings that fit fully inside it. The alternative, letting a model spill onto the
CPU (partial GPU offload, or no GPU at all), is usually worse than it looks on paper: token
generation on CPU is roughly an order of magnitude slower than on GPU, and a partially
offloaded model pins a CPU core at high utilization for every request, competing with
whatever else the machine is doing.

### Where VRAM actually goes

- **Weights**, sized by parameter count and quantization level. A 4-bit quantization (Q4)
  roughly halves the footprint of an 8-bit one for the same model.
- **KV cache**, which grows with context length, not just model size:
  `2 (K and V) x layers x KV heads x head dim x bytes per element x context length`. A model
  with fewer KV heads than attention heads (grouped-query attention) has a much smaller KV
  cache per token than one without it; this is why two models with similar weight sizes can
  need very different amounts of headroom at the same context length.
- **Compute and batch buffers**, a smaller, roughly fixed overhead per loaded model
  (scratch space for the forward pass), independent of context length.
- **Per-model overhead**: the same weights loaded twice (two processes, or a chat model and a
  judge model that happen to be the same tag) cost VRAM twice unless the server shares them.

### How to measure it

`ollama ps` (or `GET /api/ps`, whose `size_vram` field is the number that matters) shows
what's actually resident right now, cross-checked against `nvidia-smi` for anything Ollama
isn't accounting for. `GET /api/show` returns model metadata (`model_info`, including block
count, KV head count, key/value length) needed to *estimate* a model's footprint before
loading it, which is different from measuring what's loaded.

## Where this repo uses it

`src/slop_academy/vram.py` estimates every configured model's VRAM from `/api/show` metadata
and the configured `num_ctx`, and compares that estimate against what's actually loaded
(`/api/ps`) and against `Settings.vram_budget_mb` (default 5000):

```python
kv = layers * kv_heads * (k_len + v_len) * kv_bytes * ctx
```

(`estimate_model()`; `ENCODER_ARCHS` skips the KV-cache term for embedding models, which keep
no cache between requests). `COMPUTE_OVERHEAD_MB` (250, "measured ~200-300 MB for 4B-8B
models") stands in for compute/batch buffers. `kv_bytes_per_element()` reads
`OLLAMA_KV_CACHE_TYPE` from the environment (`f16` = 2 bytes, `q8_0` = 1, `q4_0` = 0.5) so the
estimate tracks a KV-cache-quantization setting if one is in effect.

`slop vram` (`cli.py`) prints a table of every configured model's estimate (weights, KV
cache, buffers) next to what's actually loaded, flags any model that's partially offloaded to
system RAM (`ModelEstimate.offloaded`), and exits nonzero when either the configured plan or
the currently loaded set is over budget (`VramReport.problems()`). `vram.preflight()` runs
this same check before any command that's about to load a model (`ask`, `study`, `eval run`,
`compare`, `ingest`; see `vram_preflight()` in `cli.py`), and either warns or, when
`SLOP_VRAM_STRICT=true`, refuses outright with a `VramBudgetExceeded` error.

### The knobs, as configured here

- **Model choice and quantization.** `ollama/slop-qwen3-4b-instruct.Modelfile` pins a
  non-thinking, already-quantized (Q4_K_M) instruct model rather than a larger thinking
  model, specifically because it fits the budget without any offload. The derived tag name
  hides the Qwen family from PydanticAI, which picks a model profile by name prefix, so the app
  passes the base model's profile explicitly (`DERIVED_TAG_BASES` in `src/slop_academy/llm.py`,
  explained in `ollama/README.md`).
- **`num_ctx`.** Set once, in the Modelfile (`PARAMETER num_ctx 8192` for chat,
  `PARAMETER num_ctx 2048` for the embedding and guard models), so the KV-cache footprint is
  predictable and identical on every API path (native `/api/chat`/`/api/embed` and the
  OpenAI-compatible `/v1` endpoints PydanticAI and LiteLLM use). `Settings.num_ctx` can
  override this per request on the LangChain and ADK paths, but doing so with a value larger
  than the Modelfile's grows the KV cache past what was budgeted for. The PydanticAI path (the
  `pydantic-ai` engine and the eval judge) cannot send it: `/v1` has no `num_ctx` field, so
  those calls always run at the Modelfile's context.
- **Full GPU placement.** Every committed Modelfile sets `PARAMETER num_gpu 99` (fit the
  whole model on the GPU) rather than a partial layer count; see the trade-off below.
- **`ollama_keep_alive`** (`Settings.ollama_keep_alive`, default `"5m"`) controls how long a
  model stays resident after its last request, so a model isn't held in VRAM indefinitely
  just because it was used once. It reaches Ollama on the LangChain and ADK paths only; models
  loaded by the PydanticAI path (the `pydantic-ai` engine and the eval judge) follow the
  server's `OLLAMA_KEEP_ALIVE`.
- **The budget itself** is a setting, `SLOP_VRAM_BUDGET_MB` (`Settings.vram_budget_mb`), not
  a constant, so it's specific to whatever the rest of the machine needs.

## The knobs and their trade-offs

- **Smaller or more heavily quantized models** reduce weights linearly-ish with parameter
  count and roughly linearly with quantization bits, at some quality cost that's model- and
  task-dependent; the only way to know if it's an acceptable cost for a given use case is to
  measure it (`slop compare --model`).
- **`num_ctx`** trades context length directly for KV-cache size; halving it roughly halves
  the KV-cache term in the formula above, which matters most for models with many layers or
  many KV heads.
- **Partial layer offload (`num_gpu N`)** puts some transformer layers on GPU and the rest on
  CPU. It buys headroom under a tight budget, but every token now crosses the PCIe bus for
  the CPU-resident layers, cutting throughput sharply and loading the CPU; measured
  differences of several times slower are typical, not an edge case, and worth confirming
  with `slop vram` plus a manual `tokens/s` measurement rather than assuming.
- **KV-cache quantization** (`OLLAMA_KV_CACHE_TYPE=q8_0` or `q4_0`, needs
  `OLLAMA_FLASH_ATTENTION=1`) shrinks the KV-cache term directly (see `KV_BYTES` in
  `vram.py`) at some precision cost to attention, typically smaller than quantizing the
  weights themselves but not free.
- **`OLLAMA_GPU_OVERHEAD`** reserves a fixed amount of VRAM Ollama won't use for models,
  useful for leaving explicit headroom for another application on the same card rather than
  discovering the conflict when it OOMs.
- **`OLLAMA_MAX_LOADED_MODELS`** bounds how many models Ollama keeps resident
  simultaneously; combined with `keep_alive`, this is what stands between "a chat model and
  an embedding model share the card" and "every model call evicts and reloads something,"
  which is slow enough to avoid by design rather than by accident.
- **Embedding model size and context** are easy to overlook: an embedding model's weights
  still cost VRAM even though it keeps no KV cache, and a larger embedding model can cost
  more than a small chat model.
- **MoE (mixture-of-experts) models** have a small *active* parameter count per token but
  still need every expert's weights resident in memory, so their VRAM footprint reflects the
  full parameter count, not the active one; "MoE is fast" does not imply "MoE is small."

## Measuring the trade-off: a worked example

The numbers below are one example comparison against a 5 GB budget for everything this
project loads. Re-run
`slop vram` and your own throughput measurement on your own hardware before trusting any of
these; they illustrate the shape of the trade-off, not a portable benchmark.

| Model config (Ollama) | VRAM | Speed |
|---|---|---|
| `qwen3:4b-instruct` (Q4_K_M, non-thinking), `num_gpu 99`, `num_ctx 8192` | 3.9 GB | ~6200 tok/s prompt (2.9k-token prompt), ~144 tok/s generation |
| `nomic-embed-text`, `num_gpu 99`, `num_ctx 2048` | 0.5 GB (`slop vram` estimates 0.3 GB: weights plus a fixed encoder overhead) | |
| `qwen3-embedding:0.6b`, `num_ctx 2048` | 2.2 GB (does not fit next to the chat model) | |
| `qwen3:8b`, full GPU, `num_ctx 8192` | 6.1 GB (over budget) | |
| `qwen3:8b`, 28 of 36 layers on GPU | 4.8 GB | ~31 tok/s, heavy CPU load |
| `qwen3:8b`, 24 layers on GPU | 4.2 GB | ~22 tok/s, heavy CPU load |
| `qwen3:8b`, CPU only | 0 | ~12.7 tok/s, CPU pinned |

Read across the rows: `qwen3:8b` fully offloaded to GPU is the best-quality option here but
doesn't fit the 5 GB budget at all. Partial offload buys it into range at the cost of
generation speed dropping by a factor of roughly 4 to 6 compared to a same-budget model that
fits fully on the GPU, and pins CPU usage high for the duration of every call. The
fully-GPU-resident `qwen3:4b-instruct` gives up some model capacity for a large, consistent
speed advantage and zero CPU load. Which trade to make depends entirely on whether the task
is latency-sensitive, how much the extra model capacity actually moves the eval numbers
(`slop compare --model`), and whether the machine has CPU headroom to spare. Lab 12 works
through this comparison directly.

## How serving stacks handle the same problem

Production serving stacks face the same budget problem at a larger scale and solve it with
mechanisms Ollama doesn't expose the same way. vLLM's `gpu_memory_utilization` sets a target
fraction of GPU memory the server is allowed to claim up front (weights plus a KV-cache
pool), and PagedAttention manages that KV-cache pool in fixed-size blocks (the same idea as
OS virtual memory paging) instead of pre-allocating a worst-case contiguous buffer per
sequence, which is what lets it pack many concurrent requests with different lengths into a
fixed memory budget without fragmenting it. That's a different problem shape than this
project's (many concurrent requests sharing one GPU, versus one local request at a time), but
it's the concept an interviewer asking about "GPU memory management for LLM serving" is
usually looking for.

## Gotchas actually hit in this codebase

- **A larger per-request `num_ctx` than the Modelfile's grows the KV cache past what was
  budgeted.** `Settings.num_ctx`'s docstring says so directly; the safe default is to leave
  it unset and let the Modelfile's value govern every path.
- **Embedding models keep no KV cache.** `vram.py`'s `ENCODER_ARCHS` list
  (`bert`, `nomic-bert`, `xlm-roberta`, `roberta`) exists because treating an encoder-only
  embedding model like a decoder model would overestimate its footprint by counting a cache
  it never keeps between calls.
- **A derived tag has to pin placement for every API path, not just one.** A Modelfile with
  `PARAMETER num_gpu 99` bakes GPU placement into the model tag itself, so it applies whether
  the call comes in through Ollama's native `/api/chat`/`/api/embed` or the OpenAI-compatible
  `/v1` endpoints that PydanticAI and LiteLLM use; setting placement only in a client
  library's request options would miss whichever path didn't get configured.
- **Loading two chat-sized models at once is the mistake this budget exists to prevent.**
  `configured_models()` in `vram.py` only adds a judge model to the estimate when it's a
  different Ollama model than the chat model (`settings.judge.name != settings.chat.name`),
  since a shared tag doesn't cost VRAM twice.

## Questions you should be able to answer

- **How do you fit a local model into a fixed VRAM budget?** Measure what's actually loaded
  (`ollama ps` / `/api/ps`'s `size_vram`), estimate what a configuration would need from model
  metadata before loading it, and choose model size, quantization, context length and layer
  placement to fit fully on the GPU rather than accept a partial offload.
- **Why does context length affect VRAM, not just prompt length?** The KV cache is sized by
  the configured maximum context, not by how long a given prompt happens to be; a larger
  `num_ctx` grows the cache whether or not requests actually use that much of it.
- **What's the trade-off with partial GPU offload?** It buys VRAM headroom by moving some
  layers to system RAM, at the cost of a large drop in generation speed (every token now
  round-trips through the CPU for those layers) and heavy CPU utilization for the duration of
  the call.
- **How would you fit a bigger model than your card comfortably holds?** Several independent
  levers: a smaller quantization, a shorter context window, KV-cache quantization, or
  accepting partial offload for some layers, each measured against the quality and speed you
  actually need rather than assumed.
- **What's the difference between how this project handles GPU memory and how a production
  serving stack like vLLM does?** This project loads one model per role and keeps its
  footprint under a fixed budget for a single local user; vLLM's `gpu_memory_utilization` and
  PagedAttention manage a shared KV-cache pool across many concurrent requests of varying
  length, a multi-tenant problem this project doesn't have.
- **Why does an MoE model's VRAM footprint not match its "fast" reputation?** MoE models are
  fast per token because only a subset of experts activate per token, but all experts still
  have to be resident in memory; the speed benefit is a compute story, not a memory one.
