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
  need very different amounts of headroom at the same context length. The cache is allocated
  for the configured maximum context when the model loads, and once per parallel request slot
  the server is configured for, whether or not any request uses that much.
- **Compute and batch buffers**, a smaller, roughly fixed overhead per loaded model
  (scratch space for the forward pass), independent of context length.
- **Per-model overhead**: the same weights loaded twice (two processes, or a chat model and a
  judge model that happen to be the same tag) cost VRAM twice unless the server shares them.

### How to measure it

`ollama ps` (or `GET /api/ps`, whose `size_vram` field is the number that matters) shows
what's actually resident right now, cross-checked against `nvidia-smi` for anything Ollama
isn't accounting for. `GET /api/show` returns model metadata (`model_info`, including block
count, KV head count, key/value length) needed to *estimate* a model's footprint before
loading it, which is different from measuring what's loaded. The difference between the two
numbers `/api/ps` reports, `size` and `size_vram`, is how much of the model sits in system
RAM: a loaded model whose `size_vram` is under 99% of its `size` is partly offloaded.

## Where this repo uses it

`src/slop_academy/vram.py` estimates every configured model's VRAM from `/api/show` metadata
and the configured `num_ctx`, and compares that estimate against what's actually loaded
(`/api/ps`) and against `Settings.vram_budget_mb` (default 5000):

```python
kv = layers * kv_heads * (k_len + v_len) * kv_bytes * ctx
```

(`src/slop_academy/vram.py:estimate_model`; `ENCODER_ARCHS` skips the KV-cache term for
embedding models, which keep no cache between requests, and gives them a 50 MB allowance
instead of the decoder models' `COMPUTE_OVERHEAD_MB`, 250, "measured ~200-300 MB for 4B-8B
models", which stands in for compute/batch buffers). `kv_bytes_per_element()` reads
`OLLAMA_KV_CACHE_TYPE` from the environment (`f16` = 2 bytes, `q8_0` = 1, `q4_0` = 0.5) so the
estimate tracks a KV-cache-quantization setting if one is in effect. The models in the plan
come from `src/slop_academy/vram.py:configured_models`: the embedder always, the chat model
when its provider is Ollama, the judge only when it is an Ollama model *different* from the
chat model, and the guard model only when `guard_classifier` is on.
`src/slop_academy/vram.py:build_report` applies `Settings.num_ctx` to the chat model alone:
the judge goes through the PydanticAI `/v1` path and the guard and embedder send no context
option, so they load at their Modelfile's `num_ctx` and are estimated at it.

`./slop vram` (`src/slop_academy/cli.py:vram`) prints a table of every configured model's
estimate (weights, KV cache, buffers) next to what's actually loaded, flags any model that's
partially offloaded to system RAM (`ModelEstimate.offloaded`, shown as `(+N MB in RAM)` in the
loaded column), lists other models Ollama has resident that are not in the plan, and exits with
code 9 when either the configured plan or the currently loaded set is over budget
(`VramReport.problems()`). `src/slop_academy/vram.py:preflight` runs the plan half of that
check (the configured models' estimate against the budget; what is loaded right now is only
logged) before any command that is about to load a model: `ask`, `explain`, `study`,
`screener`, `ingest`, `eval run`, `eval synth` and `compare` all call
`src/slop_academy/cli.py:vram_preflight` first, and every job in the web app runs it before its
model work (`preflight` in `src/slop_academy/web/app.py`, which turns the warning into a
`warning` event on the job's stream). Over budget it warns, or with `SLOP_VRAM_STRICT=true`
refuses outright with a `VramBudgetExceeded` error (exit code 9, hint "pick smaller models or a
smaller num_ctx"). It is skipped quietly when Ollama cannot be reached (the real call reports
that properly) and when no Ollama model is configured at all. The System screen in the web app
shows the same report as a live panel (`src/slop_academy/web/templates/_vram.html`, refreshed
every five seconds from `/partials/vram`; `/api/system` carries it as JSON).

### The knobs, as configured here

- **Model choice and quantization.** `ollama/slop-qwen3-4b-instruct.Modelfile` pins a
  non-thinking, already-quantized (Q4_K_M) instruct model rather than a larger thinking
  model, specifically because it fits the budget without any offload. The derived tag name
  hides the Qwen family from PydanticAI, which picks a model profile by name prefix, so the app
  passes the base model's profile explicitly (`DERIVED_TAG_BASES` in `src/slop_academy/llm.py`,
  explained in `ollama/README.md`; a unit test fails when a Modelfile has no entry there).
- **`num_ctx`.** Set once, in the Modelfile (`PARAMETER num_ctx 8192` for chat,
  `PARAMETER num_ctx 2048` for the embedding and guard models), so the KV-cache footprint is
  predictable and identical on every API path (native `/api/chat`/`/api/embed` and the
  OpenAI-compatible `/v1` endpoints PydanticAI and LiteLLM use). `Settings.num_ctx` can
  override this per request on the LangChain and ADK paths, but doing so with a value larger
  than the Modelfile's grows the KV cache past what was budgeted for. The PydanticAI path (the
  `pydantic-ai` engine and the eval judge) cannot send it: `/v1` has no `num_ctx` field, so
  those calls always run at the Modelfile's context, and `src/slop_academy/llm.py` logs an
  `llm.settings_ignored` warning when the setting is set for that path rather than dropping it
  silently.
- **Full GPU placement.** Every committed Modelfile sets `PARAMETER num_gpu 99` (fit the
  whole model on the GPU) rather than a partial layer count; see the trade-off below.
  `make models-cpu` builds explicit `-cpu` variants with `num_gpu 0`, and
  `SLOP_OLLAMA_DEVICE=cpu` (`Settings.ollama_tag`) routes every model to its variant, so
  CPU-only is a deliberate mode and never a silent fallback.
- **`ollama_keep_alive`** (`Settings.ollama_keep_alive`, default `"5m"`) controls how long a
  model stays resident after its last request, so a model isn't held in VRAM indefinitely
  just because it was used once. It reaches Ollama on the LangChain path (`ChatOllama`), the
  ADK path (`LiteLlm`) and the embedder (`OllamaClient.embed`); models loaded by the
  PydanticAI path follow the server's `OLLAMA_KEEP_ALIVE` (same warning as above when a
  non-default value is set). `OllamaClient.unload()` sends a request with `keep_alive: 0`
  to drop a chat model now, which lab 34 points at for swapping one model out before loading
  another.
- **The budget itself** is a setting, `SLOP_VRAM_BUDGET_MB` (`Settings.vram_budget_mb`), not
  a constant, so it's specific to whatever the rest of the machine needs.

## The knobs and their trade-offs

- **Smaller or more heavily quantized models** reduce weights linearly-ish with parameter
  count and roughly linearly with quantization bits, at some quality cost that's model- and
  task-dependent; the only way to know if it's an acceptable cost for a given use case is to
  measure it (`./slop compare --model`).
- **`num_ctx`** trades context length directly for KV-cache size; halving it roughly halves
  the KV-cache term in the formula above, which matters most for models with many layers or
  many KV heads.
- **Partial layer offload (`num_gpu N`)** puts some transformer layers on GPU and the rest on
  CPU. It buys headroom under a tight budget, but every token now crosses the PCIe bus for
  the CPU-resident layers, cutting throughput sharply and loading the CPU; measured
  differences of several times slower are typical, not an edge case, and worth confirming
  with `./slop vram` plus a manual `tokens/s` measurement rather than assuming. `num_gpu`
  counts layers, not bytes: the estimate still prices the whole model, and `size` minus
  `size_vram` on `/api/ps` is what actually landed in system RAM.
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
- **`OLLAMA_NUM_PARALLEL`** is the server's request concurrency, and each parallel slot gets
  its own KV cache when the model loads: at 4 slots the chat model's KV-cache term counts
  four times. The budget here assumes one slot, which is also what the single-worker web
  queue and the one-case-at-a-time eval runner send.
- **Embedding model size and context** are easy to overlook: an embedding model's weights
  still cost VRAM even though it keeps no KV cache, and a larger embedding model can cost
  more than a small chat model.
- **MoE (mixture-of-experts) models** have a small *active* parameter count per token but
  still need every expert's weights resident in memory, so their VRAM footprint reflects the
  full parameter count, not the active one; "MoE is fast" does not imply "MoE is small."

## Measuring the trade-off: a worked example

The numbers below are one example comparison against a 5 GB budget for everything this
project loads. Re-run
`./slop vram` and your own throughput measurement on your own hardware before trusting any of
these; they illustrate the shape of the trade-off, not a portable benchmark.

| Model config (Ollama) | VRAM | Speed |
|---|---|---|
| `qwen3:4b-instruct` (Q4_K_M, non-thinking), `num_gpu 99`, `num_ctx 8192` | 3.9 GB | ~6200 tok/s prompt (2.9k-token prompt), ~144 tok/s generation |
| `nomic-embed-text`, `num_gpu 99`, `num_ctx 2048` | 0.5 GB (`./slop vram` estimates 0.3 GB: weights plus a fixed encoder overhead) | |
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
(`./slop compare --model`), and whether the machine has CPU headroom to spare. Lab 12 works
through this comparison directly; its [solution notes](../labs/solutions/12-vram-budget-bigger-model.md)
record one run of it: halving the context freed 0.69 GB (close to the estimate's KV-cache
term), the 8B model with 24 of 36 layers on the GPU sat at 4.18 GB of VRAM with 2.39 GB in
RAM, and on ten golden cases it fixed four citation checks the 4B model failed at two and a
half times the latency.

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

## In production

What changes when the single local user becomes a service, or when the model moves to a
cloud provider:

- **The budget becomes capacity.** One model per server, sized by the number of concurrent
  sequences the KV-cache pool must hold rather than by one request: `max_model_len` times the
  per-token cache size times the target concurrency, which is why serving stacks make the
  context ceiling and the batch size explicit settings. Continuous batching (new requests
  join a running batch at the next token) and prefix caching (shared system prompts and
  repeated `<documents>` blocks keep one copy of their KV entries) are the two mechanisms
  that turn memory into throughput; both exist because the KV cache, not the weights, is
  what scales with load.
- **Placement is never partial.** A production server that cannot fit the model is resized,
  sharded (tensor parallelism across GPUs) or given a smaller quantization (AWQ, GPTQ, FP8),
  not offloaded to the CPU; the speed cost measured above is the reason. Quantized serving
  formats differ from Ollama's GGUF quantizations and need their own quality measurement.
- **Several models means an eviction policy.** `OLLAMA_MAX_LOADED_MODELS` plus `keep_alive`
  is a small LRU; a gateway in front of several single-model servers is the usual shape at
  scale, and model routing (lab 34) moves from "unload one, load the other" to "send the
  request to the right server".
- **The check turns into monitoring.** `./slop vram` is a point-in-time report; a service
  exports what `/api/ps` or the GPU driver reports (resident bytes, offloaded layers, cache
  utilization) as metrics and alerts on a model that loaded partly in RAM, because that
  failure is silent and only shows up as latency.
- **With a cloud provider the budget is gone and replaced by two others.** Rate limits
  (requests and tokens per minute) and price per token take over: `preflight()` returns
  `None` when no Ollama model is configured, and the useful guards become a rate limiter and
  a cost budget (labs 18 and 32). Context length is still a cost, now in money per request
  rather than in bytes on a card. The embedder usually stays local, so the plan still has one
  Ollama model in it.

## Common mistakes

Each of these happened here, in the code or in a review exercise built from a real slip.

- **An estimate that counts K but not V.** Folding `key_length` and `value_length` into one
  `head_dim` and using it once halved the KV-cache estimate at every context length. An
  under-estimate is the dangerous direction: the budget check passes, and the excess shows up
  as partial offload that the server does without complaint. The formula is pinned with a
  worked number from a real `/api/show` payload
  (`tests/test_vram.py:test_chat_estimate_matches_kv_formula`); a test that only checked "the
  estimate grows with `num_ctx`" would have passed. [Exercise 06](../exercises/06-vram-kv-estimate.md)
  is this bug, reported as a user would see it.
- **Applying `SLOP_NUM_CTX` to every model in the plan.** The override only reaches the chat
  model, but the report once estimated the judge, guard and embedder at it too, with a
  context they never load with. `build_report()` now passes it for the chat role only
  (`tests/test_vram.py:test_num_ctx_override_applies_to_the_chat_model_only`).
- **Setting an option on a path that drops it.** `num_ctx` and `keep_alive` were configured
  for every engine, and the PydanticAI engine and the judge silently ignored both, because
  Ollama's OpenAI-compatible endpoint has no such fields. A setting that is ignored is worse
  than one that is missing; the factory now logs `llm.settings_ignored` for that path.
- **"Using the headroom" by raising `num_ctx` per request.** The exercise 06 report starts
  this way: `./slop vram` said the plan fit, the user raised the context, and the KV cache grew
  past the plan. The Modelfile's context is the budgeted one; a per-request override that
  exceeds it changes the footprint for every call that carries it.
- **Concurrency that multiplies the KV cache.** A pull request that ran eval cases four at a
  time reported a run going from 40 to 15 minutes. Against a local server that can only
  happen with parallel slots, each with its own KV cache, so the measurement itself was the
  evidence that the budget had been broken; the quiet alternative, the server queueing the
  requests, inflates every case's `latency_s` with time spent waiting. Review exercise
  [05](../exercises/review/05-concurrent-eval-cases.md) walks through both.
- **Two chat models resident at once.** Comparing models (`./slop compare --model`, lab 12,
  lab 34) is where this happens: the judge is the default chat model, so a judged run of a
  second chat model keeps both loaded. The lab 12 run used `--no-judge`, `keep_alive` 0 and an
  explicit stop between tags; lab 34 asks for an assertion on the sum of `size_vram` over the
  loaded models inside the run, not a glance at `./slop vram` beforehand, because `keep_alive`
  expiry is not a guarantee.
- **Quoting the estimate as the measurement.** The embedding model's footprint was given as
  0.3 GB in one place (the estimate) and 0.5 GB in another (what `/api/ps` reports). Docs now
  quote the measured figure and name the estimate next to it, which is also how the `./slop
  vram` table is laid out: a consistent gap between the two columns is a bug in the
  estimator, not noise.
- **A bigger model that thinks.** Swapping `qwen3:8b` in for the 4B instruct model brings a
  thinking model, whose answers start with a reasoning block that breaks structured-output
  parsing unless thinking is turned off; the engines send `think: false` on every path for
  this reason (`SLOP_REASONING=off`, the default). Memory is not the only thing a model swap
  changes, and thinking tokens fill the same KV cache as everything else
  ([reasoning models](reasoning-models.md)).

## How to debug it

- **`./slop vram`, then `./slop vram --json`.** The table has the estimate per model and the
  loaded size next to it; `(+N MB in RAM)` on a loaded model is partial offload, a `problems`
  list and exit code 9 mean the plan or the loaded set is over budget, and the `other` rows
  are models Ollama holds that are not in the plan (another application's, or a tag from an
  earlier experiment still inside its `keep_alive`).
- **`/api/ps` directly** (`ollama ps`, or `OllamaClient.loaded()`): `size_vram` under 99% of
  `size` is the offload test `ModelEstimate.offloaded` applies. The Ollama server log says how
  many layers it placed on the GPU when a model loads, which is the other way to catch a
  partial placement.
- **`./slop --verbose`** prints the preflight line on every model-loading command:
  `event=vram.preflight estimate_mb=... loaded_mb=... budget_mb=... over=...` (`over` compares
  the estimate, not `loaded_mb`, with the budget), and
  `event=llm.settings_ignored path="pydantic-ai /v1" ...` when a context or keep-alive setting
  will not reach that path. `SLOP_VRAM_STRICT=true` turns the warning into the error, which is
  the setting to use in a script that must not start a run over budget.
- **`./slop doctor`** names the `make models` target for any budgeted tag that is missing, and
  with `SLOP_OLLAMA_DEVICE=cpu` adds a `cpu-only placement` check that fails when any model
  is on the GPU.
- **In the web app**, the System screen's VRAM panel refreshes every five seconds, and a job
  whose preflight warned carries a `warning` event in its progress log before the first step.
- **In an eval**, a latency column that jumped several-fold between two runs with no code
  change is the usual symptom of a model that stopped fitting. `./slop eval diff` lists the
  settings that differ between the runs (`chat_model`, `num_ctx`, `judge_model` and the guard
  settings are all in the experiment record), so a context or model change shows up next to
  the latency row.
- **Offline**, `tests/test_vram_checker.py` drives `collect()` and the CLI with canned
  `/api/tags`, `/api/show` and `/api/ps` answers (the `/api/show` payloads are real ones,
  saved under `tests/fixtures/ollama/`), so a change to the estimator or the report can be
  tested without a server;
  `tests/test_property_vram.py` pins that the estimate is monotone in context length and
  layer count and linear in the KV-cache bytes. The smoke suite (`make smoke`) asserts the
  loaded models are fully on the GPU and inside the budget against a real server.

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
- **The estimate does not know about partial offload.** For a tag with `num_gpu 24` the
  estimate prices the whole model; `size_vram` on `/api/ps` is what is on the card. Read the
  loaded column, and the `offloaded` flag, for those tags.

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
- **Your estimate is consistently half the loaded size at every context length. Where is the
  bug?** In the only term that scales with context: the KV cache. Weights are the file size
  and the buffers are a constant, so a constant ratio means a missing factor in the cache
  formula (here, counting keys but not values). Check an estimator against the measurement it
  predicts, not against a property such as "grows with context".
- **Which settings reach which API path?** `num_ctx` and `keep_alive` are request options on
  Ollama's native API (the LangChain and ADK paths and the embedder) and do not exist on the
  OpenAI-compatible `/v1` endpoint (the PydanticAI engine and the judge), which runs at the
  Modelfile's context and the server's `OLLAMA_KEEP_ALIVE`. Placement (`num_gpu`) and the
  default context are therefore pinned in the Modelfile, where every path inherits them.
- **How can an eval run that got faster have broken the budget?** A local server only
  speeds up concurrent requests by running them in parallel slots, and each slot allocates
  its own KV cache; a run that went from 40 to 15 minutes under four-way concurrency was
  holding four caches. Without parallel slots the requests queue and the per-case latency
  numbers absorb the waiting instead.
- **How do you compare two chat models inside one budget?** One at a time: a short
  `keep_alive` or an explicit unload between them, the judge either not run (`--no-judge`) or
  on a provider that costs no VRAM, and an assertion on the sum of `size_vram` during the run
  rather than a glance at `./slop vram` before it. Measured generation speed needs several
  warm answers, not one.
- **What does `offloaded` mean on a model and how is it computed?** The model is loaded
  but part of it sits in system RAM: `size_vram` from `/api/ps` is below 99% of `size`.
  It is reported as a problem even when the plan fits, because the symptom is a slow,
  CPU-heavy model rather than an error.
- **What replaces the VRAM budget when the model is a cloud API?** Rate limits and cost:
  requests and tokens per minute instead of bytes, a price per token instead of a card, and
  a budget guard that stops a run on spend rather than a preflight that stops it on memory.
  The embedder usually stays local, so part of the plan survives.
