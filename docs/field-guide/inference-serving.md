# Inference serving: vLLM, llama.cpp's server, and when Ollama is enough

## The concept

An inference server turns a model file into an HTTP endpoint and decides, many times a
second, which requests run on the GPU together. Its parts are the same everywhere: a
scheduler that admits requests and forms batches, a KV-cache manager that hands out memory
for each sequence's keys and values, kernels for the model's layers in some number format,
and an API, nearly always OpenAI-compatible `/v1/chat/completions` plus the server's own.

**Prefill and decode.** A request is processed in two phases. Prefill runs the whole prompt
through the model at once: compute-bound, fast per token, and it decides the time to first
token. Decode then produces one token per step, and each step reads every weight from GPU
memory once: memory-bandwidth-bound, so one stream's speed is capped at roughly bandwidth
divided by the bytes of the weights. A 4B model at Q4_K_M is about 2.5 GB of weights; a card
that moves 360 GB/s tops out near 144 tokens/s for one stream however fast its arithmetic is.

**Batching** is how a server gets past that cap. Decoding several sequences in one step
reads the weights once for all of them, so aggregate throughput rises almost linearly with
batch size until the step becomes compute-bound or the KV cache runs out, while each
sequence's per-token latency rises only a little. **Static batching** waits for a batch to
fill and holds every slot until the longest sequence finishes. **Continuous batching**
(iteration-level scheduling) admits a new request at the next step and releases a finished
one immediately, so the batch stays full under uneven lengths. **Chunked prefill** splits a
long prompt into pieces scheduled between decode steps, so one long prompt does not stall
every other stream's next token.

**The KV cache** holds keys and values for every token of every live sequence:
`2 x layers x KV heads x head dim x bytes per element` per token. For the shipped Qwen3 4B
chat model (36 layers, 8 KV heads, head dim 128, f16) that is 144 KiB per token, about 1.1 GB
for one 8,192-token context. Concurrency is therefore bounded by memory, not compute: the
cache has to hold the sum of all live sequences' lengths. **PagedAttention** (vLLM) stores
the cache in fixed-size blocks allocated on demand, like virtual-memory pages, instead of one
worst-case contiguous buffer per sequence, so memory goes to tokens that exist; when blocks
run out, the scheduler preempts a sequence and recomputes it later. llama.cpp's server
divides a context of `-c` tokens among its slots, or with a unified KV buffer lets all
sequences share one pool.

**Prefix caching** keeps the KV entries of a prompt prefix and reuses them for the next
request that starts with the same tokens, skipping that part of prefill. vLLM hashes full
blocks of tokens and matches them across all requests (automatic prefix caching, on by
default). llama.cpp's server compares a request with what its slot last processed
(`cache_prompt`, on by default) and can shift matching chunks into place (`--cache-reuse N`)
or keep idle slots' caches in host memory (`--cache-ram`). Either way the win needs a stable
prefix: system prompt first, then whatever changes.

**Quantization formats** decide how weights (and optionally the KV cache) are stored:

- **GGUF** (llama.cpp, and so Ollama): one file with weights, tokenizer and chat template.
  K-quants such as Q4_K_M and Q5_K_M mix bit widths per tensor; Q8_0 is near-lossless; an
  importance matrix (`llama-quantize --imatrix`) improves low-bit quality. Runs on GPU, CPU,
  or split between them.
- **AWQ and GPTQ**: 4-bit weight-only formats in Hugging Face layout, calibrated on sample
  data, served by vLLM with fast Marlin kernels on recent NVIDIA cards. Activations stay
  16-bit.
- **FP8** (weights and activations in 8-bit floating point): about half the memory of bf16
  with small quality loss, needing hardware with FP8 support for the speed-up; **NVFP4** and
  **MXFP4** are 4-bit floating-point formats for the newest generation.
- **KV-cache quantization** is separate from weights: `q8_0` or `q4_0` in llama.cpp and
  Ollama, `fp8` in vLLM. It halves or quarters the per-token cost and so doubles or quadruples
  concurrency or context in the same memory, at some precision cost to attention.

**Throughput versus latency.** The numbers that describe a server under load are time to
first token (TTFT, queueing plus prefill), inter-token latency (ITL, or time per output token,
TPOT), end-to-end latency per request, and throughput (output tokens per second across all
requests, and requests per second). Raising concurrency raises throughput and every latency
together, until the KV cache is full and requests queue; the useful figure is the throughput
at the highest concurrency that still meets a latency target, sometimes called goodput.
Speculative decoding (a small draft model, or n-gram matches, proposes tokens the large model
verifies in one step) cuts latency for one stream and helps less when the batch is already
full.

### The three servers

| | Ollama | llama.cpp `llama-server` | vLLM |
|---|---|---|---|
| Model format | GGUF (safetensors imports go to a separate runner) | GGUF | Hugging Face safetensors: bf16, FP8, AWQ, GPTQ, compressed-tensors |
| Batching | Continuous, across `OLLAMA_NUM_PARALLEL` slots (default 1) | Continuous (`-cb`, on by default) across `-np` slots | Continuous, up to `--max-num-seqs`, chunked prefill on by default |
| KV memory | Fixed per slot: `num_ctx` times slots, allocated at load | `-c` tokens divided among slots, or one unified pool (`-kvu`) | Paged pool sized by `--gpu-memory-utilization` (default 0.92) or `--kv-cache-memory-bytes` |
| Prefix cache | Per slot, inherited from llama-server | Per slot (`cache_prompt`), `--cache-reuse`, host-RAM cache `--cache-ram` | Automatic, block-hashed, across requests (`--enable-prefix-caching`, on) |
| KV quantization | `OLLAMA_KV_CACHE_TYPE` (`f16`, `q8_0`, `q4_0`), global | `-ctk` and `-ctv` per K and V | `--kv-cache-dtype` (`fp8` and others) |
| Several models | Loads and evicts by `keep_alive` and `OLLAMA_MAX_LOADED_MODELS` | One model per process (a router mode can manage several) | One model per process |
| LoRA adapters | Rejected by `ollama create` since 0.40 | `--lora`, switched through `/lora-adapters` | Per request: `--enable-lora`, `--max-loras`, `--max-lora-rank` |
| CPU and partial offload | Yes | Yes (`-ngl`) | Weights streamed from CPU memory (`--cpu-offload-gb`) and KV offload exist; built for whole-GPU serving |
| Metrics | `/api/ps` | `/metrics` (with `--metrics`), `/slots` | `/metrics` (Prometheus) |

Ollama 0.40 runs GGUF models by launching a pinned, patched build of llama.cpp's
`llama-server` per loaded model, with `-c` set to `num_ctx` times `OLLAMA_NUM_PARALLEL` and
`-np` to the number of slots, and passes `OLLAMA_KV_CACHE_TYPE` through as `--cache-type-k`
and `--cache-type-v`. For GGUF models the kernels are the same; what Ollama adds is model
management (pull, tags, Modelfiles, loading and unloading on demand) and what it hides is most
of the server's flags.

Versions these details come from: vLLM 0.32.0 (`CacheConfig`: `gpu_memory_utilization`
0.92, `enable_prefix_caching` true, `kv_cache_memory_bytes` overriding the fraction;
`SchedulerConfig`: `enable_chunked_prefill` true; `--max-num-seqs` 256 and
`--max-num-batched-tokens` 2048 for the API server on cards under 70 GB; the quantization
methods list, which has no GGUF entry; `vllm bench serve`), llama.cpp v0.8.0 (the server
README's options table and endpoints), and Ollama 0.40.13 (the FAQ, `envconfig`, and the
launcher in `llm/llama_server.go`).

## Where this repo uses it

**One server, one request at a time.** Every model call goes to Ollama at
`SLOP_OLLAMA_BASE_URL`, and the app never sends two chat requests at once on purpose. The
eval runner (`src/slop_academy/evals/runner.py:run_eval`) runs cases one after another, the
web app's `src/slop_academy/web/jobs.py:JobManager` has a single worker thread, so Study,
Compare and Evals jobs queue rather than overlap, and Compare runs its engines in sequence
(the [serving-layer page](serving-layer.md) explains why). With `OLLAMA_NUM_PARALLEL` at its
default of 1 the server matches: one slot, one KV cache of the Modelfile's `num_ctx`. That is
what the VRAM estimate assumes: `src/slop_academy/vram.py:estimate_model` prices one context
of KV cache per model, reads `OLLAMA_KV_CACHE_TYPE` through
`src/slop_academy/vram.py:kv_bytes_per_element` (`KV_BYTES` maps `f16`, `q8_0` and `q4_0` to
2, 1 and 0.5 bytes), and adds `COMPUTE_OVERHEAD_MB` (250) for buffers. Raising the server's
parallelism multiplies the KV term by the slot count without the estimate knowing.

**Three API paths into the same server.** `src/slop_academy/llm.py:langchain_chat_model`
talks to Ollama's native `/api/chat` through `ChatOllama` (which can send `num_ctx` and
`keep_alive` per request); `src/slop_academy/llm.py:pydantic_ai_model` uses the
OpenAI-compatible `/v1` endpoint through PydanticAI's Ollama provider (no `num_ctx`, no
`keep_alive`: the Modelfile and the server's settings apply, and `llm.settings_ignored` is
logged when `SLOP_NUM_CTX` or `SLOP_OLLAMA_KEEP_ALIVE` is set for that path); and
`src/slop_academy/llm.py:adk_model` goes through LiteLLM's `ollama_chat` route. This is why
the Modelfiles in `ollama/` pin `num_ctx` and `num_gpu`: the KV cache is the same size
whichever path loads the model. The `/v1` path is also the one that would reach another
OpenAI-compatible server unchanged; the native path is Ollama-only.

**Model lifetime.** `SLOP_OLLAMA_KEEP_ALIVE` (`src/slop_academy/llm.py:DEFAULT_KEEP_ALIVE` is
five minutes) keeps a model loaded between calls so the next request skips the load;
`src/slop_academy/ollama_api.py:OllamaClient.loaded` reads `/api/ps` and
`src/slop_academy/ollama_api.py:OllamaClient.unload` sends `keep_alive: 0` to free the memory
now. `./slop vram` (`src/slop_academy/vram.py:collect`) puts the estimate, the loaded set and
`SLOP_VRAM_BUDGET_MB` (5000) side by side, and `src/slop_academy/vram.py:preflight` checks the
plan before every command that loads a model.

**What the prompts look like to a prefix cache.** Every engine's first message is
`src/slop_academy/engines/common.py:system_prompt`, identical for every question in one
process (the guardrail canary in it is drawn once per runtime), followed by the user message
from `src/slop_academy/engines/common.py:user_prompt`: the documents, then the question. So
the system prompt is a shared prefix across all questions, and the documents are not.
Within one answer, the agent engines (`lc-agent`, `pydantic-ai`) re-send the growing
conversation on every step of the tool loop, and the retries after a failed citation check
re-send the whole first exchange, so each later call shares a long prefix with the one before:
the case where a per-slot prompt cache pays off even at one request at a time.

**Measuring latency.** Every run records `latency_s`, `llm_calls`, `input_tokens` and
`output_tokens` on its `src/slop_academy/schemas.py:Usage`, copied to every eval row, and the
markdown report shows latency in `src/slop_academy/evals/report.py:COST_COLUMNS`. With
`SLOP_TRACING` on, each model call is a span with its own duration and token counts (the
[tracing page](tracing.md)); time to first token is the [streaming page](streaming.md)'s
subject and `src/slop_academy/engines/base.py:Engine.stream` is where it can be measured.

**What would use concurrency.** Three places would send parallel requests if the server
accepted them: concurrent eval cases ([review exercise
05](../exercises/review/05-concurrent-eval-cases.md) is a pull request that tries it), the
fan-out workers of a multi-agent graph ([lab 13](../labs/13-multi-agent-orchestration.md),
where LangGraph's `Send` runs workers in parallel and one slot serializes them), and several
users of the web app. Each needs `OLLAMA_NUM_PARALLEL` above 1 and the memory for one KV cache
per slot.

**Where another server plugs in.** Providers are fixed in
`src/slop_academy/config.py:PROVIDERS`, and by default the `openai` provider's PydanticAI path
builds the Responses-API model class (`src/slop_academy/llm.py:_cloud_model_class`) with the
key from `src/slop_academy/llm.py:KEY_ENV`. `SLOP_OPENAI_BASE_URL`
(`src/slop_academy/config.py:Settings.openai_base_url`) turns `openai:<name>` into a local
OpenAI-compatible server instead: a chat-completions client for each framework (LangChain's
`ChatOpenAI` with `base_url`; PydanticAI's `pydantic_ai/models/openai/_chat_model.py:OpenAIChatModel` with
a `pydantic_ai/providers/openai.py:OpenAIProvider` given a `base_url`; LiteLLM's `openai/`
prefix with `api_base`), with no API key needed. `./slop vram` still only knows about Ollama's
models, so a second server's memory is yours to account for.
[Lab 50](../labs/50-inference-serving.md) uses that setting to benchmark vLLM or
`llama-server` against Ollama under concurrent load, one server on the GPU at a time.

## Trade-offs and alternatives

- **Ollama, `llama-server` or vLLM.** Ollama is the right default for one user and a few
  models: it pulls, swaps and unloads models on demand, runs GGUF on any mix of GPU and CPU,
  and since it runs `llama-server` underneath, a GGUF model decodes at the same speed through
  it. `llama-server` directly gives every flag Ollama hides: `-np` and unified KV, the
  host-RAM prompt cache, slot save and restore, speculative decoding settings, LoRA switching
  and Prometheus metrics, at the cost of one process per model and doing model management
  yourself. vLLM is built for many concurrent requests on a dedicated GPU: paged KV memory,
  block-level prefix caching across all requests, CUDA graphs, FP8 and AWQ kernels and
  multi-LoRA; it wants Hugging Face weights, claims a fixed share of GPU memory at startup,
  takes tens of seconds or more to start, and its CPU offload (`--cpu-offload-gb`) streams
  weights over PCIe on every step, a stopgap rather than llama.cpp's per-layer split.
- **GGUF or Hugging Face formats.** GGUF is one portable file with flexible bit widths and
  CPU fallback, and is the only format Ollama and llama.cpp serve. vLLM 0.32 serves bf16,
  FP8, AWQ, GPTQ and compressed-tensors checkpoints and lists no GGUF method; moving a model
  between the two ecosystems means converting from the Hugging Face original, not from one
  quantized file to the other.
- **Weight bits or KV bits.** Quantizing weights from Q8_0 to Q4_K_M saves memory once per
  model; quantizing the KV cache from f16 to q8_0 saves memory per token per sequence. At one
  short request the weights dominate; at many long requests the KV cache does, and KV
  quantization is the cheaper quality trade.
- **Throughput or latency.** More slots or a larger `--max-num-seqs` raise throughput and
  every request's latency. An interactive app wants a concurrency limit that keeps TTFT and
  ITL inside a target; an offline eval or batch job wants the largest batch memory allows.
  Chunked prefill and a cap on batched tokens per step trade a little throughput for steadier
  inter-token latency.
- **Pre-allocated or paged KV memory.** Ollama and `llama-server` reserve the whole cache at
  load, so memory use is predictable and a request never fails for lack of KV space, but
  short requests waste what they reserve. vLLM's paged pool packs more sequences into the same
  memory and handles overload by preempting and recomputing, which shows up as latency spikes
  rather than errors.
- **Keep loaded or load on demand.** A resident model answers immediately and holds its
  memory; an unloaded one frees the card and costs a load (seconds) on the next request.
  `keep_alive` is that trade in one setting; a dedicated server keeps its one model loaded
  for good.
- **One server per model or one that swaps.** Two models behind one Ollama swap within the
  memory budget; two vLLM servers need memory for both at once, and a router or gateway in
  front picks the server ([lab 34](../labs/34-model-routing.md) does the swapping version).

## Common mistakes

The first three come from how this repository configures Ollama; the rest are what changing
servers invites.

- **Raising `OLLAMA_NUM_PARALLEL` without re-budgeting.** Each slot gets its own `num_ctx` of
  KV cache: at 4 slots the chat model's 1.1 GB of cache becomes 4.5 GB, and the model no
  longer fits the 5 GB budget. `./slop vram` estimates one slot, so it reports the old number.
  Lower `num_ctx`, quantize the KV cache, or keep one slot.
- **Expecting a speed-up from parallelism the app never asks for.** The eval runner and the
  web worker send one request at a time, so extra slots hold memory and change nothing. Batching
  helps only when requests overlap: concurrent cases, fan-out workers, several users.
- **Setting the context per request on one path and not the others.** `SLOP_NUM_CTX` reaches
  the LangChain and ADK paths and not the `/v1` path, so two engines can load the same tag at
  two context sizes, and Ollama reloads the model when the size changes. The Modelfile pin is
  the fix this repository uses.
- **A prefix that changes on every request.** Anything per-request at the start of the
  prompt (a timestamp, a request id, a per-call canary) defeats every prefix cache. The
  system prompt here is stable within a process; keep variable parts after it.
- **vLLM with its default memory fraction on a shared card.** `--gpu-memory-utilization` is a
  share of the whole card's memory (0.92 by default), not of what is free, and vLLM fills
  that share with KV blocks; on a card that also runs other models it either fails at startup
  or takes memory the others need. Set `--kv-cache-memory-bytes` (which overrides the
  fraction), `--max-model-len` and `--max-num-seqs` explicitly, and consider `--enforce-eager`
  to skip the memory CUDA graphs take.
- **`llama-server` left to size itself.** With `--fit` on (the default) the server adjusts the
  arguments you did not set to the free memory, which on a shared card takes the largest
  context that fits right now. Under a budget, set `-c`, `-np` and `-ngl` yourself.
- **Benchmarking one request and calling it throughput.** A single sequential client measures
  latency. Throughput needs concurrent clients at a stated concurrency or request rate, a
  warm-up, a fixed prompt and output length distribution, and the latency percentiles reported
  next to it.
- **Comparing servers with different models or quantizations.** Q4_K_M under Ollama against
  bf16 under vLLM compares formats, not servers. Hold the weights' format and the context
  length equal, or report the comparison as what it is.
- **Comparing with a warm prefix cache on one side.** A benchmark with a repeated prompt
  measures the cache. Decide whether shared prefixes are part of the workload (they are for a
  RAG app with a fixed system prompt), and give both servers the same chance to use them.
- **Two servers on one budget.** Starting vLLM or `llama-server` while Ollama still holds the
  chat model puts both in memory. `ollama ps` first, `ollama stop` what is loaded, and run one
  server at a time.

## How to debug it

- **What is loaded and where.** `./slop vram`, or `ollama ps`: a model whose `size_vram` is
  below its `size` is partly in system RAM and will be several times slower. `nvidia-smi` shows
  every process on the card, including servers Ollama does not know about.
- **What Ollama started.** The server log (`journalctl -u ollama` on a systemd install) prints
  the `llama-server` command line of each load, with `-c`, `-np` and the cache types: the
  quickest way to see what `OLLAMA_NUM_PARALLEL`, `OLLAMA_KV_CACHE_TYPE` and the Modelfile
  actually produced.
- **Slots and the prompt cache in `llama-server`.** `GET /slots` shows each slot's context
  size, processed tokens and speed; the timings in each response give `cache_n` (prompt
  tokens reused from the cache) and `prompt_n` (prompt tokens processed), so a request that
  should have reused a prefix and re-evaluated the whole prompt is visible. `--metrics` adds counters for prompt and generated tokens, requests
  processing and deferred, and busy slots per decode call.
- **vLLM's view.** The startup log states the KV cache size in tokens and the maximum
  concurrency it allows at `--max-model-len`; `/metrics` exports running and waiting requests,
  KV-cache usage, prefix-cache hit rate, TTFT and inter-token latency histograms. Waiting
  requests with the cache near full mean memory, not compute, is the limit.
- **Load testing any of them.** `vllm bench serve --backend openai-chat --endpoint
  /v1/chat/completions --base-url URL --model NAME --tokenizer HF_NAME --dataset-name random
  --random-input-len 2000 --random-output-len 300 --max-concurrency 4 --num-prompts 200`
  reports TTFT, TPOT, ITL and throughput against any OpenAI-compatible server, Ollama's `/v1`
  included; `--dataset-name prefix_repetition` exercises the prefix cache. Repeat at
  concurrency 1, 2, 4 and 8 and plot throughput against p95 latency.
- **From the app's side.** `./slop eval run -x serve-...` and `./slop eval diff` compare latency
  per case with a paired interval between two server configurations, on the app's real
  prompts; the tracing spans split each case's time into retrieval, model calls and guards.

## In production

- **Dedicated GPUs and one model per server.** Production serving gives each model its own
  GPU (or several, with tensor parallelism), keeps it loaded, and sizes the KV pool for the
  target concurrency at the target context length; CPU offload is not an option at scale.
- **Autoscaling on the right signal.** Queue depth, waiting requests and KV-cache utilization
  predict trouble; GPU utilization does not (a memory-bound decode can be slow at 40%). Scale
  out before the cache fills, because past that point latency climbs steeply.
- **A gateway in front.** Routing between models and servers, per-tenant rate limits and
  token budgets, retries on another replica, and request logging live in one place; the
  servers stay stateless apart from their caches. Prefix-aware routing sends requests that
  share a prefix to the same replica so its cache can serve them.
- **Prefill and decode apart.** At large scale prefill and decode run on separate pools
  (disaggregated serving), with the KV cache transferred between them, so long prompts do not
  slow other users' token streams; KV caches can also spill to host memory or storage and be
  shared across replicas.
- **Measured SLOs.** TTFT and ITL percentiles per model and per route, error and preemption
  rates, tokens per second per GPU, and cost per million tokens, against stated targets;
  "the GPU looks busy" is not a capacity plan.
- **Quantization as a release, not a flag.** A new quantization (FP8, AWQ, a lower GGUF
  quant) goes through the same eval gate as a new model, because quality loss is task-specific
  and shows up in the tails, not in averages.
- **Hosted inference instead.** A provider's API removes the GPU, the scheduler and the
  memory question and adds rate limits, price per token and less control over versions; the
  [cost and routing page](cost-and-routing.md) covers that side.

## Questions you should be able to answer

- **Why is decoding one stream memory-bound, and what does that imply for batching?** Every
  decode step reads all of the weights to produce one token, so one stream's speed is about
  memory bandwidth divided by weight size. Batching shares that read across sequences, so
  throughput rises almost linearly with batch size until compute or KV memory runs out.
- **What does continuous batching change compared with static batching?** It schedules per
  step: a new request joins at the next decode step and a finished one leaves immediately,
  instead of the batch waiting to fill and holding every slot until its longest sequence ends.
- **How much KV cache does the shipped 4B chat model need per token and per 8K context?**
  Two times 36 layers times 8 KV heads times head dim 128 times 2 bytes: 144 KiB per token in
  f16, about 1.1 GB for 8,192 tokens, half that with a `q8_0` cache.
- **What does PagedAttention solve?** Fragmentation and over-reservation: the cache is split
  into fixed-size blocks allocated as sequences grow, so memory holds real tokens rather than
  worst-case buffers, more sequences fit, and overload preempts a sequence instead of failing.
- **When does prefix caching help this app, and what would defeat it?** The system prompt is
  identical across questions in one process, and agent loops and retries re-send a growing
  conversation, so later calls share long prefixes. Anything variable placed before them, such
  as a timestamp or per-request id, would defeat it.
- **What happens to VRAM when `OLLAMA_NUM_PARALLEL` goes from 1 to 4?** Each slot gets its
  own `num_ctx` of KV cache, so the chat model's cache term counts four times, about 4.5 GB
  instead of 1.1 GB at 8K, and the budget no longer holds; `./slop vram` still estimates one slot.
- **Why does more parallelism not speed up `./slop eval run` here?** The runner sends one case
  at a time and the web app has one worker, so nothing overlaps; batching only helps when
  requests are in flight together.
- **Which is the better trade for many long requests: Q4 weights or a `q8_0` KV cache?**
  Usually the KV cache: weights are paid once per model while the cache is paid per token per
  sequence, so with many long sequences the cache dominates memory, and `q8_0` halves it with
  little quality loss.
- **When is Ollama enough, and when would you move to `llama-server` or vLLM?** Ollama is
  enough for one user, a few models swapped on demand, and GGUF on a shared or small card.
  Move to `llama-server` for its flags on the same kernels; move to vLLM for many concurrent
  users on a dedicated GPU, block-level prefix caching across requests, FP8 or AWQ kernels and
  multi-LoRA.
- **How should you set vLLM's memory on a card it shares?** Not with the default
  `--gpu-memory-utilization` 0.92, which is a share of the whole card. Pin
  `--kv-cache-memory-bytes`, `--max-model-len` and `--max-num-seqs`, and consider
  `--enforce-eager` to drop the CUDA-graph memory.
- **What do TTFT and ITL measure, and which phase drives each?** TTFT is queueing plus
  prefill, so long prompts and a busy queue drive it; ITL is the time per decode step, which
  rises with batch size and with prefills interleaved into the batch.
- **How do you benchmark two servers fairly?** The same model weights and format, the same
  context length, a stated input and output length distribution, a warm-up, several
  concurrency levels, and latency percentiles next to throughput; a single sequential client
  measures latency only.
