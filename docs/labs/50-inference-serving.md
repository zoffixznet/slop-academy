# Lab 50: inference serving: vLLM or llama.cpp against Ollama under load

## Goal

Find out what a serving engine buys you. Serve the budgeted chat model through a second
inference server (vLLM, or llama.cpp's `llama-server`), write a load generator, and measure
throughput and latency under concurrent load against Ollama on the same model and the same
prompts: time to first token, time per output token, end-to-end p50 and p95, and aggregate
output tokens per second at 1, 2, 4, 8 and 16 concurrent clients. Then turn on prefix caching
with the engines' real prompt shape, try one other quantization format, and finish with a
quality check: the `pydantic-ai` engine on `golden` through the new server, paired against
Ollama. One server at a time, inside the VRAM budget.

Time: about 5 to 7 hours hands-on. Installing a server is the slow part (vLLM needs a CUDA
build of PyTorch; llama.cpp ships release binaries or builds in minutes). Each load sweep is
10 to 20 minutes of unattended GPU time per server and configuration; the quality runs are
20 to 40 minutes each.

## Before you start

- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "Where VRAM actually
  goes", "The knobs and their trade-offs" and "How serving stacks handle the same problem". The
  KV cache arithmetic there is what decides how many concurrent sequences fit.
- [Streaming](../field-guide/streaming.md): "The concept". Time to first token only exists on
  a stream, so the load generator streams.
- [Cost and routing](../field-guide/cost-and-routing.md): "The concept", for turning tokens per
  second into a cost per answer.
- [The serving layer](../field-guide/serving-layer.md): "The job lock and the VRAM budget", for
  why this app runs one model call at a time and what that means for the numbers you get here.
- Failure modes [12, latency outliers](../field-guide/failure-modes.md#12-latency-outliers) and
  [13, transient model-server errors](../field-guide/failure-modes.md#13-transient-model-server-errors).
- Reading guide: [Ollama](../field-guide/reading-the-source/ollama.md), items 5 and 6 (the
  OpenAI-compatible path PydanticAI takes, which is the one the second server speaks too) and
  question 2.
- Design rationale: [the VRAM budget and derived model tags](../design-rationale.md#the-vram-budget-and-derived-model-tags).
- [Inference serving](../field-guide/inference-serving.md): "The concept" (prefill and decode,
  continuous batching, the KV cache), "The three servers", "Where this repo uses it" and "How
  to debug it".
- Related labs: [12](12-vram-budget-bigger-model.md) for the budget measurements,
  [18](18-production-concerns.md) for client-side timeouts and retries under load, and
  [32](32-cost-model.md) for what a token costs.
- Dependencies: one second server, installed outside the project's environment: vLLM
  (`vllm==0.32.0` in a virtual environment of its own, with the CUDA build of PyTorch it
  pins) or llama.cpp's `llama-server` (a release binary or a build from source; the details
  in this lab come from v0.8.0). The LangChain engines also need `langchain-openai==1.6.2`,
  described with the hook below; the PydanticAI and ADK engines need nothing new.

## Background

Ollama wraps llama.cpp for one user on one machine. It loads a model per tag, serves
`OLLAMA_NUM_PARALLEL` requests at once (each one gets its own share of the context, so the KV
cache grows with the slot count) and queues the rest. That is the right design for this app,
which runs one model call at a time. A server for many users schedules differently.

**vLLM** batches continuously: at every decoding step it adds waiting requests to the running
batch and drops finished ones, instead of waiting for a whole batch to finish. PagedAttention
stores the KV cache in fixed-size blocks allocated on demand, so memory is not reserved for
each request's maximum length, and identical prompt prefixes can share blocks (prefix
caching, on by default in recent versions; check `vllm serve --help` for yours). vLLM reserves
memory up front: `--gpu-memory-utilization` is the fraction of the whole card the instance may
take, weights plus KV cache, so on a shared card it is your budget divided by the card's
memory, not the 0.92 default. It serves Hugging Face checkpoints; for a 4B model inside a few gigabytes
that means a 4-bit AWQ or GPTQ build (check the model card for the quantization and the
licence). Its GGUF support is limited. `--max-model-len` and `--max-num-seqs` bound the
context and the batch; `--kv-cache-dtype fp8` halves the cache.

**llama.cpp's `llama-server`** serves the same GGUF file Ollama uses (`ollama show --modelfile
<tag>` prints its path on the FROM line). `-ngl 99` puts every layer on the GPU, `-c` is the
total context shared across `-np` parallel slots, continuous batching is on by default, `-ctk`
and `-ctv` quantize the KV cache (with flash attention), and a request's `cache_prompt` reuses
the slot's cached prefix. `llama-quantize` converts between GGUF formats (Q4_K_M, Q5_K_M,
Q8_0 and the IQ formats), which is the quickest way to compare quantization formats on the
same weights.

What to measure: **TTFT** (time to first token, dominated by prompt processing and queueing),
**TPOT** (time per output token after the first), **end-to-end latency** per request with its
p50 and p95, and **throughput** (output tokens per second summed over all clients). As
concurrency rises, throughput climbs until the server saturates and latency climbs after it;
the knee of that curve is the number to know. Compare servers on the same work: the same
prompts, the same output length (set `max_tokens`, and ask for long answers or use the
server's option to ignore end of sequence where it has one), warm-up requests discarded.

The hook: `SLOP_OPENAI_BASE_URL` (`openai_base_url` in `src/slop_academy/config.py`). Set to an
OpenAI-compatible server such as `http://127.0.0.1:8000/v1`, every `openai:` model goes there
over Chat Completions and needs no `OPENAI_API_KEY` (a server started with a key gets
`SLOP_OPENAI_BASE_URL_API_KEY`; your OpenAI key is never sent to it). `pydantic_ai_model()` and `adk_model()` in
`src/slop_academy/llm.py` already follow it, so `--model openai:<served name>` runs the
`pydantic-ai` and `adk` engines against the new server. The LangChain engines need
`langchain-openai`, which is not installed; `langchain-openai==1.6.2` is the release that fits
the pinned `langchain-core`. `./slop vram` and `./slop doctor` only see Ollama: measure the other
server with `nvidia-smi`.

## Where to work

- A load generator of your own in `scripts/` (`loadtest.py`, say): asyncio and `httpx`,
  streaming `/v1/chat/completions` (Ollama has the same endpoint at `/v1`, so one client
  measures every server), N concurrent workers, one JSON line per request (start, first
  token, end, prompt and output tokens, status) and a summary with percentiles. Ask for a
  usage chunk at the end of the stream (`stream_options: {"include_usage": true}`) rather than
  counting chunks. `bootstrap_mean()` in `src/slop_academy/evals/stats.py` gives intervals.
- Prompts: real ones. `scripts/capture_trace.py --json` writes every span of an engine run with
  its full prompt; a few dozen captured prompts have the shape the app sends, a long shared
  system prompt and retrieved chunks. Keep a second set with the shared prefix scrambled for
  the prefix-cache comparison.
- A start script per server with the flags you settle on, so a run can be repeated.
  vLLM also has `vllm bench serve`; use it to cross-check your generator's numbers, not
  instead of it.
- The quality check through `./slop eval run`, below.
- `tests/test_lab_hooks_49_51.py` shows `openai:` models going to a configured server.

## Hints

- One server at a time. Stop Ollama's chat model (`ollama stop slop-qwen3-4b-instruct`) before
  starting the other server and confirm with `nvidia-smi`; stop the other server before going
  back. During `./slop eval run` Ollama still loads the embedder, so the second server's share of
  the budget is the budget minus the embedder.
- vLLM on a shared card: set `--gpu-memory-utilization` from your budget, then check
  `nvidia-smi` after start-up. The CUDA context and CUDA graphs take memory too;
  `--enforce-eager` gives some back at a speed cost. If the KV cache comes out too small for
  `--max-model-len`, vLLM refuses to start and says how much it found.
- Same work on every server: same prompts, same `max_tokens`, temperature 0, same order. The
  same quantization too, when the question is the server rather than the format: Q4_K_M in
  Ollama against Q4_K_M in `llama-server` isolates the scheduler.
- Concurrency 1 is the single-user case this app lives in. A server can lose there and still
  win at 16.
- Prefix caching shows in TTFT, not in throughput. Compare the real prompt set with the
  scrambled one, and look at the server's metrics endpoint for cache hit counts
  (`llama-server --metrics`, vLLM's `/metrics`).
- For the quantization format, keep the model and server fixed and change only the weights
  (Q4_K_M against Q8_0 or IQ4_XS through `llama-quantize`, or AWQ against GPTQ in vLLM), and
  measure both speed and quality: a faster format that loses answers is not faster.
- Run the quality comparison with `--no-judge`. The judge defaults to the configured Ollama
  chat model, and loading it next to the second server breaks the budget. The judge-free
  columns (schema, citations, refusals, retrieval) are what this comparison needs.

## Eval command

```sh
./slop eval run -e pydantic-ai -d golden -n 60 --no-judge -x lab50-ollama --note "Ollama, Q4_K_M"
ollama stop slop-qwen3-4b-instruct
SLOP_OPENAI_BASE_URL=http://127.0.0.1:8080/v1 ./slop eval run -e pydantic-ai -d golden -n 60 --no-judge --model openai:qwen3-4b-instruct -x lab50-llama-server --note "llama-server, same GGUF"
./slop eval diff <lab50-ollama run> <lab50-llama-server run>
./slop eval history -p lab50-
```

The load numbers come from your generator: a table per server and configuration with TTFT
p50 and p95, TPOT, end-to-end p50 and p95 and aggregate tokens per second at each concurrency
level, with intervals, plus the VRAM `nvidia-smi` reported. Say where each server saturates,
what prefix caching did to TTFT, what the other quantization did to speed and to the paired
diff, and which server you would run this app on and why.

## Stretch goal

Put the second server behind the app for real: install `langchain-openai==1.6.2` in the lab's
environment, run every engine through it, and compare `./slop compare` over all engines with
Ollama. Then serve a LoRA adapter (vLLM's `--enable-lora`, or `llama-server --lora`) next to
the base model and measure what it costs in throughput.

## Checkpoint questions

1. At concurrency 1 Ollama and `llama-server` are within noise of each other, and at 16 one of
   them has twice the throughput. What changed between the two measurements, and which
   setting on each server decides it?
2. vLLM refuses to start with the context length you asked for. Walk through the memory
   arithmetic that produced the refusal and the three settings you could change, with what
   each one costs.
3. Prefix caching cut TTFT on the real prompts and did nothing on the scrambled ones. What
   does that tell you about how this app's prompts are built, and how would you order a
   prompt's parts to get more out of it?

---

Solution notes: [solutions/50-inference-serving.md](solutions/50-inference-serving.md). Open them only after attempting the lab.
