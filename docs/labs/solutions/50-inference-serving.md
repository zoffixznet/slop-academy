# Lab 50 solution notes: llama-server against Ollama under load

Open this only after attempting [the lab](../50-inference-serving.md).

## Approach

The second server is llama.cpp's `llama-server`, from the project's release tarball (the CUDA
build; no compiler or CUDA toolkit needed). It serves the exact GGUF file Ollama already has
for the budgeted tag (`ollama show --modelfile slop-qwen3-4b-instruct` prints the blob's path
on its `FROM` line), so the first comparison holds everything equal except the process in
front of the kernels: Ollama's pinned `llama-server` with one slot, against the upstream
`llama-server` with one slot, then with four and eight. vLLM was not run: it wants a CUDA
build of PyTorch and an AWQ or GPTQ checkpoint instead of the GGUF, and it reserves a fixed
share of the card at start-up (`--gpu-memory-utilization`, `--kv-cache-memory-bytes`) plus a
CUDA context of its own, which on a 12 GB card shared with another application leaves a 4B
model with very little KV cache inside 5 GB. The notes say what the vLLM arithmetic would be
where it matters.

Three pieces of code, all in `scripts/`, on the solution branch `solutions/lab-50` in full
(the load generator and its tests are too long to inline; the snippets below are the parts
that matter):

1. `scripts/loadtest.py`, the load generator: asyncio and `httpx`, N workers pulling prompts
   from one list in a fixed order, each request streaming `/v1/chat/completions` with
   `stream_options.include_usage` so the token counts come from the server rather than from
   counting chunks. One JSON line per request (start, first token, end, prompt and output
   tokens, status, and llama-server's `timings` when asked for), a summary per concurrency
   level (time to first token, time per output token and end-to-end latency as a mean with a
   95% bootstrap interval from `src/slop_academy/evals/stats.py:bootstrap_mean`, plus p50 and
   p95; aggregate output tokens per second over the level's wall-clock time) and a markdown
   row per level.
2. `scripts/lab50_prompts.py`, the prompt set: the first 48 golden questions, each run through
   the app's own retriever and formatted with `src/slop_academy/engines/common.py:system_prompt`
   and `src/slop_academy/engines/common.py:user_prompt`, so every prompt has the shape the
   engines send (one shared system prompt of a few hundred tokens, then five excerpts and the
   question, about 1,500 tokens in all). `--scrambled` writes a twin set with a unique first
   line in every system prompt: same length within a few tokens, no shared prefix, which is
   the control for the prefix-cache comparison.
3. `scripts/lab50-llama-server.sh`, the start script: every memory-relevant flag explicit
   (`-c` as context per slot times slots, `-np`, `-ngl 99`, `--fit off` so the server does not
   size itself to whatever memory is free, `-fa on`, `-ctk` and `-ctv`, `--jinja`, `--metrics`,
   an `--alias` so the app can name the model), configured through environment variables so
   each run's settings are one line in a log.

The work is the same for every server and configuration: the same 32 prompts in the same
order at concurrency 1, 2, 4, 8 and 16, `max_tokens` 256, temperature 0, two discarded
warm-up requests before each level. Within the budget, one server on the GPU at a time:
`ollama stop` before `llama-server` starts, `nvidia-smi` after it is up, and the server killed
before Ollama is used again.

## The code

### The streaming request (`scripts/loadtest.py`)

The timestamps that matter are taken around the stream, not around the call: the first
chunk whose delta carries content (Ollama sends a role-only delta first), and the end of the
stream. The usage chunk arrives last with empty `choices`; a server that sends none gets its
output counted from the chunks, which for these servers is one token each.

```python
async def stream_request(client, *, label, concurrency, prompt, model, max_tokens,
                         temperature, extra_body, timeout, t0) -> Record:
    body = {
        "model": model, "messages": prompt["messages"], "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens, "temperature": temperature, **extra_body,
    }
    start = time.perf_counter()
    first = None; chunks = 0; prompt_tokens = None; completion = None; timings = None
    status, error = "ok", None
    try:
        async with client.stream("POST", "/chat/completions", json=body, timeout=timeout) as r:
            if r.status_code != 200:
                status, error = "error", f"HTTP {r.status_code}: ..."
            else:
                async for line in r.aiter_lines():
                    for chunk in parse_sse([line]):
                        if _delta_has_token(chunk):
                            chunks += 1
                            if first is None:
                                first = time.perf_counter()
                        if usage := chunk.get("usage"):
                            prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                            completion = usage.get("completion_tokens", completion)
                        if chunk.get("timings"):
                            timings = chunk["timings"]
    except (TimeoutError, httpx.HTTPError, json.JSONDecodeError) as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
    end = time.perf_counter()
    return Record(..., start=start - t0, first_token=None if first is None else first - t0,
                  end=end - t0, prompt_tokens=prompt_tokens,
                  completion_tokens=chunks if completion is None else completion,
                  status=status, error=error, chunks=chunks, timings=timings)
```

The per-request numbers are properties of the record: `ttft = first_token - start`,
`tpot = (end - first_token) / (completion_tokens - 1)` (undefined for a one-token answer),
`e2e = end - start`. Workers share one index into the prompt list, so concurrency changes
how many requests are in flight and nothing else:

```python
async def run_level(client, prompts, *, label, concurrency, requests, **kw) -> Level:
    t0 = time.perf_counter()
    next_index = 0
    records = []

    async def worker():
        nonlocal next_index
        while next_index < requests:
            i = next_index
            next_index += 1
            records.append(await stream_request(client, label=label, concurrency=concurrency,
                                                prompt=prompts[i % len(prompts)], t0=t0, **kw))

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    records.sort(key=lambda r: r.start)
    return Level(concurrency, time.perf_counter() - t0, records)
```

Throughput is `sum(completion_tokens) / wall_s` over the level: a sum over a fixed wall-clock
window, so it gets no bootstrap interval (resampling requests would not resample the clock).
The three latencies do, over requests. One more thing the request loop does: a request whose
connection drops before the server has sent a byte is re-sent on a fresh connection, up to
`--retries` times (default 2), and the record counts the re-sends. A drop after the first
byte is recorded as an error and never re-sent, because by then the server has done the
work (see Gotchas for why this exists). The tests (`tests/test_loadtest.py`) drive the stream
parser through `httpx.MockTransport` with the chunk shapes the servers send, including an
error status and a dropped connection, and check the summary's percentiles and throughput on
synthetic records, and that a connection dropped before the first byte is re-sent and
counted while one dropped mid-stream is not.

### The prompt set (`scripts/lab50_prompts.py`)

```python
def build(n, k=None, dataset="golden"):
    settings = get_settings()
    cases = load_dataset(dataset).cases[:n]
    with build_runtime(settings) as rt:
        rt.store.require()
        shared = system_prompt(rt.guardrails)
        prompts = []
        for case in cases:
            hits = rt.retriever.search(case.question, k=k or settings.top_k)
            prompts.append({"id": case.id, "messages": [
                {"role": "system", "content": shared},
                {"role": "user", "content": user_prompt(case.question, hits)},
            ]})
    return prompts


def scramble(prompt, nonce):
    """The same messages with a unique line in front of the system prompt."""
    messages = [dict(m) for m in prompt["messages"]]
    messages[0] = {**messages[0], "content": f"Session {nonce}\n\n{messages[0]['content']}"}
    return {**prompt, "messages": messages}
```

Only the embedding model runs for this; the chat model is never called, so the set is built
in seconds and the same file serves every server.

### The start script (`scripts/lab50-llama-server.sh`)

```sh
LLAMA_MODEL=${LLAMA_MODEL:-$(ollama show --modelfile "$LLAMA_TAG" | sed -n 's/^FROM //p' | head -1)}
set -- \
    -m "$LLAMA_MODEL" --alias "$LLAMA_ALIAS" --host 127.0.0.1 --port "$LLAMA_PORT" \
    -ngl 99 --fit off -c $((LLAMA_CTX * LLAMA_SLOTS)) -np "$LLAMA_SLOTS" \
    -fa on -ctk "$LLAMA_KV" -ctv "$LLAMA_KV" --jinja --metrics "$@"
if [ "${LLAMA_UNIFIED:-0}" = 1 ]; then set -- -kvu "$@"; fi
exec "$LLAMA_SERVER" "$@"
```

The release binary needs CUDA runtime libraries (`libcudart`, `libcublas`) matching its build;
the `cudart-*` tarball from the same release provides them, and an Ollama install ships a
matching set under its own library directory that `LD_LIBRARY_PATH` can point at. The
configurations measured:

| name | slots | context per slot | KV cache | `-c` total | what it tests |
|---|---|---|---|---|---|
| `ollama` | 1 (Ollama's default) | 8,192 (the Modelfile) | f16 | 8,192 | the app's server as shipped |
| `llama-np1` | 1 | 8,192 | f16 | 8,192 | the same scheduler without Ollama in front |
| `llama-np4-q8kv` | 4 | 4,096 | q8_0 | 16,384 | four sequences in the same memory |
| `llama-np8-q8kv-unified` | 8 | shared pool (`-kvu`) | q8_0 | 24,576 | eight sequences, memory going to tokens that exist |
| `llama-np4-Q4_K_M`, `-Q5_K_M`, `-IQ4_XS` | 4 | 4,096 | q8_0 | 16,384 | the same F16 weights re-quantized three ways with `llama-quantize` |

## Measurement

All numbers: 32 prompts of about 1,500 tokens (a 221-token shared prefix of system prompt and template, five
excerpts, the question), `max_tokens` 256, temperature 0, two warm-up requests discarded per
level, the same prompts in the same order for every row. "out tok/s" is output tokens
summed over the level divided by the level's wall-clock time, so at one client it includes
prefill and the gaps between requests (about 100 tok/s against a decode rate of 1/TPOT, 130
tok/s). Means carry 95% bootstrap intervals over the 32 requests; p50 and p95 are
percentiles of the same requests. VRAM is the server process as `nvidia-smi` reports it with
the model loaded and the KV cache allocated (the card also holds another application's 3.9
GB throughout, which is why the budget is 5 GB).

### Ollama as shipped: one slot

`ollama ps` shows the chat model at context 8192, which is `num_ctx` times
`OLLAMA_NUM_PARALLEL`, so one slot; Ollama's runner command line (visible with `ps`) was
`llama-server ... -c 8192 -np 1 --flash-attn auto -b 1024 -ub 1024 -ngl 99 --context-shift`,
3,888 MiB on the card.

| server | c | n | TTFT s mean [lo, hi] | TTFT p95 | TPOT ms mean [lo, hi] | E2E p50 | E2E p95 | out tok/s | out tok |
|---|---|---|---|---|---|---|---|---|---|
| ollama | 1 | 32 | 0.45 [0.43, 0.46] | 0.50 | 7.7 [7.6, 7.8] | 2.0 | 2.4 | 100.9 | 198 |
| ollama | 2 | 32 | 1.83 [1.67, 1.98] | 2.39 | 7.8 [7.8, 7.9] | 3.4 | 4.2 | 115.0 | 198 |
| ollama | 4 | 32 | 5.11 [4.67, 5.48] | 6.23 | 7.9 [7.9, 8.0] | 6.8 | 8.1 | 112.9 | 198 |
| ollama | 8 | 32 | 10.99 [9.71, 12.07] | 13.52 | 7.9 [7.9, 8.0] | 13.8 | 15.3 | 113.3 | 198 |
| ollama | 16 | 32 | 20.03 [17.08, 22.80] | 26.89 | 7.9 [7.8, 8.0] | 27.1 | 28.3 | 113.5 | 198 |

One slot means a queue: time per output token never moves (the GPU decodes one sequence
at a time, at the same speed whatever the load), throughput is flat at about 113 tok/s from
two clients up (the only gain over one client is that the next request is already waiting
when the previous one ends), and time to first token grows by one request's worth of work,
about 2 seconds, per extra client: 0.45 s alone, 20 s with sixteen. The knee is at two.

### What the per-slot prompt cache is worth (Ollama)

Same server, the scrambled set (a unique first line in every system prompt) against the
real one, paired by prompt with `loadtest.py --compare`:

| c | metric | n | real | scrambled | scrambled minus real [lo, hi] | verdict |
|---|---|---|---|---|---|---|
| 1 | TTFT s | 32 | 0.45 | 0.50 | +0.05 [+0.04, +0.06] | scrambled worse by 0.05 |
| 1 | TPOT ms | 32 | 7.7 | 7.9 | +0.2 [+0.2, +0.3] | scrambled worse by 0.24 |
| 1 | E2E s | 32 | 1.96 | 1.93 | -0.03 [-0.11, +0.04] | no detectable difference |

The 221-token shared prefix is what the slot's cache carries from one request to the next:
at a few thousand prompt tokens per second that is the 50 ms the scrambled set loses, every
request, and nothing else (the end-to-end difference is inside noise because the scrambled
prompts also produced slightly shorter answers, 181 tokens against 198). Prefix caching on
this app's prompts is worth a tenth of the time to first token at one client, and nothing at
all to throughput; at four clients the queue swamps it (TTFT 4.86 s against 5.11 s, interval
over zero).

### llama-server with one slot: the same scheduler without Ollama in front

The upstream `llama-server` (release b11982) on the GGUF behind the Ollama tag, one slot of
8,192 at f16, 3,792 MiB on the card (Ollama's runner: 3,888 MiB).

| server | c | n | TTFT s mean [lo, hi] | TTFT p95 | TPOT ms mean [lo, hi] | E2E p50 | E2E p95 | out tok/s | out tok |
|---|---|---|---|---|---|---|---|---|---|
| llama-np1 | 1 | 32 | 0.22 [0.21, 0.24] | 0.31 | 8.2 [8.2, 8.2] | 1.9 | 2.3 | 107.7 | 200 |
| llama-np1 | 2 | 32 | 2.11 [1.93, 2.27] | 2.66 | 8.5 [8.5, 8.6] | 3.8 | 4.8 | 103.1 | 200 |
| llama-np1 | 4 | 32 | 5.79 [5.26, 6.21] | 7.02 | 8.7 [8.6, 8.7] | 7.7 | 8.9 | 101.6 | 200 |
| llama-np1 | 8 | 32 | 12.36 [10.87, 13.60] | 15.50 | 8.6 [8.6, 8.7] | 15.2 | 17.5 | 101.6 | 200 |
| llama-np1 | 16 | 32 | 22.66 [19.11, 25.80] | 30.02 | 8.7 [8.6, 8.7] | 30.5 | 31.8 | 101.3 | 200 |

Paired against Ollama on the same prompts (llama-server minus Ollama):

| c | TTFT s | TPOT ms | E2E s |
|---|---|---|---|
| 1 | -0.22 [-0.24, -0.20] | +0.5 [+0.5, +0.6] | -0.10 [-0.18, -0.03] |
| 2 | +0.28 [+0.11, +0.46] | +0.7 [+0.7, +0.8] | +0.44 [+0.25, +0.63] |
| 4 | +0.67 [+0.40, +0.92] | +0.7 [+0.6, +0.8] | +0.83 [+0.54, +1.08] |
| 8 | +1.37 [+0.65, +2.06] | +0.7 [+0.6, +0.8] | +1.53 [+0.80, +2.22] |
| 16 | +2.63 [-0.90, +5.91] | +0.8 [+0.7, +0.8] | +2.81 [-0.76, +6.08] |

Same shape as Ollama: one queue, flat TPOT, throughput flat at about 102 tok/s from two
clients, the knee at two. The differences are build differences, not scheduling ones. At
one client the upstream build gets to the first token in half the time (0.22 s against
0.45 s; its own log puts prefill at 5,200 prompt tokens per second, and Ollama's runner
starts with `-b 1024 -ub 1024` where upstream defaults to `-b 2048 -ub 512`), and decodes
0.5 ms per token slower (8.2 against 7.7 ms), which nets out to 0.10 s per answer in
llama-server's favour. From two clients up the slower decode is all that is left, and
Ollama's older runner wins every column by 7 to 10%: the next request is already waiting,
so prefill speed stops mattering and decode speed is the whole game.

### Four and eight slots: what continuous batching buys

The same server with four slots of 4,096 at q8_0 KV (3,886 MiB, within 2 MiB of Ollama's
single f16 slot at 8,192), then eight slots sharing one 24,576-token pool (`-kvu`, 4,550
MiB).

| server | c | n | TTFT s mean [lo, hi] | TTFT p95 | TPOT ms mean [lo, hi] | E2E p50 | E2E p95 | out tok/s | out tok |
|---|---|---|---|---|---|---|---|---|---|
| llama-np4-q8kv | 1 | 32 | 0.25 [0.24, 0.26] | 0.31 | 8.8 [8.7, 8.9] | 2.0 | 2.5 | 99.7 | 196 |
| llama-np4-q8kv | 2 | 32 | 0.25 [0.23, 0.27] | 0.32 | 13.7 [13.4, 14.0] | 2.9 | 3.8 | 132.6 | 198 |
| llama-np4-q8kv | 4 | 32 | 0.37 [0.30, 0.45] | 0.84 | 23.1 [22.1, 23.9] | 5.1 | 6.4 | 155.5 | 199 |
| llama-np4-q8kv | 8 | 32 | 4.71 [4.09, 5.24] | 6.22 | 23.0 [22.0, 23.8] | 9.3 | 12.0 | 157.8 | 196 |
| llama-np4-q8kv | 16 | 32 | 11.22 [9.34, 13.07] | 16.13 | 23.3 [22.2, 24.2] | 18.0 | 20.9 | 155.8 | 190 |
| llama-np8-q8kv-unified | 1 | 32 | 0.24 [0.23, 0.25] | 0.30 | 8.7 [8.6, 8.7] | 2.0 | 2.5 | 101.3 | 196 |
| llama-np8-q8kv-unified | 4 | 32 | 0.44 [0.38, 0.52] | 0.90 | 23.9 [23.0, 24.7] | 5.2 | 6.7 | 149.6 | 197 |
| llama-np8-q8kv-unified | 8 | 32 | 0.86 [0.63, 1.13] | 2.54 | 33.4 [31.2, 35.3] | 7.0 | 10.7 | 198.7 | 198 |
| llama-np8-q8kv-unified | 16 | 32 | 7.04 [5.97, 8.04] | 10.86 | 33.8 [32.0, 35.5] | 13.9 | 18.8 | 190.3 | 194 |

Four slots against Ollama, paired: at one client no detectable end-to-end difference
(+0.00 s [-0.09, +0.10]; the q8_0 cache costs 1.1 ms per token, the faster prefill gives it
back); at four clients TTFT 0.37 s against 5.11 s, end to end 1.75 s better [-2.23, -1.18];
at eight 3.4 s better; at sixteen 6.0 s better [-8.33, -3.49], with 156 tok/s against 113.
Each stream is slower (23 ms per token with four in flight, 2.7 times the single-stream
figure) and four of them run at once, which is what continuous batching is: the decode
step costs about the same for four sequences as for one, so the aggregate climbs until
the slots are full. Where each saturates: Ollama and `llama-np1` at two clients;
`llama-np4` at four (throughput flat from four on, TTFT jumps from 0.4 s to 4.7 s at eight
as the queue forms); `llama-np8` at eight (199 tok/s, TTFT 0.9 s), with the queue showing
at sixteen (7 s). Eight slots against four, paired at eight clients: TTFT 3.9 s better,
end to end 1.8 s better [-2.68, -0.86], at 33 ms per token per stream. The eight-slot pool
is 4,550 MiB, which with the embedder's 532 MiB is over the 5 GB budget, so it is not a
configuration this app could run during an eval; the four-slot one is, in Ollama's own
memory.

### What the prefix cache is worth (llama-server)

The same one-slot server, real set against scrambled set, paired by prompt
(`--extra-body '{"timings_per_token": true}'` makes the server report `cache_n`, the prompt
tokens it reused):

| run | c | TTFT s | TPOT ms | E2E s | `cache_n` mean |
|---|---|---|---|---|---|
| real | 1 | 0.22 | 8.2 | 1.86 | 221 |
| scrambled | 1 | 0.30 | 8.7 | 1.97 | 4 |
| scrambled minus real | 1 | +0.07 [+0.06, +0.08] | +0.5 [+0.4, +0.5] | +0.11 [+0.01, +0.20] | |
| scrambled with `--cache-reuse 256` | 1 | 0.28 | 8.4 | 1.91 | 4 |
| reuse minus scrambled | 1 | -0.01 [-0.02, -0.01] | -0.2 [-0.3, -0.2] | -0.05 [-0.07, -0.04] | |

The cache is worth 70 ms of a 220 ms time to first token at one client, and that is the
221 shared tokens at this prefill rate; nothing beyond the system prompt is shared, because
the excerpts differ per question. `--cache-reuse 256` (shift matching chunks after the
divergence point back into place) changed nothing: `cache_n` stayed at 4, and the 10 ms
it gained is inside the run-to-run noise of a later run. The server's counters over the
one-slot sweep tell the other half of the story: 276,184 prompt tokens processed for
40,675 generated, 6.8 prompt tokens per output token, so prefill is most of the work and a
prefix that covered the excerpts (the same chunks retrieved in the same order for a
follow-up question) would be worth far more than the system prompt is.

### Quantization formats on the same weights

The published F16 weights re-quantized on the CPU with `llama-quantize` (25 s each), served
with the four-slot configuration, measured at one and four clients. The re-quantized
Q4_K_M is the control: against Ollama's shipped Q4_K_M blob it is within 0.15 ms per
token at one client and no detectable difference at four, so the rows below compare
weights and nothing else.

| format | file | VRAM | c | TTFT s | TPOT ms mean [lo, hi] | E2E p50 | out tok/s | out tok |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M | 2.50 GB | 3,886 MiB | 1 | 0.24 | 8.6 [8.6, 8.7] | 2.0 | 102.0 | 201 |
| Q4_K_M | | | 4 | 0.36 | 23.4 [22.5, 24.1] | 5.0 | 154.0 | 198 |
| Q5_K_M | 2.89 GB | 4,260 MiB | 1 | 0.25 | 9.3 [9.2, 9.4] | 2.4 | 96.7 | 226 |
| Q5_K_M | | | 4 | 0.37 | 26.2 [25.4, 26.9] | 6.4 | 141.9 | 226 |
| IQ4_XS | 2.29 GB | 3,686 MiB | 1 | 0.21 | 7.4 [7.3, 7.4] | 2.0 | 120.9 | 235 |
| IQ4_XS | | | 4 | 0.33 | 16.6 [16.1, 17.1] | 4.3 | 218.1 | 236 |

Paired against Q4_K_M: Q5_K_M decodes 0.65 ms per token slower at one client [+0.62,
+0.68] and 2.8 ms slower at four, for 374 MiB more; IQ4_XS decodes 1.26 ms faster at one
client [-1.29, -1.23] and 6.8 ms faster at four, for 200 MiB less. Both formats also write
longer answers to the same prompts (226 and 235 tokens against 200, under a 256-token cap),
so end to end Q5_K_M is 0.36 s worse per answer and IQ4_XS is no different at one client
(-0.03 s [-0.14, +0.08]) despite the faster decode. Speed per token and speed per answer
are different questions once the format changes what the model says.

### Quality: the pydantic-ai engine on golden, paired

`./slop eval run -e pydantic-ai -d golden -n 60 --no-judge`, Ollama against `llama-server`
over `SLOP_OPENAI_BASE_URL` with `--model openai:qwen3-4b-instruct`, the embedder on Ollama
throughout (llama-server 3,806 MiB plus the embedder's 532 MiB for Q4_K_M, 4,180 plus 532
for Q5_K_M: inside the budget with 300 MiB to spare). `./slop eval diff` against the Ollama
run `lab50-ollama`:

| metric | Ollama Q4_K_M | llama-server, same GGUF | difference | llama-server Q5_K_M | difference |
|---|---|---|---|---|---|
| citations_valid | 0.65 | 0.61 | -0.04 [-0.19, +0.11] | 0.69 | +0.05 [-0.13, +0.24] |
| hit@5 | 0.77 | 0.77 | 0.00 [0.00, 0.00] | 0.80 | +0.04 [-0.04, +0.11] |
| schema_valid | 1.00 | 1.00 | 0.00 | 0.97 | -0.03 [-0.08, 0.00] |
| refusal_correct | 0.97 | 0.97 | 0.00 [-0.07, +0.07] | 0.88 | -0.08 [-0.17, 0.00] |
| mean_llm_calls | 4.10 | 4.10 | 0.00 [-0.23, +0.25] | 4.05 | -0.05 [-0.37, +0.31] |
| mean_retries | 1.20 | 1.22 | +0.02 [-0.23, +0.28] | 0.98 | -0.20 [-0.53, +0.12] |
| mean_latency_s | 8.08 | 7.35 | -0.73 [-1.55, +0.15] | 13.91 | +5.77 [+2.79, +9.78] |

The same GGUF through the other server: no detectable difference on any column, which is
the expected result for the same weights, the same sampler settings and the same grammar
engine, and the per-case latency 0.7 s better with an interval over zero. Q5_K_M: no
detectable difference on the quality columns either (refusal_correct and schema_valid are
the two to watch, both intervals touch zero at n = 60), and 5.8 s per case slower, far
more than its 13% slower decode predicts. The server logs say why: over the run the Q5_K_M
weights generated 85,556 output tokens against 45,186 for Q4_K_M, 352 against 184 per model
call with the same number of calls (243 against 246), so each call took 3.65 s of server
time instead of 1.74 s. The format changed how much the model writes, and that cost more
than the format's speed.

### Which server for this app

For the app as it is (one model call at a time behind the job lock, one user), the two
servers are within a tenth of a second of each other and within noise on quality, and
Ollama's model management (tags, `keep_alive`, the derived-tag budget tooling, the
embedder and the guard on the same daemon) is worth more than the 0.1 s that llama-server
gains at one client. For anything that serves more than one caller, `llama-server` with
four slots at q8_0 KV in the same memory as Ollama's single slot is the configuration:
no loss at one client, 1.75 s per answer better at four, 6 s at sixteen, 40% more
throughput, and the same quality. Eight slots is the next step up, at 200 tok/s, but only
when the embedder lives elsewhere.

## Gotchas

- **The card's power limit floats, and nothing tells you.** On a laptop the GPU's power limit
  is set by the platform (dynamic boost, battery and thermal policy) and moves at run time:
  here a 65 W default read 120 W with the CPU idle and 15 W for a quarter of an hour while
  the machine was busy, with the card parked at P8 and 180 MHz and no error anywhere. The
  symptom in the numbers was time per output token drifting from 8 ms to 12 ms inside one
  sweep and to 250 ms in the next, with the same server and the same prompts. The check is
  `nvidia-smi -q -d POWER,PERFORMANCE`: "Current Power Limit" below "Default Power Limit"
  means the numbers are measuring the platform, not the server. The "SW Power Cap" flag
  alone says nothing, since a card running at its limit raises it all the time under load.
  The phase script reads the limit before every server start and after every sweep, waits
  while it is below the default, and discards any sweep that ended under a lowered limit.
- **Stale keep-alive connections.** The HTTP library behind `llama-server` closes keep-alive
  connections it considers done; a client that reuses one gets "Server disconnected without
  sending a response" after a millisecond, with nothing in the server log. On one sweep at
  one client that was 3 of 32 requests. The server never saw those requests, so counting
  them as errors would charge the server for the client's connection pool, and dropping them
  would silently thin the sample. The load generator re-sends a request whose connection
  dropped before the first byte (`--retries`, default 2) and counts the re-sends on the
  record; Ollama's Go front end never produced one.
- **The release build's host prompt cache.** Recent `llama-server` builds keep the KV cache of
  past prompts in host memory (`--cache-ram`, default 8192 MiB) and restore a prompt they have
  seen before instead of prefilling it. A benchmark that repeats its prompts across
  concurrency levels then measures the cache: in the first sweeps here, time to first token
  at two clients (0.11 s) came out *below* the one-client figure (0.29 s), and the server's
  anonymous memory grew by one KV cache per distinct prompt until the 8 GB memory cap sent it
  SIGKILL in the middle of a run ("server disconnected without sending a response" on the
  client). `--cache-ram 0` makes the server behave like Ollama's runner (reuse only from the
  slot that last processed the prompt, flat host memory); the start script defaults to it. A
  quality run through the app would have hit the same wall: 60 cases of four model calls each
  is 240 distinct prompts.
- **The binary needs CUDA runtime libraries.** The CUDA tarball of a llama.cpp release links
  `libcudart` and `libcublas` dynamically; `ldd` on `llama-server` does not show them because
  `libggml-cuda.so` is loaded at run time, so the first symptom is a server that silently
  falls back to the CPU. The `cudart-*` tarball from the same release has them, as does an
  Ollama install (its library directory carries a matching `cuda_v12` set); point
  `LD_LIBRARY_PATH` at the llama.cpp directory first and the runtime second.
- **Defaults that size themselves.** `-c 0` means "the model's training context", 262,144
  tokens for this model, and `--fit on` (the default) then shrinks whatever you did not set to
  the memory that happens to be free, which on a shared card is memory another application
  will want back. Set `-c`, `-np` and `-ngl` and pass `--fit off`. This build's default port
  is 9931, not 8080, so pass `--port` too.
- **Which `llama-server` is which.** Ollama runs its own `llama-server` binary from its
  library directory, so `pkill llama-server` kills the model the rest of the system is using;
  match on the full path of the binary you started. Ollama's runner is also a few hundred
  commits behind a release build: the same GGUF decoded at 7.7 ms per token under Ollama and
  8.2 ms under upstream b11982 at one client, a 6% difference that is a build difference, not
  a scheduling one, and would move again with the next release.
- **The first stream chunk is not the first token.** Ollama's `/v1` stream opens with a
  role-only delta (`"content": ""`); timing that as the first token makes TTFT look like the
  HTTP round trip. Count the first delta with content, reasoning or a tool call.
- **A scrambled prefix changes the answers.** With temperature 0 the model is deterministic
  for a given prompt, but a different system prompt is a different prompt: the scrambled set
  produced shorter answers (181 tokens against 198), so end-to-end latency and throughput are
  not comparable between the two sets. Compare TTFT, pair by prompt id, and report the output
  lengths next to it.
- **Throughput has no interval.** It is a sum over a fixed wall-clock window; resampling the
  requests would not resample the clock. The latencies get intervals, the throughput gets
  stated as what it is, and a second run of the same level is the honest check on it.
- **`ollama show --modelfile` is the way to the GGUF.** Its `FROM` line is the blob under
  Ollama's models directory, world-readable on a default Linux install, so `llama-server -m`
  can serve the exact bytes Ollama serves; `ollama ps` shows the quantization and, in its
  context column, `num_ctx` times the slot count.
- **A cloud key is not a default for a local server.** The first version of `loadtest.py`
  fell back to `OPENAI_API_KEY` for its bearer token, so measuring a local or a third-party
  OpenAI-compatible server sent it the OpenAI key. The script now sends `--api-key` or
  `unused`, and a test checks the cloud key never reaches the server under test.

## What to try next

- **IQ4_XS through the eval.** The fastest format here (15% faster decode, 200 MiB less)
  has no quality number yet; the Q5_K_M result says a format can change answer length and
  refusal behaviour while staying inside the intervals, so run `lab50-llama-server-iq4-xs`
  with the same command and read answer length next to the metrics.
- **Answer length as a metric.** The quality diff has no column for output tokens, and the
  Q5_K_M result hid in `mean_latency_s` until the server log was read. Adding the trace's
  output token count to the eval report would make the next format comparison say it
  directly.

- **The host prompt cache as a feature, not a confound.** With `LLAMA_CACHE_RAM=4096` and the
  app's real traffic (an eval run: the tool loop re-sends a growing conversation, retries
  re-send the first exchange), the cache is exactly what the inference-serving field-guide
  page says pays off at one request at a time. Measure it on `./slop eval run` latency with a
  paired diff against the cache-off run, and watch the server's anonymous memory while it
  runs.
- **Ollama with more slots.** `OLLAMA_NUM_PARALLEL=4` with `OLLAMA_KV_CACHE_TYPE=q8_0` and a
  derived tag at `num_ctx 4096` is the same memory as the shipped tag and the same
  configuration as `llama-np4-q8kv` here; the question is whether Ollama's scheduler and
  older runner match the upstream numbers at four clients.
- **vLLM, with the arithmetic done first.** Weights for a 4-bit AWQ build of this model are
  about 2.7 GB; the CUDA context and CUDA graphs take 0.5 to 1 GB (`--enforce-eager` gives
  most of that back); what is left of 4.5 GB (the budget minus the embedder during an eval)
  is the KV pool, 144 KiB per token at f16 or 72 KiB at `--kv-cache-dtype fp8`, so about
  7,000 or 14,000 tokens in flight: two or four of this app's prompts at `--max-model-len
  4096`, pinned with `--kv-cache-memory-bytes` rather than a fraction of the card. That is a
  fair fight at four clients and a loss at sixteen; `vllm bench serve` against the same
  prompts would say by how much.
- **Speculative decoding for the one-client case.** This build's `--spec-type ngram-*` needs
  no draft model and no extra memory; on RAG answers that quote the excerpts verbatim,
  n-gram lookup should accept several tokens per step. Measure TPOT at one client, and check
  the paired eval diff is zero (it should be: the target model verifies every token).
- **The stretch goal.** `langchain-openai==1.6.2` in the lab environment puts every engine
  behind `SLOP_OPENAI_BASE_URL`; `./slop compare` over all engines through `llama-server` against
  Ollama would show whether the LangChain engines (constrained JSON decoding through
  `with_structured_output`) behave the same on a server whose grammar engine is the same
  llama.cpp code.
