# Lab 12 solution notes: fitting a bigger model into the VRAM budget

Open this only after attempting [the lab](../12-vram-budget-bigger-model.md).

## Approach

Three configurations, each a derived Ollama tag so it is addressable by name without touching
the defaults, all built from the committed chat Modelfile with one line changed:

| tag | from | change | what it tests |
|---|---|---|---|
| `slop-qwen3-4b-instruct` | `qwen3:4b-instruct` | none (`num_ctx 8192`, `num_gpu 99`) | the default: fully resident |
| `lab12-qwen3-4b-ctx4096` | `qwen3:4b-instruct` | `num_ctx 4096` | the same model with half the KV cache |
| `lab12-qwen3-8b-gpu24` | `qwen3:8b` | `num_gpu 24` (of 36 layers) | a bigger model, partly on the CPU |

```sh
sed 's/^FROM .*/FROM qwen3:8b/; s/num_gpu 99/num_gpu 24/' ollama/slop-qwen3-4b-instruct.Modelfile \
    > lab12-qwen3-8b-gpu24.Modelfile
ollama create lab12-qwen3-8b-gpu24 -f lab12-qwen3-8b-gpu24.Modelfile
```

Two rules shaped the measurement. First, two chat models must never be resident at once, so
every run used `SLOP_OLLAMA_KEEP_ALIVE=0` and each tag was stopped before the next loaded;
second, the judge is the default 4B model, and a judged run would keep it resident next to the
model under test, so quality was measured with `--no-judge` (schema, citations, refusal and
retrieval checks only). Per configuration: one warm `./slop ask`, then `/api/ps` and
`./slop vram --json` while the model was loaded, then `./slop eval run -e chain -n 10 --no-judge
-x lab12-<tag>`. Tokens per second come from the answer's token count and latency.

## Measurement

What Ollama reported while each tag was loaded (`/api/ps`), the app's estimate (`./slop vram`),
and one warm answer to "What is reciprocal rank fusion?" through `chain`:

| configuration | `size` | `size_vram` | estimate | answer tokens | answer latency |
|---|---|---|---|---|---|
| 4B, `num_ctx 8192` (default) | 3.87 GB | 3.87 GB | 3.8 GB | 101 | 7.3 s |
| 4B, `num_ctx 4096` | 3.18 GB | 3.18 GB | 3.2 GB | 101 | 3.6 s |
| 8B, `num_gpu 24` of 36 layers | 6.57 GB | 4.18 GB | 6.4 GB | 187 | 14.3 s |

Halving the context frees 0.69 GB, close to the estimate's KV-cache term. The 8B with 24
layers on the GPU sits inside the budget at 4.18 GB with the other 2.39 GB in system RAM
(`size` minus `size_vram`), which is the 12 layers that run on the CPU; `./slop vram` estimates
the whole model at 6.4 GB because it does not know how many layers will be offloaded. Answer
latencies here include loading the model (every run used `keep_alive` 0 so that no two chat
models were ever resident), so they are not generation speed: the 8B produced 187 tokens in
14.3 s against the 4B's 101 in 7.3 s, both load included.

Quality on the first 10 golden cases, `chain`, no judge, paired against the default
(experiments `lab12-slop-qwen3-4b-instruct`, `lab12-lab12-qwen3-4b-ctx4096` and
`lab12-lab12-qwen3-8b-gpu24`; A and B are means over the cases both runs scored, which is why
the default's citation mean differs between the two tables):

| metric | default | `num_ctx 4096` | difference |
|---|---|---|---|
| citations ok | 0.38 | 0.38 | +0.00 [-0.38, +0.38], no detectable difference |
| refusal ok | 0.90 | 0.80 | -0.10 [-0.30, +0.00], no detectable difference |
| LLM calls | 2.30 | 2.00 | -0.30 [-0.90, +0.20], no detectable difference |
| latency s | 10.4 | 9.2 | -1.18 [-3.29, +0.63], no detectable difference |

| metric | default | 8B, `num_gpu 24` | difference |
|---|---|---|---|
| citations ok | 0.33 | 0.78 | +0.44 [+0.11, +0.78], B better |
| refusal ok | 0.90 | 1.00 | +0.10 [+0.00, +0.30], no detectable difference |
| LLM calls | 2.30 | 1.70 | -0.60 [-1.30, +0.20], no detectable difference |
| latency s | 10.4 | 25.2 | +14.85 [+7.35, +22.92], B worse |

(Latencies include a reload per call because of `keep_alive` 0; the default's 10.4 s here is
4.1 s on the same ten cases in the run behind the committed baseline,
`20261021-161835-chain-golden`, where the model stays resident.)

The smaller context changes nothing measurable on ten cases: one citation flip each way and one
answer that became a refusal. The bigger model does: four citation checks flipped to pass and
none the other way, the retries that the 4B spends on paraphrased quotes mostly disappear (1.7
calls against 2.3), and the price is two and a half times the latency with a third of the
model on the CPU. On ten cases the citation interval is wide (+0.11 to +0.78), but it clears
zero; the same comparison on 40 cases is the next thing to run before deciding. The trade this
points at for a fixed 5 GB card: the 8B partly offloaded when answer quality is the point and
a 25-second answer is acceptable (an eval run, a batch), the 4B fully resident for anything
interactive, and the 4B at `num_ctx 4096` only when the freed 0.7 GB buys something else
(a resident guard model, say), since it buys no quality.

## Gotchas

- `qwen3:8b` is a thinking model. The engines already send `think: false` (`reasoning=False`
  on `ChatOllama`, `openai_reasoning_effort="none"` for PydanticAI, `think=False` through
  LiteLLM), so no thinking tokens are generated; without that, every answer would start with
  a long `<think>` block and the structured-output parsing would break.
- `num_gpu` counts layers, not memory. The VRAM estimate in `./slop vram` and the measured
  `size_vram` from `/api/ps` disagree for a partially offloaded model because the KV cache for
  the CPU layers lives in RAM; `ModelEstimate.offloaded` is the flag to watch.
- Measuring speed with one call is not measuring; the numbers above are from one warm answer
  per configuration and are indicative only. Repeat the ask five times and take the median
  before deciding anything on tokens per second.
- With `--no-judge`, `faithful` and `coverage` are absent; the comparison is on citations,
  schema validity, refusals and retrieval, which do not depend on the model's prose quality.
  A judged comparison needs a judge that fits next to the biggest model under test, or a
  cloud judge.

## What to try next

- `OLLAMA_KV_CACHE_TYPE=q8_0` with `OLLAMA_FLASH_ATTENTION=1` on the server, then the 8B tag
  with more layers on the GPU; `./slop vram` estimates the saving before you load anything.
- A judged run of the same 10 cases with `SLOP_JUDGE_MODEL` on a cloud provider, so quality
  is compared as well as cost.
- The 4B model at `num_ctx 16384` under the quantised cache: what the freed memory buys in
  context rather than in model size.

## Changelog

- 2026-10-22: corrected the default's citation mean in the `num_ctx 4096` table (0.38 over
  the shared cases, as `./slop eval diff` reports it), named the three experiments and the
  baseline run, and fixed a pointer to the speed table (above, not below).
