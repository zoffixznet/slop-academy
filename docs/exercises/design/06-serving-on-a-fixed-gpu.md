# Design 06: Cost-bounded serving on a fixed GPU

When the hardware is fixed, "cost" means VRAM, GPU-seconds and the latency users wait
through. The design is an accounting exercise first: every model and every concurrent
request has a footprint, the sum has to stay under the line with headroom, and anything that
spills to the CPU is not slower, it is a different and much worse system. This repository
runs under exactly that rule with a 5 GB budget, and its estimate, derived model tags and
single-worker queue are the small version of the answer.

## The prompt

> You have one GPU with 24 GB of VRAM and no budget for another for at least a year. A
> speech-to-text service that runs on the same card is guaranteed 6 GB, so your ceiling is
> 18 GB. On that you must serve an internal assistant: chat answers with retrieval,
> embeddings for ingest and for queries, and an LLM judge that runs the nightly evals. Design
> the serving layer so that nothing ever spills to the CPU, the latency targets hold at the
> peak, and the nightly evals finish in their window, and say what you would measure to know
> it is holding.

**Constraints.**

- VRAM: 18 GB for everything you load, at every moment, including the nightly run.
- Users: 40 people, with peaks of 10 concurrent conversations. A complete answer under 6 s at
  the median; the first token within 1.5 s. Prompts are about 3,000 tokens (system prompt
  plus five retrieved chunks); answers are capped at 400 tokens.
- Context: 8,000 tokens per request is enough and must be enforced, whatever the client
  sends.
- Nightly: 300 judged eval cases must finish within a two-hour window, and the judge should
  not be the same model that answers (or you must say what that costs you).
- No cloud fallback (the documents may not leave the network) and no CPU-only mode: a request
  that cannot be served within the budget waits or is refused with a clear message.
- Cost to bound: VRAM, GPU-seconds per answer, and queue wait, in that order.

## What a good answer must cover

- The accounting: for each model, weights at the chosen quantisation, the KV cache per
  concurrent sequence from the formula (2 x layers x KV heads x head dimension x bytes per
  element x context length), a compute allowance, and for the embedding model no KV cache at
  all; a table that sums to a number under 18 GB with headroom stated.
- Concurrency as a VRAM cost: every parallel slot is another KV cache at full context; the
  choice of slot count against the peak of 10, and what happens to the eleventh request.
- Model choice by measurement: a smaller model with more retries against a larger one with
  fewer, decided by tokens per second on the card and by the eval numbers, never by partial
  offload of a model that does not fit.
- Context enforcement in the model tag or the server configuration, so every API path (native
  and OpenAI-compatible) gets the same limit and a client option cannot grow the cache.
- Output and time bounds: a cap on generated tokens, a per-call timeout, bounded retries (and
  fewer of them in the interactive path), a per-request budget.
- Residency rules: which models stay loaded together (chat and embedding), how long they stay
  after use, what loads only at night, and the rule that no request path may load a tag that
  is not in the plan.
- The judge plan: a different family at the same size (no extra VRAM, no self-preference), or
  a larger judge that only fits when the chat model drops to one slot at night, with the
  arithmetic for both.
- Demand reduction: an exact and a semantic cache in front of generation, routing easy
  questions to a smaller model, shorter prompts, prefix caching for the shared system prompt,
  and what each one costs in correctness or VRAM.
- Admission control: a queue with visible position, a maximum wait after which the request
  is refused with a retry-after, per-user concurrency of one, and priorities (interactive
  before batch).
- Measurement: planned against resident (the server's own report of VRAM per model, cross-
  checked with the driver), a preflight that refuses a configuration over budget, tokens per
  second per slot and in aggregate, queue wait and first-token latency at the 95th
  percentile, offload detection, the nightly run's wall-clock, and GPU-seconds per answer as
  the cost metric.

## Trade-offs a strong candidate names

- Quantisation against quality: 4-bit weights halve the footprint of 8-bit ones; the quality
  cost is task-dependent and only an eval says whether it is acceptable.
- Context length against KV cache: the cache is linear in context; 8K at four slots is a
  different plan from 32K at one.
- Parallel slots against per-request latency: batching raises aggregate throughput and
  lengthens each request's generation; first-token latency is the number that tells users.
- A bigger model with fewer retries against a smaller one with more: retries are whole model
  calls; on this repository's recorded runs they drove the latency tail.
- KV-cache quantisation (8-bit, 4-bit): a direct cut to the cache term with a precision cost
  smaller than quantising weights, and not free.
- A general serving stack (continuous batching, paged KV cache, a memory fraction claimed up
  front, prefix caching) against a model manager with per-tag pinned options: throughput and
  knobs against simplicity and model management.
- Reusing the chat model as the judge: no VRAM, no reload, and a judge that prefers its own
  answers; a bigger judge is better and only fits at night.
- Caching against freshness: a cached answer outlives a re-ingest unless the key includes the
  index version; refusals and blocked inputs should not be cached.
- Routing against routing errors: a small model on "easy" questions saves GPU-seconds and
  costs a second resident model plus the misroutes.
- Strict preflight (refuse to start over budget) against flexibility: strict is what keeps
  the other application's 6 GB safe.
- Keep-alive forever against reload latency: a model that unloads after five idle minutes
  costs the next user a cold load; one that never unloads holds VRAM through the night.

## How this repository's design relates

The repository runs its models on a 5 GB budget shared with other applications, and the
mechanisms it uses are the ones this exercise scales up: an estimate from the model server's
metadata, derived tags that pin context and placement, a preflight that compares the plan
with what is loaded, and a queue that runs one piece of model work at a time. The
[VRAM budget](../../field-guide/vram-budget.md) page has the formula and the knobs, the
[serving layer](../../field-guide/serving-layer.md) page the queue, and the
[design rationale](../../design-rationale.md) the reasons.

- **The estimate.** `src/slop_academy/vram.py:estimate_model` computes weights from the file
  size, the KV cache from the architecture fields in the server's model metadata (layers, KV
  heads, key and value lengths, bytes per element, context) and a fixed compute allowance
  (`src/slop_academy/vram.py:COMPUTE_OVERHEAD_MB`); it skips the cache for encoder
  architectures (`src/slop_academy/vram.py:ENCODER_ARCHS`), and
  `src/slop_academy/vram.py:KV_BYTES` is the bytes-per-element table for the server's KV
  cache type. `tests/test_vram.py:test_chat_estimate_matches_kv_formula` pins the formula.
  [Exercise 06](../06-vram-kv-estimate.md) is an estimate that silently drops half the cache.
- **The plan and the check.** `src/slop_academy/vram.py:configured_models` lists what the
  configuration can load (embedding, chat, a judge only when it is a different model, a
  classifier only when enabled); `src/slop_academy/vram.py:build_report` and
  `src/slop_academy/vram.py:VramReport.problems` compare the plan and the loaded models with
  the budget and flag offloaded models (`src/slop_academy/vram.py:ModelEstimate.offloaded`);
  `src/slop_academy/vram.py:preflight` runs before any command that loads a model, warning or
  refusing (`src/slop_academy/errors.py:VramBudgetExceeded`) under `SLOP_VRAM_STRICT`.
  `src/slop_academy/ollama_api.py:OllamaClient.loaded` is the resident-size query and
  `src/slop_academy/ollama_api.py:OllamaClient.unload` the explicit eviction.
- **Pinned tags.** `ollama/slop-qwen3-4b-instruct.Modelfile` and
  `ollama/slop-nomic-embed-text.Modelfile` pin `num_ctx` and full GPU placement in the tag,
  so the footprint is the same whichever framework and API path sends the request;
  `src/slop_academy/config.py:Settings.ollama_tag` maps a configured model to its derived
  tag. The VRAM page records which options reach the server on which path.
- **Bounds.** `src/slop_academy/llm.py:langchain_chat_model` caps generation at 2,048 tokens
  and sets keep-alive (`src/slop_academy/llm.py:DEFAULT_KEEP_ALIVE`);
  `src/slop_academy/config.py:Settings` holds `llm_timeout_s`, `output_retries`,
  `vram_budget_mb`, `vram_strict`, `num_ctx` and `ollama_keep_alive`; the PydanticAI engine
  adds request and tool-call limits.
- **One piece of model work at a time.** `src/slop_academy/web/jobs.py:JobManager` is the
  queue (single worker, visible `src/slop_academy/web/jobs.py:JobManager.position`, a timeout,
  cancellation), and `src/slop_academy/services.py:compare_question` runs engines
  sequentially for the same reason. [Review exercise 05](../review/05-concurrent-eval-cases.md)
  is a pull request that makes eval cases concurrent by default, and its planted problems are
  the KV-cache arithmetic this exercise asks for.
- **Demand reduction hooks.** `src/slop_academy/engines/base.py:AnswerCache` is the cache slot
  (lab [27](../../labs/27-semantic-caching.md)); lab
  [34](../../labs/34-model-routing.md) routes between a small and a large model; lab
  [35](../../labs/35-context-engineering.md) shortens prompts inside the 8K window; lab
  [32](../../labs/32-cost-model.md) builds the cost accounting (`evals/prices.yaml` is the
  price table, and GPU-seconds take the place of a price on fixed hardware).
- **Fitting a bigger model.** Lab [12](../../labs/12-vram-budget-bigger-model.md) is the
  exercise's model-choice question on the 5 GB budget, including the partial-offload cliff,
  and lab [18](../../labs/18-production-concerns.md) adds timeouts, transport retries and
  budgets.
- **The recorded tail.** The [failure-modes catalogue](../../field-guide/failure-modes.md):
  the slowest tenth of cases took 18% to 34% of a run's time, a 41 s case in a run with a
  3.3 s median, three attempts producing 4,376 output tokens for a 605-character answer, and
  two runaway generations that each ran to the 2,048-token cap three times.

The [solution note](solutions/06-serving-on-a-fixed-gpu.md) has one worked plan with the
table. Write yours first.
