# Design 06 solution: Cost-bounded serving on a fixed GPU

Exercise: [Cost-bounded serving on a fixed GPU](../06-serving-on-a-fixed-gpu.md).

The constraint that decides this design is the nightly window: a judge that is not the chat
model has to be resident next to the chat model and the embedding model, at the peak of the
plan, under 18 GB with headroom. Everything about the daytime plan has to leave room for
that, which is why the KV cache, not the weights, is where this design spends its effort.

## One worked design

### The accounting

Assumptions stated up front, each one replaced by a measurement on the real card before the
plan is trusted: an 8B-class instruct model at 4-bit has about 4.9 GB of weights; with
grouped-query attention (36 layers, 8 KV heads, a head dimension of 128) its KV cache is
2 x 36 x 8 x 128 x 2 bytes x 8,192 tokens, about 1.2 GB per 8K sequence in 16-bit and 0.6 GB
with an 8-bit cache; the compute buffers are about 0.3 GB per loaded model; the embedding
model keeps no KV cache and costs about 0.5 GB with its overhead. Every parallel slot is a
whole KV cache at full context, allocated when the model loads, and the server gives every
loaded model the same number of slots.

The plan runs four slots with the server's KV cache in 8-bit, and pins the judge to a 4K
context, because its prompts (question, answer, retrieved context, rubric) fit in 3K tokens
with a short output.

| Model | Role | Resident | Weights | KV cache (4 slots, 8-bit) | Compute | Total |
| --- | --- | --- | --- | --- | --- | --- |
| 8B instruct, 4-bit, 8K context | chat | always | 4.9 GB | 4 x 0.6 = 2.4 GB | 0.3 GB | 7.6 GB |
| 137M embedding, 2K context | embeddings | always | 0.3 GB | none | 0.2 GB | 0.5 GB |
| 8B of another family, 4-bit, 4K context | judge | nightly | 4.9 GB | 4 x 0.3 = 1.2 GB | 0.3 GB | 6.4 GB |

Daytime: 8.1 GB, headroom 9.9 GB. Nightly peak: 14.5 GB, headroom 3.5 GB. Without the 8-bit
cache the same plan is 10.0 GB for chat and 7.6 GB for the judge, 18.1 GB at the peak, over
the line, which is the arithmetic that makes KV-cache quantisation the first decision rather
than a tuning knob; its precision cost is measured on the golden set before and after, with
the paired interval, and is expected to be smaller than the cost of quantising the weights.
The estimate is an estimate (a fixed compute allowance, a rounded weight size), so the live
check against what the server reports as resident is part of the plan, not a diagnostic.

### Throughput and latency

- Single stream, an 8B model at 4-bit on a card of this class generates somewhere around 60
  tokens a second and prefills a few thousand tokens a second; four busy slots share the card
  at perhaps 40 tokens a second each. Measure both on the real card with `./slop compare
  --model`-style runs before promising anything.
- A request: 3,000-token prefill at about 1 s (0.6 s when the shared system prompt is a cached
  prefix, which needs the system prompt first and the retrieved chunks after it), then a
  median answer of about 200 tokens at 40 tokens a second, 5 s. Median total about 6 s, first
  token at about 1 s plus queue wait. The 400-token cap bounds the tail at about 11 s plus
  retries; the median target holds only if answers stay short, so the prompt asks for short
  answers and the eval tracks output tokens per answer.
- Demand: 10 concurrent conversations is not 10 concurrent generations. A turn is about 6 s of
  generation and 40 s of reading and typing, so each conversation holds a slot about 13% of
  the time and ten of them average 1.3 busy slots. Four slots absorb the bursts; the queue
  absorbs the rest.
- The eleventh request waits in the application's queue with a visible position and an
  expected wait (queue length divided by slots, times the median service time). Past 20 s of
  expected wait it is refused with a retry-after and a message that says why. Per-user
  concurrency is one.

### Context and output enforcement

- The context length is pinned in the derived model tag (the Modelfile's `num_ctx 8192` for
  chat, 4,096 for the judge, 2,048 for the embedding model), so the native and the
  OpenAI-compatible paths load the same cache and a client cannot grow it: the application
  never forwards per-request context options, and the `/v1` path has no field for one. This
  is `ollama/slop-qwen3-4b-instruct.Modelfile` and `ollama/slop-nomic-embed-text.Modelfile`,
  mapped from configured names by `src/slop_academy/config.py:Settings.ollama_tag`.
- The prompt is built to a token budget in the application (system prompt, five chunks,
  history trimmed to fit), so 3,000 in plus 400 out never approaches 8K; a request whose
  retrieved context would overflow drops chunks rather than failing. Lab 35 is this budget.
- Generation is capped at 400 tokens on every path (the repository's `num_predict` is 2,048
  because its answers are longer; the number is the only difference), the per-call timeout is
  30 s on the interactive path and 120 s at night, output retries are one by day and two at
  night, and a per-request budget of model calls and tokens ends a runaway with a clear
  error. The repository's recorded tail (three attempts producing 4,376 output tokens for a
  605-character answer) is the case these bounds exist for.

### Residency

- The chat and embedding models never unload: the server's default keep-alive is set to
  forever, which also covers the paths that cannot send a keep-alive of their own (the
  OpenAI-compatible path the judge and one engine use here, per the VRAM page). The
  repository's own default, `src/slop_academy/llm.py:DEFAULT_KEEP_ALIVE`, is five minutes
  because a single user's idle card is better given back; a shared service wants the opposite.
- The judge loads when the nightly run starts and is unloaded explicitly when it ends
  (`src/slop_academy/ollama_api.py:OllamaClient.unload`), since on its API path it would
  otherwise follow the server's forever and hold 6.4 GB through the day.
- The server reserves the speech service's 6 GB with its headroom setting, keeps at most
  three models resident, and runs four slots. All three are server configuration, deployed
  with the model tags, and the plan document names them.
- No request path may load a tag outside the plan: the application builds models only from
  its configured names (`src/slop_academy/vram.py:configured_models` is the list, with the
  judge counted only when it differs from the chat model), the preflight compares the plan
  with the loaded models and the budget before anything loads
  (`src/slop_academy/vram.py:preflight`, strict in production so an over-budget plan refuses
  to start rather than warns), and the API rejects a request naming any other model.

### The judge plan

A different family at the same size, pinned to 4K, is the plan: no self-preference, 6.4 GB at
night, nothing waits. The window: 300 cases, generation on two of the four slots (interactive
keeps two) at about 6 s each is 15 minutes; two judge calls per case (faithfulness, coverage),
600 calls at about 6 s each on two slots, 30 minutes; with retries and the slow tail, about an
hour, inside the two. The run has the lowest priority in the queue, so an interactive request
that arrives at night goes first.

### Demand reduction

- An exact cache keyed by normalised question, the user's scope and the index version, then
  a semantic cache behind a threshold measured on a paraphrase set; refusals and blocked
  inputs are never cached, and a re-ingest changes the index version. The repository's cache
  slot is `src/slop_academy/engines/base.py:AnswerCache` and lab 27 measures the hit rate.
- Routing easy questions to a 4B model is deferred: it would be a fourth resident model (about
  2.5 GB of weights plus four 8-bit caches, about 5.2 GB) that fits by day and not at night,
  and the misroutes cost quality. It is the first addition if GPU-seconds per answer stop
  falling by other means, with a keep-alive that lets it unload before the nightly run and
  a preflight that refuses the night plan while it is resident.
- Shorter prompts and prefix caching are free in VRAM and are measured by prefill time and
  tokens per answer.

### Measurement

- Planned against resident: the server's per-model resident size against the plan's table,
  cross-checked with the driver's total (which includes the speech service), alerting on
  any model whose resident size is below its full size (the offload signal the repository's
  `src/slop_academy/vram.py:ModelEstimate.offloaded` flag encodes) and on total use above
  the ceiling.
- Per slot and in aggregate: tokens per second for prefill and generation, slot occupancy.
- Per request: queue wait, first-token latency and complete latency at the median and the
  95th percentile, output tokens, retries, cache hit, and the refusal-with-retry-after count.
- The nightly run's wall clock, its per-case latencies sorted, and its judge-error count.
- GPU-seconds per answer: the slot-seconds a request held, prefill plus generation plus
  retries, summed per day against four slots times 86,400. It is the cost the cache, the
  routing and the prompt length are judged by, and the number that says how many more users
  the card can take (lab 32 builds the accounting with GPU-seconds in place of a price).

### What is cut

No cloud fallback (forbidden), no partial offload (a different and much worse system), no
routing model yet, no second judge for a tie-break, and no per-request context options at
all. Each cut is a number in the table that stays where it is.

## Alternatives

**A general serving stack with continuous batching and a paged KV cache.** Higher aggregate
throughput for the same VRAM, prefix caching across slots, and a memory fraction claimed up
front so the ceiling is enforced by construction. Against it: the judge and the embedding
model each need their own server process or a reload, there is no model manager, and the
memory fraction has to be set so three processes sum below 18 GB. The right move once the
chat model's slot-seconds are the bottleneck and the judge has moved to a separate card.

**The chat model as the judge.** No extra VRAM, no nightly load, and the repository's default
for a single user. The judge prefers its own kind of answer (self-preference is one of the
biases lab 22 measures) and a small model grades subtle questions badly; the numbers are
cheaper and less trustworthy, and switching judges later means re-recording every baseline.

**A 14B judge, loaded only after the chat model is evicted at night.** Better grading. About
9 GB of weights plus a 4-slot cache, 11 GB or so, which fits only with the chat model gone;
the nightly run becomes two phases (generate all answers, unload chat, judge) and an
interactive request during the judge phase waits behind a cold reload of the chat model or is
refused. Worth it when the judge's agreement with hand labels (lab 04) is the number that is
failing.

**A 4B chat model with eight slots.** About 2.5 GB of weights plus eight 8-bit caches, under
8 GB, twice the slots for less VRAM, and the first-token latency is better. The quality cost is
on record in this repository's baselines: paraphrased quotes removed from 22% of answers, more
retries, a weaker tool caller. Right if the eval says the answers are good enough.

**A 4K context for chat.** Halves the chat cache term again. Five chunks plus a system prompt
plus history at 3,000 tokens leaves 1,000 for the answer and nothing for a longer chunk, so
the gain is small and the overflow failures are not; 6K is the version of this worth
measuring.

**Partial offload to run a larger model.** The cliff the repository measured: an 8B model with
28 of 36 layers on the GPU dropped to a fraction of its full-GPU speed with a busy CPU, and
24 layers was slower still. With four slots all crossing the bus the latency targets are not
reachable, and the CPU is also the speech service's. The prompt forbids it for a reason.

## Interviewer follow-ups

**The speech service grows to 8 GB next quarter. What goes first?** The ceiling is 16 GB and
the nightly peak 14.5, so nothing goes immediately; the headroom drops to 1.5 GB, which is
below the estimate's error. First the judge moves to two phases (chat evicted while judging,
interactive requests refused with a message for that hour), which takes the peak to 8.1 plus
6.4 at different times; second the chat context drops to 6K; third the chat model drops to
two slots and the queue arithmetic is redone. The routing model stays deferred.

**It is 9:05, ten people are typing, and the first-token 95th percentile is 4 s. What do you
look at?** First-token time is queue wait plus prefill. If it is queue wait, the slots are
full: check whether the nightly run or a batch job is still holding slots, whether one user
has more than one request in flight, and the cache hit rate on the morning's repeated
questions. If it is prefill, the prompt grew (chunk count, history) or the prefix cache is
missing (the system prompt no longer first), or the model is partly offloaded, which the
resident-size check shows in one line.

**How do you know, right now, that nothing is offloaded?** The server reports each loaded
model's total size and its resident size on the card; they are equal or the model is partly
on the CPU, and the application's estimate flags that as offloaded. The driver's total
confirms the sum, including the speech service. Both are polled by the monitor, and a slow
generation with the GPU idle is the symptom that reaches users when the check is missing.

**A client sends a 32K context and asks for 4,000 output tokens. What happens on each path?**
On the native path the application never forwards those options; the tag pins 8K and the
application sets its own 400-token cap. On the OpenAI-compatible path there is no context
field, so the request cannot grow the cache, and the output cap is applied by the
application whatever the client asked. The API layer validates the request body and drops
unknown options, so the answer is the same on both paths: the plan wins.

**The nightly run took 2 h 40 last night. Where did the time go?** Sort the cases by latency:
the slowest tenth of cases took a fifth to a third of the run's time in this repository's
records, and the cause was retries, each a whole model call, some running to the output cap.
Then: judge calls that timed out and retried, interactive traffic taking priority, a cold load
of the judge. Fixes in order: retries down to one for the night, the output cap, a judge
timeout that fails the case rather than the window, and the run starting when the last user
leaves rather than at a fixed hour.

**You want a 14B chat model. What would it take?** About 9 GB of weights, a cache of about
0.65 GB per 8K slot in 8-bit, so four slots is about 12 GB by day; at night with the judge
that is 18.4 GB, over. Either two slots and a longer queue, or the judge in two phases, or
the 14B as its own judge with the self-preference cost. And it generates slower, so the 6 s
median needs shorter answers or fails; the eval has to show the quality gain is worth all of
that, which is lab 12's question at a larger scale.

**Why GPU-seconds and not tokens as the cost?** Tokens price a hosted API. Here the card is
paid for and the scarce resource is slot time: two answers with the same token count cost
differently when one retried or waited on a long prefill, and slot-seconds per answer divides
straight into how many users the card can serve. Tokens stay on the record because they
predict slot time and because a cloud comparison needs them.

**Why not quantise the weights further instead of the KV cache?** Smaller weights cut a
fixed term once; a smaller cache cuts a term that is multiplied by the slot count, and the
precision cost of an 8-bit cache is typically smaller than another step down in weight
precision. Both are measured, not assumed, and the eval decides; the arithmetic only says
which to try first.
