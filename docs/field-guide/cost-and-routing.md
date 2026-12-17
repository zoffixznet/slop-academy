# Cost and routing: token accounting, price tables, budget guards, model routing and caching

## The concept

Every model call costs tokens in and tokens out, and with a hosted provider each has a
price per million. A run's bill is the sum over every call it made: the engine's calls, its
retries, the structuring step, the judge that graded it, the classifier that screened it,
the embeddings that found its context. Cost engineering is four related habits:

- **Accounting**: count every token a run spends, per call and per model, and keep the counts
  on the record of the run, not in a log that scrolls away.
- **Pricing and projection**: a committed price table with a date, so a local run can be
  priced as if it had run on any model, and a projection can be refused before the money is
  spent.
- **Guards**: limits that stop a run, a session or a day from costing more than was allowed,
  placed where the spend happens (per call, per case, per session, per eval run).
- **Spending less for the same quality**: route easy questions to a small model and hard ones
  to a large one, let the small one answer first and escalate when its answer looks weak
  (a cascade), and serve repeated or paraphrased questions from a cache instead of a model.

On a local GPU the per-token price is zero and the costs are time, VRAM and the queue: a
larger model is slower and may not fit next to the one already loaded, and every second of
generation is a second another job waits. Routing between two local models is the same
problem with the budget in gigabytes instead of dollars.

Every count here is in the model's own tokens, and the same text is a different number of
them on each model and for each kind of text. How to count them, and what a chat template
adds, is in [tokens, sampling and logprobs](tokens-and-sampling.md).

## Where this repo uses it

**Accounting.** `src/slop_academy/schemas.py:Usage` carries `llm_calls`, `tool_calls`,
`retries`, `latency_s`, `input_tokens`, `output_tokens` and `peak_input_tokens` for every
run; each engine's `src/slop_academy/engines/common.py:RunState` owns one. The counts come
from each framework's own report: `src/slop_academy/llm.py:usage_from_langchain` reads a
message's `usage_metadata` for the LangChain-based engines, the PydanticAI engine reads the
`RunUsage` it passes into the run (`requests`, `input_tokens`, `output_tokens`), which keeps
what a run used before an exception ended it, and the ADK engine reads the
response's `usage_metadata` in its after-model callback. A path that reports no counts leaves
them `None`. Every eval row copies the fields (`src/slop_academy/evals/runner.py:_summary_row`)
together with `model`, the chat model that answered;
`src/slop_academy/evals/runner.py:aggregate` sums them into `total_tokens` and counts cases
per model under `models` (`src/slop_academy/evals/runner.py:_model_counts`), so a run that
mixed models can be priced per row. `src/slop_academy/evals/report.py:COST_COLUMNS` puts
latency, LLM calls and errors in comparison tables and
`src/slop_academy/evals/report.py:COST_KEYS` keeps the hardware-dependent ones out of the
baseline.

What is not counted: the judge (`src/slop_academy/evals/judge.py:JudgeEvaluator` runs a
PydanticAI agent per case and drops its usage), the optional guard classifier
(`src/slop_academy/guardrails/policy.py:SafetyClassifier` calls Ollama directly), the query
embeddings (`src/slop_academy/ollama_api.py:OllamaClient.embed`), and `./slop eval synth`
(`src/slop_academy/evals/synth.py`). With a cloud judge the judge is most of the bill.

**Prices.** `evals/prices.yaml` is a committed table of list prices per million tokens keyed
by `provider:model` exactly as `SLOP_CHAT_MODEL` and `SLOP_JUDGE_MODEL` take them, with
`ollama:*` at zero, an `as_of` date and the pricing page each provider's numbers came from.
It lists base rates only: batch discounts, cached-input rates and the higher rate some models
charge above a long-prompt threshold are left out, since every prompt here fits in 8K. An entry
may add `cache_read` and `cache_write` (per million tokens) in a table of your own; `Price`
leaves them None when they are not given, which means unknown, not the base rate.
`src/slop_academy/evals/prices.py:load_prices` reads and validates it,
`src/slop_academy/evals/prices.py:PriceTable.price_for` returns a model's
`src/slop_academy/evals/prices.py:Price` or `None`, and
`tests/test_lab_hooks_31_34.py:test_committed_price_table_loads_and_prices_the_default_models`
keeps the table in step with the configured defaults.

**The arithmetic, for a sense of scale.** Suppose a `chain` run over the 258 golden cases
averages 2,000 input and 300 output tokens per case: 516K in, 77K out. At the table's
`google:gemini-2.5-flash` rates that is about $0.35; at `anthropic:claude-sonnet-4-5` about
$2.70; at `openai:gpt-5` about $1.40. The judge reads the question, the excerpts, the answer
and the key points, say 2,500 in and 150 out per case: 645K in and 39K out, about $0.29 on
the same flash model. So with the engines local and only the judge in the cloud, the judge is
the whole bill, and a full-set run costs well under a dollar; with everything on a mid-tier
model, a run is a few dollars and a day of experiments tens. The outliers are retries:
[failure mode 12](failure-modes.md#12-latency-outliers) records one case whose three
attempts produced 4,376 output tokens for a 605-character answer, fifteen times a typical
case's output, and output tokens are priced at five to ten times input tokens.

**Guards that exist.** PydanticAI's `UsageLimits` caps a run at
`src/slop_academy/engines/pydantic_ai.py:_REQUEST_LIMIT` (12) model calls and
`src/slop_academy/engines/pydantic_ai.py:_TOOL_CALLS_LIMIT` (6) tool calls, and the
`lc-agent` engine carries the same two numbers; `SLOP_OUTPUT_RETRIES` (2) bounds validation
retries; `num_predict=2048` on the LangChain path bounds one answer; `SLOP_LLM_TIMEOUT_S`
bounds one call and `SLOP_WEB_JOB_TIMEOUT_S` one job; and the web app's single worker
(`src/slop_academy/web/jobs.py:JobManager`) is the budget on concurrency. None of them is
denominated in tokens or money. `src/slop_academy/evals/runner.py:CaseHook` is the hook for
one: `before_case(case_id, question)` and `after_case(case_id, result)` run inside each case,
and an exception from either ends that case as a crashed row while the run goes on
(`tests/test_lab_hooks_31_34.py:test_case_hook_sees_every_case_in_order`,
`tests/test_lab_hooks_31_34.py:test_a_hook_that_raises_ends_that_case_only`).

**Records.** Every run writes an `experiment.json`
(`src/slop_academy/evals/experiments.py:experiment_record`) with the effective settings in
`src/slop_academy/evals/experiments.py:SETTING_KEYS`, the models among them, so a cost per
named experiment can be rolled up from the reports `./slop eval list` finds
(`src/slop_academy/services.py:list_eval_runs`), and `./slop eval diff` lists the settings
that differ between two runs (`src/slop_academy/evals/experiments.py:settings_differences`).

**Routing.** An engine builds its model once from `settings.chat_model` through the
factories in `src/slop_academy/llm.py` (`src/slop_academy/llm.py:langchain_chat_model`,
`src/slop_academy/llm.py:pydantic_ai_model`, `src/slop_academy/llm.py:adk_model`), keyed by
`src/slop_academy/config.py:ModelSpec`'s `provider:model` with the four providers in
`src/slop_academy/config.py:PROVIDERS`; a cloud provider needs its key
(`src/slop_academy/llm.py:KEY_ENV`, checked by `src/slop_academy/llm.py:_require_key`). Two
instances of one engine over two runtimes with different settings are two models behind one
interface: `dataclasses.replace(rt, settings=rt.settings.model_copy(update={"chat_model": ...}))`
and `src/slop_academy/engines/base.py:build_engine`. A router is then an `Engine` that picks
one per question, registered in `src/slop_academy/engines/base.py:REGISTRY`, and it runs
under `./slop ask`, `./slop eval run` and `./slop compare` like any engine. Every
`src/slop_academy/schemas.py:EngineResult` has a `model` field; when an engine leaves it
empty, `src/slop_academy/engines/base.py:_traced` fills it from the settings after `answer()`
returns, so a router's inner engines each report their own
(`tests/test_lab_hooks_31_34.py:test_an_engine_can_name_the_model_it_used`). The `--model`
override on `./slop eval run` and `./slop compare` swaps the chat model for one run and never
changes the judge (`src/slop_academy/config.py:Settings.judge` falls back to the chat model
only when `SLOP_JUDGE_MODEL` is unset).

The VRAM side: `src/slop_academy/ollama_api.py:OllamaClient.loaded` is the `/api/ps` list
with each model's `size_vram`, and `src/slop_academy/ollama_api.py:OllamaClient.unload` sends
a request with `keep_alive: 0` that drops a chat model now
(`tests/test_lab_hooks_31_34.py:test_unload_sends_keep_alive_zero`). `./slop vram`
(`src/slop_academy/vram.py:collect`) compares estimates and loaded models with
`SLOP_VRAM_BUDGET_MB`, and `src/slop_academy/vram.py:preflight` runs before `./slop ask`,
`./slop compare` and every web job. Models stay resident for `SLOP_OLLAMA_KEEP_ALIVE` (five minutes,
`src/slop_academy/llm.py:DEFAULT_KEEP_ALIVE`) after their last call. The [VRAM budget
page](vram-budget.md) has the numbers: the default 4B chat model takes about 3.9 GB fully on
the GPU, so a 5 GB budget has no room for a second chat model next to it, and the server
will keep both resident if its own limits allow.

**Caching.** `src/slop_academy/engines/base.py:AnswerCache` is the protocol (`lookup(engine,
question)` and `store(engine, question, result)`), `src/slop_academy/runtime.py:Runtime`
holds one under `answer_cache` (none by default), and the wrapper
`src/slop_academy/engines/base.py:_cached`, attached to every engine's `answer()`, asks it
first. A hit comes back marked `cache_hit=True` with the new question, fresh usage (zero
model calls, the lookup's own latency), `cache_hit` as the first `trace` step and no trace
id; a miss runs the engine and hands the result to `store()`. What to keep and how keys are
built (which engine, which model, which settings, which index) is the cache's decision. Eval
rows carry `cache_hit`, the summary counts `cache_hits`, and the markdown report marks cached
rows (`tests/test_lab_hooks_27_30.py:test_answer_cache_serves_a_hit_without_running_the_engine`,
`tests/test_lab_hooks_27_30.py:test_eval_rows_and_report_count_cache_hits`). A semantic cache
gets its embeddings from the same encoder the retriever uses
(`src/slop_academy/store/embeddings.py:OllamaEncoder.embed_query`, with the query prefix from
`src/slop_academy/store/embeddings.py:prefixes_for`).
`evals/datasets/cache-paraphrases.yaml` is the measuring set: 16 `cs-` seeds (golden
questions verbatim), 16 `ct-` trivial variants (case, spacing, punctuation), 16 `cp-` real
paraphrases and 15 `cn-` near misses (other golden questions close to a seed in wording that
need a different answer), run in file order so the seeds fill the cache first; every variant
keeps its seed's expected sources and key points, so the judge scores a cached answer as it
would a fresh one (`tests/test_cache_paraphrases.py:test_near_misses_are_other_golden_cases`).

### What labs 27, 32 and 34 add

[Lab 32](../labs/32-cost-model.md) builds the accounting: every token a run spends, rolled
up per run and per named experiment, projected onto every model in the price table, and a
budget option on `./slop eval run` that refuses a run whose projection is over the limit and
stops one whose actual spend crosses it, with the totals checked against an independent
count. [Lab 34](../labs/34-model-routing.md) builds two routers between a small and a larger
local model, one deciding before answering from the question and its retrieval, one a
cascade that escalates when the small answer looks weak, and shows on `golden-hard` how
much of the larger model's quality each keeps at what fraction of its time, with `/api/ps`
proving the two never sat in VRAM together. [Lab 27](../labs/27-semantic-caching.md) builds
an exact-match and a semantic cache and measures hit rate, false hits, latency saved and
answer quality on `cache-paraphrases`, choosing the similarity threshold from the near
misses. [Lab 18](../labs/18-production-concerns.md) adds the cost column to the report and
the rate limiter and retries around model calls; [lab 09](../labs/09-fastapi-streaming.md)
puts a per-session token budget in front of the web queue; [lab
17](../labs/17-provider-swap.md) runs the same engines on a cloud provider with the judge
pinned, which is where the price table stops being hypothetical.

## Trade-offs and alternatives

- **Count at the call or at the gateway.** Counting in the engine (as here) sees every call
  with its purpose and keeps the numbers on the run; a gateway (LiteLLM's proxy, a provider's
  dashboard) sees every call from every process, including the ones the engine forgot, and
  attributes them by API key. Production needs both: the engine's counts for experiments,
  the gateway's for the bill.
- **Pre-routing or a cascade.** A router that decides first pays one model per question and
  needs a signal available before answering: the question's shape, the retrieval's scores,
  a classifier. A cascade needs no classifier and pays twice for every escalated case; its
  escalation signal (a refusal, a citation block, a low support score) is available after
  the small model answers and is more reliable than a guess. On one GPU the cascade also
  swaps models per escalation, and the swap costs the load time each way.
- **Which difficulty signal.** `golden-hard`'s id prefixes (`hx-` comparisons, `hm-`
  multi-hop, `hr-` repository code, `hn-` should-refuse) are labels a router can be checked
  against; in production the labels do not exist and the router has to be measured by the
  paired diff of its quality and cost against always-large.
- **Exact or semantic cache.** Exact match on a normalised question is cheap, never wrong,
  and only hits repeats. A semantic cache hits paraphrases and risks a false hit on a near
  miss, which is a wrong answer served with confidence; the threshold is a precision/recall
  choice, and the `cn-` cases are the precision side.
- **Cache the answer or the prompt.** An answer cache skips generation entirely. Provider
  prompt caching (a cached prefix billed at a fraction of the rate) skips nothing but makes
  the stable prefix cheap; the two compose, and the [context page](context-engineering.md)
  covers the layout that makes the second one work.
- **A budget per call, per run, per session or per day.** The call limit (`UsageLimits`)
  stops a loop; a run budget stops an experiment; a session budget stops a user; a daily cap
  stops a bill. Each needs a different place to count and a different thing to do when hit
  (fail the case, stop the run, refuse the request, page someone).
- **Thinking or not.** A reasoning model's thinking is billed as output tokens and costs
  decode time on a local GPU, often several times the answer itself; a mode or a budget per
  route (off for lookups, on for the hard questions) is another router. `SLOP_REASONING`
  switches it for the engines, the eval rows count it, and the [reasoning models
  page](reasoning-models.md) covers the modes, the budgets and how to measure what thinking
  buys.
- **Local or hosted for the judge.** A local judge is free, slow and shares the GPU with the
  engines (so it runs after them, never beside them); a hosted judge is the bill but is
  stronger and independent of the model under test. The [judge statistics
  page](judge-statistics.md) has the quality side of that choice.

## Common mistakes

The first six are in this repository's code or history; the rest are what the labs are
written to expose.

- **Pricing a mixed run at one rate.** A cascade or a fallback answers some cases with
  another model; before `model` was recorded per row, the summary's token total could only
  be priced at one rate. Now `models` in the summary says when a run mixed, and the price is
  per row.
- **Leaving the judge out.** `JudgeEvaluator` drops its usage, so the run's `total_tokens`
  is the engines' spend only; with a cloud judge that is the smaller part of the bill. The
  lab adds the judge's counts for exactly this reason.
- **Paths that report nothing count as zero.** `aggregate()` sums `input_tokens` with
  `None` treated as nothing, so an engine on a path without usage reporting makes a run
  look cheaper, not unknown. Check `null` counts on the rows before trusting a total.
- **Retries that cost more than the answer.** The case in failure mode 12 generated fifteen
  times a typical case's output across three attempts; a budget per case that counts output
  tokens catches it, a budget on calls alone does not.
- **Two chat models resident.** The server keeps a model loaded for `keep_alive` after its
  last call; a router that loads the larger model while the smaller is still resident goes
  over the budget, and the server may spill layers to the CPU rather than refuse. `unload()`
  before the swap, and `/api/ps` after it, are the lab's proof.
- **A judge that changed with `--model`.** It does not, by design: `--model` swaps the chat
  model for the run and the judge stays put, so every configuration in a comparison is
  graded on the same scale. A judge override is `SLOP_JUDGE_MODEL`, and runs under different
  judges are not comparable.
- **Comparing totals of runs of different sizes.** A `--limit` run over ten cases and a
  full run differ in case count before anything else; cost is per case, and the baseline is
  keyed by case count for the same reason.
- **A price table without a date.** Prices change and tiers exist (batch, cached input, long
  prompts); `as_of` and the source URL are what make a projection quotable, and a projection
  from a stale table is a number nobody should repeat.
- **`ollama:*` as free.** Zero per token, not zero: electricity, the hardware, and the queue
  time every other job waits while a slow model answers. A router that moves work to the
  larger local model moves it onto the shared GPU everyone else uses.
- **A cache keyed on the question alone.** The same question through another engine, model,
  prompt version or index build has another answer. A key without those (or an invalidation
  when the index is rebuilt) serves stale answers after every change, and the eval diff that
  was meant to show the change shows the cache.
- **A threshold from a blog post.** A similarity cutoff chosen without near misses hits the
  `cn-` cases, which share a seed's wording and need a different answer. Measure false hits
  before hit rate.
- **Caching refusals and blocked results.** `cs-ref-02` must be refused; a cache that stores
  the refusal serves it again, which is right for a refusal on missing documents and wrong
  for a transient error dressed as one. A hit also skips the input guard inside `answer()`,
  and the hit carries the new question's text as sent.
- **A cascade measured without its swaps.** The escalated case's latency includes unloading
  one model and loading the other; a cascade timed with both models warm reports a number
  the budget cannot deliver.

## How to debug it

- **What a run spent.** From `report.json`:
  `jq '.summary | {total_tokens, models, cache_hits, mean_llm_calls}'` for the whole,
  `jq '.cases | sort_by(-(.output_tokens // 0)) | .[:5][] | {id, input_tokens, output_tokens, llm_calls, retries, model}'`
  for the expensive cases, and `jq '[.cases[] | select(.input_tokens == null)] | length'`
  for rows whose path reported nothing.
- **What changed between two runs.** `./slop eval diff RUN_A RUN_B` prints the paired
  difference on `mean_llm_calls` and `mean_latency_s` with intervals and the settings that
  differ, the models among them; `./slop eval list` shows every run's engine and model;
  `./slop eval history -p lab32-` lines a lab's named runs up over time.
- **What is loaded.** `./slop vram` shows the budget, the estimates and `/api/ps` with each
  model's VRAM; run it between a cascade's steps to see the swap. The `warning` event on a
  web job and the preflight warning on `./slop ask` or `./slop compare` say when the plan is
  over budget.
- **Why a cloud call cost more than expected.** The provider's own usage page is the
  authority; compare its daily totals with the sum of the run reports for the day, and the
  difference is the judge, the classifier, the embeddings and whatever ran outside the
  harness. With `SLOP_TRACING` on, each model call is a span with its token counts, which
  the [tracing page](tracing.md) shows how to group by model.
- **Whether the cache hit.** `cache_hit` on the row, `cache_hits` in the summary, the
  `cache_hit` step at the front of `trace`, and zero `llm_calls` with a latency of a lookup;
  a cached row with a judge score that fell against its seed is a false hit on a near miss.
- **Tests.** `tests/test_lab_hooks_31_34.py` covers the price table, the case hook, the
  model on every row and `unload()`; `tests/test_lab_hooks_27_30.py` the cache wrapper and
  its rows; a router or a budget guard belongs next to them with fake engines that report
  known usage.

## In production

- **A gateway in front of every provider.** One place that counts, attributes by tenant and
  purpose, enforces rate limits and budgets, falls back between providers on the errors
  `src/slop_academy/llm.py:classify_error` recognises, and pins model versions so a
  provider's silent update does not change the scale under the evals.
- **Attribution.** Every call carries who asked and why (tenant, feature, experiment) as a
  trace attribute and a usage tag, so the bill can be split and the expensive feature found;
  the experiment record is the local version of that tag.
- **Tiers the table leaves out.** Batch endpoints at a fraction of the rate for anything that
  can wait, cached-input rates for a stable prefix, and the long-prompt surcharge above a
  threshold; a projection that ignores them is wrong in both directions.
- **Budgets with a response.** Per-request caps on output tokens, per-session and per-day
  budgets that degrade (a smaller model, a shorter answer, a cached answer) before they
  refuse, and alerts on spend rate rather than on totals.
- **Routing learned from traffic.** A router trained on your own questions and their
  measured outcomes beats a hand rule, and is measured the same way: a paired diff against
  always-large on quality, and the fraction of traffic sent to each model on cost. Keep the
  always-large sample running on a slice of traffic as the reference.
- **Caches with a lifetime.** A TTL, invalidation on index rebuild and prompt change, a key
  that includes the tenant (a semantic cache shared across tenants leaks one user's answer
  to another), and a hit-quality check: re-grade a sample of hits against fresh answers.
- **Streaming and cost.** Usage arrives at the end of a stream; a budget guard on streamed
  answers counts from the chunks and reconciles, and a disconnected client's generation is
  cancelled rather than paid for (the [streaming page](streaming.md) covers both).

## Questions you should be able to answer

- **Which tokens does this repository count and which does it not?** The engine's calls,
  retries and structuring steps, per run and per row. Not the judge, the guard classifier,
  the query embeddings or `./slop eval synth`; with a cloud judge the uncounted part is most
  of the bill.
- **Why does every eval row carry `model`?** A router, a cascade or a fallback answers
  different cases with different models, and tokens can only be priced per model; the
  summary's `models` counts say when a run mixed.
- **What does `--model` on `./slop eval run` change, and what does it leave alone?** The chat
  model for that run. The judge stays at `SLOP_JUDGE_MODEL` (or the configured chat model
  when unset), so every configuration in a comparison is graded on the same scale.
- **Why is a cascade's cost not simply the small model's?** Every escalated case pays the
  small model's attempt and the large model's answer, plus, on one GPU, the time to unload
  one and load the other; the saving is the fraction of cases that never escalate.
- **How do two local models share a 5 GB budget?** One at a time: unload the resident model
  with a `keep_alive: 0` request before the other loads, and check `/api/ps` afterwards; the
  default chat model alone takes about 3.9 GB, so both resident is over budget.
- **What makes a semantic cache return a wrong answer?** A near miss: a question close to a
  cached one in wording that needs a different answer. The `cn-` cases exist to measure that
  false-hit rate, which is the side of the threshold to set first.
- **What should a cache key contain besides the question?** The engine, the model, the
  prompt version and the index build, or an invalidation for each; otherwise a change in any
  of them is hidden behind stale hits.
- **Where does a budget guard go in the eval harness?** In a `CaseHook`: `before_case` can
  refuse the run on a projection and `after_case` can stop it on actual spend, and an
  exception from either ends that case as crashed while the run goes on.
- **What is missing from the committed price table on purpose?** Batch discounts, cached-
  input rates and long-prompt surcharges; every prompt here fits in 8K, and the base rate is
  what a projection quotes with its `as_of` date.
- **Why is a zero-priced local model not free?** Its cost is GPU time on a shared card, the
  queue every other job waits in, and the VRAM it holds for `keep_alive` after its last
  call; routing to a larger local model spends all three.
- **How would you prove a router kept the quality?** A paired diff of its run against the
  always-large run on the same cases: quality rows "no detectable difference", latency and
  the per-model case counts showing the saving. Two bare means prove nothing.
- **What does a cache hit skip that the engine would have done?** Retrieval, generation,
  the output guard and the input guard inside `answer()`: a hit returns the stored result
  with the new question's text, zero model calls and the lookup's latency.
