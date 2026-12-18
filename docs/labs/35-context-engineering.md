# Lab 35: context engineering inside an 8K window

## Goal

Make the tool-calling engines fit what they send the model into the 8192-token window on
purpose instead of by luck. Measure how close each engine's largest prompt gets to the window
on `golden-hard`, then try three ways of keeping it inside: trimming what goes in, editing
old tool results out of the conversation, and summarizing it with LangChain's
`SummarizationMiddleware`. Show with paired diffs what each one does to `coverage`,
`faithfulness` and `recall@5`, and what it costs in model calls and tokens.

[Part 2](#part-2-cache-aware-prompt-design-for-multi-turn-agents), after the checkpoint
questions, asks what each prompt costs the next time it is sent: how much of a multi-turn
conversation the server reuses from its prompt cache, what a timestamp, a reordered tool list,
trimming and summarizing do to that, and what the same conversations would cost on a hosted
provider that bills cached input at a discount.

## Time and requirements

- About 7 hours hands-on: 4 for part 1 (the measurement, the trimmed and summarizing engines,
  the paired diffs) and 3 for part 2 (the multi-turn driver, five prompt layouts, the reuse
  estimate, the pricing and the payback turn).
- GPU: the budgeted chat model and the embedding model, one call at a time. Part 1 is about
  2 hours unattended: three engines and two strategies on `golden-hard`, with the judge.
  Part 2 is about 30 minutes: 26 turns per layout, five layouts, each run twice, a short
  calibration run and the summarizer's calls, with no judge. The pricing reads the stored
  turns and needs no GPU.
- Dependencies: nothing new.

## Before you start

- [Context engineering](../field-guide/context-engineering.md): "Where this repo uses it"
  ("The window", "Where it fills up", "What gets measured" and "The hook"), "What labs 25
  and 35 add", and in "Common mistakes" the entries "Reading the sum as the window", "A
  search tool that returns everything so far", "Summarizing the evidence away" and
  "Measuring on `golden`".
- [LangChain](../field-guide/langchain.md): "`create_agent`, in `lc-agent`" for the agent
  loop and where its middleware runs, and in "Common mistakes" the entries "An agent loop
  with no ceiling" and "A runaway generation read as a schema problem".
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "The concept" and
  "Where VRAM actually goes" for what the 8K window costs in KV cache and why it is pinned.
- The [lc-agent walkthrough](../field-guide/walkthroughs/lc-agent.md): "The prompts the
  model saw" and "Tool calls and retries" show the conversation growing call by call.
- Reading guide: [LangChain](../field-guide/reading-the-source/langchain.md), items 9 and 10
  (`create_agent` and the middleware hook points) and question 3 on middleware order.
- Failure modes [12, latency outliers](../field-guide/failure-modes.md#12-latency-outliers)
  (the long cases are the ones that fill the window) and
  [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called) (a summarizer that
  drops the tool results changes what the model does next).
- Design rationale: [the VRAM budget and derived model tags](../design-rationale.md#the-vram-budget-and-derived-model-tags)
  (why `num_ctx` is fixed in the tag rather than raised per request) and
  [the guardrail layer and each framework's hook points](../design-rationale.md#the-guardrail-layer-and-each-frameworks-hook-points)
  (the middleware order your additions join).
- Related labs: [25](25-long-context-versus-rag.md) finds out what the server does with a
  prompt that overflows; [16](16-streaming.md) and [08](08-opentelemetry-tracing.md) show the
  per-call token counts in a trace.
- For part 2: [Context engineering](../field-guide/context-engineering.md#prompt-caching-across-turns),
  "Prompt caching across turns" in full; [Cost and routing](../field-guide/cost-and-routing.md),
  "Prices" and, in "Common mistakes", the entry "A price table without a date";
  [Inference serving](../field-guide/inference-serving.md), "Slots and the prompt cache" in
  "How to debug it". Related labs: [32](32-cost-model.md) built the price model this part
  extends, [50](50-inference-serving.md) measured one shared prefix under load on
  `llama-server`, and [41](41-conversational-study.md) carries history between turns for
  answer quality, where this part carries it for cost.

## Background

The default chat model runs with `num_ctx 8192`, pinned in
`ollama/slop-qwen3-4b-instruct.Modelfile` so the KV cache, and with it the VRAM footprint, is
predictable (the [VRAM budget](../field-guide/vram-budget.md) page has the arithmetic).
Everything a call sends has to fit: system prompt, tool schemas, the question, every tool
result so far, any retry feedback, and room for the answer. A single `chain` call sends five
chunks and stays far below the limit. The agent loops are where it fills up: each search adds
a tool result to the conversation, a citation retry resends the whole conversation plus the
feedback, and the structuring step sends the context again.

The engines do not build that context the same way. `search_docs` in the `lc-agent` engine
(`LCAgentEngine._search_docs_tool` in `src/slop_academy/engines/lc_agent.py`) returns every
chunk retrieved so far on each call; the PydanticAI engine's tool
(`src/slop_academy/engines/pydantic_ai.py`) returns only the new hits of that call; the ADK
engine (`src/slop_academy/engines/adk/agent.py`) starts with a fixed retrieval node and its
tool returns only the call's own hits. The `lc-agent` engine's citation retry
re-invokes the agent with the whole message list plus the feedback.

What gets measured: every model call reports its prompt size, and
`Usage.peak_input_tokens` (`src/slop_academy/schemas.py`) keeps the largest one of a run,
next to `input_tokens`, the sum over all calls. Eval rows carry both. The peak is the number
that has to fit in the window; the sum is what the run cost. The PydanticAI engine reads the
per-call counts from each `ModelResponse`, because its run usage only has totals.

`LCAgentEngine.extra_middleware(run)` returns middleware a subclass adds to the agent; the
list sits after the guardrail middleware and before the call limits. LangChain ships the
pieces this lab needs in `langchain.agents.middleware`: `SummarizationMiddleware` (a model
summarizes older messages once a `trigger` is reached, keeping what `keep` says), and
`ContextEditingMiddleware` with `ClearToolUsesEdit` (replaces older tool results with a
placeholder once the conversation passes a token count). `langchain_core.messages.utils` has
`count_tokens_approximately` and `trim_messages`. The
[LangChain source guide](../field-guide/reading-the-source/langchain.md) shows where
middleware hooks run in the agent loop.

`golden-hard` (`evals/datasets/golden-hard.yaml`) is the measuring set: its `hx-`
comparisons and `hm-` multi-hop cases make the agents search more than once, which is when
the context grows. `hx-13` asks how `SummarizationMiddleware` and ADK's context compaction
differ, which is worth reading before you choose.

## Where to work

- A subclass of `LCAgentEngine` (in a new module next to `src/slop_academy/engines/lc_agent.py`)
  that overrides `extra_middleware()`, registered under its own name in `REGISTRY` in
  `src/slop_academy/engines/base.py`; one subclass, or a setting, per strategy.
- `ChainEngine.prepare` in `src/slop_academy/engines/chain.py`, the retrieve-then-format
  runnable `__init__` builds, for the retrieval side: a token budget on what
  `format_context()` (`src/slop_academy/engines/common.py`) receives.
- `src/slop_academy/config.py` and `SETTING_KEYS` in `src/slop_academy/evals/experiments.py`
  for any budget or trigger setting, so the experiment record names it.
- `tests/test_lab_hooks_35_38.py` shows extra middleware running before every model call and
  the peak prompt on rows, with the fake models from `tests/test_engine_lc_agent.py`.

## Hints

- Measure before changing anything. Run the three tool-calling engines on `golden-hard`,
  then list per engine the largest `peak_input_tokens`, how many cases came within 1,000
  tokens of 8192, and which kinds (`hx-`, `hm-`, `hr-`, `hn-`) they are. Compare the peak
  with `input_tokens` on the same rows: a run can cost 25K tokens and still never send more
  than 5K at once.
- Find out what the server does when a prompt is too long before you rely on it (lab 25
  covers this): the reported `input_tokens` of a call that overflowed is evidence, and so is
  whether the answer still knows the question.
- Read what `search_docs` returns on its second and third call in each engine. Repeating
  the same chunks costs tokens and adds nothing; fix the cheapest problem first and measure
  it on its own before adding a summarizer.
- `SummarizationMiddleware` makes its own model calls that the guardrail middleware does not
  see, so they are missing from `llm_calls` and the token counts unless you add them to
  `run.usage`. An uncounted summarizer makes every strategy look free. It also runs on the
  same local model, inside the same window.
- Its `trigger` and `keep` take `("tokens", n)`, `("messages", n)` or `("fraction", f)`. A
  fraction is relative to the model profile's `max_input_tokens`; check whether `ChatOllama`
  reports one before you use it. `count_tokens_approximately` is a character estimate, not the
  server's tokenizer: compare it with the rows' `peak_input_tokens` and leave a margin.
- Summaries and citations do not mix well. A summarized tool result no longer has the chunk
  ids and verbatim text the citation check needs, so watch `citations_valid` and the share of
  answers refused by the output guard, not just `coverage`. Clearing old tool results has the
  same problem in a different shape.
- On the chain side the window is not the limit; the question is whether fewer, better
  chunks beat five. A token budget on the context (fill to N tokens by rank, cut the last
  chunk or drop it) is the same experiment as `top_k`, measured in tokens.

## Eval command

```sh
./slop eval run -e lc-agent -d golden-hard -x lab35-lc-baseline
./slop eval run -e pydantic-ai -d golden-hard -x lab35-pai-baseline
./slop eval run -e adk -d golden-hard -x lab35-adk-baseline
./slop eval run -e lc-agent-trimmed -d golden-hard -x lab35-lc-trimmed --note "tool results deduped"
./slop eval run -e lc-agent-summary -d golden-hard -x lab35-lc-summary --note "SummarizationMiddleware, tokens 5000"
./slop eval diff <lab35-lc-baseline run> <lab35-lc-trimmed run>
./slop eval diff <lab35-lc-baseline run> <lab35-lc-summary run>
jq '[.cases[] | .peak_input_tokens // 0] | max' <run dir>/report.json
./slop eval history -p lab35-
```

(`lc-agent-trimmed` and `lc-agent-summary` are what you add.) Success is a table with one
row per engine and strategy: the largest and mean `peak_input_tokens`, cases within 1,000
tokens of the window, mean `input_tokens`, `mean_llm_calls` (summarizer calls included), and
`coverage`, `faithfulness`, `citations_valid` and `recall@5` with their paired differences
against the baseline, plus one sentence per strategy on when you would use it.

## Stretch goal

Do the same for history instead of retrieval. The screener keeps a session's graded turns in
its state (`history` in `src/slop_academy/screener/graph.py`) but writes and grades each
question without them (a bank session reads it only to avoid asking a question twice). Give the question writer the earlier turns, so it can avoid repeats
and probe weak answers, and keep that history inside the window as a ten-question session
grows: the last turns verbatim, older ones summarized. Then compare with ADK's own context
compaction (the `hx-13` sources) on the `adk` engine, and decide whether compaction belongs
in the framework or in the engine.

## Checkpoint questions

1. Why is `peak_input_tokens` the number that has to fit and `input_tokens` the number that
   costs, and which engine cannot report the peak from its run totals alone?
2. A summarizer's call is not in `llm_calls`. Where does it have to be counted for the diff
   to be fair, and what does summarizing do to `citations_valid` even when `coverage` holds?
3. Which of the three engines resends every chunk retrieved so far on each tool call, and
   what is the cheapest change that fixes it before any summarization?

## Part 2: cache-aware prompt design for multi-turn agents

### Goal

Part 1 asked whether each prompt fits. This part asks what each prompt costs the next time it
is sent. A model server keeps the KV cache of the prompt it just processed, and a request that
starts with the same tokens reuses it: only the tokens after the first difference are
evaluated again. A multi-turn agent resends its whole conversation every turn, so its layout
decides how much of every turn is recomputed. Part 1's trimming and summarizing rewrite the
early messages, which is exactly where the reuse comes from.

Drive the conversations of `evals/datasets/conversations.yaml` (ten conversations, 26 turns)
through Ollama's native chat API turn by turn, each turn carrying its retrieved excerpts and
the earlier turns of its conversation, and record per turn the prompt tokens, how many of them
the server reused and how many it evaluated, the prefill time and the time to the first token.
Compare five layouts:

- **stable**: the system prompt and the tool list never change, and each turn is appended;
- **timestamp**: the same, with the current time at the top of the system prompt;
- **reordered tools**: the same tools, in a different order on every turn;
- **trimmed**: part 1's trimming applied to the history, the oldest turns dropped past a
  budget;
- **summarized**: the older turns replaced by a summary past a trigger, the last turns kept
  verbatim.

Then price the same turns as a hosted provider would bill them, with lab 32's price model and a
table of your own that carries cache rates (a surcharge on cache writes, cheap reads). Report
the cost per conversation with and without caching, and the turn at which compaction pays back
the cache miss it causes.

### Background

The KV cache entry of a token depends on every token before it, so reuse is by prefix only:
one changed token at position p invalidates everything after p, even when the rest of the
prompt is identical. The chat template decides what comes first. The system prompt opens the
prompt, the tool list is rendered into the system turn, and the messages follow in order.
`ollama show --template slop-qwen3-4b-instruct` prints the template: read where the tools land
relative to the system prompt's text before you decide where a timestamp is harmless.

What Ollama reports. `OllamaClient.chat_once()` (in `src/slop_academy/ollama_api.py`) sends
one request to `/api/chat` and returns a `Generation` with `prompt_tokens` (Ollama's
`prompt_eval_count`), `output_tokens`, `tool_calls`, and the server's timings in milliseconds:
`prompt_eval_ms` (the prefill), `eval_ms` (generation), `load_ms` and `total_ms`. Its `tools`
argument sends tool definitions in the order given; `ToolSpec.openai_tool()` in
`src/slop_academy/evals/datasets.py` makes one. `prompt_tokens` counts the whole prompt even
when the server reused most of it, so reuse is not in the count. It shows in the prefill time:
a 2,087-token prompt took about 330 ms to evaluate cold and 7 ms when sent again, on a 4B model
whose prefill runs at about 6,300 tokens a second. `total_ms` minus `eval_ms` is roughly the
server's time to the first token, which also holds work `prompt_eval_ms` leaves out.

Ollama 0.32 starts a `llama-server` process per model with one slot (`-np 1` in the command
line its log prints), and that server logs each request: `cached n_tokens = N` is the reused
prefix and `prompt eval time = X ms / N tokens` the evaluated rest. That log is the ground
truth to check an estimate against (`journalctl -u ollama` on a systemd install). The same
server also keeps recent prompts' KV state in host memory (its log prints the cache state and
its limit) and restores the best match when a new prompt matches a saved one better than the
slot's current one; a restore takes time that `total_ms` shows and `prompt_eval_ms` does not.
`llama-server` run on its own, as in [lab 50](50-inference-serving.md), returns the reused and
evaluated counts in each response (`timings.cache_n` and `timings.prompt_n`).

The pieces the driver needs are here: `load_conversations()` in
`src/slop_academy/evals/conversations.py` groups the turns by conversation, with each turn's
`standalone` question; `Retriever.search()` in `src/slop_academy/store/retriever.py` and
`format_context()` in `src/slop_academy/engines/common.py` give the excerpts the engines send;
`system_prompt()` in the same module fills `SYSTEM_PROMPT`'s reference code. For the pricing,
`load_prices()` in `src/slop_academy/evals/prices.py` reads a table of your own, and an entry
there may carry `cache_read` and `cache_write` beside `input` and `output` (per million
tokens). `Price` leaves both None when the table does not give them, and the committed table
does not. Nothing in the repository drives a conversation turn by turn, estimates reuse,
prices cached tokens or finds a payback turn: those are this part.

Hosted providers bill the same mechanism. Cached input costs a fraction of the base rate, some
providers charge extra to write a prefix to the cache, a prefix shorter than a minimum length
is not cached at all, and an entry expires after a few minutes without use. The field-guide
section in "Before you start" has each provider's terms and the usage fields that report
them.

### Where to work

- A driver (a script in the scripts directory, `lab35_cache.py` in the commands below, or a
  module beside part 1's engines) that runs one layout over every conversation, one
  conversation after the other, and writes one JSON line per turn: layout, conversation, turn,
  `prompt_tokens`, `output_tokens`, the four timings, the wall-clock time of the call, the
  reuse estimate, and the summarizer's tokens when it ran.
- One function per layout that takes the conversation so far and the new turn and returns the
  messages and the tools to send. The two compaction layouts reuse part 1's budget and trigger
  settings, or your own constants named in the run record.
- A pricing function that takes a turn's uncached input, cache writes, cache reads and output,
  and a `Price`, and returns money; and your table, a copy of `evals/prices.yaml` with
  `cache_read` and `cache_write` for two or three hosted models, from the providers' pricing
  pages, with the date.
- Tests: the driver against `chat_reply()` from `tests/fake_ollama.py`, which carries the
  timings, and the pricing and the payback turn against numbers worked out by hand.

### Hints

- Calibrate first. A random line at the very top of the system prompt leaves nothing to
  reuse, so prompts sent that way give the cold prefill time. Fit `prompt_eval_ms = a + b ×
  tokens` over a few lengths; then the evaluated tokens of any turn are about
  `(prompt_eval_ms − a) / b`, and the reused ones are `prompt_tokens` minus that. Check the
  estimate against the server log's `cached n_tokens` lines for a few turns of every layout
  before you trust it. An identical prompt sent twice still evaluates one token: the server
  needs at least one to produce the reply.
- One slot means one conversation's cache at a time. Anything else sent to the chat model
  between two turns, a judge, another conversation, the summarizer's own call, takes the slot,
  and the next turn either recomputes or waits for a restore from host memory. Run the
  conversations one after another, leave the judge out of the driver, and record `total_ms`
  beside `prompt_eval_ms` so a restore is visible.
- The conversations are two or three turns long, so a compaction trigger at part 1's numbers
  may never fire. Either set the budget low or run all ten conversations back to back as one
  long session of 26 turns, where the trigger fires several times. A low budget has to sit
  between the second turn and the third: each turn adds its excerpts (about 1,300 tokens) and
  the previous reply, so with five tools in the request the second turn is already about 3,400
  tokens and a budget of 3,000 drops the whole history on every follow-up; about 4,000 lets the
  second turn through and fires on the third. Say which you did; the second is closer to a long
  agent session.
- Move the timestamp before you conclude anything about timestamps: at the top of the system
  prompt, at its end, and in the last user message. Only the last keeps the prefix, because
  the end of the system prompt is still before the tools and the whole history.
- A tool list changes order in real code without anyone reordering it on purpose: tools
  collected into a set, a registry filled in import order, an MCP server's listing, schemas
  serialized with unsorted keys. Shuffle per turn for the experiment, then fix the order once
  (sorted by name) and confirm the arm matches `stable`.
- Trimming the oldest turn changes the second message, so the turn after a trim is a miss from
  just past the system prompt. A trim that drops just enough every turn misses on every turn;
  one that drops down to half the budget when it fires misses once per firing. Measure both:
  that difference is a design decision part 1's diffs could not see.
- Summarizing misses twice: the summarizer's call reads the whole history (cold, unless it is
  laid out to share the conversation's prefix: same system prompt and tools, the request to
  summarize appended as a last message), and the next turn starts with a new summary. Count
  the summarizer's tokens in the cost and its calls in the turn count, as in part 1.
- Payback, with tokens as the unit. Compaction removes R tokens from every later prompt and
  costs a miss of M tokens once, plus the summarizer's own tokens S. Without compaction the R
  tokens would have been cache reads on every later turn, so each later turn saves about `R ×
  read price`, and the one-off cost is about `M × (write price − read price) + S`. The
  payback turn is the one-off cost divided by the saving per turn, counted from the
  compaction: the turn that pays the miss already sends the shorter prompt, so it is turn 1
  and it saves too. With reads at a tenth of the base rate it can take many turns, which is why
  compaction is usually a window decision rather than a cost one. On the local server do the
  same sum in milliseconds of prefill.
- Price a write correctly for each provider. A provider without a write surcharge bills
  uncached input at the base rate, which is also what writes it to the cache; one with a
  surcharge bills the newly cached tokens at the write rate. A prompt under the provider's
  minimum is billed in full every turn, which is what turn 1 of a short conversation often is.
- Time to first token from the client needs streaming ([lab 16](16-streaming.md)); a
  non-streamed call gives the server's share as `total_ms` minus `eval_ms`. Report which one
  your numbers are.

### Measurement

```sh
uv run python scripts/lab35_cache.py --layout stable --repeat 2 --out lab35-cache-stable.jsonl
uv run python scripts/lab35_cache.py --layout timestamp --repeat 2 --out lab35-cache-timestamp.jsonl
uv run python scripts/lab35_cache.py --layout tools-shuffled --repeat 2 --out lab35-cache-tools.jsonl
uv run python scripts/lab35_cache.py --layout trimmed --repeat 2 --out lab35-cache-trimmed.jsonl
uv run python scripts/lab35_cache.py --layout summarized --repeat 2 --out lab35-cache-summary.jsonl
uv run python scripts/lab35_cache.py --price my-prices.yaml lab35-cache-*.jsonl
```

(The driver, its options and `my-prices.yaml` are what you add.) Success is a table with one
row per layout: the mean reused share of prompt tokens on turns 2 and later, the mean
`prompt_eval_ms` and server-side time to first token, each paired by turn against `stable`
with `paired_bootstrap()` from `src/slop_academy/evals/stats.py`; how far your reuse estimate
was from the server log on the turns you checked; the projected cost per conversation for each
hosted model in your table, with caching and without; and, for the two compaction layouts,
the turn at which compaction paid back its miss, or the statement that it never did inside
the session. Add one sentence per layout on what you would change in real code.

### Stretch goal

Measure the same inside one agent run instead of across turns. Each model call of an
`lc-agent` run on `golden-hard` resends the growing conversation, and `ClearToolUsesEdit`
rewrites earlier tool results, which is a cache miss from the first edited message. Add a
middleware through `LCAgentEngine.extra_middleware()` that reads each model reply's
`response_metadata` (`ChatOllama` passes `prompt_eval_count` and `prompt_eval_duration`
through) and records the prefill per call, then compare the baseline, part 1's trimmed engine
and a context-editing engine on the evaluated tokens per run. Then repeat the stable and
summarized layouts on `llama-server` run as in lab 50, where `cache_n` gives the reused count
directly, and say how far the duration-based estimate was off.

### Checkpoint questions

1. Why does a timestamp at the end of the system prompt cost as much as one at the top, and
   where can it go without breaking the prefix?
2. Your summarized layout cut the prompt by R tokens at turn t. On a provider that bills cached
   reads at a tenth of the base rate, how many turns does it take to pay back, and what would
   make you compact anyway?
3. `prompt_eval_count` did not change between a cold turn and a cached one. Which number did,
   and what else did you check the reuse estimate against?

---

Solution notes: [solutions/35-context-engineering.md](solutions/35-context-engineering.md). Open them only after attempting the lab.
