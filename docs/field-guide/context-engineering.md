# Context engineering: fitting retrieval and history into a window

## The concept

A model call sends one prompt, and that prompt has to fit the model's context window with
room left for the answer. Context engineering is the discipline of deciding what goes into
that window on purpose: the system prompt, the tool schemas, the question, the retrieved
text, the conversation so far (every earlier tool result and model turn in an agent loop),
any retry feedback, and the answer's own budget. The naive approach, append everything and
hope, fails in two ways. Past the window the server fits the prompt by dropping part of it,
without an exception your code sees. Ollama 0.32 drops the oldest messages of the
conversation until the rest fits, keeping the system prompt and the last message, so an agent
loop silently loses its question and its first tool results; it refuses with HTTP 400 only
when the system prompt, the tools and the last message alone do not fit. Other servers and
other versions cut tokens from the start or the end instead, so test yours. Well before the
window, more text costs prefill time and money, pushes the KV cache (which grows with context
length) toward the VRAM budget, and buries the evidence that matters in the middle of text
that does not: models attend less reliably to the middle of a long context than to its ends.

Two numbers describe a run. The **sum** of input tokens over all calls is what the run cost.
The **peak**, the largest single prompt, is what had to fit. An agent loop with four model
calls can have a modest sum and a peak near the window, or the reverse, and only the peak
says whether the next harder question will overflow.

The levers, in the order to reach for them:

1. **Send less.** Fewer or smaller retrieved chunks, tool results that return only what is
   new, a shorter system prompt, tool schemas only for the tools the run can use. With more
   than a handful of tools, that last one is its own problem: every schema is prompt tokens
   on every turn, and retrieving tools, loading them on demand or switching to code mode are
   the ways out ([Many tools: schema budgets, tool search and code
   mode](tool-protocols.md#many-tools-schema-budgets-tool-search-and-code-mode)).
2. **Trim.** Drop the oldest turns, or the oldest tool results, by a token count, keeping
   the system prompt and the question.
3. **Edit.** Replace old tool results with a placeholder once the conversation passes a
   threshold, so the loop keeps its shape but not its bulk.
4. **Summarize.** Have a model compress the older part of the conversation into a summary,
   paid for with an extra call and the loss of whatever the summary dropped.
5. **Raise the window.** Only when the budget allows: the KV cache grows linearly with the
   context length, and a window the budget cannot hold spills to the CPU.

## Where this repo uses it

**The window.** The default chat model is pinned to `PARAMETER num_ctx 8192` in
`ollama/slop-qwen3-4b-instruct.Modelfile`, so its KV-cache footprint is predictable (the
[VRAM budget page](vram-budget.md) has the formula and the numbers; `./slop vram` shows the
estimate against `SLOP_VRAM_BUDGET_MB`). The embedding and guard models run at 2048.
`SLOP_NUM_CTX` can override the window per request on the LangChain and ADK paths
(`src/slop_academy/llm.py:langchain_chat_model`, `src/slop_academy/llm.py:adk_model`), which is
useful for shrinking it and dangerous for growing it: a value above the Modelfile's grows the
KV cache past what was budgeted. The PydanticAI path cannot send it at all: the
OpenAI-compatible `/v1` endpoint has no `num_ctx` field, so the `pydantic-ai` engine and the
eval judge always run at the Modelfile's window, and `src/slop_academy/llm.py:pydantic_ai_model`
logs an `llm.settings_ignored` warning rather than dropping the setting silently. The answer's
own budget is `num_predict=2048` on the LangChain path.

**What goes in.** `src/slop_academy/engines/common.py:SYSTEM_PROMPT` and
`src/slop_academy/engines/common.py:ANSWER_FORMAT_HINT` are the fixed part, assembled by
`src/slop_academy/engines/common.py:system_prompt`. The question is capped at
`SLOP_MAX_QUESTION_CHARS` (2000) by `src/slop_academy/guardrails/checks.py:check_length`
before anything else happens. Retrieved chunks are rendered by
`src/slop_academy/engines/common.py:format_context` in fused-rank order, best first, and
`src/slop_academy/engines/common.py:user_prompt` puts them under the question. A validation
retry appends `src/slop_academy/engines/common.py:retry_feedback` and sends the whole thing
again. Chunks are cut by `src/slop_academy/corpus/chunk.py` at `chunk_size` 1200 characters
with `chunk_overlap` 150 (heading-aware for Markdown, per function for code), and retrieval
returns `top_k` 5 of `fetch_k` 20 candidates, so a `chain` prompt carries about 6,000
characters of evidence and stays far below the window. Adjacent chunks share their overlap,
so two neighbours in one context repeat 150 characters.

**Where it fills up.** The agent loops are the problem, and they do not build context the
same way:

- `lc-agent`: the search tool
  (`src/slop_academy/engines/lc_agent.py:LCAgentEngine._search_docs_tool`) returns every chunk
  retrieved so far on each call, merged by `src/slop_academy/engines/lc_agent.py:_merge_retrieved`,
  so the second search's result contains the first's, and the conversation holds both. A
  citation retry re-invokes the agent with the whole message list plus the feedback, and
  `src/slop_academy/engines/lc_agent.py:LCAgentEngine._structure_prose` sends the context again
  to turn the draft into an `Answer`. The loop is bounded by
  `src/slop_academy/engines/lc_agent.py:_REQUEST_LIMIT` (12 model calls) and
  `src/slop_academy/engines/lc_agent.py:_TOOL_CALLS_LIMIT` (6), which bound the context too,
  loosely.
- `pydantic-ai`: the tool returns only the new hits of each call
  (`src/slop_academy/engines/pydantic_ai.py:_build_agent`), under the same limits
  (`src/slop_academy/engines/pydantic_ai.py:_REQUEST_LIMIT`,
  `src/slop_academy/engines/pydantic_ai.py:_TOOL_CALLS_LIMIT`, enforced by PydanticAI's
  `UsageLimits`), and `src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine._structure`
  is the second pass.
- `adk`: the Workflow runs a retrieval node with the question before the model's first turn
  (`src/slop_academy/engines/adk/agent.py:build_workflow`), and the tool returns only its own
  hits.
- `langgraph`: no tool calls, but up to `src/slop_academy/engines/langgraph_rag.py:MAX_REWRITES`
  (2) rewrite rounds, each adding a retrieval whose hits
  `src/slop_academy/engines/langgraph_rag.py:_merge_chunks` folds into the state, so the
  generate step after two rewrites sees up to three retrievals' worth of chunks.
- `chain`: one call per attempt over the `prepare` runnable built in
  `src/slop_academy/engines/chain.py:ChainEngine.__init__`; the smallest prompt of the five.

The screener has the same shape on a smaller scale: question generation and grading each
format the retrieved documents into one call
(`src/slop_academy/screener/graph.py:_format_context`).

**What gets measured.** `src/slop_academy/schemas.py:Usage` keeps `input_tokens` (the sum)
and `peak_input_tokens` (the largest single call). `Usage.add_tokens` updates the peak only
when it is given one call's count; `Usage.note_prompt` records a prompt size without touching
the totals, for a framework that reports per-call counts apart from the run total. The
engines feed it differently: the LangChain-based engines count per call
(`src/slop_academy/engines/lc_agent.py:GuardrailMiddleware.wrap_model_call`, the `chain` and
`langgraph` nodes through `src/slop_academy/llm.py:usage_from_langchain`); the PydanticAI
engine's run usage only has totals, so `src/slop_academy/engines/pydantic_ai.py:_note_prompts`
reads each `ModelResponse` in the message list `capture_run_messages()` filled, which also
holds a run that ended in an exception; the ADK engine reads
`usage_metadata.prompt_token_count` in its after-model callback. The counts are the server's
own (`prompt_eval_count` on the Ollama path), not an estimate. Eval rows carry both numbers
(`src/slop_academy/evals/runner.py:_summary_row`), and
`tests/test_lab_hooks_35_38.py:test_peak_tracks_the_largest_single_call_and_ignores_run_totals`,
`tests/test_lab_hooks_35_38.py:test_lc_agent_peak_is_one_call_not_the_sum` and
`tests/test_lab_hooks_35_38.py:test_pydantic_ai_peak_comes_from_each_response` pin the
semantics.

**The hook.** `src/slop_academy/engines/lc_agent.py:LCAgentEngine.extra_middleware` returns
middleware a subclass adds to the agent, after the guardrail middleware and before the call
limits; `tests/test_lab_hooks_35_38.py:test_extra_middleware_runs_before_every_model_call`
shows it running before every model call. LangChain ships the pieces: `SummarizationMiddleware`
(a model summarizes older messages once a trigger is reached, keeping what `keep` says),
`ContextEditingMiddleware` with `ClearToolUsesEdit` (older tool results replaced by a
placeholder past a token count), and `count_tokens_approximately` and `trim_messages` in
`langchain_core.messages.utils`;
`tests/test_lab_hooks_35_38.py:test_the_framework_pieces_the_labs_cite_exist` pins their
import paths against the installed version, and the [LangChain source
guide](reading-the-source/langchain.md) shows where middleware hooks run in the loop.

### What labs 25 and 35 add

[Lab 35](../labs/35-context-engineering.md) measures how close each engine's largest prompt
gets to the window on `golden-hard` (its `hx-` comparisons and `hm-` multi-hop cases make
the agents search more than once), then tries three ways of staying inside, trimming what
goes in, editing old tool results out, and summarizing with `SummarizationMiddleware`, and
shows with paired diffs what each does to `coverage`, `faithfulness` and `recall@5` and what
it costs in calls and tokens. [Lab 25](../labs/25-long-context-versus-rag.md) goes the other
way: `src/slop_academy/corpus/load.py:load_document` stuffs whole documents into the prompt
instead of retrieved chunks, within the same 8K window, to find out when retrieval is worth
its machinery. Labs [23](../labs/23-query-rewriting-hyde-multi-query.md) and
[28](../labs/28-graphrag-lite.md) push from the retrieval side: multi-query fusion and graph
expansion raise the candidate count, which is context pressure by another name. Lab 35's
second part turns from fitting to reuse: it drives the conversation set turn by turn and
measures what a timestamp, a reordered tool list, trimming and summarizing do to the prompt
cache, then prices the same turns with cache rates ([below](#prompt-caching-across-turns)).

## Prompt caching across turns

**The mechanism.** A transformer's KV cache entry for a token depends on every token before
it, so a server can reuse the cache of an earlier prompt only up to the first token where the
new prompt differs. Everything after that point is evaluated again, even when it is identical
to what was there before. Reuse is by prefix, never by content: moving a paragraph, editing a
message in the middle, or changing one character near the top costs the whole rest of the
prompt. Appending costs only what was appended. A multi-turn agent resends its whole
conversation on every call, so the layout of that conversation decides how much of each call
is recomputed, and it matters more as the conversation grows.

**What one prompt is made of, in order.** The chat template sets the order, and the order is
the cache's. In Qwen3's template (`ollama show --template` prints it) the system prompt's text
comes first, then the tool list inside the same system turn, then the messages. Anthropic's
API builds its cache prefix as tools, then system, then messages. The rule is the same either
way: stable first, volatile last. Instructions and tool definitions, then long-lived reference
material, then the conversation history, then the new turn. Anything that changes per request
(the time, a request id, the user's name, today's retrieved excerpts) belongs in the newest
message, not near the top. A turn's excerpts are fine once they sit in the history, because
from then on they are part of the prefix.

**What it is worth, measured.** A 2,087-token prompt to a 4B model (Q4_K_M) on Ollama 0.32,
one request at a time, no tools in the request:

| what changed since the previous request | prefill (`prompt_eval_ms`) | server time (`total_ms`) |
|---|---|---|
| nothing cached (cold) | 330 ms | 612 ms |
| nothing: the same prompt again | 7 ms (1 token evaluated) | 138 ms |
| a 22-token turn appended | 11 ms | 127 ms |
| a timestamp at the top of the system prompt, changed | 321 ms | 593 ms |
| a timestamp at the end of the system prompt, changed | 13 ms | 122 ms |
| the slot held another prompt; this one restored from host memory | 15 ms | 306 ms |

`prompt_eval_count` was the whole prompt in every row: Ollama counts the prompt it was sent,
not what it evaluated, so reuse shows in the time and never in the count. The timestamp at the
end of the system prompt was cheap only because nothing followed it but one user message; with
tools in the request, the tool list comes after it and is recomputed too. The last row is the
`llama-server` that Ollama 0.32 starts per model: it has one slot (`-np 1`) whose cache holds
one prompt, keeps recent prompts' KV state in host memory (about 0.14 MiB per token for this
model), and restored 296 MiB for this prompt in 191 ms, time that shows in `total_ms` and not
in `prompt_eval_ms`. Its log is the ground truth: `cached n_tokens = N` per request is the
reused prefix, and `prompt eval time = X ms / N tokens` the evaluated rest.

**Where this repository stands.** `src/slop_academy/ollama_api.py:Generation` carries the
server's timings (`prompt_eval_ms`, `eval_ms`, `load_ms`, `total_ms`) beside the counts, and
`src/slop_academy/ollama_api.py:OllamaClient.chat_once` sends `tools` in the order given, so a
reordered list is a different prompt
(`tests/test_lab_hooks_35_cache.py:test_chat_once_sends_the_tools_in_the_order_given`).
`ChatOllama` passes the same durations through in each reply's `response_metadata`; the `/v1`
endpoint's `usage` has the token counts only. The answer prompt
(`src/slop_academy/engines/common.py:system_prompt`) ends with a reference code that
`src/slop_academy/guardrails/policy.py:Guardrails` draws once per process: stable for every
call of a run, so the cache works inside it, and different in the next process, whose first
call is cold. A price table entry (`src/slop_academy/evals/prices.py:Price`) may carry
`cache_read` and `cache_write` rates; the committed table lists base rates only.

**What breaks the prefix without anyone deciding to.**

- A timestamp, date, request id or user name in the system prompt. Put it in the last
  message, or leave it out.
- Tool order. A set, a dict built from one, a registry filled in import order, an MCP
  server's listing, tools loaded on demand by rewriting the list: each can change the order
  between calls. Sort once and keep it. JSON key order inside a schema counts the same way.
- Adding or removing a tool mid-session. Anthropic's write-up on Claude Code keeps every tool
  in every request and signals modes (its plan mode) with a message instead, and defers rarely
  used tools as stubs that load on demand without changing the cached list.
- Editing the system prompt to deliver news (the time, changed files). Send it as a note in
  the next user message or tool result.
- Switching models mid-session. Caches are per model; a cheaper model on a long conversation
  starts cold. Hand off a summary to a subagent instead.
- A template that renders earlier turns differently once a new one arrives. Thinking models
  whose template drops the reasoning of earlier assistant turns change those turns' text, and
  the prefix ends there every time. Compare `prompt_eval_ms` with the tokens you appended to
  find it.
- Trimming the oldest turn. The message right after the system prompt changes, so every turn
  after a trim is a miss over the whole history. Trimming a little every turn misses every
  turn; trimming down to half the budget when a threshold is passed misses once per firing.
- Summarizing. The summarizer's own call misses if it uses a different system prompt or no
  tools, and the first turn after the summary misses from the summary on. Running the
  summarize request with the conversation's exact system prompt, tools and history, the
  instruction appended as the last message, makes the summarizer's input a cache read (the
  Claude Code write-up calls this cache-safe forking).

**How hosted providers bill it.** The rates change; copy them with a date, as the committed
table does (`evals/prices.yaml`). The shape, as of late 2026:

- Anthropic caches at explicit breakpoints (`cache_control`, at most four, or one top-level
  `cache_control` that places a breakpoint on the last cacheable block). A cache write costs
  1.25 times the base input rate for the default five-minute lifetime and twice the base rate
  for one hour; a read costs a tenth of it on most models. A read refreshes the lifetime. A
  prefix under the model's minimum (512 to 4,096 tokens depending on the model) is not cached
  and no error says so. The usage reports `cache_creation_input_tokens`,
  `cache_read_input_tokens` and `input_tokens` (the uncached rest), which add up to the prompt.
- OpenAI caches automatically from 1,024 tokens. On the models in the committed table writes
  cost nothing extra, cached input has its own lower rate, and an entry lasts minutes of
  inactivity (up to an hour) or, with `prompt_cache_retention` set to `24h`, a day; newer
  models charge for writes as Anthropic does. `prompt_cache_key` routes related requests to the
  same cache. The usage reports `cached_tokens` under `input_tokens_details` (Responses) or
  `prompt_tokens_details` (Chat Completions).
- Gemini caches implicitly on recent models and offers explicit caches with a lifetime and an
  hourly storage charge; the usage reports `cached_content_token_count`.

Two consequences for a design. A prompt below the minimum is billed in full every time, which
is what the first turns of a short conversation are. And a request that waits longer than the
lifetime between turns, a user who reads the answer for ten minutes, pays the write again.

**When compaction pays.** Take a conversation of K + R tokens compacted to K, at base input
rate u per token, write rate w and read rate r. Without compaction the R tokens would have been
cache reads on every later turn, so each later turn saves about `R × r`, starting with the
first one. The compaction costs, once, the summarizer's tokens S plus a miss: that first turn
writes the K tokens of the new prompt instead of reading them, about `K × (w − r)`. The
payback turn, counted from the compaction, is the one-off cost `K × (w − r) + S` divided by
the saving per turn. With K = 1,500, R = 4,500, a summarizer that reads 6,000 tokens from the
cache and writes 300, output at five times the input rate, writes at 1.25u and reads at 0.1u:
S is 2,100u, the one-off cost is 1,725u + 2,100u, about 3,800u, the saving is 450u a turn,
and compaction pays back on the ninth turn after it (3,825u over 450u is 8.5). With no cache
at all writes and reads both cost u, so the one-off cost is the summarizer alone (7,500u, its
6,000 tokens read uncached), the saving is 4,500u a turn and it pays back in under two.
Cheap reads make a long prefix cheap to keep, so compaction is mostly a decision about the
window and about the model's attention, and its cost case is weaker than the token count
suggests. On a local server the same sum runs in milliseconds of prefill.

**Measuring it.** Per call, record the prompt tokens, the reused tokens (from the provider's
usage, `timings.cache_n` on `llama-server`, or an estimate from the prefill time on Ollama),
the prefill time and the time to first token. The hit rate that matters is the reused share of
prompt tokens on calls after the first, per conversation; a few points of extra misses on a
long-running agent are a visible cost and latency change, which is why the Claude Code team
alerts on it. [Lab 35](../labs/35-context-engineering.md)'s second part measures five layouts
on the conversation set this way, and [lab 50](../labs/50-inference-serving.md) measured one
shared prefix under concurrent load.

## Trade-offs and alternatives

- **Trim, edit or summarize.** Trimming is free and lossy at the boundary: the dropped turn
  might have held the fact. Editing keeps the conversation's shape (the model still sees that
  a search happened) at the cost of the result text, which for this repository's engines is
  the evidence. Summarizing keeps the gist of everything at the cost of a model call per
  trigger and of fidelity: a summary is prose, and the citation check
  (`src/slop_academy/guardrails/checks.py:check_citations`) needs verbatim quotes from the
  retrieved chunks. Any compaction that removes the chunk text before the structuring step
  turns a correct answer into one with no valid citations, which the guard refuses. Keep the
  chunks the answer will cite reachable (the engine's `run.retrieved` list survives whatever
  the message list loses).
- **Tool results that accumulate or replace.** `lc-agent` returns everything so far, which
  lets the model see the merged picture in one place and makes each call larger;
  `pydantic-ai` returns only what is new, which keeps calls small and relies on the
  conversation to hold the earlier results. Both reach the same evidence; they put the
  growth in different places.
- **Smaller `top_k` or smaller chunks.** Five chunks of 1200 characters and ten of 600 cost
  the same tokens; the first keeps more of a section together, the second covers more
  sections. [Lab 01](../labs/01-tune-chunking-and-recall.md) measures the retrieval side of
  that trade; the context side is that smaller chunks dilute the window with more headers and
  boundaries.
- **Retrieval or long context.** With a model whose window holds the whole document set,
  stuffing beats retrieval on recall and loses on cost, latency and attention. At 8K the
  question is which documents, and lab 25 measures where the line sits. With a cloud model
  and a 200K window the line moves, and prompt caching (below) changes the cost side.
- **A bigger window.** The KV cache is `2 x layers x KV heads x head dim x bytes x context
  length`; doubling `num_ctx` doubles that term, and on a fixed budget the extra goes to the
  CPU, where generation slows by an order of magnitude. The [VRAM budget page](vram-budget.md)
  has the knobs (KV-cache quantization, fewer parallel slots) that buy some room back.
- **Where to count.** The server's count is exact and arrives after the call; a client-side
  estimate (`count_tokens_approximately`) is available before the call, which is when a
  trigger has to fire, and is wrong by some percent. Use the estimate to decide and the
  server's number to measure.

## Common mistakes

The first four are in this repository's code or history; the rest are what the lab was written
to expose.

- **Reading the sum as the window.** `input_tokens` over a run said nothing about whether any
  one call fit; `peak_input_tokens` was added because an `lc-agent` run with a comfortable
  total could still have one call near the limit.
- **Setting `num_ctx` where it cannot reach.** `SLOP_NUM_CTX` is honoured on the LangChain and
  ADK paths and ignored on the PydanticAI `/v1` path; before the warning existed, the setting
  looked applied everywhere. An eval that "raised the window" for the `pydantic-ai` engine
  changed nothing.
- **A search tool that returns everything so far.** `lc-agent`'s tool makes the conversation
  grow with the square of the search count: the third call's result repeats the first two.
  It is the engine most likely to hit the window on `golden-hard`.
- **Retrying with the whole conversation.** The citation retry resends every message plus the
  feedback; the retry is the largest prompt of the run, and the one that overflows first.
- **Summarizing the evidence away.** A summary of the tool results reads well and cites
  nothing: the quotes the model writes afterwards no longer match a chunk, `citations_valid`
  drops them, and the support check refuses. Compaction has to keep the cited chunks verbatim
  somewhere the structuring step can reach.
- **Raising `num_ctx` to make the overflow go away.** It moves the KV cache past the budget;
  `./slop vram` shows the estimate turning red, and the model spills to the CPU, where every
  call is slower than the overflow was.
- **Trusting a summary as if it were retrieved text.** The context guard
  (`src/slop_academy/guardrails/checks.py:check_context_injection`) runs on the chunks, not
  on what a model later made of them; an instruction smuggled in a document can survive a
  summarization step in paraphrase. Treat summaries as untrusted input too.
- **Counting the schema as free.** Tool schemas and the `Answer` format hint are sent on every
  call; a verbose docstring on a tool costs its tokens times the number of calls.
- **Measuring on `golden`.** Its single-source questions rarely need a second search, so the
  peak stays low and a strategy looks harmless. `golden-hard` is where the loops run long.
- **Reading `prompt_eval_count` as the tokens evaluated.** Ollama reports the whole prompt
  whether it reused a cached prefix or not, so a layout that destroys the cache and one that
  keeps it show the same count. The prefill time (`prompt_eval_ms`) and the server log's
  `cached n_tokens` lines are where the difference is.
- **Compacting for cost on a cached provider.** Trimming or summarizing rewrites the prefix,
  and the turn after it pays full price or a write surcharge for everything it kept; with
  reads at a tenth of the base rate, the saving takes several turns to arrive. Compact for the
  window, and do the payback sum before claiming a saving.
- **Overlap counted twice.** Two adjacent chunks in one context repeat their 150-character
  overlap; a context budget that counts chunks, not tokens, undercounts by that much per
  neighbour.

## How to debug it

- **The peak per case.** From a run's `report.json`:
  `jq '.cases[] | {id, peak: .peak_input_tokens, sum: .input_tokens, calls: .llm_calls}'`
  shows which cases came close; `jq '[.cases[].peak_input_tokens] | max'` is the number to
  compare with 8192 minus the answer budget. A `null` peak means no call reported its own
  count.
- **What was sent.** `./slop ask -e lc-agent --context "the question"` lists the retrieved
  chunks; `./slop search -k 10 --full "the question"` prints whole chunks with their sizes, so
  the characters per chunk and the overlap are visible. With `SLOP_TRACING` on, each model
  call is a span with its prompt token count, and the [tracing page](tracing.md) shows how to
  read the sequence of calls growing; `scripts/capture_trace.py` prints the span tree for one
  question.
- **Whether the setting reached the model.** `llm.settings_ignored` in `<data dir>/logs/slop.log`
  names the path that dropped `num_ctx`; its absence on the LangChain and ADK paths means the
  value was sent.
- **Whether the prompt overflowed.** Usually there is no error. Ollama 0.32 answers a
  conversation that does not fit with a 200 after dropping its oldest messages, and the sign
  is a `peak_input_tokens` that stays just under the window while the conversation grows,
  beside an answer that ignores the question or the format hint, a `schema` block on the
  output guard after retries, or a refusal on a question whose chunks were right. Only a last message that cannot fit even alone fails, with a 400
  `exceed_context_size_error` that names both sizes. The server's log says more than the
  client sees.
- **What a strategy did.** Name the runs and read the paired diff:
  `./slop eval run -e lc-agent -d golden-hard -x lab35-trim --note "trim at 6000"` and then
  `./slop eval diff RUN_A RUN_B` on `coverage`, `faithfulness`, `recall@5`, `mean_llm_calls`
  and the "Path changes" table, which lists the cases whose steps changed (a summarization
  call shows up there).
- **Tests.** `tests/test_lab_hooks_35_38.py` covers the peak semantics per engine and the
  extra middleware running before every call with the fake models from
  `tests/test_engine_lc_agent.py`; a new strategy belongs next to them with a fake that
  returns a conversation of known size.

## In production

- **Prompt caching changes the arithmetic.** Hosted providers charge cached input tokens at a
  fraction of the base rate when a prompt repeats a prefix (the committed price table in
  `evals/prices.yaml` lists base rates only). That rewards a stable prefix: system prompt and
  tool schemas first, variable text last, and no timestamp or request id near the top. Local
  servers reuse the KV cache for a repeated prefix too, which cuts prefill time rather than
  money. [Prompt caching across turns](#prompt-caching-across-turns) has the rules, the
  measured costs and the payback arithmetic for compaction; alert on the cache hit rate the
  way you alert on latency.
- **Windows of 128K and more** make "does it fit" a cost and latency question instead of a
  correctness one, and the middle-of-context effect gets worse, not better. Retrieval stays
  worth it for the same reasons it is at 8K; what changes is that `top_k` becomes a cost knob.
- **Compaction is a policy, not a middleware.** A long-running agent needs a rule for what
  persists across compactions (the task, decisions taken, open questions, the identifiers it
  found) and what is summarized, plus a record of what was dropped. ADK's context compaction
  and LangChain's summarization middleware are the two shapes in the corpus (`golden-hard`
  case `hx-13` asks how they differ); [lab 14](../labs/14-agent-memory.md) covers what should
  leave the window for a store instead.
- **Per-tenant and per-request budgets.** A token budget on the prompt per call, enforced
  before the call with an estimate and reconciled after it with the server's count, is what
  stops one conversation from paying for the whole window every turn; the [cost
  page](cost-and-routing.md) covers the accounting.
- **Observability.** Record prompt tokens per call, not per run, and alert on the p95 of the
  peak against the window; a slowly growing system prompt is the regression that no test
  catches and this chart does.
- **Multimodal and tool-heavy prompts.** Images and long tool outputs (a file, a query
  result) dominate the window; truncate at the tool boundary with a note that says so, and
  let the model ask for more.

## Questions you should be able to answer

- **What is the difference between `input_tokens` and `peak_input_tokens`, and which one has
  to fit?** The sum over all calls is the run's cost; the peak is the largest single prompt and
  the one that has to fit the window. A loop can have a small sum and a peak near the limit.
- **What happens when a prompt exceeds `num_ctx` on a local server?** Usually nothing your
  code sees. Ollama 0.32 drops the oldest messages until the rest fits, keeping the system
  prompt and the last message, and answers with a 200: an agent loop loses its question
  first. It refuses with HTTP 400 (`exceed_context_size_error`, naming the prompt's size and
  the window) only when the system prompt, the tools and the last message alone are too
  long. Other servers cut tokens instead. The symptoms are ignored instructions and a peak
  just under the limit.
- **Why can `SLOP_NUM_CTX` not raise the window for the `pydantic-ai` engine?** It talks to
  the OpenAI-compatible `/v1` endpoint, which has no `num_ctx` field; the Modelfile's value
  applies and the factory logs `llm.settings_ignored` instead of dropping the setting silently.
- **Why does raising `num_ctx` cost VRAM?** The KV cache is proportional to the context
  length; doubling the window doubles it, and on a fixed budget the overflow goes to the CPU.
- **How do the `lc-agent` and `pydantic-ai` tools differ in what they return, and why does it
  matter?** One returns every chunk retrieved so far, the other only the new hits. The first
  makes each call larger and the conversation grow quadratically with searches; the second
  keeps calls small and relies on the history.
- **Which call in an `lc-agent` run is usually the largest?** The citation retry, which
  resends the whole message list plus the feedback, or the structuring call that sends the
  context again; both come after every search result is already in the conversation.
- **What does summarization do to citations in this design?** A summary is prose, and
  citations must quote retrieved chunks verbatim; if the chunks leave the context before the
  structuring step, the quotes fail `check_citations` and the guard refuses the answer.
- **When should a token estimate be used and when the server's count?** The estimate before
  the call, to decide whether to trim or summarize; the server's count after it, to measure.
  The estimate is wrong by a few percent and the count arrives too late to act on.
- **Why measure on `golden-hard` rather than `golden`?** Its comparisons and multi-hop cases
  make the agents search more than once, which is when the context grows; single-source
  questions rarely get near the window.
- **What stays in the window and what goes to a store?** The task, the question, the evidence
  to be cited and the recent turns stay; facts learned earlier that a later turn might need
  go to a store and are retrieved back, which is what separates memory from context.
- **How does prompt caching change what a good prompt layout is?** A stable prefix (system
  prompt, tool schemas) followed by the variable part is billed at the cached rate on hosted
  providers and reuses the KV cache locally; anything unique near the top defeats both.
- **Why is a timestamp at the end of the system prompt still a cache miss?** In Qwen3's
  template, as in most, the tool list follows the system prompt's text, and the history follows
  both; a changed token there invalidates the tools and every turn after them. The time belongs
  in the newest message.
- **How can you tell, on Ollama, how much of a prompt was reused?** Not from
  `prompt_eval_count`, which counts the whole prompt. The prefill time drops to a few
  milliseconds for a reused prefix, and the `llama-server` log Ollama 0.32 writes has
  `cached n_tokens` per request. Fit the cold prefill time against tokens to estimate the
  evaluated part, and check it against the log.
- **What do trimming and summarizing do to a prompt cache, and how do you limit the damage?**
  Both rewrite early messages, so the next turn misses from the first change. Trim in steps
  (down to half the budget when a threshold is passed) so the miss comes once per firing, and
  run the summarizer with the conversation's own system prompt, tools and history plus the
  instruction as the last message, so its input is a cache read.
- **When does compaction pay for itself on a provider with cache pricing?** When the reads it
  saves on later turns (the removed tokens times the read rate, per turn) add up to its one-off
  cost: the summarizer's tokens plus rewriting the kept prefix at the write rate. With reads at
  a tenth of the base rate that takes several turns; without caching it takes one or two.
- **Is a summary trusted input?** No. The context guard scanned the chunks, not the summary a
  model wrote from them; an injected instruction can survive in paraphrase, so a summary is
  model output and gets the same suspicion as a tool result.
