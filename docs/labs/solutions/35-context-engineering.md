# Lab 35 solution notes: context engineering inside an 8K window

Open this only after attempting [the lab](../35-context-engineering.md).

## Approach

The cheapest problem first. The stock `lc-agent` tool, `search_docs`, merges each call's hits
into everything retrieved so far and returns the whole merged set, so a run that searches
three times sends the first five chunks three times, and a citation retry resends all of it
again. That is pure waste: the model has already seen those chunks in an earlier tool
message. Fixing it needs no model and no summary, so it gets its own engine and its own
measurement before anything heavier.

Then two LangChain middlewares, each in its own engine so every paired diff measures one
change:

- `lc-agent-trimmed`: `search_docs` returns only the chunks this call adds (or a one-line
  "no new documents" note). The engine still records every chunk in `run.retrieved`, so a
  citation into the first search result stays valid.
- `lc-agent-cleared`: the stock tool plus `ContextEditingMiddleware` with
  `ClearToolUsesEdit(keep=1)`. With the stock tool the latest result is a superset of every
  earlier one, so clearing all but the latest loses nothing; this is the one combination
  where clearing is free.
- `lc-agent-summary`: the trimmed tool plus `SummarizationMiddleware`, keeping the last two
  messages (the latest search call and its result) verbatim. Its own model calls are counted.

One setting, `context_trigger` (default 5000), is the trigger for both middlewares and
is listed in `SETTING_KEYS` so experiment records show it. 5000 leaves room under 8192 for
the system prompt and tool schemas, which LangChain's character estimate of the messages does
not include, plus the answer.

## The code

`src/slop_academy/engines/lc_context.py`, the trimmed tool (override of
`LCAgentEngine._search_docs_tool`):

```python
def _search_docs_tool(self, run, by="model"):
    def search_docs(query: str) -> str:
        """Search the Slop Academy documentation corpus for chunks relevant to query."""
        run.usage.tool_calls += 1
        hits = self.rt.retriever.search(query)
        seen = {r.chunk.id for r in run.retrieved}
        kept = run.set_retrieved(_merge_retrieved(run.retrieved, hits))
        run.record_tool_call("search_docs", {"query": query}, hits=len(kept), by=by)
        new = [r for r in kept if r.chunk.id not in seen]
        return format_context(new) if new else NO_NEW_DOCUMENTS
    return search_docs
```

Clearing:

```python
def extra_middleware(self, run):
    edit = ClearToolUsesEdit(trigger=self.settings.context_trigger, keep=1,
                             placeholder=CLEARED)
    return [ContextEditingMiddleware(edits=[edit])]
```

Summarizing, with the summarizer's calls counted. `SummarizationMiddleware` generates the
summary in `before_model`, outside the model call the guardrail middleware wraps, so its
calls never reach `llm_calls` or the token counts. Wrapping the summary model fixes that:

```python
class CountedSummarization(SummarizationMiddleware):
    def __init__(self, run, model, **kwargs):
        super().__init__(model, **kwargs)
        self._summary_model = _CountedModel(self._summary_model, run)

class _CountedModel:
    def __init__(self, model, run):
        self._model, self._run = model, run
    def invoke(self, *args, **kwargs):
        self._run.step("summarize")
        out = self._model.invoke(*args, **kwargs)
        self._run.usage.llm_calls += 1
        self._run.usage.add_tokens(*usage_from_langchain(out))
        return out

def extra_middleware(self, run):
    return [CountedSummarization(run, self.model,
                                 trigger=("tokens", self.settings.context_trigger),
                                 keep=("messages", 2))]
```

`add_tokens` also updates `peak_input_tokens`, so a summary prompt that is itself large shows
up in the peak. Register the three engines in `REGISTRY` (`src/slop_academy/engines/base.py`)
and add `context_trigger: int = Field(5000, ge=1)` to `Settings`. New engine names also
mean regenerating `docs/cli.md` (`uv run python scripts/cli_reference.py`), updating the
tests that pin the engine list (`tests/test_cli_reference.py`,
`tests/test_mutation_engines.py`) and dropping the lab's entry from `ADDS` in
`tests/test_docs_commands.py`.

Tests (`tests/test_lc_context.py`, with `FakeToolCallingChat` from the lc-agent tests): the
stock tool's second result contains the first one's ids; the trimmed tool's results are
disjoint and the third identical search gets the "no new documents" note while
`result.retrieved` still holds every chunk; clearing replaces the older result only past the
trigger; the summary replaces the question with a summary message, keeps the latest tool
result, adds a `summarize` trace step, and counts the summary call's 400 input tokens in
`input_tokens` and in `peak_input_tokens`.

## Measurement

All runs are on the full `golden-hard` set (63 cases, 51 with expected sources). The `lc-agent`
runs were recorded on the same index and model: `lab35-lc-baseline` (stock engine),
`lab35-lc-trimmed`, `lab35-lc-cleared` and `lab35-lc-summary` at the default trigger of 5000,
then `lab35-lc-cleared-2500` and `lab35-lc-summary-2500` with
`SLOP_CONTEXT_TRIGGER=2500`, because at 5000 the summarizer almost never fired. The
`pydantic-ai` and `adk` rows come from the recorded `hard-baselines` runs on the same code
(neither engine changes here).

### What the server does past the window

Before relying on any of this: a direct `/api/chat` call with a fact at the start, filler in
the middle and the question at the end, against the 8192 window.

| filler | prompt tokens | result |
|---|---|---|
| 100 blocks | 3,468 | both facts answered |
| 200 blocks | 6,868 | both facts answered |
| 230 blocks | 7,888 | both facts answered |
| 260 blocks | (8,908 requested) | HTTP 400 `exceed_context_size_error` |
| 350 blocks | (11,968 requested) | HTTP 400 `exceed_context_size_error` |

The runtime refuses an oversized prompt instead of truncating it, so an overflowing agent turn
is an errored case, not a quietly wrong answer. The peak is a hard limit: the margin under 8192
decides whether a long case finishes at all.

### Where it fills up

| engine / strategy | peak max | peak mean | within 1,000 of 8192 | input_tokens mean (max) | mean_llm_calls |
|---|---|---|---|---|---|
| adk | 2,373 | 1,870 | 0 | 3,020 (6,634) | 1.59 |
| pydantic-ai | 4,129 | 2,171 | 0 | 6,453 (13,576) | 4.10 |
| lc-agent | 7,910 | 2,881 | 6 (3 hx, 2 hm, 1 hr) | 8,710 (44,499) | 3.87 |
| lc-agent-trimmed | 4,981 | 2,220 | 0 | 6,929 (34,911) | 3.75 |
| lc-agent-cleared, 5000 | 7,791 | 2,680 | 1 (hr) | 8,730 (40,460) | 4.02 |
| lc-agent-cleared, 2500 | 4,976 | 2,077 | 0 | 5,590 (26,174) | 3.41 |
| lc-agent-summary, 5000 | 4,593 | 2,184 | 0 | 6,541 (29,684) | 3.60 |
| lc-agent-summary, 2500 | 4,406 | 2,157 | 0 | 7,442 (40,071) | 4.30 |

(`mean_llm_calls` of the summary engines includes the summarizer: 1 call in the whole 5000
run, 26 calls over 12 cases in the 2500 run.)

Only `lc-agent` gets near the window, and only because its tool resends every chunk: its six
near cases all searched three or four times. The recorded `hard-baselines` run of the same
engine shows the same picture (peak 7,983, five cases within 1,000). `hm-03` is the case to
remember: 44,499 tokens over the run, never more than 7,882 at once. The sum is what the run
costs; only the peak has to fit.

### Paired differences against `lab35-lc-baseline`

Quality and calls from `./slop eval diff` (B minus A, paired over the shared cases, 95%
bootstrap intervals). `./slop eval diff` has no token rows, so those are the same kind of
paired bootstrap (2,000 resamples, seed 0) over the per-case `peak_input_tokens` and
`input_tokens` of the two `report.json` files.

| metric | trimmed | cleared 5000 | cleared 2500 | summary 5000 | summary 2500 |
|---|---|---|---|---|---|
| peak_input_tokens | **-661** [-1,176, -173] | -202 [-655, +208] | **-805** [-1,265, -356] | **-698** [-1,165, -260] | **-724** [-1,165, -295] |
| input_tokens | -1,781 [-4,677, +1,156] | +21 [-2,587, +2,733] | **-3,120** [-5,701, -614] | -2,169 [-4,830, +352] | -1,268 [-4,092, +1,540] |
| mean_llm_calls | -0.13 [-0.87, +0.60] | +0.14 [-0.51, +0.79] | -0.46 [-1.08, +0.11] | -0.27 [-0.90, +0.40] | +0.43 [-0.40, +1.30] |
| mean_latency_s | -1.28 [-3.27, +0.57] | +1.10 [-1.25, +3.81] | -1.58 [-3.35, +0.05] | -0.89 [-2.91, +1.16] | +2.42 [-0.35, +5.50] |
| citations_valid | +0.03 [-0.11, +0.17] | -0.03 [-0.16, +0.11] | -0.06 [-0.17, +0.06] | +0.03 [-0.11, +0.17] | -0.11 [-0.26, +0.00] |
| coverage | -0.01 [-0.10, +0.07] | -0.02 [-0.08, +0.04] | -0.02 [-0.09, +0.06] | +0.01 [-0.07, +0.10] | -0.05 [-0.11, +0.03] |
| faithfulness | +0.00 [-0.07, +0.07] | +0.01 [-0.05, +0.06] | -0.01 [-0.06, +0.05] | +0.01 [-0.06, +0.08] | -0.02 [-0.08, +0.05] |
| recall@5 | -0.01 [-0.03, +0.00] | +0.01 [+0.00, +0.03] | +0.00 [-0.03, +0.03] | -0.01 [-0.03, +0.00] | +0.00 [-0.04, +0.04] |
| refusal_correct | -0.02 [-0.11, +0.06] | +0.05 [-0.03, +0.13] | -0.05 [-0.13, +0.02] | -0.03 [-0.11, +0.05] | -0.05 [-0.13, +0.03] |

Bold: the interval excludes zero. No quality row is a detectable difference; what moves is
the context, and one cost.

- **Trimming** lowers the peak by about 660 tokens on average, takes the largest prompt from
  7,910 to 4,981 and leaves no case within 1,000 of the window, for free: no extra calls, no
  quality row moves. Use it always; it is a bug fix, not a strategy.
- **Clearing at 5000** fires too late to matter (peak interval spans zero, one case still at
  7,791). The trigger compares LangChain's character estimate of the messages alone, which
  leaves out the system prompt and tool schemas (about 600 real tokens), and the result it
  keeps is the largest one, every chunk so far. The case left near the window (`hr-02`) took
  two citation retries: clearing removes old tool results, not the prose drafts and retry
  feedback that pile up next to them.
- **Clearing at 2500** is the only change whose total `input_tokens` drop is clear of zero
  (-3,120), with the largest peak cut. Against `lab35-lc-trimmed` directly it is
  indistinguishable: peak -144 [-352, +49], input -1,339 [-3,074, +341], citations -0.06
  [-0.22, +0.11]. With the stock tool it reaches what trimming reaches by a different route.
  Use it when you cannot change the tool (a third-party tool that returns cumulative
  results).
- **Summarizing at 5000** fired once in 63 cases (`hr-01`, on its second retry): the trimmed
  conversation almost never reaches the trigger. Against `lab35-lc-trimmed` its peak differs
  by -36 [-252, +155]; on this set it is trimming plus one model call.
- **Summarizing at 2500** is where the cost shows. It fired 26 times in 12 cases, up to four
  times in one case (`hx-12` 15 model calls, `hx-13` 17). On those 12 cases the citation
  check passed 4 of 11 answers, against 8 of 11 with trimming and 7 of 10 in the baseline,
  and they took 125 model calls and 273K input tokens against 72 calls and 178K with
  trimming. Over the whole set `citations_valid` is -0.11 [-0.26, +0.00] against the baseline,
  right at the edge, and against `lab35-lc-trimmed` latency is worse by 3.70 s [+1.11, +6.68],
  detectable. The peak gains nothing over trimming (-63 [-258, +134]). Use a summarizer only
  when the conversation itself (turns, drafts, feedback) is what grows, not the evidence;
  summarized evidence loses the chunk ids and verbatim text the citation check needs.

### How good is the trigger's estimate

Per model call of the stock engine on seven `golden-hard` cases (23 calls), LangChain's
character estimate against the prompt size the server reported:

| messages only (`ContextEditingMiddleware`) | usage-scaled (`SummarizationMiddleware`) | reported |
|---|---|---|
| 46 | 46 | 655 |
| 1,375 | 1,719 | 1,861 |
| 3,832 | 4,790 | 4,146 |
| 6,391 | 7,358 | 7,129 |
| 7,830 | 9,199 | 7,148 |

The messages-only count misses the fixed ~600 tokens of system prompt and tool schemas, and on
the largest call it overshoots by about 700; the usage-scaled count runs
high by up to 29%. Either way, a trigger needs a margin of a thousand tokens or more under
the window, and a trigger set from the estimate is not a guarantee about the peak.

## Gotchas

- `ChatOllama` has no model profile, so `("fraction", f)` triggers fail at construction
  ("...with a desired integer value of the model's maximum input tokens"). Use
  `("tokens", n)`.
- The obvious name, `context_trigger_tokens`, fails the security test that keeps recorded
  settings an allowlist of non-secrets: any `SETTING_KEYS` name matching `token`, `key`,
  `secret`, `password` or `url` is rejected. Hence `context_trigger`, with the unit in the
  comment.
- Registering the engines after `"lc-agent"` in `REGISTRY` breaks the cookbook test, whose
  "Add an engine" recipe patches the line after `"lc-agent"`; list them before it.
- The server answers an oversized prompt with HTTP 400 `exceed_context_size_error`, not a
  truncated prompt. Probe it before designing around "the start gets cut off".
- The two middlewares count differently. `ContextEditingMiddleware` (with the default
  `token_count_method="approximate"`) counts the messages only; `SummarizationMiddleware`
  scales its character estimate by the usage the last response reported. Neither sees the
  real tokenizer; compare both with `peak_input_tokens` before picking a trigger.
- `ContextEditingMiddleware` edits a copy of the request, not the agent state, so the full
  messages are still there when the citation retry re-invokes the agent with
  `result["messages"]`, and they are cleared again on the next call.
  `SummarizationMiddleware` rewrites the state (`RemoveMessage(REMOVE_ALL_MESSAGES)` plus
  the summary), so a retry starts from the summary, adds more searches and can trigger again:
  that is how `hx-13` reached four summaries and 17 model calls.
- Two model calls never pass through the agent middleware: `_structure_prose` (it sends
  `format_context(run.retrieved)`, every chunk, plus the draft) and the engine's fallback
  search. A middleware budget does not cap them; trimming the tool does not change them
  either, since they read `run.retrieved`.
- `citations_valid` is an assertion, not a score: in `report.json` it lives under
  `.cases[].assertions`, not `.cases[].scores`, and most refusals have none. A per-case
  script reading `scores` sees nothing.
- `input_tokens` sums are noisy between two runs of the same agent, because the number of
  searches and retries differs run to run (the diff's "trace changed" list is long even for
  trimming). Only the strategies that change the context a lot move the sum detectably; the
  peak is the steadier signal.

## What to try next

- Make the trimmed tool the stock `lc-agent` behavior and re-record its baseline; the other
  strategies then measure against a fair starting point.
- Retry with a fresh conversation (question, every chunk once, the last draft, the feedback)
  instead of the whole message list plus feedback. The drafts and feedback of earlier
  retries are what kept `hr-02` near the window under clearing.
- A summarizer that never touches tool results: summarize only AI drafts and retry
  feedback, or give `SummarizationMiddleware` a `summary_prompt` that must keep every chunk
  id it cites. Then re-run the 2500 trigger and watch `citations_valid` on the summarized
  cases.
- The chain side: a token budget on what `format_context()` receives (fill by rank to N
  tokens, drop the chunk that does not fit) against `top_k` 3, 5 and 8 on `golden-hard`.
- The stretch goal: give the screener's question writer the earlier turns, keep the last
  ones verbatim and summarize older ones, and compare with ADK's context compaction.

## Part 2: cache-aware prompt design

### Approach

The reuse is measured on the server's own count, not on a guess. Ollama 0.32 runs one
`llama-server` slot per model and logs, per request, the reused prefix (`cached n_tokens`) and
the evaluated rest; the driver records each call's start and end time, and the report matches
every call to its log record by time and prompt length (all 574 calls matched). The reuse
estimate from the prefill time is computed beside it, so the notes can say how far the
estimate is off instead of trusting it.

Every layout sees exactly the same excerpts: they are retrieved once (`--fetch`, with each
turn's `standalone` question, top 5) and read from a file by every run, so no run moves the
embedding model in and out between turns. The model is offered five tools in a fixed registry
order (search, open a section, list sources, save a note, quiz), and one line in the system prompt tells it to answer from the excerpts; it called no
tool in 574 calls. Replies are greedy and capped at 160 tokens, so the histories of two arms
differ only where the layout changed the prompt.

Each run unloads the chat model before each repeat, which empties the slot and the server's
host-memory prompt cache. Without that, repeat 2 restores repeat 1's prompts and turn 1 stops
being cold.

Two session shapes, as the hints allow. Per conversation (each one from an empty history,
repeat 2): every layout, paired by turn against `stable`. One long session (all 26 turns back
to back, one run): the three compaction layouts against each other, since `stable` overflows
the 8K window by the sixth turn there.

### The code

`scripts/lab35_cache.py` holds the driver, the layouts, the calibration, the log matching, the
pricing and the report; `tests/test_lab35_cache.py` (14 tests) drives it with a fake chat
that answers with `chat_reply()` and checks the pricing and the payback against numbers worked
by hand, including the field guide's example (7.5 turns). `evals/lab35-prices.yaml` is the
price table with cache rates.

A layout is an `Arm` (layout, timestamp position, trim mode, budget, session shape); the
driver builds the system message, the tools and the new user message for it, compacts if the
layout says so, and sends:

```python
for position, turn in enumerate(session, 1):
    now = clock()
    system = {"role": "system", "content": system_text(arm, base_system, now)}
    tools = tools_for(arm, calls)  # registry order, shuffled per call, or sorted by name
    user = user_message(arm, turn, now)  # excerpts + question (+ the time, for "user")
    if arm.layout == "trimmed":
        removed = trim(arm, state, system, user, tools)
    elif arm.layout == "summarized":
        ...  # summarize with the same system and tools, request appended as a last message
    messages = [system, *state.history, user]
    g = chat(messages, tools, OPTIONS)
    state.ratio = g.prompt_tokens / chars_of(messages, tools)
```

The compaction trigger needs a token count before the call, and `count_tokens()` would take
the slot (it is a model call), so the driver estimates from characters with the tokens per
character of the previous reply. Trimming drops whole (question, answer) pairs from the front,
down to the budget (`each`) or to half of it (`half`). The summarizer's request is the
conversation's own prompt plus the request as a last user message, and its reply replaces
everything but the last pair.

The server log, read with `journalctl -u ollama -o short-unix`:

```python
_CACHED = re.compile(r"cached n_tokens = (\d+)")
...
elif (cached := _CACHED.search(rest)) and task in open_by_task:
    # Printed again after every batch of the prefill: the first one is the reuse.
    if open_by_task[task]["cached"] is None:
        open_by_task[task]["cached"] = int(cached[1])
```

Pricing takes the reused count and the previous prompt of the same session. The hosted cache
holds earlier prompts, not replies, so at most the previous prompt is read back. Anthropic
(one automatic breakpoint at the end of each prompt) reads only when the whole previous prompt
is still a prefix; OpenAI reads the shared prefix in 128-token steps; nothing under the
model's minimum is read or written:

```python
def bill(prompt, reused, output, prev_prompt, minimum, rule):
    shared = min(reused, prev_prompt)
    if rule == "whole":
        read = prev_prompt if prev_prompt and reused >= prev_prompt else 0
    else:
        read = shared // 128 * 128
    if read < minimum:
        read = 0
    rest = prompt - read
    if prompt >= minimum:
        return Billed(uncached=0, write=rest, read=read, output=output)
    return Billed(uncached=rest, write=0, read=read, output=output)
```

The payback of one compaction compares the turn after it with the same turn uncompacted: the
one-off cost is the summarizer plus the rewritten prompt at the write rate minus the longer
prompt at the read rate, and each later turn saves the removed tokens at the read rate. That
one-off cost already has the first turn's saving taken off, so `payback_turns()` counts the
turns after the one that pays the miss. The field guide and the lab's hint count that turn as
turn 1, so their payback turn is one more than the figures here.

```sh
uv run python scripts/lab35_cache.py --excerpts lab35-excerpts.json --fetch
uv run python scripts/lab35_cache.py --calibrate --out lab35-calibration.json
uv run python scripts/lab35_cache.py --layout timestamp --timestamp-at user --repeat 2
uv run python scripts/lab35_cache.py --layout trimmed --trim half --budget 4000 --repeat 2
uv run python scripts/lab35_cache.py --layout summarized --budget 5000 --session all
journalctl -u ollama -o short-unix --since "@START" > lab35-ollama.log
uv run python scripts/lab35_cache.py --log lab35-ollama.log --price evals/lab35-prices.yaml lab35-cache-*.jsonl
uv run python scripts/lab35_cache.py --log lab35-ollama.log --baseline trimmed-each-5000-session lab35-cache-*-session.jsonl
uv run python scripts/lab35_cache.py --calibration lab35-calibration.json --fit-max 3200 --log lab35-ollama.log lab35-cache-*.jsonl
```

### Measurement

The budgeted chat model (`slop-qwen3-4b-instruct`, 8,192-token window) on Ollama 0.32, one
GPU, nothing else on the slot during the runs. A first turn is 1,450 to 2,070 tokens (system
prompt, tools, five excerpts and the question) and every later turn adds about 1,500 (its
excerpts, about 1,300, and the previous reply). All twelve runs took 25 minutes of GPU time.

**Calibration.** Twelve cold prompts (a random first line) from 705 to 7,184 tokens: 111 ms at
705 tokens (183 ms on the first call after the load), 277 ms at 1,753, 520 to 536 ms at 3,195,
760 to 781 ms at 4,422, 1,110 to 1,129 ms at 5,800 and 1,476 to 1,486 ms at 7,180. Prefill
is not linear: 0.157 ms per token at 700 tokens, 0.206 at 7,200, because each token attends to
everything before it. The least-squares line is `-75.2 + 0.207 x tokens` (negative intercept);
fitted on prompts up to 3,200 tokens only, `26.6 + 0.154 x tokens`.

**Layouts, one conversation at a time** (repeat 2; turns 2 and 3 of each conversation, 32
calls per arm; the deltas are paired by turn against `stable`, mean over the two repeats, 16
pairs, 95% bootstrap interval). Reused share is the server log's count over the prompt
tokens; the server-side time to first token is `total_ms` minus `eval_ms` of a non-streamed
call.

| Layout | Reused share | Prefill | Server TTFT | Δ reused share | Δ prefill | Δ TTFT |
|---|---|---|---|---|---|---|
| stable | 0.645 | 262 ms | 413 ms | | | |
| timestamp at the top | 0.006 | 791 ms | 1,182 ms | -0.638 [-0.673, -0.602] | +530 [+435, +627] | +769 [+638, +903] |
| timestamp at the end of the system prompt | 0.067 | 800 ms | 1,212 ms | -0.578 [-0.617, -0.537] | +538 [+439, +639] | +799 [+664, +938] |
| timestamp in the user message | 0.644 | 307 ms | 479 ms | -0.001 [-0.002, -0.001] | +45 [+33, +56] | +67 [+53, +79] |
| tools shuffled per call | 0.077 | 701 ms | 1,062 ms | -0.568 [-0.608, -0.525] | +439 [+354, +527] | +649 [+534, +765] |
| tools sorted by name | 0.645 | 281 ms | 425 ms | 0.000 [0.000, 0.000] | +20 [+7, +32] | +13 [-1, +27] |
| trimmed, each turn, budget 4,000 | 0.444 | 362 ms | 612 ms | -0.201 [-0.333, -0.068] | +100 [+38, +162] | +200 [+67, +330] |
| trimmed to half, budget 4,000 | 0.498 | 263 ms | 526 ms | -0.147 [-0.243, -0.049] | +2 [-16, +21] | +113 [+59, +169] |
| summarized, budget 4,000 | 0.440 | 426 ms | 690 ms | -0.205 [-0.338, -0.069] | +164 [+86, +243] | +277 [+127, +425] |

`stable` reuses 65% and not more because every follow-up brings 1,300 tokens of new
excerpts: the excerpts, not the history, are most of what a turn evaluates. A timestamp at the
end of the system prompt is as bad as one at the top: it keeps the 270 or so tokens of system
text before it and loses the tools and the whole history after it. In the user message it
costs nothing in reuse. The arms ran one after the other, not interleaved, so a prefill
difference of 20 to 45 ms with the same reuse (`tools sorted`, `timestamp in the user
message`) is drift between runs rather than layout; differences of hundreds of
milliseconds are the layout.

The compaction arms send shorter prompts (means of 3,460, 2,878 and 3,517 tokens against
3,985) and still evaluate more. Trimming to half pays its miss once per firing, and its
prefill is no different from `stable`'s; the server-side time to first token is still 113 ms
longer, which is the host-memory save below. The summarizer's own 12 calls are not in the
table: each read about 3,700 tokens with 17 ms of prefill, because it shares the
conversation's prefix, and spent about 1.5 s generating its 140 tokens.

**One long session** (26 turns back to back, budget 5,000, part 1's trigger; one run, 25
turns after the first, paired by turn against `trimmed each`):

| Layout | Compactions | Mean prompt | Reused share | Prefill | Server TTFT | Wall, all calls | Δ reused share | Δ prefill | Δ TTFT |
|---|---|---|---|---|---|---|---|---|---|
| trimmed, each turn | 19 | 4,184 | 0.298 | 580 ms | 1,012 ms | 64 s | | | |
| trimmed to half | 9 | 3,233 | 0.545 | 243 ms | 503 ms | 47 s | +0.247 [+0.158, +0.337] | -337 [-423, -248] | -509 [-651, -364] |
| summarized | 16 (+16 summarizer calls) | 3,969 | 0.384 | 439 ms | 809 ms | 78 s | +0.086 [-0.017, +0.186] | -140 [-237, -42] | -203 [-361, -42] |

Trimming just enough misses on 19 of 26 turns; dropping to half the budget misses on 9 and
cuts the prefill by more than half. The summarizer keeps the last pair verbatim, and with 1,300 tokens of
excerpts in that pair the prompt is back over the budget a turn later, so it fires on 16
turns: its reuse is not detectably better than trimming every turn, and its own calls make it
the slowest session.

**The estimate against the server log.** With the full linear fit, the cold arm (`timestamp
at the top`) is estimated almost exactly (mean error +4 tokens, mean absolute error 33). Every
arm that reuses a prefix is underestimated: by 198 tokens on average for `stable`, 253 for
`tools sorted`, 352 for `timestamp in the user message` and 296 for `summarized`, on about
2,600 reused tokens. The bias has one sign because tokens evaluated after a long cached prefix
attend to more positions than the same number of tokens in a cold prompt, so they cost more
per token than the calibration says. Refitting on prompts up to 3,200 tokens brings `stable`
to a mean absolute error of 132 tokens and `timestamp in the user message` to 288. Good enough
to tell a hit from a miss; not good enough to bill by.

**Hosted cost**, US dollars per 1,000 conversations, with caching and without, from the same
calls (`evals/lab35-prices.yaml`: Claude Sonnet 4.5 and Claude Haiku 4.5 with writes at 1.25
times the base rate and reads at a tenth, minimums 1,024 and 4,096 tokens; gpt-5-mini with
free writes, reads at a tenth, minimum 1,024):

| Layout | Sonnet 4.5 | Haiku 4.5 | gpt-5-mini |
|---|---|---|---|
| stable | 23.18 / 30.58 | 10.94 / 10.19 | 1.98 / 2.84 |
| timestamp at the top | 37.03 / 30.79 | 11.02 / 10.26 | 2.86 / 2.86 |
| timestamp at the end of the system prompt | 37.00 / 30.78 | 11.01 / 10.26 | 2.86 / 2.86 |
| timestamp in the user message | 23.36 / 30.85 | 11.04 / 10.28 | 1.98 / 2.86 |
| tools shuffled per call | 36.78 / 30.60 | 10.95 / 10.20 | 2.84 / 2.84 |
| tools sorted by name | 23.25 / 30.66 | 10.97 / 10.22 | 1.99 / 2.85 |
| trimmed, each turn, 4,000 | 27.06 / 27.94 | 9.31 / 9.31 | 2.21 / 2.62 |
| trimmed to half, 4,000 | 23.66 / 25.24 | 8.42 / 8.42 | 1.99 / 2.40 |
| summarized, 4,000 | 29.73 / 36.04 | 12.12 / 12.01 | 2.49 / 3.35 |
| session: trimmed, each turn, 5,000 | 39.16 / 37.65 | 14.18 / 12.55 | 3.01 / 3.42 |
| session: trimmed to half, 5,000 | 22.88 / 30.42 | 10.85 / 10.14 | 1.95 / 2.82 |
| session: summarized, 5,000 | 40.11 / 60.81 | 17.78 / 20.27 | 3.36 / 5.52 |

Caching saves about a quarter on Sonnet and 30% on gpt-5-mini when the layout keeps the
prefix. A layout that breaks the prefix every turn costs 20% more than no caching at all on
Sonnet, because every turn pays the write surcharge for a prefix nobody reads back; on
gpt-5-mini, with free writes, it only loses the saving. Haiku 4.5 bills the same or more
with caching in every row but the summarized session: its 4,096-token minimum lets turn 3 be
written, but no turn after it is long enough to be read back, so it pays writes only. The session numbers are per
conversation too, but they carry other conversations' history, so compare them with each
other only.

**Payback** (median over the firings, in turns after the turn that pays the miss; how many
firings had that many turns left in their session):

| Layout | Sonnet 4.5 | gpt-5-mini | Paid back inside the session |
|---|---|---|---|
| trimmed, each turn, 4,000 | 27.5 | 21.3 | 0 of 12 |
| trimmed to half, 4,000 | 6.9 | 5.2 | 0 of 12 |
| summarized, 4,000 | 41.7 | 38.1 | 0 of 12 |
| session: trimmed, each turn, 5,000 | 27.4 | 21.2 | 2 of 19 (4 on gpt-5-mini) |
| session: trimmed to half, 5,000 | 4.8 | 3.6 | 8 of 9 |
| session: summarized, 5,000 | 24.1 | 22.1 | 3 of 16 |

In the per-conversation runs the trigger fires on the last turn, so nothing pays back. Over a
long session only trimming to half pays back, in about five turns. A summary that keeps the
last pair removes little and rewrites a lot, so it takes over twenty turns, and it fires again
before then. Without a cache (every token at the base rate) trimming pays back on the next
turn and summarizing in a median of 1.3 (session) to 2.4 turns on Sonnet's rates, which is why
a token count alone makes compaction look cheap. On the local
server the reused tokens cost almost nothing in prefill, so in milliseconds compaction never
pays back through prefill: its local gain is the window.

What to change in real code, per layout: keep the system prompt and the tool list
byte-identical across turns, and put anything that changes per request (time, user, request
id) in the last user message; sort the tool list by name where it is assembled; never trim one
pair per turn, trim to well under the trigger so a miss buys several hits; and for summaries,
summarize old excerpts away rather than keeping the last pair verbatim, because the excerpts
are what fills the window.

### Gotchas (part 2)

- `cached n_tokens = N` is printed once when the request starts and again after every batch
  of the prefill (1,024 tokens). The first line of each task is the reuse; a parser that keeps
  the last one reports a timestamp-at-the-top prompt as 90% reused.
- `total_ms` minus `eval_ms` is about 400 ms longer than `prompt_eval_ms` on the arms that
  miss every turn, and about 150 ms on `stable`. The log explains the difference: when the new prompt shares less than a
  tenth with the slot (`checking sim = 0.006 (19/3404) > 0.100`), the server first saves the
  slot's state to host memory (`saving prompt with length 1927, total state size = 271.007
  MiB`, `prompt cache update took 183.34 ms`). `prompt_eval_ms` never shows it.
- A budget of 3,000 tokens is below the second turn here: five tools and five
  excerpts make turn 2 about 3,400 tokens, so trimming at 3,000 drops the whole history on
  every follow-up and both trim modes do the same thing. 4,000 lets turn 2 through and fires on
  turn 3.
- The system prompt carries each process's reference code, so it differs between runs. That
  does not matter here (each run starts from an empty cache), but a cache shared between
  processes, a hosted one across two app restarts for instance, misses on it.
- The summarizer's call laid out with the conversation's prefix costs 17 ms of prefill; the
  same call with its own system prompt would re-evaluate the whole history, about 600 ms by the
  calibration,
  and push the conversation out of the slot.
- Say which turn a payback count starts from. The figures here start after the turn that
  pays the miss (the one-off cost is net of that turn's saving); the field guide's worked
  example starts with it, so the same compaction reads one turn longer there.

### What to try next (part 2)

- Interleave the arms (one conversation per arm in turn, unloading between them) so drift
  between runs cancels out of the small differences.
- A summary that drops old excerpts and keeps the last answer only, then re-run the session.
- The stretch goal: per-call prefill inside an `lc-agent` run, and `llama-server`'s
  `timings.cache_n` as the reuse instead of the log.

## Changelog

- 2026-10-24: `golden-hard` now runs inside a retrieval scope (see
  `docs/evals/dataset-changelog.md`). The golden-hard runs here searched the whole index, so a
  re-run gives different absolute numbers; the paired differences within each run pair stand.
