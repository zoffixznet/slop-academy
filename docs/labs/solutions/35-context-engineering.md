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

Quality and calls from `slop eval diff` (B minus A, paired over the shared cases, 95%
bootstrap intervals). `slop eval diff` has no token rows, so those are the same kind of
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

## Changelog

- 2026-10-24: `golden-hard` now runs inside a retrieval scope (see
  `docs/evals/dataset-changelog.md`). The golden-hard runs here searched the whole index, so a
  re-run gives different absolute numbers; the paired differences within each run pair stand.
