# Lab 35: context engineering inside an 8K window

## Goal

Make the tool-calling engines fit what they send the model into the 8192-token window on
purpose instead of by luck. Measure how close each engine's largest prompt gets to the window
on `golden-hard`, then try three ways of keeping it inside: trimming what goes in, editing
old tool results out of the conversation, and summarizing it with LangChain's
`SummarizationMiddleware`. Show with paired diffs what each one does to `coverage`,
`faithfulness` and `recall@5`, and what it costs in model calls and tokens.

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
slop eval run -e lc-agent -d golden-hard -x lab35-lc-baseline
slop eval run -e pydantic-ai -d golden-hard -x lab35-pai-baseline
slop eval run -e adk -d golden-hard -x lab35-adk-baseline
slop eval run -e lc-agent-trimmed -d golden-hard -x lab35-lc-trimmed --note "tool results deduped"
slop eval run -e lc-agent-summary -d golden-hard -x lab35-lc-summary --note "SummarizationMiddleware, tokens 5000"
slop eval diff <lab35-lc-baseline run> <lab35-lc-trimmed run>
slop eval diff <lab35-lc-baseline run> <lab35-lc-summary run>
jq '[.cases[] | .peak_input_tokens // 0] | max' <run dir>/report.json
slop eval history -p lab35-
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

---

Solution notes: [solutions/35-context-engineering.md](solutions/35-context-engineering.md). Open them only after attempting the lab.
