# Lab 61: reasoning mode control, and where thinking pays on a small model

## Goal

Find out what thinking buys on this app, and what it costs. Swap a hybrid Qwen3 model in
for the default chat model. Then answer `golden-hard` and a slice of `golden` four ways:
thinking off, thinking on, thinking on at the temperature its authors recommend, and
thinking under a token budget you build (stop and continue). Do it through at least two
engines that reach Ollama by different paths. Report faithfulness, coverage,
`refusal_correct`, latency, output tokens and thinking characters, with paired differences.
Split them by question kind, so the write-up can say where thinking helped, where it cost
time for nothing, and where it made answers worse. On the way, check each control on the
wire: Ollama's `think` field, the `/think` and `/no_think` soft switches, `reasoning_effort`
on the OpenAI-compatible endpoint, and your budget.

## Time and requirements

- About 6 hours hands-on. Unattended GPU time is about 4.5 hours. A thinking call on a 4B
  model spends 500 to 2,000 tokens before it answers, at roughly 144 tokens/s, so the
  generation side runs about four times slower with thinking on. The judge on the same
  weights takes the same time either way, so a judged `golden-hard` run takes about 40
  minutes with thinking on against about 25 with it off. The plan below has six `golden-hard` runs (four of them thinking) and two 60-case
  `golden` runs.
- GPU: one chat model at a time. `qwen3:4b-q4_K_M` (the hybrid release, about 2.6 GB to
  download; plain `qwen3:4b` in the Ollama library is the thinking-only 2507 build)
  has the same architecture and quantization as the default chat model, so under a derived
  tag with `num_ctx` 8192 it takes the same 3.9 GB. Next to the embedder that is 4.4 GB, inside a
  5 GB budget. It does not fit next to the default chat model, so `ollama stop
  slop-qwen3-4b-instruct` before you start, and keep the judge on the same tag (see Where to work).
  `qwen3:1.7b` (about 1.4 GB to download) measures about 1.7 GB at `num_ctx` 4096 and 2.2 GB at
  8192, and is a cheaper second subject. `qwen3:8b` does not fit fully on the GPU.
- Dependencies: none new. The behaviour described here was measured on Ollama 0.32;
  `think` and `reasoning_effort` need a recent Ollama, so check `ollama --version` and
  read the release notes if yours is older.

## Before you start

- [Reasoning models](../field-guide/reasoning-models.md): "The concept", "Where this repo
  uses it" and "Common mistakes". The mode table, the token-count caveat and the
  default-model trap are what this lab measures.
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "Where VRAM
  actually goes" and "The knobs and their trade-offs". Thinking tokens fill the same KV cache
  as the prompt.
- [LLM evals](../field-guide/evals.md): "Datasets" and "Paired differences". Every
  comparison here is a paired diff on the same cases.
- [Cost and routing](../field-guide/cost-and-routing.md): "Trade-offs and alternatives". A
  thinking mode per question is a router, and the stretch goal builds one.
- [Judge statistics](../field-guide/judge-statistics.md): "Common mistakes". Thinking answers
  are longer, and a judge's length bias then looks like a quality gain.
- Reading guide: [the Ollama HTTP API](../field-guide/reading-the-source/ollama.md), for
  `/api/chat`, streaming and `/api/show`. The guide does not cover `/api/generate` with
  `raw`, which the budget's second call needs: item 1's request types include
  `GenerateRequest` with its `raw` and `template` fields, and "The concept" on the
  [reasoning-models page](../field-guide/reasoning-models.md) says why the continuation cannot
  be a new chat turn.
- Failure modes [6, malformed structured output after retries](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries)
  and [12, latency outliers](../field-guide/failure-modes.md#12-latency-outliers). Thinking
  makes both more likely.
- Design rationale: [the VRAM budget and derived model tags](../design-rationale.md#the-vram-budget-and-derived-model-tags)
  and [named experiments](../design-rationale.md#named-experiments).
- Related labs: [12](12-vram-budget-bigger-model.md) for swapping models inside the budget,
  [34](34-model-routing.md) for routing between configurations, [51](51-record-and-replay.md)
  for a transport that shows exactly what each request carried, and
  [50](50-inference-serving.md) if you want the same controls on vLLM or `llama-server`.

## Background

A reasoning model writes its working before the answer, and spending those tokens buys
accuracy on problems with several dependent steps. Qwen3 comes in three kinds. The original
release (`qwen3:4b-q4_K_M`, `qwen3:1.7b`, `qwen3:8b`) is hybrid: one set of weights, thinking on by
default and switchable. The 2507 builds split into a thinking-only and a non-thinking model.
The default chat model here, `slop-qwen3-4b-instruct`, is built on the non-thinking one. It
lists `thinking` among its capabilities, accepts `think: true`, and never thinks. So a lab
that flips the switch on the default model measures nothing.

The switch already exists. `SLOP_REASONING` (`Settings.reasoning` in
`src/slop_academy/config.py`) takes `off` (the default), `on`, `low`, `medium`, `high` or
`unset`. Each model factory in `src/slop_academy/llm.py` turns it into its own path's option:
`ollama_think()` gives the `think` value ChatOllama and LiteLLM send to `/api/chat`, and
`openai_reasoning_effort()` gives the `reasoning_effort` PydanticAI sends to `/v1`. All five
engines pass the setting. The judge and the other helpers never get it, so a comparison of
modes is graded by one judge in one mode. Each engine keeps the thinking its model returned
(the LangChain engines read it with `thinking_from_langchain()`):
`RunState.note_thinking()` in `src/slop_academy/engines/common.py` adds one entry per model
call to `EngineResult.thinking`, eval rows record `thinking_chars`
(`src/slop_academy/evals/runner.py`), and the `engine.answer` span carries the mode, the counts
and the redacted text (`src/slop_academy/engines/base.py`). `reasoning` is part of every
experiment record, so `./slop eval diff` names it when two runs differ.

Two measured facts shape how you read the numbers. First, `qwen3:1.7b` asked "What is
17 * 23? Answer with the number only." with thinking on spent 960 to 1,730 tokens recomputing
the product three ways, then ignored "the number only". Thinking is not free on easy
questions. Second, Ollama has no separate count for thinking tokens. A request with a JSON
schema `format` (every call of `chain` and `langgraph`) came back with `eval_count` counting
the answer alone, while one without a format counted thinking and answer together. So
`output_tokens` means different things on different engines, and `thinking_chars` and latency
are the comparable columns.

What is left for you is the part that needs judgement: a hybrid model under a budgeted tag,
a budget for a model that has none, the soft-switch and level experiments, and an honest
account of where thinking pays on retrieval-grounded questions with a small model.

## Where to work

- A derived tag for the hybrid model: a Modelfile like `ollama/slop-qwen3-4b-instruct.Modelfile`
  (`FROM qwen3:4b-q4_K_M`, `num_ctx 8192`, `num_gpu 99`), created with `ollama create`. A file under
  `ollama/` is pulled by `make models` for every user, and a `slop-` tag needs an entry in
  `DERIVED_TAG_BASES` in `src/slop_academy/llm.py` (a test keeps the two in step), or the
  PydanticAI path gets no Qwen profile. Decide which you want and say why.
- The setting: `SLOP_CHAT_MODEL=ollama:<your tag>` and `SLOP_REASONING` per run, with
  `SLOP_JUDGE_MODEL` left empty so the judge is the same weights with thinking off.
- The soft switch and the levels, on the wire: a short script of your own (not an eval) that
  sends twenty `golden` questions straight to `/api/chat` with `think` absent, `false`, `true`,
  `"low"` and `"high"`, with and without `/think` or `/no_think` at the end of the question,
  and records whether `message.thinking` came back and how long it was. Do the same once
  against `/v1/chat/completions` with `reasoning_effort`.
- A thinking budget: a module of your own in `src/slop_academy/` (say `thinking_budget.py`) that
  streams `/api/chat` with thinking on, stops once the thinking reaches N tokens, closes the
  thinking itself and gets the answer with a second call that continues the same assistant
  turn (`/api/generate` with `raw: true` and the prompt rendered in the model's template). It
  returns the answer, the thinking and both calls' counts. `OllamaClient` in
  `src/slop_academy/ollama_api.py` shows the error handling to copy.
- Wiring the budget into an engine. One option is a `ChainEngine` subclass whose `generate`
  runnable calls your budget, registered in `REGISTRY` in `src/slop_academy/engines/base.py`.
  The other is a transport installed with `model_transport()` in `src/slop_academy/llm.py`
  that turns one `/api/chat` request into the two budgeted calls for every LangChain engine.
  Either way, the engine must still see a reply with the thinking in
  `additional_kwargs["reasoning_content"]` and honest token counts, so `thinking_chars` and
  `output_tokens` stay meaningful. `SLOP_THINKING_BUDGET` is the setting you add for N.
- Tests: the budget against a fake HTTP transport (the stream is cut at the budget, the second
  request is raw and contains the closing text, a model that stops thinking early costs one
  call), and the engine or transport wiring with the same fake.

## Hints

- Prove the model thinks before you measure anything. `./slop ask --json` on one question with
  `SLOP_REASONING=on` should show non-empty `thinking`; zero means the flag did not go out,
  or the model is a non-thinking build.
- Thinking is screened like the answer. A run whose thinking restates the system prompt's
  reference code comes back `blocked` with a `prompt_leak` verdict ("system prompt canary in
  thinking") and no thinking, so its `thinking_chars` is 0. Count those per mode next to the
  errored cases: they are a cost of thinking, not a wrong answer.
- Look for every cap on generated tokens. `langchain_chat_model()` sets `num_predict`, sized
  for answers, and thinking counts against it. A case that errors with a schema failure and
  `output_tokens` at the cap ran out while thinking. Count errored cases per mode before you
  compare scores.
- Temperature is part of the mode. The Qwen3 model cards recommend 0.6, top-p 0.95 and
  top-k 20 for thinking and warn against greedy decoding. `SLOP_TEMPERATURE` is 0.1 for every
  engine, and the judge reads the same setting, so a run at 0.6 changes the judge too. Decide
  how you hold the judge fixed while the engine's temperature moves, and say what you did.
- Split every diff by question kind. `golden-hard` ids say what a case is (`hx-` comparisons,
  `hm-` multi-hop, `hr-` repository code, `hn-` should refuse); `--case 'hx-*'` runs one kind.
  Expect help on `hx-` and `hm-` when both sources were retrieved, nothing on retrieval misses,
  and a risk on `hn-`, where a small model can think itself into an answer.
- Compare token counts within one engine only. The `chain` path's `output_tokens` hides most
  thinking (the schema `format`), the `pydantic-ai` and `adk` tool-calling turns do not.
  `thinking_chars` and `latency_s` compare across engines.
- For the budget, count tokens as they stream (each streamed chunk is about one token) and
  check against `eval_count` at the end. Get the model's template with `ollama show
  --template <tag>`. The continuation prompt ends with the assistant turn you started, your
  partial thinking, a short closing sentence and `</think>`, then a blank line.
- Read some thinking. `jq -r '.thinking[0]'` on a few `./slop ask --json` outputs per kind tells
  you more about why a mode won or lost than any average: repetition, a right first idea
  talked out of, a refusal reasoned away.
- Keep the VRAM plan explicit: `./slop vram` before the first run, `ollama ps` after, one chat
  model resident. Thinking does not change the weights, only how full the context gets.

## Eval command

```sh
export SLOP_CHAT_MODEL=ollama:slop-qwen3-4b
SLOP_REASONING=off ./slop eval run -d golden-hard -x lab61-hard-off --note "qwen3:4b-q4_K_M hybrid, thinking off, t=0.1"
SLOP_REASONING=on ./slop eval run -d golden-hard -x lab61-hard-on --note "thinking on, t=0.1"
SLOP_REASONING=on SLOP_TEMPERATURE=0.6 ./slop eval run -d golden-hard -x lab61-hard-on-t06 --note "thinking on, t=0.6"
SLOP_REASONING=on SLOP_THINKING_BUDGET=512 ./slop eval run -d golden-hard -x lab61-hard-budget512 --note "stop and continue at 512"
SLOP_REASONING=off ./slop eval run -d golden-hard -e pydantic-ai -x lab61-hard-off-pai
SLOP_REASONING=on ./slop eval run -d golden-hard -e pydantic-ai -x lab61-hard-on-pai
SLOP_REASONING=off ./slop eval run -d golden -n 60 -x lab61-golden-off
SLOP_REASONING=on ./slop eval run -d golden -n 60 -x lab61-golden-on
./slop eval diff <lab61-hard-off run> <lab61-hard-on run>
./slop eval diff <lab61-hard-on run> <lab61-hard-budget512 run>
./slop eval diff <lab61-golden-off run> <lab61-golden-on run>
./slop eval history -p lab61-
```

Report faithfulness, coverage and `refusal_correct` for each mode with their intervals, and
the paired difference against thinking off, overall and per `golden-hard` kind. Next to them
put mean latency, mean `thinking_chars` and the errored count, and output tokens per engine.
Pair the rows by case id (`jq '.cases[] | {id, latency_s, output_tokens, thinking_chars}'` on
each report) for the cost side. The budget should land between off and on in cost; say
whether it keeps the quality of on. With 63 cases the intervals will be wide. Say which
differences you would act on and which you would not.

## Stretch goal

Think only when it pays. Build a router that answers with thinking off and escalates to
thinking on when the first answer is weak (a refusal on a question with good retrieval
scores, a citation the output guard dropped, or an `hx-`-shaped question). Run it on
`golden-hard` as `-x lab61-hard-routed`, and diff it against always-off and always-on for
quality and against always-on for latency. Then repeat the main comparison on `qwen3:1.7b`.
Does thinking close the gap to the 4B model without thinking, and at what cost in seconds per
answer?

## Checkpoint questions

1. `SLOP_REASONING=on` with the default chat model gives the same scores as off. Give two
   different reasons this could happen, and for each, the one field of a run that tells
   them apart.
2. Thinking on raised faithfulness on `hx-` cases and lowered `refusal_correct` on `hn-`
   cases. What is the mechanism behind each, and what would you ship: one mode, a router, or
   a budget?
3. The `chain` run with thinking on shows nearly the same `output_tokens` as with it off, but
   twice the latency. Where did the time go, why do the counts not show it, and how did your
   write-up measure it instead?

---

Solution notes: [solutions/61-reasoning-mode-control.md](solutions/61-reasoning-mode-control.md). Open them only after attempting the lab.
