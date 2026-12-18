# Reasoning models: thinking modes, budgets, and what thinking costs on a small local model

## The concept

A reasoning model writes a stretch of working before its answer: it restates the question,
tries an approach, checks it, and only then commits. The working is ordinary generated text,
usually wrapped in `<think>` ... `</think>`, and the model was trained to produce it, by
reinforcement learning on tasks with checkable answers (maths, code) or by distillation from
a larger model that was. Spending more tokens at inference time buys accuracy on problems
that need several dependent steps. It buys little on lookups, and it always costs latency.

**Three kinds of model.** A *hybrid* model has one set of weights that can answer either way,
switched by the chat template. The original Qwen3 release (`qwen3:0.6b` to `qwen3:32b` in
Ollama, including `qwen3:1.7b`, `qwen3:8b` and `qwen3:4b-q4_K_M`) is hybrid and thinks unless
told not to. Plain `qwen3:4b` resolves to the thinking-only 2507 build, so check with
`ollama show`: a 2507 build lists its `Thinking` or `Instruct` finetune in the model info. A
*thinking-only* model always thinks: DeepSeek-R1 and its distills, and Qwen3's 2507
thinking builds (`qwen3:4b-thinking-2507-q4_K_M`). A *non-thinking* model never does: the
2507 instruct builds, including `qwen3:4b-instruct`, the base of this repository's default
chat model. Some models offer *levels* instead of a switch: gpt-oss takes low, medium and
high, and OpenAI's hosted reasoning models take a `reasoning_effort`.

**How the thinking travels.** Servers split the thinking from the answer so the client does
not have to parse tags. Ollama's native `/api/chat` returns it as `message.thinking` beside
`message.content`; its OpenAI-compatible `/v1/chat/completions` returns it as a `reasoning`
field on the message. DeepSeek's API and LiteLLM call it `reasoning_content`. OpenAI's hosted
reasoning models do not return it at all: the tokens are counted in
`usage.completion_tokens_details.reasoning_tokens` and billed, and only a summary can be
requested. Anthropic returns `thinking` content blocks; Gemini returns thought parts. Whether
the thinking goes back to the model on the next call of a tool cycle is a separate choice,
measured in [the agent loop by hand](agent-loop.md#reasoning-across-tool-turns).

**How it is controlled.** Four kinds of control exist, and a provider offers some of them:

- **On or off.** Ollama's `think` field (`true` or `false`), which Ollama turns into the
  template's switch (for Qwen3, the `enable_thinking` flag of its chat template). vLLM takes
  the same flag as `chat_template_kwargs={"enable_thinking": false}`, and llama.cpp's
  `llama-server` has `--reasoning-budget 0` to disable it.
- **A soft switch in the prompt.** Qwen3's hybrid models were trained to obey `/think` and
  `/no_think` at the end of a user turn. It only works if nothing else decides first: through
  Ollama, the API flag wins (see Common mistakes).
- **A level.** `think: "low" | "medium" | "high"` for models trained with levels (gpt-oss);
  `reasoning_effort` on OpenAI-compatible APIs. A model without levels treats any level as on.
- **A budget in tokens.** Anthropic's extended thinking takes `budget_tokens`; Gemini takes a
  thinking budget. Qwen3 has no native budget. The technique its authors describe is *stop
  and continue*: let the model think until it reaches N tokens, stop it, close the thinking
  yourself (a short sentence such as "Considering the limited time, I have to answer now."
  followed by `</think>`), and let it continue from there to write the answer. That takes
  two calls and a raw prompt, because the second call has to resume inside the assistant
  turn. The opposite trick, *budget forcing* (from the s1 paper), suppresses the end of
  thinking and appends "Wait" to make a model think longer.

**What it costs.** Thinking tokens are output tokens. On a hosted API they are billed at the
output rate. On a local GPU they are decode steps, and decode speed is set by memory bandwidth,
so each token costs the same as an answer token. The default 4B chat model decodes at about
144 tokens/s, so a thousand tokens of thinking is about seven seconds per call before the answer
starts. Thinking also fills the KV cache: the context has to hold the prompt, the thinking and
the answer. Hybrid Qwen3 overthinks easy questions. Asked "What is 17 * 23? Answer with the
number only." with thinking on, `qwen3:1.7b` (about 290 tokens/s) spent 960 to 1,730 tokens
over two seeds, recomputed the product by three methods, and then ignored "the number only".
With thinking off it answered "391" in four tokens.

**Where it helps.** Multi-step problems where an intermediate result feeds the next step:
arithmetic, logic, planning a sequence of tool calls, reconciling two sources that disagree,
and comparisons that need both sides held at once. **Where it does not.** Single-fact
lookups, extraction, classification and anything whose quality is limited by retrieval
rather than by reasoning. A model that thinks about documents it was not given still has not
been given them. Small models gain less from thinking than large ones: the working is only
as good as the model doing it, and a 4B model's thinking often repeats itself or talks itself
out of a right first answer.

## Where this repo uses it

**One setting, every engine.** `SLOP_REASONING` (`Settings.reasoning` in
`src/slop_academy/config.py`, type `Reasoning`) is the thinking mode the five engines ask the
chat model for: `off` (the default), `on`, `low`, `medium`, `high`, or `unset`, which sends no
flag so the model's own default applies. Each model factory in `src/slop_academy/llm.py`
takes a `reasoning` argument and turns it into its path's option, and every engine passes
`reasoning=self.settings.reasoning` when it builds its model:

| Mode | LangChain (`chain`, `langgraph`, `lc-agent`): `ChatOllama(reasoning=...)`, sent as `think` to `/api/chat` | PydanticAI: `openai_reasoning_effort`, sent as `reasoning_effort` to `/v1` | ADK: `LiteLlm(think=...)`, sent as `think` to `/api/chat` |
|---|---|---|---|
| `off` | `false` | `"none"` | `false` |
| `on` | `true` | `"medium"` (the field has no plain on) | `true` |
| `low`, `medium`, `high` | the level | the level | the level |
| `unset` | not sent | not sent | not sent |

The mapping lives in two functions, `src/slop_academy/llm.py:ollama_think` and
`src/slop_academy/llm.py:openai_reasoning_effort`. A factory's `reasoning` defaults to
`"off"`, and only the engines pass the setting, so the eval judge (`./slop eval run`), the
screener's question writer and grader, `./slop eval synth` and `./slop explain` keep thinking off
whatever `SLOP_REASONING` says. A comparison of modes is then graded by the same judge. On a
cloud or OpenAI-compatible model the setting does not reach the model. The factory logs
`llm.settings_ignored` with the mode instead of dropping it silently.

**The thinking is kept.** Each engine reads the thinking its model returned and adds it to
the run with `src/slop_academy/engines/common.py:RunState.note_thinking`, one entry per model
call that thought. The result carries the entries as `EngineResult.thinking` (in
`src/slop_academy/schemas.py:EngineResult`), screened like the answer: PII is redacted, and a
run whose thinking restates the system prompt's canary is blocked (a failed run keeps its
error status) and keeps none of it. Each engine reads it this way:

- LangChain engines read `additional_kwargs["reasoning_content"]` with
  `src/slop_academy/llm.py:thinking_from_langchain`. ChatOllama (`langchain-ollama` (1.1.0))
  fills it only when its own `reasoning` is set, so with `unset` the text is lost even though
  the model thought.
- The PydanticAI engine reads the `ThinkingPart`s that `pydantic-ai-slim` (2.70.0) builds
  from the `/v1` reply's `reasoning` field (`src/slop_academy/engines/pydantic_ai.py:_note_prompts`).
- The ADK engine reads the parts marked `thought=True`, which `google-adk` (2.14.1) builds from
  LiteLLM's `reasoning_content`, in its `after_model_callback`
  (`src/slop_academy/engines/adk/agent.py:_thinking_text`). `_response_text()` already skipped
  those parts, so a thought is never parsed as the answer.

**Where it shows.** `./slop ask` adds `thinking N chars` to its summary line and `--json`
prints the entries. Every eval row records `thinking_chars` next to `output_tokens` and
`latency_s` (`src/slop_academy/evals/runner.py:_summary_row`). The `engine.answer` span
carries `reasoning`, `output_tokens`, `thinking_calls`, `thinking_chars` and the thinking
itself, PII-redacted like everything else on the app's spans
(`src/slop_academy/engines/base.py:_traced`). The frameworks' own LLM spans record the
thinking too, as part of each reply; a span processor redacts PII in it before export
(`src/slop_academy/tracing.py:_framework_pii_redactor`). `reasoning` is one of the settings an
experiment record keeps (`src/slop_academy/evals/experiments.py:SETTING_KEYS`), so `./slop eval
diff` names it when two runs differ in it.

**Token counts.** Ollama reports no separate count for thinking, and what `output_tokens`
holds depends on the request. Without a `format`, `eval_count` (native) and
`completion_tokens` (`/v1`) count thinking and answer together. With a `format` (a JSON
schema), Ollama 0.32 counted only the constrained answer: a reply with 1,436 characters of
thinking and a 38-character JSON answer came back with `eval_count` 14. Which calls send a
schema depends on the engine: every call of `chain` and `langgraph` (`with_structured_output(...,
method="json_schema")`), the final structuring call of `lc-agent`, and the `pydantic-ai`
structuring agent (`NativeOutput`); tool-calling turns do not. So `output_tokens` undercounts
thinking by an amount that differs per engine, and `thinking_chars` is the number that is
comparable across all five. Characters per token vary with the text: Qwen3's thinking measured
about 2.3 on arithmetic (digits are single tokens) and about 4 on English prose, so divide by
4 for a first estimate on these questions and use the model's tokenizer for the real count.
Latency counts everything either way.

**A model that cannot think.** Asking a model without the thinking capability to think is a
400 from Ollama (`"<model>" does not support thinking`), which
`src/slop_academy/llm.py:classify_error` turns into a `ConfigError` naming `SLOP_REASONING`.
The default chat model is the trap the error does not catch: `qwen3:4b-instruct` lists
`thinking` among its capabilities (it shares the Qwen3 template), accepts `think: true`, and
never thinks. Lab [61](../labs/61-reasoning-mode-control.md) swaps in a hybrid model for that
reason.

## Trade-offs and alternatives

- **Thinking or a bigger model.** Thinking spends time per call and keeps the weights small;
  a bigger model spends VRAM once. Inside a 5 GB budget the bigger model may not exist (the
  8B does not fit fully on the GPU, see the [VRAM page](vram-budget.md)), so thinking is the
  only way to spend more compute on a hard question. It is also worth checking whether the
  hard question is hard because of retrieval: no amount of thinking recovers a chunk that was
  not retrieved.
- **The flag, the template or the prompt.** The API flag (`think`, `enable_thinking`,
  `reasoning_effort`) is explicit and visible in the request log. The soft switch in the
  prompt can be set per question by anyone who writes prompts, but a server or template
  that sets the flag overrides it, and it only exists on models trained for it. Prefer the
  flag and test the switch before you rely on it.
- **One mode for everything, or a mode per route.** Thinking on for the multi-hop and
  comparison questions and off for lookups is a router, with the same problem as routing
  between models: the signal (question shape, retrieval scores, a first answer's refusal) has
  to be available before the expensive path runs. A cascade (answer without thinking, think
  only when the citation check or a refusal says the first answer is weak) needs no
  classifier and pays twice on escalated questions. The [cost and routing
  page](cost-and-routing.md) has both designs.
- **A hard cap or a budget.** Capping output tokens (`num_predict` on Ollama, `max_tokens` on
  `/v1`) bounds the cost but cuts wherever the cap falls, usually inside the thinking, and
  leaves no answer. Stop-and-continue bounds the thinking and still gets an answer, at the
  price of a second call and a raw prompt in the model's own template. A level is the
  cheapest control when the model has levels, and does nothing when it does not.
- **Visible or hidden thinking.** Visible thinking is the best debugging aid a model gives
  you, and it is also text a user did not ask for. It can quote the context, and it is not
  guaranteed to be the actual reason for the answer. Keep it in traces and reports, decide
  deliberately whether to show it in a product, and do not treat it as an explanation a
  reviewer can trust.
- **Structured output with thinking.** With a separating server (Ollama, vLLM's reasoning
  parser) the answer field still carries clean JSON. Without one, the `<think>` block lands
  in the content and breaks the parser. The engines here rely on the separation and never
  parse thinking.

## Common mistakes

- **Turning thinking on for a model that does not think.** The default chat model is a
  non-thinking build. `SLOP_REASONING=on` with it raises no error, sends `think: true`, and
  produces exactly the same answers, so a "no difference" result means nothing. Check that
  `thinking_chars` is above zero before you compare anything.
- **Leaving the output cap where it was.** `langchain_chat_model()` sets `num_predict=2048`,
  sized for answers. Thinking counts against it. With a cap of 1,024 tokens, `qwen3:1.7b`
  thought for all 1,024 and returned empty content, which reaches an engine as a schema
  failure, not as "the model ran out of tokens". Look at every cap on generated tokens on
  every path before blaming the model.
- **Thinking at near-greedy temperature.** Qwen's model cards recommend temperature 0.6,
  top-p 0.95 and top-k 20 in thinking mode, 0.7 and 0.8 without, and warn that greedy
  decoding in thinking mode can loop. `SLOP_TEMPERATURE` defaults to 0.1 for every engine. A
  comparison of modes at 0.1 measures thinking at a temperature its authors advise against.
  State it, or run both settings. What each sampling knob does, and which engine path sends
  top-p, top-k and a seed, is in [tokens, sampling and logprobs](tokens-and-sampling.md).
- **Trusting the soft switch through Ollama.** With no `think` field, `/no_think` at the end
  of the question still produced 2,700 characters of thinking from `qwen3:1.7b`, and with
  `think: false`, `/think` produced none. Ollama renders the template from the flag (or the
  model's default), so the prompt text does not decide. Measure it on the server and model
  you run.
- **Expecting levels to mean something on Qwen3.** `think: "low"` and `think: "high"` both
  turn thinking on for a model without levels. The two runs differ only by sampling noise.
- **Reading `output_tokens` as answer length, or as thinking plus answer.** Without a
  `format` it includes the thinking, so a mode that "doubles output tokens" may have left the
  answers the same length and spent the rest thinking. With a `format` (the `chain` and
  `langgraph` engines) Ollama counted only the answer, so the same mode can look free.
  Report `thinking_chars` and latency next to output tokens, and compare token counts only
  between runs of the same engine.
- **Changing the judge with the model.** `./slop eval run --model` keeps the configured judge,
  which is then a second model resident next to the first. With two 4B models that is about
  7.8 GB, over a 5 GB budget. Point `SLOP_CHAT_MODEL` at the thinking model instead: the
  judge then uses the same weights with thinking off, and stays the same across every mode
  you compare.
- **Losing the text with `unset`.** ChatOllama keeps `reasoning_content` only when its own
  `reasoning` is set. With `unset` the LangChain engines record no thinking even though the
  tokens were spent, while the PydanticAI and ADK engines still record it. Compare
  `thinking_chars` across engines only for `on` or a level.
- **Forgetting the context window.** A 3,000-token prompt and 2,000 tokens of thinking leave
  3,000 of an 8,192 context for the answer and any retries. A retry sends the failed reply
  back, so a thinking model's retries grow faster than a non-thinking model's.

## How to debug it

- **Does the model think at all?** `ollama show <model>` lists capabilities, but the 2507
  instruct builds list `thinking` too, so ask directly:
  `curl -s localhost:11434/api/chat -d '{"model": "<model>", "messages": [{"role": "user", "content": "What is 17 * 23?"}], "think": true, "stream": false}' | jq '.message | {thinking: (.thinking // "" | length), content}'`.
  Interactively, `ollama run <model> --think=true` (or `--think=false`, and `--hidethinking`
  to keep the thinking off the terminal).
- **What did one run think?** `./slop ask --json "<question>" | jq '{status, out: .usage.output_tokens, thinking: [.thinking[] | length]}'`,
  and `jq -r '.thinking[0]'` for the text itself.
- **Where did a run's time go?** The eval report's rows:
  `jq '.cases[] | {id, status, latency_s, output_tokens, thinking_chars}' <report.json>`.
  Pair two runs by `id` to see which cases paid for thinking and which gained from it.
- **What did the request carry?** `./slop --debug` logs each HTTP call's URL and status, not
  its body. To see the body, install a transport that prints `request.content` with
  `model_transport()` in `src/slop_academy/llm.py` (the LangChain and PydanticAI paths; lab
  [51](../labs/51-record-and-replay.md) builds a recorder on it), or replay the call with
  `curl`. With `SLOP_TRACING=phoenix` (`make phoenix-up`), read the `engine.answer` span's
  `reasoning` and `thinking_*` attributes against the framework's LLM span under it.
- **An empty answer or a schema failure with thinking on.** Compare `output_tokens` with the
  path's cap. A call that stopped exactly at the cap hit it. Raise the cap or budget the
  thinking.
- **A mode that seems to change nothing.** Check `thinking_chars` (zero means the model did
  not think), then the request body (did the flag go out?), then the model (is it a hybrid
  build?).

## In production

- **Hosted reasoning models bill thinking you cannot see.** OpenAI counts reasoning tokens in
  usage and returns none of them; Anthropic and Gemini return thinking (or a summary) and bill
  it. Budget per request (`budget_tokens`, a thinking budget, `reasoning_effort`) and alert on
  output-token drift. A provider update that thinks longer is a price change.
- **Latency SLOs.** Time to first answer token includes all of the thinking. Stream the
  thinking (or a progress indicator) if users wait on it, and set the budget from the latency
  target, not from the quality curve alone.
- **Route by need.** Most traffic is lookups. Thinking for every request is the expensive
  default. Measure where it pays on your own eval set, then route.
- **Treat thinking as sensitive output.** It can repeat retrieved text, user data and system
  prompt content that the output guard would have caught in the answer. Keep it out of
  user-facing logs, redact it on traces, and decide on retention like any other model output.
- **Pin the mode with the model.** The mode is part of the model configuration: record it on
  every experiment and every deployment, as `reasoning` is recorded here, since the same
  weights behave like two different models.

## Questions you should be able to answer

- **What is the difference between a hybrid, a thinking-only and a non-thinking model, and
  which is the default chat model here?** A hybrid model (original Qwen3, `qwen3:4b-q4_K_M`) switches
  thinking on or off through its chat template; a thinking-only model (DeepSeek-R1 distills,
  Qwen3 thinking-2507) always thinks; a non-thinking model (Qwen3 instruct-2507) never does.
  The default chat model is built on `qwen3:4b-instruct`, a non-thinking 2507 build.
- **What does `SLOP_REASONING=on` send on each framework path?** `think: true` to Ollama's
  `/api/chat` from ChatOllama (`chain`, `langgraph`, `lc-agent`) and from LiteLLM (`adk`), and
  `reasoning_effort: "medium"` to `/v1/chat/completions` from PydanticAI, because that field
  has no plain on and Ollama turns any level into `think`.
- **Why does the eval judge not think when `SLOP_REASONING=on`?** The factories default to
  `"off"` and only the engines pass the setting, so a comparison of modes is graded by the
  same judge in the same mode.
- **Why can `SLOP_REASONING=on` with the default chat model show no difference at all?** The
  2507 instruct build never thinks. It lists the capability and accepts the flag, so nothing
  errors, and `thinking_chars` stays at zero. The comparison needs a hybrid model such as
  `qwen3:4b-q4_K_M`.
- **Where is the thinking in Ollama's replies, and where does this repository keep it?**
  `message.thinking` on `/api/chat`, `reasoning` on `/v1`. The engines record it per call
  with `RunState.note_thinking` into `EngineResult.thinking`; eval rows keep
  `thinking_chars`, and the `engine.answer` span keeps the redacted text and its counts.
- **How many of a run's output tokens were thinking?** Ollama does not say. Without a
  `format`, `eval_count` and `completion_tokens` include both; with a JSON-schema `format`
  (the `chain` and `langgraph` engines) Ollama 0.32 counted the answer only. Estimate from
  `thinking_chars` (about 4 characters per token for English prose, fewer for arithmetic) or
  count with the model's tokenizer, and compare token counts only within one engine.
- **A thinking run returns empty content and fails schema validation. What is the likely
  cause?** The output cap (`num_predict`, 2048 on the LangChain path) ran out during the
  thinking, so no answer was written. `output_tokens` at the cap confirms it.
- **What is stop-and-continue, and why does it need two calls?** A thinking budget for models
  without one: generate thinking up to N tokens, stop, close the thinking with a short
  transition and `</think>`, then let the model continue to the answer. The second call has to
  resume inside the same assistant turn, which needs the raw prompt in the model's template
  (Ollama's `/api/generate` with `raw: true`) rather than a new chat turn.
- **Does `/no_think` in the question turn thinking off through Ollama?** Not reliably: Ollama
  renders the template from the `think` flag or the model's default, and a measured `qwen3:1.7b`
  run with no flag thought anyway. Use the flag.
- **On which golden-hard cases would you expect thinking to help, and on which not?**
  Comparisons (`hx-`) and multi-hop questions (`hm-`) when both sources were retrieved, since
  the model has to combine them. Not on questions whose sources were never retrieved, and not
  much on single-fact lookups. On should-refuse cases (`hn-`) thinking can talk a small model
  into an answer from outside knowledge, so watch `refusal_correct`.
- **Why compare modes with `SLOP_CHAT_MODEL` rather than `./slop eval run --model`?** `--model`
  keeps the configured judge, a second 4B model resident next to the thinking one, over a
  5 GB budget. Setting the chat model makes the judge the same weights with thinking off, one
  model in VRAM.
- **Why does thinking need redacting on the spans when the question does not?** The question
  the model saw was already redacted, but the thinking can quote retrieved text, and the
  frameworks record it on their LLM spans before any guard has read it. The `engine.answer`
  span carries the result's redacted copy, and a span processor
  (`src/slop_academy/tracing.py:_framework_pii_redactor`) redacts PII on the framework spans
  before export. Thinking that restates the system prompt is dropped from the result but
  not from the framework spans, whose input is that same prompt.
