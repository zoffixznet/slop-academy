# Lab 32: a cost model: token accounting, projected spend and a budget guard

## Goal

Know what a run costs before you start it and stop it when it costs more than you allowed.
Account for every token a run spends (the engine's calls, its retries, the judge), roll the
counts up per run and per named experiment, project the spend of a run onto every model in
the committed price table, and add a budget guard to `./slop eval run` that refuses a run
whose projection is over a limit and stops one whose actual spend crosses it. Show the
accounting is right by checking the totals against an independent count.

## Before you start

- [Cost and routing](../field-guide/cost-and-routing.md): "Where this repo uses it" for the
  counters, the price table and the guards that already exist, "What labs 27, 32 and 34 add",
  and in "Common mistakes" the entries "Leaving the judge out", "Paths that report nothing
  count as zero", "Pricing a mixed run at one rate" and "A price table without a date".
- [LLM evals](../field-guide/evals.md): "Report and baseline" and "Experiment records,
  `./slop eval list` and `./slop eval diff`" for where the counts you roll up are stored, and in
  "Common mistakes" the entry "A crashed case dropping out of the means" (what a stopped run
  does to every mean).
- [Tracing with OpenTelemetry](../field-guide/tracing.md): "How to read a trace" for the
  token attributes per span, and in "Common mistakes" the entries "Counting a nested LLM
  call twice" and "Trusting the engine's counters over the trace", the two ways a token
  total goes wrong.
- [Running local models on a VRAM budget](../field-guide/vram-budget.md), "In production":
  what replaces the budget when the model is billed per token.
- Reading guides: [LiteLLM](../field-guide/reading-the-source/litellm.md), item 12
  (`cost_calculator.py`, a price table in library form; question 5 is about a cost of zero);
  [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md), item 10 (`RunUsage`, what
  the judge agent returns and the evaluator drops);
  [pydantic-evals](../field-guide/reading-the-source/pydantic-evals.md), item 3
  (`EvaluationReason`, the way a number leaves an evaluator).
- Failure modes [12, latency outliers](../field-guide/failure-modes.md#12-latency-outliers)
  (`output_tokens` and `retries` as the cost drivers) and
  [13, transient model-server errors](../field-guide/failure-modes.md#13-transient-model-server-errors)
  (crashed rows, which a budget stop also produces).
- [Review exercise 05](../exercises/review/05-concurrent-eval-cases.md): a change to the
  runner's case loop, the code your hook sits in.
- [Design exercise 06](../exercises/design/06-serving-on-a-fixed-gpu.md): cost-bounded
  serving, the question this lab's numbers answer.
- Design rationale: [named experiments](../design-rationale.md#named-experiments) (what the
  record holds and why the roll-up keys on the name) and
  [pydantic-evals with intervals and paired diffs](../design-rationale.md#pydantic-evals-with-intervals-and-paired-diffs).
- Related labs: [18](18-production-concerns.md) adds the cost column this accounting feeds,
  [17](17-provider-swap.md) is where a cloud key comes from, and
  [34](34-model-routing.md) and [12](12-vram-budget-bigger-model.md) produce the runs worth
  pricing.

## Background

Engines already count tokens: every model call adds to `Usage.input_tokens` and
`Usage.output_tokens` (`src/slop_academy/schemas.py`), through `usage_from_langchain()` in
`src/slop_academy/llm.py` for the LangChain-based engines, PydanticAI's `usage` in
`src/slop_academy/engines/pydantic_ai.py` and the response's `usage_metadata` in
`src/slop_academy/engines/adk/agent.py`. Eval rows carry `input_tokens` and `output_tokens`,
and `aggregate()` in `src/slop_academy/evals/runner.py` sums them into `total_tokens`. Paths
that report no counts leave them `None`. The report's cost columns are latency and call
counts; nothing turns tokens into money. Each row and the
summary also say which chat model answered (`model` per row, `models` in the summary), so a
run that mixes models can be priced per row.

What is not counted: the judge (`JudgeEvaluator` in `src/slop_academy/evals/judge.py` runs a
PydanticAI agent per case and drops its `usage`), the optional guard classifier
(`SafetyClassifier` in `src/slop_academy/guardrails/policy.py` posts to Ollama's `/api/chat`
itself), the query embeddings, and
`./slop eval synth`. With a cloud judge the judge is most of the bill.

`evals/prices.yaml` is a committed table of list prices per million tokens, keyed by
`provider:model` (with `ollama:*` at zero), with the date the numbers were copied and the
pricing page each provider's numbers came from. `load_prices()` in
`src/slop_academy/evals/prices.py` reads and validates it, and `PriceTable.price_for(model)`
returns a model's `Price` or `None` when the table does not know it.

`run_eval(..., case_hook=...)` takes an object with `before_case(case_id, question)` and
`after_case(case_id, result)` (`CaseHook` in the same runner module). Both run inside the
case: an exception from either ends that case as a crashed row with the exception's message,
and the run goes on to the next case. Named experiments (`-x`, `--note`) write an
`experiment.json` next to each report (`src/slop_academy/evals/experiments.py`), and
`./slop eval list` reads them back through `list_eval_runs()` in `src/slop_academy/services.py`.
Lab 18 adds a cost column; this lab builds the accounting and the guard that column needs.

## Where to work

- A new module next to the runner in `src/slop_academy/evals/` (a `cost.py`): cost of a row
  from its tokens and model, a run total, a per-experiment roll-up over the runs that share a name, and a
  projection of a run's token counts onto other models.
- `src/slop_academy/evals/judge.py`: get the judge's token usage onto the row (the agent run
  returns it; `EvaluationReason` and the evaluator's return value are the ways out of an
  evaluator).
- `src/slop_academy/cli.py` (`eval_run`): a `--budget` option (or a setting), the pre-flight
  projection and the `case_hook` that enforces it; a new `SlopError` subclass in
  `src/slop_academy/errors.py` with its own exit code for a refused run.
- `src/slop_academy/evals/report.py`: cost lines in the run report; `./slop eval list` or a new
  `./slop eval cost` command for the per-experiment view.
- `src/slop_academy/config.py` and `SETTING_KEYS` in `src/slop_academy/evals/experiments.py`
  for any new setting, so the experiment record shows the budget a run ran under.
- `tests/test_lab_hooks_31_34.py` shows the hook and the price table in tests; add yours next
  to them with the fake models from `tests/fakes.py` (`ai()` reports 100 input and 20 output
  tokens per call, which makes expected totals easy to write down).

## Hints

- Decide what `None` means before writing any arithmetic. A row with no token counts has an
  unknown cost, not a zero one, and a total over rows with unknowns is a lower bound. Say so
  in the output; a cost report that silently treats unknown as free will be trusted wrongly.
- Count before you price. First make the token totals right (engine plus judge, retries
  included), then multiply. Check the engine's counts against the server's own: Ollama
  returns `prompt_eval_count` and `eval_count` per response, and its log shows them. Find out
  whether a repeated prompt prefix is counted again on every call or served from the cache,
  and what a cloud provider would bill for the same prefix.
- A projection onto another model reuses this model's token counts, but tokenizers differ:
  the same prompt is a different number of tokens to Qwen, Gemini, Claude and GPT. Either
  label the projection as an estimate with that caveat, or calibrate a ratio per provider
  from a handful of prompts counted with the provider's own token-counting endpoint or
  tokenizer, and record which you did. Output length differs between models too; a
  projection from one model's answers is a floor for a wordier one.
- A pre-flight projection needs an expected cost per case. A previous run of the same
  experiment on the same dataset is the best source (mean tokens per case times the case
  count, priced for the run's chat and judge models); with no previous run, refuse to guess
  or fall back to a stated per-case allowance.
- The in-flight guard sees the engine's tokens in `after_case`, but the judge runs after the
  hook. Account for the judge one case late, or reserve its expected cost per case in
  `before_case`. Decide what the rows after a stop look like: crashed rows with "budget
  exceeded" count as errors and drag every mean down, so a stopped run must not be diffable
  against a full baseline as if it were complete. Mark it in the report and in the experiment
  record.
- Keep the price table honest: the `as_of` date goes with the numbers, and a projection
  prints the date of the prices it used.

## Eval command

```sh
./slop eval run -e langgraph -n 30 -x lab32-accounting --note "engine and judge tokens"
./slop eval cost lab32-accounting                     # the command you add, or eval list
./slop eval cost lab32-accounting --project google:gemini-2.5-flash \
    --project anthropic:claude-haiku-4-5 --project openai:gpt-5-mini
./slop eval run -e langgraph -n 30 --budget 0.05 -x lab32-guard --note "pre-flight refusal"
SLOP_JUDGE_MODEL=google:gemini-2.5-flash ./slop eval run -e chain -n 30 --budget 0.02 \
    -x lab32-guard-cloud --note "stopped in flight"
./slop eval history -p lab32-
```

(The command and option names are yours.) Success is a table per experiment: tokens in and
out for the engine and the judge separately, the run's own cost and its projection onto each
priced model with the price table's date; the engine token totals agreeing with the Ollama
server's counts for the same run; a refused run that exits with your error's exit code before
any model call; and, if you have a cloud key, a stopped run whose spend at the stop is within
one case's cost of the limit, with its report marked as stopped.

## Stretch goal

Model the local side too: measure the energy a local run uses (GPU power from `nvidia-smi
--query-gpu=power.draw` sampled during the run, times its duration) and add an electricity
price as a setting, so `ollama:*` gets a real per-run cost and the projection can answer
"at what volume does the cloud model become cheaper than the local one?". Then use the cost
per case as a metric in `./slop eval diff`, so a change that keeps quality but doubles the
judge's tokens shows up as a regression.

## Checkpoint questions

1. A run has 30 rows, four with `input_tokens` of `None`. What is the run's cost, what is
   that number a bound on, and what must the report say next to it?
2. The judge runs after `after_case`. What are the two ways to keep an in-flight budget honest
   about it, and what does a stopped run have to carry in its report and experiment record so
   `./slop eval diff` is not fooled?
3. Why is a projection onto another provider's model an estimate even with exact token
   counts, and which two things would you measure to give it a stated error?

---

Solution notes: [solutions/32-cost-model.md](solutions/32-cost-model.md). Open them only after attempting the lab.
