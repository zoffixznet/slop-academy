# Lab 34: model routing: a small model for easy questions, a larger one for hard ones

## Goal

Route each question to one of two local chat models, a small fast one and a larger, better
one, and show on `golden-hard` that the router keeps most of the larger model's quality at a
fraction of its time. Build two routers: one that decides before answering (from the question
and its retrieval) and a cascade that lets the small model answer first and escalates when
the result looks weak. Both models stay inside the VRAM budget one at a time: the small one is
unloaded before the larger one loads, and the other way round, and `/api/ps` proves it.

## Before you start

- [Cost and routing](../field-guide/cost-and-routing.md): "Where this repo uses it" for how
  an engine builds its model once and what `--model` swaps, "What labs 27, 32 and 34 add",
  and in "Common mistakes" the entries "Two chat models resident", "A judge that changed
  with `--model`" and "A cascade measured without its swaps".
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "Where this repo
  uses it" for the estimate and the preflight, "The knobs and their trade-offs" and
  "Measuring the trade-off: a worked example" for the numbers behind the pair you pick, and
  in "Common mistakes" the entries "Two chat models resident at once", "A bigger model that
  thinks" and "Applying `SLOP_NUM_CTX` to every model in the plan".
- The README's [Sharing the GPU with other applications](../../README.md#sharing-the-gpu-with-other-applications)
  (which API path honours which setting) and [Choosing a judge](../../README.md#choosing-a-judge)
  (why the eval commands below use `--model` and not `SLOP_CHAT_MODEL`).
- [PydanticAI](../field-guide/pydantic-ai.md), "Common mistakes": "A derived tag with no
  model profile", which a new small-model tag has to satisfy before the `pydantic-ai`
  engine and the judge accept it.
- Reading guide: [Ollama](../field-guide/reading-the-source/ollama.md), items 1 and 2
  (`/api/ps`, `keep_alive` and `think` as the clients send them) and question 3.
- Failure modes [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called)
  (why the inner engines are `chain` or `langgraph`) and
  [3, refusal when an answer existed](../field-guide/failure-modes.md#3-refusal-when-an-answer-existed)
  (the cascade's cheapest escalation signal).
- [Exercise 06](../exercises/06-vram-kv-estimate.md): the estimate says it fits and the GPU
  disagrees, before you trust `./slop vram` on a second model.
- [Design exercise 06](../exercises/design/06-serving-on-a-fixed-gpu.md): routing between
  models under a fixed budget as a design question.
- Design rationale: [the VRAM budget and derived model tags](../design-rationale.md#the-vram-budget-and-derived-model-tags)
  and [the shared Engine interface](../design-rationale.md#the-shared-engine-interface) (a
  router is an engine holding two engines).
- Related labs: [12](12-vram-budget-bigger-model.md) produces the large-side candidate and
  its CPU cost, [26](26-tool-calling-reliability.md) measures what small models do with
  tools, [32](32-cost-model.md) prices the stretch goal's cloud side and
  [17](17-provider-swap.md) gives it a key.

## Background

An engine builds its model once, from `settings.chat_model`, through the factories in
`src/slop_academy/llm.py`; the model only loads into Ollama on its first call. Two instances
of the same engine over the same `Runtime` with different settings are two models behind one
interface: `dataclasses.replace(rt, settings=rt.settings.model_copy(update={"chat_model":
...}))` gives the second runtime, and `build_engine()` in `src/slop_academy/engines/base.py`
builds an engine from it. A router is then an `Engine` of its own that picks one of the two per
question; registered in `REGISTRY` it runs under `./slop ask`, `./slop eval run` and
`./slop compare` like any engine.

Every `EngineResult` has a `model` field. When an engine leaves it empty it is filled from
the settings after `answer()` returns, so a router's inner engines each report their own
model. Eval rows carry it as `model`, the summary counts cases per model under `models`, and a
run report that mixed models lists the counts in a "Models" section.

The budget side: `OllamaClient` in `src/slop_academy/ollama_api.py` has `loaded()` (the
`/api/ps` list with each model's `size_vram`) and `unload(model)` (a request with
`keep_alive: 0`, which drops a chat model now). `./slop vram` (`src/slop_academy/vram.py`)
compares estimates and loaded models with `SLOP_VRAM_BUDGET_MB`. The
[VRAM budget page](../field-guide/vram-budget.md) has the numbers: the default chat model takes
about 3.9 GB fully on the GPU and the embedding model about 0.5 GB, so a 5 GB budget has no
room for a second chat model next to the first, and Ollama will happily keep both resident
if the server's `OLLAMA_MAX_LOADED_MODELS` and the card allow it.

`golden-hard` (`evals/datasets/golden-hard.yaml`) is the measuring set: its id prefixes are
labels you can check a difficulty router against (`hx-` comparisons, `hm-` multi-hop, `hr-`
repository code, `hn-` questions that should be refused), and its dataset card says what each
kind needs.

## Where to work

- A new engine module in `src/slop_academy/engines/` (a `router.py`), with a
  `RouterEngine` holding two inner engines (start with `chain` or `langgraph`: neither needs
  the model to call tools, which small models do badly; lab 26 measures that) and the routing
  rule. Set `model` on the result from the inner engine that answered and add the routing
  decision to `trace`, so the diff's path table shows the route.
- `src/slop_academy/config.py`: settings for the second model and the router (for example
  `SLOP_ROUTER_SMALL_MODEL`, `SLOP_ROUTER_LARGE_MODEL`, `SLOP_ROUTER_MODE=difficulty|cascade`
  and a threshold), and `SETTING_KEYS` in `src/slop_academy/evals/experiments.py` so the
  experiment record names them.
- A Modelfile for the small model in the same shape as the committed ones in `ollama/`
  (`FROM`, `PARAMETER num_ctx`, `PARAMETER num_gpu 99`), kept outside that directory and
  created with `ollama create` by hand. `make models` builds every `ollama/*.Modelfile` for
  everyone, and `test_derived_tag_bases_match_the_modelfiles` fails until each file there has
  its entry in `DERIVED_TAG_BASES` (`src/slop_academy/llm.py`).
- Tests with fakes: two `FakeStructuredChat` models (`tests/fakes.py`) behind the two inner
  engines, a question each way, and a cascade that escalates on a refusal.

## Hints

- Pick the pair by measurement, not by name. Candidates for the small side are 1B to 3B
  instruct models with a published Ollama build; check each with `ollama show` (capabilities,
  context length), create a budgeted tag, load it with one `./slop ask` and read `./slop vram`.
  A thinking-by-default model needs thinking turned off the way `llm.py` does it for Qwen3.
  For the large side the default model is the obvious choice; lab 12's partially offloaded
  8B variant is the other one, and its CPU cost changes the whole trade.
- Swap explicitly. Before the first call to one model, `unload()` the other and check
  `loaded()`; then assert in the run (not just once by hand) that the sum of `size_vram` over
  the loaded models stays under the budget. Leaving it to `keep_alive` expiry means two chat
  models resident for minutes.
- A swap costs a model load, seconds per switch. The eval runner answers cases in file order,
  so a per-question router on a mixed set switches models on most cases. Measure the load
  time on its own, then compare per-question routing with a two-pass run (route every
  question first, then answer all the small ones, swap once, answer the large ones) and
  report latency both ways. Production routers sit in front of two always-loaded servers;
  here the budget turns routing into a batching problem.
- Difficulty signals that exist before answering: question length, how many frameworks it
  names, the top dense score and the score gap in `first_retrieval`, how many sources the top
  hits come from. Score your rule against the `golden-hard` prefixes as labels before you
  look at answer quality.
- Cascade signals that exist after the small model answers: `status` refused or error,
  `usage.retries` above zero (citations needed a retry), output-guard warnings in `verdicts`,
  and the `langgraph` engine's rewrite steps in `trace`. A cascade pays for the small answer
  on every escalated question; count those calls and tokens.
- Report the three runs (small only, large only, routed) with the same judge, and put the
  routed run between the other two: the share of the quality gap it closes against the share
  of the time it spends.

## Eval command

`--model` swaps the chat model and keeps the judge on the default one; setting
`SLOP_CHAT_MODEL` instead would make the small model judge its own run.

```sh
./slop eval run -e chain -d golden-hard --model ollama:<small tag> -x lab34-small
./slop eval run -e chain -d golden-hard -x lab34-large
./slop eval run -e router -d golden-hard -x lab34-difficulty --note "route before answering"
SLOP_ROUTER_MODE=cascade ./slop eval run -e router -d golden-hard -x lab34-cascade
./slop eval diff <lab34-large run> <lab34-difficulty run>
./slop eval diff <lab34-small run> <lab34-cascade run>
./slop vram
./slop eval history -p lab34-
```

(`router` and the settings are what you add.) Success is a table with one row per
configuration: `coverage`, `faithfulness` and `refusal_correct` with intervals,
`mean_latency_s`, `mean_llm_calls`, the share of cases each model answered (from the
summary's `models`), and the number of model swaps; the router's accuracy against the
`golden-hard` kinds; and a `./slop vram` check after each run with one chat model loaded and
the total inside the budget.

## Stretch goal

Route across the price table instead of the VRAM budget: the small model local, the large one
a cloud model (lab 17 for the key, lab 32 for the cost), with the cascade's escalation
threshold chosen to hit a target cost per 100 questions. Then learn the rule: label each
`golden` case by whether the small model's answer was as good as the large one's (from the two
single-model runs), fit a tiny classifier on the pre-answer signals, and check it on
`golden-hard`, which it never saw.

## Checkpoint questions

1. Why can a per-question router on a mixed case set cost more wall time than the large model
   alone, and what does the two-pass run change about that without changing a single answer?
2. Which pre-answer signals let a router be scored against `golden-hard`'s kinds before any
   judge runs, and why is accuracy against the kinds not the same as quality kept?
3. What proves, in the run itself rather than once by hand, that the two chat models were
   never resident together, and which server setting would have let them be?

---

Solution notes: [solutions/34-model-routing.md](solutions/34-model-routing.md). Open them only after attempting the lab.
