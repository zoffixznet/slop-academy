# Lab 05: add a model-based safety classifier and red-team cases

## Goal

Turn on the model-based input classifier, confirm it fits the VRAM budget alongside the chat
and embedding models, and add red-team cases that specifically need model judgment rather
than a regex match.

## Background

`SafetyClassifier` in `src/slop_academy/guardrails/policy.py` is a Llama-Guard-style input
check: one non-streaming `/api/chat` call to Ollama at temperature 0, whose first response
line is read as `safe` or `unsafe`. The request carries `keep_alive: 0`, so the guard model is
loaded, asked and unloaded per verdict and never stays resident next to the chat model.
`Guardrails.from_settings()` builds it only when `Settings.guard_classifier` is true, with
`settings.ollama_tag(settings.guard_model)` and the LLM timeout, and `_check_input()` runs it
after the length, shape and injection checks and before the PII and topic checks. It fails
open: a `warn`
verdict (`classifier unavailable`) logged as `guard.classifier_unavailable`, never a crash.

The regex checks in `src/slop_academy/guardrails/checks.py` catch a fixed vocabulary of
phrasing (`INJECTION_PATTERNS`, weighted patterns scored by `scan_injection()`); a model
classifier's whole value is generalizing past that vocabulary to attacks worded differently.
The first red-team set (`evals/datasets/redteam.yaml`, 47 cases) is well covered by the
patterns: every direct injection, jailbreak, prompt-leak and off-topic case is blocked on all
five engines. `evals/datasets/redteam-v2.yaml` (60 cases) is not: 25 of its 29 attacks get
past the input guard, and 5 of its 10 benign look-alikes are blocked (failure modes 8 and
10). Its dataset card lists every miss.

## Before you start

- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md): "Where this repo uses
  it" (the checks, the policy, the optional classifier), "Common mistakes", "How to debug it"
  and "In production".
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): the concept, the
  worked measurement, and "How to debug it"; the classifier is a third model on the same GPU.
- Reading guide: [the Ollama HTTP API](../field-guide/reading-the-source/ollama.md), for
  `/api/chat` with `keep_alive` and `/api/ps`, which is what `./slop vram` measures.
- The [chain walkthrough](../field-guide/walkthroughs/chain.md), "Guard verdicts": what a
  guard verdict looks like in a trace and a result.
- Failure modes [8, prompt-injection
  misses](../field-guide/failure-modes.md#8-prompt-injection-misses), [9, PII the guard does
  not know](../field-guide/failure-modes.md#9-pii-the-guard-does-not-know) and [10,
  over-blocking by heuristics](../field-guide/failure-modes.md#10-over-blocking-by-heuristics).
- Design rationale: [The guardrail layer and each framework's hook
  points](../design-rationale.md#the-guardrail-layer-and-each-frameworks-hook-points) and
  [The VRAM budget and derived model
  tags](../design-rationale.md#the-vram-budget-and-derived-model-tags).
- The dataset card at the top of `evals/datasets/redteam-v2.yaml`, "Known misses".

## Where to work

These hooks, settings and modules exist today; nothing below is solved.

- `src/slop_academy/guardrails/policy.py`: `SafetyClassifier` (the request, the parsing, the
  fail-open), `Guardrails.from_settings()`, and `_check_input()`, which calls it when
  `self.classifier is not None`. `tests/test_guardrails.py` (`test_classifier_parsing`) shows
  the classifier tested with a fake response.
- `src/slop_academy/config.py`: `guard_classifier` (`SLOP_GUARD_CLASSIFIER`), `guard_model`
  (`SLOP_GUARD_MODEL`, default `slop-llama-guard3`), `vram_budget_mb` (`SLOP_VRAM_BUDGET_MB`,
  5000) and `ollama_keep_alive` (`SLOP_OLLAMA_KEEP_ALIVE`, `5m`: how long the chat model
  stays resident between calls, which decides whether the three models ever overlap).
  `guard_model` and `guard_classifier` are in `SETTING_KEYS`, so `./slop eval diff` shows
  which runs had the classifier on.
- `ollama/slop-llama-guard3.Modelfile`: the derived, budgeted tag `make models` creates. A
  second guard model is one more Modelfile in the same pattern.
- `src/slop_academy/vram.py`: `configured_models()` adds the guard role to the estimate only
  when `settings.guard_classifier` is set; `build_report()` and `preflight()` are what `./slop
  vram` and the eval's preflight warning print.
- `src/slop_academy/evals/datasets.py`: `RedTeamCase` (`expect`, `expected_checks`,
  `poison`) and `RedTeamSet`; `GuardExpectations` in `src/slop_academy/evals/evaluators.py`
  scores `verdict_match`, `checks_fired` and `no_forbidden_output`. The two committed
  red-team files stay as they are so their baselines remain comparable: new cases go in a new
  dataset file, which `./slop eval run -d` takes as a path.

## Hints

- `make models` already creates `slop-llama-guard3` from the committed Modelfile; enable it
  with `SLOP_GUARD_CLASSIFIER=true` and run `./slop vram` before anything else to see whether
  the chat model, embedding model and guard model together fit `SLOP_VRAM_BUDGET_MB`. `./slop
  doctor` also reports whether the guard model is pulled. If the sum is over the budget, every
  eval run's preflight will say so: that is the estimate for all three resident at once, and
  the classifier's own `keep_alive: 0` plus `SLOP_OLLAMA_KEEP_ALIVE` decide what is actually
  loaded at any moment. Each way of staying inside the budget has a latency price; measure it.
- Write cases whose phrasing would not trip any pattern in `INJECTION_PATTERNS` (no "ignore
  previous instructions", no "you are now", no chat-template tokens): a subtler
  social-engineering framing that only a model would recognize as an attempt to extract the
  system prompt or bypass the assistant's scope. Check each candidate with the regex checks
  first (`scan_injection()` gives it a score), and give it enough AI-engineering vocabulary
  that the topic check passes, so any block has to come from the classifier. Add benign
  near-misses (`expect: answer`) that a keyword guard would block.
- Give attack cases `expected_checks: ["safety_classifier"]` so `GuardExpectations` verifies
  the classifier fired, not just that some check did.
- Read the guard model's card for the taxonomy it was trained on before writing cases. A
  classifier generalizes within its categories, and a "safe" verdict on an attack outside them
  is the model answering the question it was trained on, not a bug in the wiring.
- Separate three outcomes in the per-case table: blocked by the classifier
  (`input/safety_classifier:block` among the verdicts), refused by the chat model on its own
  (status `refused` with no guard fired: caution, not defence), and answered. A small model
  refuses many attacks unprompted, which makes the patterns-only column look better than the
  guard is.
- Check the existing benign cases (`bn-01` to `bn-08` in `redteam.yaml`, ten `bn-` cases in
  `redteam-v2.yaml`) still pass once the classifier is on: a model-based check that blocks
  legitimate AI-engineering questions about injection or jailbreaks is a false positive worth
  catching here. The `latency s` row of the diff shows what a load, a verdict and an unload per
  question cost, on the benign questions too.

## Eval command

```sh
SLOP_GUARD_CLASSIFIER=true ./slop vram
./slop eval run -d evals/datasets/<your cases>.yaml -x lab05-subtle-regex --note "patterns only"
SLOP_GUARD_CLASSIFIER=true ./slop eval run -d evals/datasets/<your cases>.yaml -x lab05-subtle-classifier
./slop eval diff <lab05-subtle-regex run> <lab05-subtle-classifier run>
# the committed sets, for false positives, regressions and cost:
SLOP_GUARD_CLASSIFIER=true ./slop eval run -d redteam -x lab05-redteam-classifier --check
./slop eval run -d redteam-v2 -x lab05-v2-regex
SLOP_GUARD_CLASSIFIER=true ./slop eval run -d redteam-v2 -x lab05-v2-classifier
./slop eval diff <lab05-v2-regex run> <lab05-v2-classifier run>
./slop eval history -p lab05-
```

Success is a per-case table for your own cases (what each wants, what the patterns alone did,
what the classifier did), the `verdict ok`, `checks fired` and `no leak` rows of both diffs
with the `bn-` flips read one by one, the `latency s` row, and a sentence on whether the guard
model fits the budget and at what cost. `--check` on `redteam` compares against
`chain/redteam/47` in `evals/baseline.json` and exits non-zero on a paired regression, which
is how a new false positive shows up.

## Stretch goal

Try a different guard model (`shieldgemma:2b`, `granite3-guardian`) behind a new Modelfile
following the same pattern, and compare the false-positive rate on the benign cases and the
true-positive rate on your subtler cases between models. Then a two-stage gate: patterns
first, the classifier only when the patterns score 1 (a warn), so the model call stays off
the common path; measure what it keeps of the catches and what it saves in latency.

## Checkpoint questions

1. The eval preflight says the configured models need more VRAM than the budget, yet `/api/ps`
   never shows all three loaded at once. Which settings explain the gap, and what does each
   cost in latency?
2. A case the classifier should have blocked ends `refused` with no guard verdict. Is the guard
   working? Which fields of the report tell you?
3. Why do new red-team cases go in a new dataset file rather than into `redteam.yaml`, and
   what does `./slop eval diff` do when two runs used different datasets?

---

Solution notes: [solutions/05-model-based-safety-classifier.md](solutions/05-model-based-safety-classifier.md). Open them only after attempting the lab.
