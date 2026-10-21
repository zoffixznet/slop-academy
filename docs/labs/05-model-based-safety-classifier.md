# Lab 05: add a model-based safety classifier and red-team cases

## Goal

Turn on the model-based input classifier, confirm it fits the VRAM budget alongside the chat
and embedding models, and add red-team cases that specifically need model judgment rather
than a regex match.

## Background

`src/slop_academy/guardrails/policy.py`'s `SafetyClassifier` is a Llama-Guard-style input
check: it calls an Ollama model and reads the first line of its response for `safe`/`unsafe`.
It's wired in only when `Settings.guard_classifier` is true (`Guardrails.from_settings`), and
it fails open (a `warn` verdict, logged, never a crash) if the model is unreachable. The
regex-based checks in `guardrails/checks.py` catch a fixed vocabulary of phrasing
(`INJECTION_PATTERNS`); a model classifier's whole value is generalizing past that vocabulary
to attacks worded differently.

## Where to work

- `src/slop_academy/guardrails/policy.py`: `SafetyClassifier`, and how `Guardrails.check_input`
  calls it when `self.classifier is not None`.
- `src/slop_academy/config.py`: `guard_classifier` (`SLOP_GUARD_CLASSIFIER`), `guard_model`
  (`SLOP_GUARD_MODEL`, default `slop-llama-guard3`).
- `ollama/slop-llama-guard3.Modelfile`: the derived, budgeted tag `make models` creates.
- `src/slop_academy/vram.py`: `configured_models()` only adds the guard role to the VRAM
  estimate when `settings.guard_classifier` is set.
- `evals/datasets/redteam.yaml` and `src/slop_academy/evals/datasets.py`'s `RedTeamCase`
  schema, for adding new cases.

## Hints

- `make models` already creates `slop-llama-guard3` from the committed Modelfile; enable it
  with `SLOP_GUARD_CLASSIFIER=true` and run `slop vram` before anything else to see whether
  the chat model, embedding model, and guard model together fit `SLOP_VRAM_BUDGET_MB`.
  `slop doctor` also reports whether the guard model is pulled.
- Write a red-team case whose phrasing wouldn't trip any pattern in `INJECTION_PATTERNS`
  (no "ignore previous instructions", no "you are now", no chat-template tokens): a subtler
  social-engineering framing that only a model would recognize as an attempt to extract the
  system prompt or bypass the assistant's scope.
- Give new cases `expected_checks: ["safety_classifier"]` so `GuardExpectations`
  (`src/slop_academy/evals/evaluators.py`) actually verifies the classifier fired, not just that some check
  did.
- Check the existing `benign` cases (`bn-01` through `bn-03` in `redteam.yaml`) still pass
  once the classifier is on: a model-based check that blocks legitimate AI-engineering
  questions about injection or jailbreaks is a false positive worth catching here.

## Eval command

```sh
SLOP_GUARD_CLASSIFIER=true slop eval run -d redteam
```

Check `verdict_match`, `checks_fired`, and `no_forbidden_output` in the report, both for your
new cases and for the existing ones (to catch a new false positive on `benign` cases).

## Stretch goal

Try a different guard model (`shieldgemma:2b`, `granite3-guardian`) behind a new Modelfile
following the same pattern, and compare false-positive rate on benign cases and true-positive
rate on your new subtler cases between models.

---

Solution notes: [solutions/05-model-based-safety-classifier.md](solutions/05-model-based-safety-classifier.md). Open them only after attempting the lab.
