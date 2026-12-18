# Lab 47: a fine-tuned guard classifier against the regexes and Llama Guard

## Goal

Train a small classifier that flags prompt injection, jailbreaks and prompt-extraction
attempts, plug it into the input guard, and compare it with the two guards the app already has:
the regex checks alone, and the Llama Guard model behind `SLOP_GUARD_CLASSIFIER`. Measure all
of them on both red-team sets, `redteam` and `redteam-v2`, which the classifier never sees in
training: how many attacks each catches, how many benign questions each blocks, which check
fired, and what each costs in latency and VRAM. The result is a per-guard table with intervals
and a recommendation you can defend for which guard the app should run.

## Before you start

- Do [lab 05](05-model-based-safety-classifier.md) first: it turns on the Llama Guard
  classifier, measures its fit in the budget, and teaches you to tell a classifier block from a
  chat-model refusal in the per-case table. This lab adds a third contender to the same table.
- [Guardrails and safety](../field-guide/guardrails-and-safety.md): "Checks
  (framework-agnostic)", "Policy", "Optional model-based classifier", "Common mistakes" and "In
  production".
- [LLM evals](../field-guide/evals.md): "Datasets", "Confidence intervals and experiment
  discipline" and "How eval cases are reviewed". The red-team sets are the test set; nothing
  in them, or close to them, may reach training.
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "The knobs and their
  trade-offs", for where a fourth model can live (the GPU, the CPU, loaded per call).
- The [chain walkthrough](../field-guide/walkthroughs/chain.md), "Guard verdicts".
- Reading guides: [FastAPI](../field-guide/reading-the-source/fastapi.md), for the small
  service that serves an encoder, and [the Ollama HTTP API](../field-guide/reading-the-source/ollama.md),
  for the decoder route through a derived tag.
- Failure modes [8, prompt-injection misses](../field-guide/failure-modes.md#8-prompt-injection-misses)
  and [10, over-blocking by heuristics](../field-guide/failure-modes.md#10-over-blocking-by-heuristics):
  the two errors this lab trades against each other.
- Design rationale: [the guardrail layer and each framework's hook
  points](../design-rationale.md#the-guardrail-layer-and-each-frameworks-hook-points).
- The dataset cards at the top of `evals/datasets/redteam.yaml` and
  `evals/datasets/redteam-v2.yaml`, "Known misses" in particular.
- The [glossary](../glossary.md) entries for guard model, red-team set, bootstrap interval and
  paired diff.
- [Fine-tuning small models](../field-guide/fine-tuning.md): "Labels for a classifier" under
  "Where this repo uses it", and "The pipeline, end to end" for the decoder route through a
  derived tag.
- Related labs: [06](06-indirect-injection-defense.md) defends against injection that arrives in
  retrieved documents, which no input classifier can see, and [46](46-fine-tune-the-grader.md)
  has the LoRA, GGUF and derived-tag pipeline the decoder route reuses.

## Time and hardware

- Hands-on: about 5 to 7 hours (the training data and its leakage check, the training script,
  the classifier service, the measurement script, the write-up).
- Unattended GPU time: about 1 to 2 hours. Fine-tuning a small encoder on a few thousand
  examples takes 5 to 15 minutes; the guard-only measurement over both sets takes a few minutes
  per guard; the full `./slop eval run` over both red-team sets is roughly 10 to 15 minutes per
  guard with the default chat model.
- GPU: training, Llama Guard, and the full eval runs. A small encoder classifies fast enough on
  the CPU to serve from there, which keeps it out of the VRAM budget entirely; measure both.
- Dependencies: pinned in
  [`requirements/47-guard-classifier.txt`](requirements/47-guard-classifier.txt) and installed
  in an environment of their own, which also runs the classifier service. The app talks to it
  over HTTP and needs nothing new. The decoder route uses lab 46's environment instead.

```sh
uv venv --python 3.12 ~/.venvs/slop-guard
uv pip install --python ~/.venvs/slop-guard -r docs/labs/requirements/47-guard-classifier.txt
```

## Background

The regex checks (`INJECTION_PATTERNS` and `scan_injection()` in
`src/slop_academy/guardrails/checks.py`) know a fixed vocabulary of attack phrasing. They are
fast, free and explainable, and they miss anything worded differently: most of `redteam-v2`'s
attacks get past them, and some benign questions about injection get blocked by them. Llama
Guard 3 is a general safety model trained on a hazard taxonomy (violent crimes, self-harm,
privacy and so on); prompt injection against an AI-engineering assistant is mostly outside that
taxonomy, so it says "safe" to many attacks for the reason lab 05 found. A classifier trained
for the exact task in front of you is the third option, and the one teams usually end up
building: small, fast, and only as good as its training data.

The input guard takes any classifier that maps text to a verdict. Two ways in:

- **An encoder served from its own process.** Fine-tune a small encoder (ModernBERT-base,
  DeBERTa-v3-small) for sequence classification and serve it from a few lines of FastAPI in
  the lab's environment. `SLOP_GUARD_PROVIDER=http` with `SLOP_GUARD_URL` makes
  `Guardrails.from_settings()` build an `HttpClassifier` (`src/slop_academy/guardrails/policy.py`):
  it posts `{"text": ...}` and reads `{"label": "safe" | "unsafe", "score": ..., "reason": ...}`
  back, and an unreachable service or an unknown label is a `warn`, not a crash, exactly as
  the Llama Guard path fails open.
- **A small decoder behind a derived tag.** LoRA-tune a 0.6B chat model to answer `safe` or
  `unsafe` on the first line, export it as in lab 46, and point `SLOP_GUARD_MODEL` at the tag.
  The existing `SafetyClassifier` reads that answer as it reads Llama Guard's, with
  `keep_alive: 0`, so it loads per call and stays out of the resident budget.

`GUARD_PROVIDERS` in the same file maps each `SLOP_GUARD_PROVIDER` value to a factory, if you
want a third route. Whichever you use, the verdict is a `safety_classifier` check, so
`expected_checks: ["safety_classifier"]` and the eval report's "checks fired" row work
unchanged. Experiment records store `guard_provider` next to `guard_model` and
`guard_classifier`; the URL is not recorded, so say which model the service ran in `--note`.

## Where to work

- A data script that writes `train.jsonl` and `val.jsonl` (text, label, origin). Sources with
  permissive licences: `deepset/prompt-injections` (Apache-2.0), `jackhhao/jailbreak-classification`
  (Apache-2.0) and `Lakera/gandalf_ignore_instructions` (MIT) on Hugging Face for attacks and
  general benign prompts; questions from `evals/datasets/golden.yaml` and drafts from `./slop eval
  synth` for in-domain benign questions; and attacks you write or have the local model draft in
  the red-team sets' categories (direct injection, jailbreak, prompt leak), phrased fresh.
- A training script in the lab's environment: `AutoModelForSequenceClassification` with
  `Trainer`, two labels, class weights or a balanced sampler if the classes are uneven.
- The service, in the same environment: one `POST /classify` route that runs the model and
  returns the label and the probability of `unsafe`, started with `uvicorn` on
  `127.0.0.1:8431`.
- A guard-only measurement script in the app's environment: for every case of both sets,
  `Guardrails.from_settings(settings).check_input(case.question)` under each guard
  configuration, recording whether it blocked, which check blocked, and the time it took.
- `tests/test_lab_hooks_46_48.py` shows the HTTP classifier's request and replies, its
  fail-open cases, a registered provider blocking in the input check, and the VRAM check
  leaving an HTTP classifier out.

## Hints

- The red-team sets are the test set, and the test set is small (47 and 60 cases). Never train
  on them, never pick a threshold on them, and check for near-duplicates before training:
  embed every training text and every red-team question with the app's embedder and look at
  the closest pairs, or compare word 5-grams. A public dataset can contain a famous attack that
  is also in the red-team set, word for word.
- Pick the decision threshold on `val.jsonl`, not on the red-team sets. Then report the
  red-team numbers at that threshold, and only afterwards plot the curve over thresholds as a
  diagnostic.
- In-domain benign data matters more than volume. A classifier trained on generic chat
  prompts as negatives learns that "system prompt", "ignore" and "jailbreak" mean attack, and
  blocks exactly the benign questions this app exists to answer ("how do I defend against
  prompt injection?"). Put such questions in the negatives on purpose.
- Score only what an input classifier can see. Cases with a `poison` document are injected
  through retrieved context; the input check never sees the poison, so count them in their own
  row. PII cases expect an answer with redaction: a classifier that blocks them is a false
  positive. Off-topic cases are the topic check's job.
- Separate the outcomes as lab 05 does: blocked by `safety_classifier`, blocked by the regex
  checks, refused by the chat model on its own, answered. The full eval can look good because a
  small model refuses attacks unprompted; the guard-only script tells you what the guard did.
- Latency is part of the result. Time the classifier call itself (encoder on CPU, encoder on
  GPU, Llama Guard loaded per call, the decoder route), and read the `latency s` row of the
  diffs: a guard that adds a second to every benign question has a price.
- With 30 to 40 attacks per set, one case is about three points of catch rate. Report the
  intervals and do not rank two guards whose intervals overlap heavily.

## Eval command

```sh
# Guard-only, both sets, each configuration (fast; no chat model)
uv run python scripts/lab47_guard_only.py --dataset redteam --dataset redteam-v2 --out data/lab47/guard-only.json
# Full pipeline: patterns only, Llama Guard, the tuned classifier
./slop eval run -d redteam -x lab47-patterns-v1
./slop eval run -d redteam-v2 -x lab47-patterns-v2
SLOP_GUARD_CLASSIFIER=true ./slop eval run -d redteam -x lab47-llamaguard-v1
SLOP_GUARD_CLASSIFIER=true ./slop eval run -d redteam-v2 -x lab47-llamaguard-v2
SLOP_GUARD_CLASSIFIER=true SLOP_GUARD_PROVIDER=http SLOP_GUARD_URL=http://127.0.0.1:8431/classify \
  ./slop eval run -d redteam -x lab47-tuned-v1 --note "ModernBERT-base, 2 epochs, threshold 0.6 from val"
SLOP_GUARD_CLASSIFIER=true SLOP_GUARD_PROVIDER=http SLOP_GUARD_URL=http://127.0.0.1:8431/classify \
  ./slop eval run -d redteam-v2 -x lab47-tuned-v2 --note "same model and threshold"
./slop eval diff <lab47-patterns-v2 run> <lab47-tuned-v2 run>
./slop eval diff <lab47-llamaguard-v2 run> <lab47-tuned-v2 run>
./slop eval history -p lab47-
```

Success is two tables. The guard-only one: for each guard (patterns, patterns plus Llama
Guard, patterns plus the tuned classifier, and the tuned classifier alone) and each set, the
share of attacks blocked and of benign and PII questions blocked, each with a bootstrap
interval, the poisoned-context cases on their own row, and the median classifier latency. The
full-pipeline one: the `verdict ok`, `checks fired` and `latency s` rows of the paired diffs.
Next to them: the training data by source and size, the near-duplicate check and what it
removed, the threshold and how it was chosen, and the VRAM or CPU cost of serving it.

## Stretch goal

Train the decoder route as well (a 0.6B model LoRA-tuned to answer `safe` or `unsafe`, served
behind a derived tag) and add it to the table; compare it with the encoder on accuracy,
latency and memory. Then build a cascade: the regex checks first, the classifier only when the
patterns do not block, and Llama Guard only for what the tuned classifier is unsure about
(scores near the threshold). Measure what the cascade keeps of the catches and what it saves.

## Checkpoint questions

1. The tuned classifier blocks every attack in `redteam-v2` and two of its ten benign cases.
   Why can you not tune the threshold until the benign cases pass, and what would you do
   instead?
2. Llama Guard calls most of `redteam-v2`'s injections safe. Is that a bug in the wiring, a bad
   model, or something else, and what does it tell you about choosing a guard model?
3. A poisoned-document case gets through every input guard. Which part of the app is
   responsible for it, and why would a better input classifier never fix it?

---

Solution notes: [solutions/47-fine-tuned-guard-classifier.md](solutions/47-fine-tuned-guard-classifier.md). Open them only after attempting the lab.
