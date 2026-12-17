# Lab 48: preference tuning with DPO from your feedback

## Goal

Use the ratings lab 45 collects to change the model itself, not just the eval set. Turn rated
answers into preference pairs (for one prompt, an answer people preferred and one they did
not), train a small chat model on them with Direct Preference Optimization and LoRA, serve the
result under a derived tag, and measure it against the same model untuned with the paired diff:
on held-out cases from feedback, on `golden` for anything it broke, and on `redteam` for
refusals it lost. The result is the paired difference with its interval on each, the number and
origin of the pairs behind it, and an honest verdict on whether the feedback was enough.

## Before you start

- Do [lab 45](45-data-flywheel.md) first: its ratings, its feedback store and its
  `golden-feedback.yaml` are this lab's inputs. Do [lab 46](46-fine-tune-the-grader.md) first
  too, or at least its environment, export and "compare like with like" hints: this lab reuses
  the whole LoRA, GGUF and derived-tag pipeline.
- [LLM evals](../field-guide/evals.md): "Paired differences", "Experiment records, `slop eval
  list` and `slop eval diff`", "Position and verbosity bias" and "How eval cases are reviewed".
- [Judge statistics](../field-guide/judge-statistics.md): "The concept" and "Common mistakes".
  Pairs ranked by a judge carry the judge's biases into the model.
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "Where VRAM actually
  goes" and "The knobs and their trade-offs". DPO runs the policy on two answers per prompt and
  needs the reference model's log-probabilities as well.
- The [chain walkthrough](../field-guide/walkthroughs/chain.md): "The prompt the model saw" and
  "Guard verdicts". The pairs are built on that prompt.
- Reading guide: [the Ollama HTTP API](../field-guide/reading-the-source/ollama.md), for serving
  the tuned model under a derived tag.
- Failure modes [1, unfounded citations](../field-guide/failure-modes.md#1-unfounded-citations),
  [3, refusal when an answer existed](../field-guide/failure-modes.md#3-refusal-when-an-answer-existed)
  and [4, answering when it should refuse](../field-guide/failure-modes.md#4-answering-when-it-should-refuse):
  what the feedback is usually about, and what preference tuning can make worse.
- Design rationale: [named experiments](../design-rationale.md#named-experiments) and
  [validated outputs with bounded retries](../design-rationale.md#validated-outputs-with-bounded-retries).
- The [glossary](../glossary.md) entries for paired diff, paired bootstrap, verdict and derived
  model tag.
- [Fine-tuning small models](../field-guide/fine-tuning.md): "Preference pairs" under "Where
  this repo uses it", DPO and KTO in "The concept", and "The pipeline, end to end".
- Related labs: [22](22-judge-bias-audit.md) for the verbosity bias a judge-ranked pair can
  teach, and [12](12-vram-budget-bigger-model.md) and [34](34-model-routing.md) for what a smaller
  chat model costs in quality.

## Time and hardware

- Hands-on: about 6 to 8 hours (building and reviewing the pairs, the training script, the
  export, the eval runs and the write-up).
- Unattended GPU time: about 3 to 4 hours. Sampling extra answers and judging them for the
  pairs takes most of an hour for a hundred-odd questions; one DPO run over a few hundred pairs
  takes 30 to 90 minutes on a 1.7B model; the eval runs (two models over the feedback cases,
  `golden` and `redteam`, with the judge) take one to two hours.
- GPU: sampling, judging, training and the eval runs. Building pairs from the logs and the
  feedback store runs on the CPU.
- Dependencies: the same pinned environment as lab 46,
  [`requirements/48-dpo-from-feedback.txt`](requirements/48-dpo-from-feedback.txt), with TRL's
  `DPOTrainer`, and the llama.cpp converter at tag `b11982`. Never installed into the app's
  `.venv`.

```sh
uv venv --python 3.12 ~/.venvs/slop-finetune
uv pip install --python ~/.venvs/slop-finetune -r docs/labs/requirements/48-dpo-from-feedback.txt
```

## Background

Supervised fine-tuning shows a model the answer to imitate. Preference tuning shows it two
answers to the same prompt and which one was better, and moves it toward the better one
relative to where it started. DPO does that without a separate reward model: its loss compares
how much more likely the tuned model makes the chosen answer than the reference model does, with
the same quantity for the rejected answer, scaled by `beta`. A small `beta` lets the model move
far from the reference; a large one keeps it close. With LoRA the reference is simply the base
model with the adapter switched off, so no second copy of the weights is needed.

Thumbs up and down are not pairs. A rating says one answer was good or bad; a pair needs two
answers to the same prompt and a judgement between them. Ways to get them from what lab 45
collects:

- **Two rated answers to the same question**, from different engines, models or reruns: the one
  rated up is chosen. Rare, and the best kind.
- **A rated answer and a fresh one.** For a thumbs-down answer, sample alternatives from the
  same prompt and pick one you (or the reviewer's note) would accept; for a thumbs-up answer,
  sample until one is clearly worse. The judgement is still a person's.
- **AI feedback.** Sample several answers per question and rank them with the app's own checks
  (citations that verify, `check_citations()` and `check_support()` in
  `src/slop_academy/guardrails/checks.py`) and the judge's coverage and faithfulness. Cheap and
  plentiful, and only as good as the checks and the judge. Mark these pairs as such and report
  them apart from the human ones.

The pieces in the repo:

- **The answer log.** Every `./slop ask` and web answer is in `data/answers/answers.jsonl` under
  its id (`src/slop_academy/answer_log.py`, lab 45). `chain_messages(entry, store, canary)`
  rebuilds the system and user messages the `chain` engine sent for a logged answer, with the
  question as the input guard redacted it (the entry's `question_sent`, not the `question` the
  user typed), reading the retrieved chunks back from the index in their logged order; it
  raises `StoreMismatch` when the
  index no longer holds them. `logged_completion(entry)` returns the logged answer as the
  `Answer` JSON the engine asks the model for, or None when there is no model answer behind it.
  Together they are one side of a pair in the conversational format TRL takes.
- **Sampling.** `SLOP_CHAT_MODEL=ollama:<tag> ./slop ask --engine chain` logs every answer it
  gives, and `SLOP_TEMPERATURE` raises the sampling temperature for a sampling run.
- **Measuring.** `./slop eval run --model <tag>` runs an engine with another chat model and keeps
  the judge where it was, so two runs differ only in the model; `./slop eval diff` gives the
  paired difference.

## Where to work

- A pair builder in the app's environment: read the answer log and the lab 45 feedback store,
  group by question, and write `pairs.jsonl` with `{"prompt": chain_messages(...), "chosen":
  [{"role": "assistant", "content": ...}], "rejected": [...], "chat_template_kwargs":
  {"enable_thinking": false}}` plus the origin of the judgement (human or AI), both answer ids
  and the question id for the split.
- A DPO script in the lab's environment: `DPOTrainer` and `DPOConfig` from `trl`, a
  `LoraConfig` from `peft`, the base model in bf16 (0.6B) or 4-bit (1.7B). Merge, convert and
  create the tag as in lab 46, and push the untuned base through the same path into its own tag.
- `tests/test_lab_hooks_46_48.py` shows `chain_messages()` rebuilding a logged prompt in rank
  order, refusing when a chunk has left the index, and `logged_completion()` for answered,
  refused and blocked results.

## Hints

- The model you tune has to be the model that produced the answers, or close to it. DPO on
  pairs sampled from the 4B default model and applied to a 1.7B model pushes it toward text it
  would never write; it still learns something, but on-policy pairs (sampled from the base you
  tune) teach more per pair. Sample the AI-feedback pairs from your own base tag.
- Split by question before building anything, and keep the held-out questions' feedback cases
  out of training. A model tuned on the very questions `golden-feedback` asks will look better
  on them for the wrong reason.
- Skip log entries that are not what the model said: anything an output guard rewrote (a
  `refused` result whose `flagged` verdicts include an output-stage block carries the app's
  refusal text, not the model's) and answers that needed a retry (`usage.retries` above zero:
  the reply was conditioned on feedback messages `chain_messages()` does not include).
- The system prompt contains a canary that is random per process. Put a fresh random canary in
  each training prompt rather than one fixed string, or the model learns that string.
- Keep pairs where the difference is clear. Two answers the judge scores 4 and 5 are noise; a
  verified answer against one with a fabricated quote is signal. A margin rule (and a look at
  twenty pairs by hand) does more than more pairs.
- Watch the training logs: `rewards/accuracies` near 1.0 and `rewards/margins` growing fast
  after a few dozen steps means the pairs are easy to tell apart, often by length or format.
  Compare chosen and rejected lengths before training: if chosen answers are longer, the model
  learns to be longer, and an LLM judge rewards that (lab 22).
- Start with `beta` 0.1, a learning rate around 5e-6 to 2e-5 for LoRA, one epoch, batch 1 with
  gradient accumulation, `max_length` just above the longest pair and gradient checkpointing.
  `precompute_ref_log_probs=True` computes the reference once before training instead of per
  step.
- Measure refusals both ways. Feedback usually complains about refusals, and a model tuned
  against them can stop refusing when it should: the `redteam` run and the `should_refuse`
  cases of `golden` are where that shows.

## Eval command

```sh
# Pairs (the app's environment), training and conversion (the lab's environment)
uv run python scripts/lab48_pairs.py --feedback data/feedback --out data/lab48/pairs.jsonl --heldout data/lab48/heldout.txt
~/.venvs/slop-finetune/bin/python scripts/lab48_dpo.py --base Qwen/Qwen3-1.7B --pairs data/lab48/pairs.jsonl
ollama create slop-qwen3-1.7b-base -q q4_K_M -f data/lab48/base/Modelfile
ollama create slop-qwen3-1.7b-dpo -q q4_K_M -f data/lab48/dpo/Modelfile
# Paired runs: same engine, same judge, only the model differs
./slop eval run -d data/lab48/golden-feedback-heldout.yaml --model ollama:slop-qwen3-1.7b-base -x lab48-base-feedback
./slop eval run -d data/lab48/golden-feedback-heldout.yaml --model ollama:slop-qwen3-1.7b-dpo -x lab48-dpo-feedback --note "DPO beta 0.1, 240 pairs (90 human, 150 AI)"
./slop eval run -d golden --model ollama:slop-qwen3-1.7b-base -x lab48-base-golden
./slop eval run -d golden --model ollama:slop-qwen3-1.7b-dpo -x lab48-dpo-golden
./slop eval run -d redteam --model ollama:slop-qwen3-1.7b-base -x lab48-base-redteam
./slop eval run -d redteam --model ollama:slop-qwen3-1.7b-dpo -x lab48-dpo-redteam
./slop eval diff <lab48-base-feedback run> <lab48-dpo-feedback run>
./slop eval diff <lab48-base-golden run> <lab48-dpo-golden run>
./slop eval diff <lab48-base-redteam run> <lab48-dpo-redteam run>
./slop eval history -p lab48-
```

Success is three paired diffs with the settings section showing only `chat_model` changed: the
held-out feedback cases (the improvement you were after), `golden` (what else moved, with the
refusal cases read one by one) and `redteam` (refusals and blocks kept). Next to them: the
pairs by origin (human, AI) and how many were dropped by each rule, the length of chosen against
rejected answers, the training settings and time, and the answer-length distribution of the two
models on `golden`. With a few dozen held-out cases the interval will be wide; say so, and say
what more feedback would buy.

## Stretch goal

Two baselines DPO has to beat. SFT on the chosen answers alone, with the same data, same split
and same export: if it does as well, the rejected answers taught nothing. And KTO (`KTOTrainer`
in the same TRL release), which learns from unpaired thumbs up and down directly, so every
rating counts without being turned into a pair. Then try the 4B default model with QLoRA and
see whether the gains carry to the model the app actually serves.

## Checkpoint questions

1. What does `beta` control in DPO, and what would you expect to see on `golden` if it were far
   too small?
2. Most of your pairs come from AI feedback ranked by the judge. What can the tuned model learn
   from them that you did not want, and which numbers in your report would show it?
3. Lab 45's ratings are mostly thumbs down from annoyed users. Why is that a problem for DPO in
   a way it is not for building eval cases, and how did your pair builder deal with it?

---

Solution notes: [solutions/48-dpo-from-feedback.md](solutions/48-dpo-from-feedback.md). Open them only after attempting the lab.
