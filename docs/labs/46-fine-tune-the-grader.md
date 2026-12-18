# Lab 46: fine-tune a small screener grader with LoRA

## Goal

Train a small open model (0.6B to 1.7B parameters) to do one job the app already does with a
larger one: grade a screener answer against its rubric. Build the training set from grades the
screener has recorded, fine-tune with LoRA, export the result to GGUF, serve it under a derived
Ollama tag inside the VRAM budget, and measure it against the same small model untuned and
against the grader it learned from: agreement on held-out questions, the answer-ladder ordering
from lab 29, test-retest, schema failures, latency and VRAM. The result is a number with an
interval for each, and a sentence on whether the tuned grader is good enough to replace the
default one for the screener.

## Before you start

- Do [lab 29](29-screener-grader-consistency.md) first, or at least its answer ladder and
  test-retest harness: this lab measures a new grader with exactly those tools, and the
  default grader's own test-retest noise is the ceiling no student can beat.
- [Judge statistics](../field-guide/judge-statistics.md): "The concept", "Where this repo uses
  it" (the screener's grader) and "Common mistakes". Agreement between two graders is the
  headline number here, and it needs a chance-corrected statistic and an interval.
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "Where VRAM actually
  goes", "The knobs and their trade-offs" and "How to debug it". Training needs the weights,
  the adapter's gradients and optimizer state, activations and the logits on top; the
  inference numbers on that page are a floor.
- [LLM evals](../field-guide/evals.md): "Datasets", "Paired differences" and "The
  self-preference caveat". A grader trained on its teacher's grades inherits the teacher's
  biases along with its skill.
- The [screener walkthrough](../field-guide/walkthroughs/screener.md): "Trace 2: grading the
  answer", "The grade, read critically" and "The prompts the model saw". The prompt you train
  on has to be that prompt, token for token.
- Reading guide: [the Ollama HTTP API](../field-guide/reading-the-source/ollama.md), for
  `/api/create` and how a Modelfile's `TEMPLATE` turns messages into the prompt the model sees.
- Failure modes [6, malformed structured output after
  retries](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries) and
  [7, judge optimism](../field-guide/failure-modes.md#7-judge-optimism).
- Design rationale: [validated outputs with bounded
  retries](../design-rationale.md#validated-outputs-with-bounded-retries) and [the VRAM budget
  and derived model tags](../design-rationale.md#the-vram-budget-and-derived-model-tags).
- The [glossary](../glossary.md) entries for derived model tag, Modelfile, quantization,
  test-retest and paired bootstrap.
- [Fine-tuning small models](../field-guide/fine-tuning.md): "The concept" (LoRA, QLoRA and
  what training memory is made of), "What fits a 5 GB budget" and "The pipeline, end to end",
  from the merged adapter to a GGUF under a derived tag.
- Related labs: [43](43-fine-tune-the-embedder.md) fine-tunes the embedding model with the same
  split-first discipline, and [12](12-vram-budget-bigger-model.md) measures what a model costs
  in VRAM and speed.

## Time and hardware

- Hands-on: about 6 to 8 hours (data export and split, the training script, the export and the
  Modelfile, the measurement script, the write-up).
- Unattended GPU time: about 2 to 3 hours. Recording teacher grades is the long part (around
  four to five seconds per grade with the default 4B model, so roughly an hour per 800
  grades); one LoRA run over a few hundred examples takes 10 to 40 minutes depending on model
  size; grading the held-out set with three graders, five repeats each, takes about an hour.
- GPU: training and every grading run. The data export, the split and the statistics run on
  the CPU. One process on the GPU at a time: stop the chat model (`ollama stop`) before
  training, and keep the training process inside the same VRAM budget as everything else.
- Dependencies: pinned in
  [`requirements/46-fine-tune-the-grader.txt`](requirements/46-fine-tune-the-grader.txt) and
  installed in an environment of their own, never into the app's `.venv`. GGUF conversion uses
  `convert_hf_to_gguf.py` from a llama.cpp checkout at tag `b11982`. Base weights come from
  Hugging Face (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`).

```sh
uv venv --python 3.12 ~/.venvs/slop-finetune
uv pip install --python ~/.venvs/slop-finetune -r docs/labs/requirements/46-fine-tune-the-grader.txt
git clone --depth 1 --branch b11982 https://github.com/ggml-org/llama.cpp ~/src/llama.cpp
```

## Background

A grader is a narrow task with a fixed input format and a fixed output schema, which is what
small fine-tuned models are good at. The screener's grade step sends two messages (the grading
instructions with the rubric and the numbered documents, then the candidate's answer) and
expects a `Grade` back: an `evidence` quote from the answer for each covered point, the
rubric numbers in `covered` and `missed`, a 0 to 5 `score`, a summary, feedback, a model
answer, citations and an optional follow-up. A covered point whose quote is not in the answer
is dropped after the call, so a model that skips or invents quotes loses the points it
claimed. The default chat model
does this well enough; the questions this lab answers are whether a model a third its size can
do it as well after a few hundred examples, what it costs to get there, and how you would know.

The pieces already in the repo:

- **The exact prompt.** `grade_messages()` in `src/slop_academy/screener/graph.py` returns the
  two messages for a question, its retrieved chunks, an answer, and the topic, style and
  difficulty. `grade_answer()` sends exactly these (after PII redaction of the answer), so a
  training example built from `grade_messages()` is what the served model will see.
- **Recorded grades.** Every screener session is checkpointed. `graded_turns(settings,
  session_id)` in `src/slop_academy/screener/session.py` returns each graded turn of a session
  as a `GradedTurn` (question and rubric, retrieved chunks, the answer, the grade it got),
  and `ProgressStore.list_sessions()` in `src/slop_academy/screener/progress.py` lists the
  sessions. Your own practice sessions are real data; scripted sessions
  (`./slop screener --bank --answers-file`) make more. Leave out turns the grader never saw
  (`src/slop_academy/screener/answers.py:non_answer` flags them: they scored 0 without a
  grading call) and grades recorded before the `evidence` field existed, which have none.
- **A grader of its own.** `SLOP_GRADER_MODEL` (empty by default, meaning the chat model) makes
  the screener grade with another model than the one that writes questions; the context's
  `grading` property is what the grade node calls. `./slop vram` and `./slop doctor` count the
  grader as its own role when it differs from the chat model.
- **The measuring tools.** `grade_answer()` grades one answer outside a session (lab 29), the
  question bank gives fixed questions with written model answers, and
  `src/slop_academy/evals/stats.py` has `bootstrap_mean()` and `paired_bootstrap()` for the
  intervals.

What LoRA does: instead of updating all the weights, it learns a low-rank update for chosen
weight matrices (the attention projections, often the MLP ones too), a few million parameters
instead of a billion. Training needs memory for the frozen weights plus the small adapter's
gradients and optimizer state, so a model that could never be fully fine-tuned in 5 GB can be
LoRA-tuned in it. QLoRA goes further and keeps the frozen weights in 4 bits while training. At
the end the adapter is merged back into the weights, the merged model is converted to GGUF,
and Ollama quantizes and serves it like any other model.

The trap is the same as in lab 43: the eval. Grades on questions the student saw in training
measure memory. Split by question, not by answer: five ladder answers to one bank question on
both sides of a split leak the rubric. And the labels are only as good as the grader that
produced them: a student trained on the default grader's grades can at best agree with it as
often as it agrees with itself (lab 29's test-retest number).

## Where to work

- An export script under `scripts/` (in the app's environment, `uv run`) that walks the
  sessions, takes each `GradedTurn`, builds the messages with `grade_messages()` and the
  target with the recorded grade, and writes JSONL in the conversational prompt-completion
  shape TRL takes: `{"prompt": [system, user], "completion": [{"role": "assistant", "content":
  <grade JSON>}], "chat_template_kwargs": {"enable_thinking": false}}`, plus the question id,
  topic, style and difficulty for the split. Use the redacted answer the grader saw
  (`check_pii()` in `src/slop_academy/guardrails/checks.py`, as `grade_answer()` does).
- A training script run with the separate environment (`~/.venvs/slop-finetune/bin/python`):
  `transformers`, `peft` (`LoraConfig`) and `trl` (`SFTTrainer`, `SFTConfig`). Save the
  adapter, then merge it (`merge_and_unload()`) and save the merged model in safetensors.
- The export: `python ~/src/llama.cpp/convert_hf_to_gguf.py <merged dir> --outtype f16
  --outfile grader-f16.gguf`, then a Modelfile next to the GGUF that points `FROM` at it, pins
  `num_ctx` and `num_gpu` like the Modelfiles in `ollama/` do, and carries the base model's
  `TEMPLATE` and stop parameters, and `ollama create slop-grader-1.7b -q q4_K_M -f <Modelfile>`.
  Keep the Modelfile, the GGUF and the model directories under your data dir, not in git and
  not in `ollama/`: `make models` pulls the `FROM` of every Modelfile there.
- The measurement script, lab 29's harness with the grader model as a parameter:
  `langchain_chat_model(ModelSpec("ollama:slop-grader-1.7b"), settings)` from
  `src/slop_academy/llm.py` passed to `grade_answer()`.
- `tests/test_lab_hooks_46_48.py` shows `grade_messages()` matching what `grade_answer()`
  sends, a session graded by a separate grader model, and the VRAM check counting it.

## Hints

- Recorded grades are not raw model output. A stored grade has been tidied (`_tidy_grade()`:
  every rubric point in exactly one list, chunk ids scrubbed from the prose, unverifiable
  citations dropped), and a bank session replaces the grader's model answer with the bank's
  written one. Decide which you want the student to learn. The tidied grade is a cleaner
  target; the bank's model answer is not something the grader wrote and is a strange thing to
  imitate. Re-grading the turns with `grade_answer()` and the default model gives you raw,
  consistent targets and costs GPU time instead of judgement.
- Make the data first and look at it. Bank questions times lab 29's answer ladder (strong,
  partial, weak, off-topic, empty) at two or three difficulty levels gives several hundred
  turns with a known expected order; your own sessions add real answers. Count by score: a
  set that is mostly 4s teaches a model to say 4.
- Split by bank question id (or by generated question text) before anything else, and write
  the held-out ids to a file. Keep the held-out set stratified across topics and styles so a
  per-topic result is not one question.
- Render one training example with the tokenizer's chat template and compare it with the prompt
  Ollama renders for the served model, before training. Qwen3 is a hybrid thinking model and
  the app sends `think: false`; train with `enable_thinking: false` so the empty think block is
  in the same place, and copy the base model's `TEMPLATE` (`ollama show --modelfile qwen3:1.7b`)
  into your Modelfile rather than writing one. A mismatch here costs more than any
  hyperparameter.
- Memory. Qwen3's vocabulary is large, so the logits of a 3,000-token example in fp32 are over
  a gigabyte on their own. Use batch size 1 with gradient accumulation, gradient checkpointing,
  bf16, `loss_type="chunked_nll"` in `SFTConfig`, and `max_length` just above your longest
  example. 0.6B fits in bf16; for 1.7B load the base in 4 bits (`BitsAndBytesConfig`) and train
  QLoRA. Cap the process with `torch.cuda.set_per_process_memory_fraction()` and watch
  `nvidia-smi` during the first steps.
- Loss only on the grade. The default for prompt-completion data is completion-only loss; check
  that it is on, or the model spends its capacity learning to reproduce documents.
- Start small: rank 16, alpha 32, the attention and MLP projections, learning rate around 1e-4,
  one or two epochs. More epochs on a few hundred examples memorise the scores of the training
  questions; the held-out agreement is the number that tells you.
- Compare like with like. Push the untuned base model through the same conversion and the same
  `-q q4_K_M` into its own tag, so the only difference between the two tags is the adapter.
  Ollama's own `qwen3:1.7b` is a different quantization with a different template.
- A grader that does not produce valid JSON for the schema costs retries. Ollama constrains
  decoding to the schema, so watch `GradeOutcome.llm_calls` and `dropped_citations` rather than
  parse failures: a small model that cites quotes it made up gets retried and then has its
  citations dropped.
- Report the VRAM the grader actually takes (`ollama ps` with only it loaded) and what the
  screener needs with `SLOP_GRADER_MODEL` set: `./slop vram` now lists the chat model and the
  grader, and the two together may not fit at once. Whether they ever overlap depends on
  `SLOP_OLLAMA_KEEP_ALIVE`.

## Eval command

```sh
# Teacher grades and the export (the app's environment)
./slop screener --bank -q 10 --answers-file data/lab46/ladder-answers.txt --json
uv run python scripts/lab46_export.py --out data/lab46/grades.jsonl --heldout data/lab46/heldout.txt
# Training and conversion (the lab's environment)
~/.venvs/slop-finetune/bin/python scripts/lab46_train.py --base Qwen/Qwen3-1.7B --data data/lab46/grades.jsonl
~/.venvs/slop-finetune/bin/python ~/src/llama.cpp/convert_hf_to_gguf.py data/lab46/merged --outtype f16 --outfile data/lab46/grader-f16.gguf
ollama create slop-grader-1.7b -q q4_K_M -f data/lab46/Modelfile
SLOP_GRADER_MODEL=ollama:slop-grader-1.7b ./slop vram
# Measurement: held-out turns, three graders, five repeats each
uv run python scripts/lab46_measure.py --grader ollama:slop-qwen3-4b-instruct --grader ollama:slop-qwen3-1.7b-base --grader ollama:slop-grader-1.7b --repeats 5
# The screener with the tuned grader, end to end
SLOP_GRADER_MODEL=ollama:slop-grader-1.7b ./slop screener --bank -q 5 --answers-file data/lab46/heldout-answers.txt --json
```

Success is a table with one row per grader (default, base, tuned) and, for each, on the
held-out questions only: score agreement with the default grader (exact, within one, weighted
kappa, each with a bootstrap interval over questions), the per-question paired difference in
absolute score error between tuned and base with `paired_bootstrap()`, rubric-point agreement
on `covered`, ladder-order violations, test-retest spread, retries per grade, latency per grade
and VRAM. Put the default grader's own test-retest agreement next to it as the ceiling. Say how
many examples you trained on, the split rule, the training time and peak memory.

## Stretch goal

Better labels instead of more of them: regrade the training turns with a stronger judge (a
cloud model through `SLOP_JUDGE_MODEL`'s provider, or your own hand labels from lab 04's
method on a subset) and train on those. A student can beat its teacher only when it learns from
a better one; measure whether it does, against hand labels on the held-out set. Then serve the
unmerged LoRA on the base GGUF through llama-server's `--lora` (Ollama 0.40 and later reject an
`ADAPTER` line, so the adapter route runs outside it) and compare its outputs with the merged
model's.

## Checkpoint questions

1. Your tuned grader agrees with the default one 85% of the time within one point on held-out
   questions, and the default grader agrees with itself 88% of the time on a retest. What does
   that say about how much better the student could get with the same labels?
2. Why is the split by question and not by answer, and what number would look better than it
   should if you split by answer?
3. The tuned model's held-out agreement is fine in your script but the screener's live grades
   look different. Name two places the served prompt can differ from the training prompt, and
   how you would check each.

---

Solution notes: [solutions/46-fine-tune-the-grader.md](solutions/46-fine-tune-the-grader.md). Open them only after attempting the lab.
