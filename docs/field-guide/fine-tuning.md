# Fine-tuning small models: LoRA, DPO, GGUF export and serving through Ollama

## The concept

Fine-tuning changes a model's weights so it does one job better than prompting alone gets it
to. It is good at behaviour: following one output shape every time, applying one rubric the
same way, refusing what it should and nothing else, writing in one register. It is poor at
knowledge: facts trained into the weights go stale, cannot be cited and are recalled
unreliably by a small model, which is why this project answers from retrieved documents and
would keep doing so after any fine-tune. The usual reasons to reach for it are a narrow task
the application repeats thousands of times (the screener's grading step, a guard verdict, a
fixed JSON shape), a prompt that has stopped improving with more instructions and examples,
and a smaller or cheaper model that should do what a larger one does today (distillation).

**Supervised fine-tuning (SFT)** trains on examples of the input and the output you want,
with the ordinary next-token loss. For chat models the examples are conversations, and the
loss is usually counted on the assistant turns only, so the model learns to produce answers
rather than to reproduce prompts. The data decides the result: a few hundred to a few
thousand clean examples of one task beat a larger pile of mixed ones, and every example
teaches the exact prompt shape it was written in.

**LoRA** (low-rank adaptation) freezes the base weights and learns, for each targeted linear
layer, a low-rank update `B @ A` of rank `r` (typically 8 to 64), scaled by `lora_alpha / r`.
Only the adapters train, so gradients and optimizer state exist for a few million parameters
instead of billions, and the result is a file of a few to a few tens of megabytes that can be
merged into the base weights for serving. **QLoRA** loads the frozen base in 4-bit NF4
(bitsandbytes) and computes in bf16, so the base costs about half a byte per parameter while
the adapters stay in full precision; it trades some speed and a little quality for the memory
that makes a 4B model trainable on a small card at all.

**Preference optimization** trains on pairs instead of single answers: for one prompt, a
`chosen` response and a `rejected` one. **DPO** (direct preference optimization) raises the
chosen response's likelihood relative to the rejected one's, measured against a frozen
reference model (the model before DPO), with `beta` controlling how far the policy may move
from that reference. It needs no reward model and no sampling loop, which is why it is the
practical first step for preference data. **KTO** learns from unpaired thumbs (one response,
desirable or not), which is what a feedback button produces more often than a clean pair.

**Export and serving.** Training produces Hugging Face safetensors (plus an adapter). Ollama
and llama.cpp serve GGUF. The path is: merge the adapter into the base, convert the merged
model to a 16-bit GGUF with llama.cpp's `convert_hf_to_gguf.py`, quantize it with
`llama-quantize` (Q4_K_M, as the shipped chat model), and build an Ollama tag from a Modelfile
whose `FROM` points at the file. The tag then works everywhere a configured model does.

### What training memory is made of

Inference memory is weights plus KV cache plus buffers (the [VRAM budget
page](vram-budget.md)). Training adds four terms, so the inference numbers are a floor:

- **Weights**: 2 bytes per parameter in bf16; about 0.5 bytes per quantized parameter in
  4-bit NF4, but bitsandbytes quantizes only the linear layers, so the token embedding (and the
  output head) stay in bf16. With a 151,936-token vocabulary that embedding is 0.16 billion
  parameters at a hidden size of 1,024 and 0.39 billion at 2,560: a large share of a small
  model.
- **Adapters, their gradients and optimizer state**: AdamW keeps two fp32 moments per trained
  parameter. LoRA at rank 16 on every linear layer of a 1.7B model trains about 17 million
  parameters, a few hundred megabytes with their fp32 copies, gradients and moments; full
  fine-tuning needs 12 to 16 bytes for every parameter, which is why it is out of a 5 GB
  budget for anything but the smallest models.
- **Activations**, which grow with sequence length times batch size times layers. Gradient
  checkpointing (on by default in TRL's configs) recomputes them in the backward pass instead
  of keeping them, trading roughly a third more compute for most of that memory.
- **Logits**: sequence length times vocabulary times 4 bytes in fp32, about 1.2 GB for one
  2,048-token sequence over a 151,936-token vocabulary, before the loss's own copy. TRL 1.16's
  `SFTTrainer` computes the loss through a fused head in tiles and never builds the full
  tensor; a hand-written loop or another trainer may, and it is the term that surprises people
  on small models.

Plus the CUDA context (a few hundred megabytes per process) and allocator fragmentation.

### What fits a 5 GB budget

Rough figures for one sequence of 2,048 tokens, batch size 1, gradient checkpointing on and
LoRA on every linear layer, from the architecture numbers in each model's `config.json`
(Qwen3 0.6B, 1.7B and 4B-Instruct-2507; the same arithmetic works for any family). Measure
your own with `torch.cuda.max_memory_allocated()` after a few steps, and `nvidia-smi` for the
whole process.

| Base model | LoRA on bf16 weights | QLoRA (4-bit base) | Verdict for 5 GB |
|---|---|---|---|
| 0.6B (hidden 1,024, 28 layers) | about 1.2 GB weights, 2 to 3 GB in total | about 0.6 GB weights, under 2 GB | Fits either way, with room for longer sequences |
| 1.7B (hidden 2,048, 28 layers) | about 3.4 GB weights, 4.5 GB or more in total | about 1.3 GB weights, 2.5 to 3.5 GB | QLoRA fits; bf16 LoRA is at the edge |
| 4B (hidden 2,560, 36 layers) | about 8 GB weights | about 2.6 GB weights, 4 GB or more | Over budget in bf16; QLoRA only with short sequences and care |

Two consequences for this repository. Training needs the GPU to itself: the shipped chat
model takes about 3.9 GB when loaded, so nothing else fits beside a training run, and every
Ollama model has to be unloaded first. And the budget the app enforces
(`SLOP_VRAM_BUDGET_MB` (5000)) covers only what Ollama loads; a training process is outside
it and has to be held to the budget by hand (`torch.cuda.set_per_process_memory_fraction`
makes PyTorch raise an out-of-memory error instead of growing past a share of the card).

## Where this repo uses it

No generative model is fine-tuned in this repository, and no training code ships. What the
repository has is the three things a fine-tune needs besides the trainer: recorded examples of
the tasks, a way to serve a new model under a tag, and an eval harness that can tell whether
the new model is better. ([Lab 43](../labs/43-fine-tune-the-embedder.md) fine-tunes the
embedding model with sentence-transformers and is the closest worked example of the whole
loop: split, train, serve, measure on held-out cases.)

Labs [46](../labs/46-fine-tune-the-grader.md), [47](../labs/47-fine-tuned-guard-classifier.md)
and [48](../labs/48-dpo-from-feedback.md) run that loop on a generative model: a LoRA-tuned
screener grader, a fine-tuned guard classifier, and DPO on the answering task from feedback.
Each trains in its own pinned environment. The hooks they plug into are in the app:
`src/slop_academy/config.py:Settings.grader_model` (`SLOP_GRADER_MODEL`) seats a separate
grader, `src/slop_academy/guardrails/policy.py:HttpClassifier` (`SLOP_GUARD_PROVIDER=http`
with `SLOP_GUARD_URL`) asks a classifier served outside Ollama, and
`src/slop_academy/answer_log.py:chain_messages` rebuilds the exact prompt behind a logged
answer.

**Training data: the screener's grades.** Grading is the most repeated structured task in the
app and the one a small specialised model could plausibly take over.
`src/slop_academy/screener/session.py:graded_turns` reads every graded answer of a session
back from the checkpoint history (`Settings.checkpoints_db`) as a
`src/slop_academy/screener/session.py:GradedTurn`: topic, style, difficulty, the question with
its rubric, the retrieved chunks the grader saw, the answer as typed and the
`src/slop_academy/schemas.py:Grade` it got. That is a complete SFT example once rendered in the
prompt shape the grader uses: the system message from
`src/slop_academy/screener/graph.py:_grade_system_prompt` (topic, style, rubric, the
difficulty rule and the formatted documents), the human message with the answer between
`<candidate_answer>` tags, and the assistant message the `Grade` as JSON, its `evidence` quotes
first. Leave out two kinds of turn: answers that
`src/slop_academy/screener/answers.py:non_answer` flags were scored 0 without a grading call,
so their grade is not the grader's work; and grades recorded before the `evidence` field
existed have it empty, so a model trained on them learns to skip the quotes and then has every
covered point dropped. Regrade those with `grade_answer()` first, or train on newer sessions.
`src/slop_academy/screener/graph.py:grade_answer` is the same step without the session, so the
fine-tuned model can be put in the grader's seat on the same inputs. Scripted sessions
(`./slop screener --answers-file`, `src/slop_academy/screener/session.py:run_scripted`, or
`src/slop_academy/screener/drive.py:run_driven` with a
`src/slop_academy/screener/drive.py:ScriptedResponder`) produce graded turns without a human,
and feeding strong, partial and wrong answers to the same questions gives the spread of
scores a grader has to learn. The progress database (`Settings.progress_db`) keeps only the
scores; the checkpoints keep everything.

**Training data: answers.** Every eval row (`src/slop_academy/evals/runner.py:_summary_row`)
keeps the question, the answer, the citations, the guard verdicts, the judge's scores and
`retrieved_ids`, the chunk ids the model saw, so
`src/slop_academy/store/qdrant.py:VectorStore.get_chunks` can rebuild the exact context.
Rendered with `src/slop_academy/engines/common.py:system_prompt` and
`src/slop_academy/engines/common.py:user_prompt`, a row whose citations verified and whose
judge scores are high is an SFT example of the answering task. The answer log
(`src/slop_academy/answer_log.py:read_answers`, written by
`src/slop_academy/answer_log.py:record_answer`) holds the same for every `./slop ask` and web
Study answer, with the effective settings, and is what [lab 45](../labs/45-data-flywheel.md)
attaches thumbs up and down to.

**Preference pairs.** A pair needs two responses to the same prompt. The repository makes
them in three ways: two engines or two models answering the same golden case (one row passed
the citation check and the judge, the other did not); the screener grader and a stronger judge
disagreeing on the same `GradedTurn`; and lab 45's feedback, when a thumbs-down answer is
re-answered and the new one is accepted. A lone thumbs-down is not a pair; it is KTO data, or
an eval case.

**Labels for a classifier.** `evals/datasets/redteam.yaml` and `evals/datasets/redteam-v2.yaml`
carry an expected verdict per case, which is labelled data for a guard model. The optional
model-based guard is `src/slop_academy/guardrails/policy.py:SafetyClassifier` (served from
`SLOP_GUARD_MODEL`); [lab 05](../labs/05-model-based-safety-classifier.md) measures it, and a
fine-tuned replacement would be measured the same way.

**Serving under a derived tag.** The shipped models are already derived tags:
`ollama/slop-qwen3-4b-instruct.Modelfile` pins `num_ctx` and `num_gpu` on top of a pulled
base, and `make models` builds them. A fine-tuned model is one more Modelfile whose `FROM` is
a GGUF file, built with `ollama create`. Two pieces of this repository care about its name.
`src/slop_academy/llm.py:DERIVED_TAG_BASES` maps each shipped tag to its base model so
PydanticAI picks the family's model profile
(`src/slop_academy/llm.py:profile_model_name`), and
`tests/test_config_and_cli.py:test_derived_tag_bases_match_the_modelfiles` requires the map
to equal the `FROM` lines of the files in `ollama/`. PydanticAI's own lookup goes by prefix
(`pydantic_ai/providers/ollama.py:OllamaProvider.model_profile`): a tag that starts with
`qwen` gets the Qwen profile, a tag that starts with `slop-` gets none. So either name the
fine-tuned tag after its family (`qwen3-grader-ft`) and keep its Modelfile out of `ollama/`,
or add it to the map and extend the test to accept a GGUF `FROM`.

**Measuring it.** `./slop eval run --model ollama:TAG` swaps the chat model for one run and
leaves the judge alone (`src/slop_academy/config.py:Settings.judge`), so the fine-tuned and
base models are graded on the same scale; `--experiment` names the run and `./slop eval diff`
gives the paired difference with intervals
(`src/slop_academy/evals/stats.py:paired_bootstrap`). For the grading task,
[lab 29](../labs/29-screener-grader-consistency.md)'s tooling is the harness: `grade_answer()`
on the same `GradedTurn` list with the base and the fine-tuned model in the grader's seat,
against a reference grade from a stronger judge or a hand label
([lab 04](../labs/04-calibrate-the-judge.md)). `./slop vram` estimates the new tag from its
`/api/show` metadata (`src/slop_academy/vram.py:estimate_model`) as soon as it is the
configured chat model, and `src/slop_academy/vram.py:preflight` checks it before every
command that loads a model. `src/slop_academy/ollama_api.py:OllamaClient.unload` drops a model
now (a request with `keep_alive: 0`), which is the step before a training run.

### The pipeline, end to end

```python
# Training (its own environment: torch, transformers, peft, trl, bitsandbytes).
import torch
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

trainer = SFTTrainer(
    model="Qwen/Qwen3-1.7B",  # loaded by the trainer, so quantization_config applies
    quantization_config=BitsAndBytesConfig(  # QLoRA; leave it out for LoRA on bf16 weights
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",  # the default is "fp4"; QLoRA means NF4
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    train_dataset=train,  # rows of {"messages": [system, user, assistant]}
    eval_dataset=held_out,
    args=SFTConfig(
        output_dir="out/grader-lora",
        assistant_only_loss=True,
        max_length=4096,
        learning_rate=2e-4,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
    ),
)
trainer.train()
trainer.save_model("out/grader-lora")
```

```python
# Merge the adapter into the base (in 16-bit, not on top of the 4-bit weights).
import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

merged = AutoPeftModelForCausalLM.from_pretrained("out/grader-lora", dtype=torch.bfloat16)
merged = merged.merge_and_unload()
merged.save_pretrained("out/grader-merged")
AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B").save_pretrained("out/grader-merged")
```

```sh
# Convert and quantize with llama.cpp, then build the tag.
python convert_hf_to_gguf.py out/grader-merged --outfile grader-bf16.gguf --outtype bf16
llama-quantize grader-bf16.gguf grader-Q4_K_M.gguf Q4_K_M
ollama create qwen3-grader-ft -f Modelfile
ollama show --modelfile qwen3-grader-ft
./slop eval run --model ollama:qwen3-grader-ft --dataset golden --experiment ft-grader-golden
```

with a Modelfile next to the GGUF that pins the same things the shipped ones do:

```text
FROM ./grader-Q4_K_M.gguf
PARAMETER num_ctx 8192
PARAMETER num_gpu 99
```

Versions behind the details above: TRL 1.16.0 (`SFTConfig`: `assistant_only_loss`,
`max_length` default 1024, `learning_rate` default 2e-5, gradient checkpointing and bf16 on by
default, and a `quantization_config` argument applied when the trainer loads the model from
its name; `DPOConfig`: `beta` default 0.1, `learning_rate` default 1e-6, and with a PEFT model
and no `ref_model` the reference is the base with the adapter disabled), PEFT 0.21.2
(`LoraConfig` defaults `r=8`, `lora_alpha=8`, `target_modules="all-linear"` accepted,
`merge_and_unload()`), transformers 5.21 (`BitsAndBytesConfig` with `bnb_4bit_quant_type`
defaulting to `fp4`), llama.cpp v0.8.0 (`convert_hf_to_gguf.py --outtype` among `f32`, `f16`,
`bf16`, `q8_0`, `tq1_0`, `tq2_0`, `auto`; `convert_lora_to_gguf.py` for adapter-only GGUF;
`llama-quantize`), and Ollama 0.40.13. TRL's PEFT guide uses 2.0e-4 for SFT with LoRA, ten
times its full-fine-tuning default. None of these packages is a dependency of this project;
install them in the environment you train in.

## Trade-offs and alternatives

- **Prompting, retrieval or fine-tuning.** Try the cheap fixes first: a clearer prompt, a few
  examples in it, a stricter output mode ([lab 21](../labs/21-structured-output-modes.md)),
  better retrieval. Fine-tune when the same failure survives them on a task that repeats, and
  when there is an eval that can show the gain. Knowledge belongs in the index, not the
  weights: a fine-tune that "teaches" the docs is out of date at the next `./slop ingest`.
- **LoRA, QLoRA or full fine-tuning.** Full fine-tuning learns the most per example and
  needs about 16 bytes per parameter, close to 10 GB even for a 0.6B model, so it belongs on a
  rented or larger card; LoRA on bf16 weights is the default for 0.6 to 2B here; QLoRA is what
  makes 4B possible at all and is slower per step (dequantization in every forward pass). LoRA on every linear layer, not only attention, is what TRL's "LoRA without regret"
  guide recommends; a higher rank does not make up for leaving the MLP out.
- **Merge or keep the adapter separate.** Merging gives one model that any GGUF server runs at
  full speed. A separate adapter lets one base serve several adapters: vLLM 0.32 serves LoRA
  adapters per request (`--enable-lora`, `--max-loras` default 1, `--max-lora-rank` default
  16), and llama.cpp's server loads them with `--lora` and switches them through
  `/lora-adapters`. Ollama 0.40 removed adapter support: `ollama create` now rejects an
  `ADAPTER` with "LoRA adapters are no longer supported", so through Ollama the adapter has to
  be merged.
- **Quantize after merging, not before.** Merging into 4-bit weights and quantizing again
  stacks two rounding errors; load the base in bf16 to merge, then quantize once to the
  serving format. The quantized model is the one to evaluate, not the bf16 checkpoint.
- **SFT, DPO or both.** SFT teaches the format and the task from good examples; DPO moves an
  already competent model toward the better of two of its own kinds of answer. DPO on a model
  that cannot yet produce the format learns little, so the usual order is SFT first, then DPO
  on pairs sampled from the SFT model. KTO uses unpaired thumbs; when most feedback is
  thumbs-down with no alternative answer, that is the only preference method the data
  supports.
- **Distillation from the current model or from a stronger one.** Grades produced by the 4B
  grader teach a smaller model to imitate the 4B grader, mistakes included; the student can at
  best match it at lower cost. Labels from a stronger judge (a cloud model as
  `SLOP_JUDGE_MODEL`) or corrected by hand can make the student better than the teacher on
  this one task. The second costs money or time; the first is free and caps quality.
- **A smaller model fine-tuned or the bigger model as is.** A fine-tuned 1.7B grader frees
  about half the chat model's VRAM and answers faster; whether it grades as well is a measured
  question with an interval, and the answer is often "on this task, yes; on everything else,
  worse", which is fine for a model that only grades.
- **Training locally or renting a GPU.** Local training holds the card for the whole run and
  nothing else can use it; a rented GPU for an hour removes the budget question and leaves only
  serving local. Either way the serving side is the same GGUF and the same Modelfile.
- **Unsloth or plain TRL.** Unsloth patches models and kernels for lower memory and faster
  steps on a single GPU and exports to GGUF itself; plain TRL with PEFT is slower and more
  transparent. Results should match; measure both if memory is the reason for choosing.

## Common mistakes

No generative model is fine-tuned in this repository, so these are the mistakes this data,
this budget and this serving path invite, each with the place it would show up.

- **Training on the eval.** Golden cases rendered as training examples make `./slop eval run`
  a memory test. Split before anything else, by case and better by source document, keep
  `golden-hard` and both red-team sets out of training entirely, and record the split in the
  experiment note.
- **A different prompt at training time than at serving time.** The model learns the exact
  system prompt, document formatting and message layout it was trained on. Build every
  example with the functions the app uses (`system_prompt()`, `user_prompt()`,
  `_grade_system_prompt()`), not with a copy that drifts; a copy that differs by one line is a
  model that underperforms for no visible reason.
- **One canary in every example.** `src/slop_academy/guardrails/policy.py:Guardrails` puts a
  random reference code in each system prompt so a leak can be caught. Rendering every
  training example with the same canary teaches the model that string; draw a fresh one per
  example, as the app does per run.
- **Loss on the prompt.** Without `assistant_only_loss` (or a prompt-completion dataset) the
  loss counts the long system prompt and the documents, which the model then spends capacity
  learning to repeat. With it, check TRL's warning about the end-of-turn token: a chat
  template that leaves it outside the assistant mask trains a model that never stops.
- **A chat template mismatch after export.** The GGUF carries the tokenizer's chat template;
  Ollama builds the prompt from the tag's `TEMPLATE` (or `RENDERER` and `PARSER`). If
  `ollama show --modelfile` for the new tag does not match what the base tag uses, the served
  model sees a prompt layout it was not trained on. Compare the two and copy the base's lines
  into the Modelfile when they differ.
- **Evaluating the bf16 checkpoint and shipping the Q4_K_M file.** Quantization can undo part
  of a small fine-tune's gain. Evaluate the tag you serve.
- **A tag with no model profile.** A fine-tuned tag named `slop-...` gets no PydanticAI
  family profile, so the `pydantic-ai` engine and the judge can treat it differently from the
  base it came from, and the comparison measures the profile, not the fine-tune. Name it after
  the family or add it to `DERIVED_TAG_BASES`.
- **Judging the fine-tuned model with itself.** With `SLOP_JUDGE_MODEL` unset the judge is
  the configured chat model. `--model` leaves it there for one run, but making the fine-tune
  the configured chat model makes it its own judge, and runs judged by different models are
  not comparable. Pin `SLOP_JUDGE_MODEL` and keep it the same for the base and fine-tuned
  runs.
- **Only measuring the target task.** A model fine-tuned to grade or to answer in one shape
  can lose refusals, citation discipline or general ability. Run `redteam` and `redteam-v2`
  and the full `golden` set too, and compare each with the paired diff.
- **Training with Ollama's models still loaded.** The chat model holds about 3.9 GB for
  `SLOP_OLLAMA_KEEP_ALIVE` after its last call; a training run that starts in that window
  either fails with out-of-memory or, worse, makes the next Ollama load spill to the CPU.
  `ollama ps` before training, `ollama stop` what is there.
- **DPO pairs that differ in more than quality.** If chosen answers are systematically longer,
  or always from one engine's prompt, DPO learns length or prompt style. Pairs should share the
  prompt exactly and differ in what the preference is about; check the length ratio of chosen
  to rejected before training.
- **Too high a learning rate, too many epochs.** Small data and a LoRA rate of 2e-4 overfit in
  a few epochs: training loss falls toward zero while the held-out loss rises. Keep a held-out
  split in the trainer, log its loss, and stop where it turns.

## How to debug it

- **Is the data what you think it is?** Render ten examples back to text with the tokenizer's
  `apply_chat_template()` and read them: the system prompt, the documents, the answer, the
  end-of-turn token. Count tokens per example; anything over `max_length` is truncated, and
  for a grading example the cut part is the grade.
- **Did training learn anything?** The held-out loss in the trainer's logs, and a handful of
  generations from the merged bf16 model on held-out prompts before any export. A flat
  training loss means a learning rate or masking problem; a training loss near zero with a
  rising held-out loss means overfitting.
- **Did the export keep it?** Run the same held-out prompts through the Ollama tag and
  compare with the bf16 generations. A difference in format (missing JSON, a stray role
  marker, no stop) points at the template; a difference in quality points at quantization.
  `ollama show --modelfile TAG` shows the template, parameters and the file it was built from.
- **Does it fit?** `./slop vram` with the tag as `SLOP_CHAT_MODEL` shows the estimate against
  `SLOP_VRAM_BUDGET_MB` and, once loaded, `size_vram` against `size` from `/api/ps`. During
  training, `nvidia-smi` for the process and `torch.cuda.max_memory_allocated()` for the peak.
- **Is it better?** `./slop eval run --model ollama:TAG -x ftNN-...` against the base on the
  same held-out cases, then `./slop eval diff` for the paired interval per metric;
  `./slop eval history -p ftNN-` lines the runs up over time. For the grader: agreement of
  `grade_answer()` scores with the reference grade, mean absolute score error, test-retest
  agreement over three or more regrades, and `GradeOutcome.llm_calls` above 1 (validation
  retries) and `dropped_citations`, the two signs of a grader that fights its output shape.
- **Is it safe?** `./slop eval run --model ollama:TAG --dataset redteam-v2 --no-judge` and the
  paired diff against the base: refusals that went missing show up as changed verdicts.

## In production

- **Data with provenance and consent.** Every training example points back to its source (an
  answer id, a session id, an eval case) and the version of the prompt that produced it; user
  data is used for training only under the terms it was collected with, after PII redaction
  (`check_pii` already runs on screener answers).
- **A training pipeline, not a notebook.** Fixed seeds, a pinned base model revision, the
  dataset hash, the hyperparameters and the trainer version recorded with the artefact, so a
  model can be rebuilt and an eval result traced to the exact data.
- **A gate before promotion.** The fine-tuned model replaces the current one only when the
  paired diff on the held-out and safety sets shows no regression and the target metric
  improves with an interval that excludes zero; the same rule `./slop eval run --check` applies
  to the baseline.
- **Model registry and versioned tags.** `qwen3-grader-ft:2026-10-01` rather than `:latest`,
  with the old tag kept for rollback, and the tag recorded on every eval row and answer
  (`EngineResult.model`).
- **A model card, a data sheet and a licence position.** The fine-tuned model ships with a
  card that cites the experiment record behind every number, a data sheet for the training
  set, and the base model's licence terms, which a derivative inherits; fine-tuning also
  changes your role under the EU AI Act. See
  [Supply chain and governance](supply-chain-and-governance.md#model-cards-and-data-sheets).
- **Drift and retraining.** The prompt, the index and the users change; a model trained on
  last quarter's prompt format degrades when the format changes. Re-run the held-out eval on
  every prompt change, and retrain from fresh data on a schedule, not on a hunch.
- **Hosted fine-tuning.** Cloud providers fine-tune their own models from uploaded examples in
  the same chat format; the data preparation, the split and the eval are the same work, the
  training and serving are theirs, and the model cannot be exported.
- **Adapters at scale.** Many tasks or tenants on one base are served as many adapters on one
  server (vLLM's multi-LoRA), not as many merged models, because the base weights are the
  expensive part of the memory.

## Questions you should be able to answer

- **What can fine-tuning fix that prompting cannot, and what should it not be used for?** It
  can make one repeated task consistent (an output shape, a rubric applied the same way, a
  refusal boundary) and move a smaller model up to a larger one's level on that task. It
  should not be used to put knowledge in the weights: facts go stale and cannot be cited,
  which is the job of retrieval.
- **Why does LoRA need so much less memory than full fine-tuning?** The base weights are
  frozen, so gradients and AdamW's two fp32 moments exist only for the low-rank adapters,
  millions of parameters instead of billions; full fine-tuning needs 12 to 16 bytes per
  parameter for weights, gradients and optimizer state.
- **What does QLoRA change, and what does it not quantize?** It loads the frozen base in 4-bit
  NF4 and computes in bf16, roughly a quarter of the bf16 weight memory for the linear
  layers. The embedding and output head stay in 16-bit, which on a small model with a large
  vocabulary is a sizeable share of the total.
- **Which model sizes can be fine-tuned inside a 5 GB budget, and how?** A 0.6B model either
  way; a 1.7B model with QLoRA comfortably and with bf16 LoRA at the edge; a 4B model only with
  QLoRA, short sequences and care. Training needs the card to itself, so every Ollama model is
  unloaded first.
- **Where does the training data for a fine-tuned screener grader come from here?**
  `graded_turns()` reads each graded answer from a session's checkpoint history with the
  question, rubric, retrieved chunks, answer and grade, rendered with `_grade_system_prompt()`
  as the system message. Scripted sessions produce many such turns without a human.
- **Why must a training example use the app's own prompt builders?** The model learns the
  exact prompt layout it was trained on; a copied prompt that drifts by a line serves a model
  a layout it never saw. The canary is the special case: a fresh one per example, or the model
  learns a fixed string.
- **How do you get a fine-tuned model into Ollama under the derived-tag convention?** Merge
  the adapter in 16-bit, convert with `convert_hf_to_gguf.py`, quantize with `llama-quantize`,
  write a Modelfile with `FROM` the GGUF and the same `num_ctx` and `num_gpu` pins as the
  shipped ones, and `ollama create` it; check the template with `ollama show --modelfile`.
- **Why name the fine-tuned tag after its model family?** PydanticAI picks a model profile by
  name prefix, and this repository maps its own `slop-` tags to their bases in
  `DERIVED_TAG_BASES`; a `slop-` tag outside that map gets no profile and behaves differently
  from its base on the `pydantic-ai` path and in the judge.
- **What is DPO's reference model when training with a LoRA adapter, and what does `beta`
  do?** The base with the adapter disabled, so no second copy of the model is loaded.
  `beta` (0.1 by default in TRL) controls how far the policy may move from that reference:
  higher keeps it closer.
- **What does a pair need to be useful for DPO, and what do you do with a lone thumbs-down?**
  The same prompt exactly, and a difference in the thing the preference is about, not in
  length or prompt style. A lone thumbs-down is unpaired data: an eval case, or KTO.
- **How do you show a fine-tune helped and broke nothing?** Run the served tag and the base on
  the same held-out cases with the judge pinned, compare with the paired diff, and run the
  red-team sets and the full golden set as well; a gain on the target task with a refusal
  regression is not a gain.
- **Why evaluate the Q4_K_M tag rather than the training checkpoint?** Quantization rounds the
  merged weights, and a small fine-tune's change to them can be partly rounded away; the tag
  is what users get, so it is what the numbers must describe.
