# Lab 46 solution notes: fine-tuning a small screener grader with LoRA

## STATUS

Work in progress on branch `solutions/lab-46`; this section goes before the final commit.

Done and committed: `src/slop_academy/screener/distill.py`, the four `scripts/lab46_*.py`
scripts and their tests (green, ruff clean); the lab environment with the pinned requirements
(`/tmp/slop-lab-46-ft`, `HF_HOME=/tmp/slop-lab-46-hf` with the `Qwen/Qwen3-1.7B` and `0.6B`
weights, llama.cpp at `/tmp/slop-lab-46-llama.cpp`); the untuned base converted to an f16 GGUF
and a Modelfile for each tag under `/tmp/slop-lab-46-data/lab46/`; 421 teacher grades on file
(`grades.jsonl`: all 160 held-out rows over the 32 held-out questions, 261 training rows over
53 questions, but only four topics with more than one training question).

In progress, unattended: `/tmp/slop-lab-46-run/driver.sh` (detached with `setsid`, log
`driver.log`, per-phase logs next to it, a `phaseN.ok` marker per finished phase). It takes the
shared model lock once per phase and stops at the first failure: phase 2 grades 240 more
training rows (one question per topic in turn, rate guard kills it above 40 s per grade or if
the model is not fully on the GPU); phase 3 trains QLoRA on the 1.7B (`--vram-fraction 0.41`,
`MemoryMax=8G`), merges (falls back to `--merge-only`), converts, creates both tags, runs the
prompt check (`/tmp/slop-lab-46-check.py` -> `prompt-check.json`) and `slop vram` ->
`vram-grader.txt`; phase 4 measures each grader in its own lock slot, three repeats, the
export's held-out grades imported as the default grader's first repeat (`measure.jsonl`);
phase 5 runs the screener end to end with `SLOP_GRADER_MODEL=ollama:slop-grader-1.7b` and
`SLOP_OLLAMA_KEEP_ALIVE=0` (`phase5.json`, `phase5-ps.log` samples the resident VRAM).
Check `driver.log` for `DRIVER_DONE` or `DRIVER_FAILED <phase>` before starting anything; if
the driver is still running (`pgrep -f driver.sh`), do not start a second one. If it failed,
fix the phase and rerun `driver.sh`: finished phases are skipped by their `.ok` files, the
export and the measurement resume from their files.

Then: `uv run python scripts/lab46_stats.py /tmp/slop-lab-46-data/lab46/measure.jsonl
--reference ollama:slop-qwen3-4b-instruct --base ollama:slop-qwen3-1.7b-base --tuned
ollama:slop-grader-1.7b --grades /tmp/slop-lab-46-data/lab46/grades.jsonl` (CPU, no lock);
`run-1.7b/training.json` has the loss curve, wall time and peak memory; write Measurement,
Gotchas (the stock `qwen3:1.7b` template appends ` /no_think` to the last user turn when
thinking is off, which the training rendering never contains; a chunk of teacher grading once
crawled at 139 s per grade while another model shared the card, hence the guard) and What to
try next below, remove this section, rebase on master if cheap, make the docs commit (notes
plus the pointer at the end of the lab), remove the worktree, the `/tmp/slop-lab-46*`
directories and the two derived tags.

Open this only after attempting [the lab](../46-fine-tune-the-grader.md).

## Approach

The grader is the most repeated structured task in the app and has a fixed prompt
(`grade_messages()` in `src/slop_academy/screener/graph.py`) and a fixed output (`Grade`), so
it is the natural distillation target: a 1.7B model trained on the default 4B grader's own
verdicts, served under a derived tag, measured against the model it learned from.

1. **Data from the question bank, not from typed sessions.** The 209 bank questions each
   ship a rubric and a hand-written model answer, which gives an answer ladder with no
   writer model and no judgement calls: the model answer (`strong`), its first half cut at a
   sentence boundary (`half`), another bank question's model answer on the same topic and
   style (`neighbour`: fluent, on topic, not an answer to this question), lab 29's "it
   depends on the trade-offs" one-liner (`weak`) and the empty string (`empty`). Five answers
   per question, 1,045 in all, and a known order down the ladder. Recorded sessions can be
   added as one more rung (`typed`, with the score on record kept for reference), but the
   target is always a fresh grade from `grade_answer()`: the stored grade of a bank session
   carries the bank's model answer in place of the grader's own, and a session's follow-up
   reply is folded into its notes, so re-grading costs model time instead of guesses about
   what the student should imitate. The teacher's grade is the tidied one `grade_answer()`
   returns (every rubric point in exactly one list, unverifiable citations dropped, chunk
   ids scrubbed from the prose): the student learns the shape the app stores.
2. **Split by question, first.** Two questions per topic (32 of 209, spread over styles)
   are drawn once from a seeded generator and written to `heldout.txt` before anything is
   graded; every later step reads that file. Nothing from a held-out question is trained
   on, including its documents and rubric.
3. **The exact prompt.** A training row's prompt is the two messages `grade_messages()`
   returns for the redacted answer (the one `grade_answer()` sent), in the prompt-completion
   chat shape TRL takes, with `enable_thinking: false` so the rendered assistant turn starts
   with the empty think block the app's `think: false` produces. The completion is the
   grade as JSON with keys in schema order, which is the order Ollama's schema-constrained
   decoder emits them in.
4. **QLoRA on Qwen3-1.7B**, rank 16, alpha 32, every linear layer, completion-only loss,
   two epochs, the held-out rows as the trainer's eval set, the process capped at 41% of the
   card (`torch.cuda.set_per_process_memory_fraction`), then the adapter merged into the
   bf16 base on the CPU. The merged model goes through `convert_hf_to_gguf.py` to f16 and
   `ollama create -q q4_K_M` into `slop-grader-1.7b`. The untuned base goes through the same
   conversion and quantization into `slop-qwen3-1.7b-base` with the same Modelfile, so the
   two tags differ in nothing but the adapter.
5. **Measurement is lab 29's harness with the grader as a parameter.** Each of the three
   graders (the default 4B, the base 1.7B, the tuned 1.7B) grades every held-out
   (question, rung) item three times through `grade_answer()`. Agreement with the default
   grader is the mean over every (student repeat, teacher repeat) pair of an item; the
   default grader's own row pairs its repeats with each other, which is its test-retest
   agreement and the ceiling for a student trained on its grades. Intervals are a cluster
   bootstrap over held-out questions, not over grades: the five rungs of one question share
   its rubric and documents.

## The code

Five pieces: the ladder, the split, the training rows and the statistics in
`src/slop_academy/screener/distill.py`; `scripts/lab46_export.py` (turns and teacher grades
to JSONL, resumable); `scripts/lab46_train.py` (the lab's environment: TRL, PEFT,
bitsandbytes); `scripts/lab46_measure.py` (held-out grades per grader and repeat, resumable);
`scripts/lab46_stats.py` (the tables). Tests: `tests/test_lab46_distill.py` and
`tests/test_lab46_scripts.py`, on the fixture bank with the fake structured chat.

The ladder, deterministic per question so every run grades the same text:

```python
RUNGS = ("strong", "half", "neighbour", "weak", "empty")
RUNG_RANK = {"strong": 0, "half": 1, "neighbour": 2, "weak": 2, "empty": 3}

def ladder(q: BankQuestion, bank: QuestionBank, seed: int = 0) -> dict[str, str]:
    rng = random.Random(f"{seed}:{q.id}")
    strong = q.model_answer.strip()
    return {
        "strong": strong,
        "half": half_answer(strong),            # first half of the sentences
        "neighbour": neighbour_answer(q, bank, rng),  # same topic and style, another question
        "weak": WEAK_ANSWER,
        "empty": "",
    }
```

A bank turn is grounded exactly as a bank session grounds it (`ground()` in
`src/slop_academy/screener/bank.py`: the named documents, then the model answer as the last
document), and a training row is the grader's own prompt:

```python
def training_row(turn, rung, clean_answer, grade, *, heldout, llm_calls=1, dropped_citations=0):
    system, user = grade_messages(turn.question, turn.retrieved, clean_answer,
                                  topic=turn.topic, style=turn.style, difficulty=turn.difficulty)
    return {
        "prompt": [{"role": "system", "content": system.content},
                   {"role": "user", "content": user.content}],
        "completion": [{"role": "assistant", "content": json.dumps(grade.model_dump())}],
        "chat_template_kwargs": {"enable_thinking": False},
        "question_id": turn.question_id, "rung": rung, "score": grade.score,
        "heldout": heldout, "llm_calls": llm_calls, "dropped_citations": dropped_citations,
    }
```

The export grades each (turn, rung) once with `settings.grader` (the chat model unless
`SLOP_GRADER_MODEL` says otherwise), appends one line per grade and skips what is on file, so
the hour of teacher time can be taken in chunks (`--limit`, `--heldout-first`).

The training script, the part that runs in the lab's environment:

```python
model = AutoModelForCausalLM.from_pretrained(
    base, dtype=torch.bfloat16, device_map={"": 0},
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.bfloat16,
                                           bnb_4bit_use_double_quant=True),
)
trainer = SFTTrainer(
    model=model, processing_class=tok,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                           target_modules="all-linear", task_type="CAUSAL_LM"),
    train_dataset=Dataset.from_list(train), eval_dataset=Dataset.from_list(held_out),
    args=SFTConfig(per_device_train_batch_size=1, gradient_accumulation_steps=8,
                   num_train_epochs=2, learning_rate=1e-4, lr_scheduler_type="cosine",
                   bf16=True, gradient_checkpointing=True, max_length=4096,
                   completion_only_loss=True, eval_strategy="steps", eval_steps=55,
                   save_strategy="no", report_to="none"),
)
trainer.train()
trainer.save_model(out / "adapter")
# merge in bf16 on the CPU, never on top of the 4-bit weights
base_model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": "cpu"})
merged = PeftModel.from_pretrained(base_model, out / "adapter").merge_and_unload()
merged.save_pretrained(out / "merged"); tok.save_pretrained(out / "merged")
```

Before training, the script renders the first example twice, as a prompt with the
generation prompt and as the full conversation, and asserts the first is a prefix of the
second: that is the property TRL's completion mask relies on, and with Qwen3's template it
holds only because `enable_thinking: false` puts the empty think block in both renderings.

The Modelfile. The lab suggests copying the base tag's `TEMPLATE`; see Gotchas for why
that template is not the training rendering, and this one is:

```text
FROM ./grader-f16.gguf
PARAMETER num_ctx 8192
PARAMETER num_gpu 99
TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ .Content }}{{ if not $last }}<|im_end|>
{{ end }}
{{- end }}
{{- if and $last (ne .Role "assistant") }}<|im_start|>assistant
<think>

</think>

{{ end }}
{{- end }}"""
PARAMETER stop <|im_start|>
PARAMETER stop <|im_end|>
PARAMETER repeat_penalty 1
PARAMETER top_k 20
PARAMETER top_p 0.95
```

The statistics: quadratic-weighted kappa over the six score levels, rubric-point agreement
(the share of points both grades put in the same list), ladder violations (a worse rung
scored above a better one, over the pairs whose order is known: the dodge and the
neighbour's answer are both wrong and are not ordered against each other), and the cluster
bootstrap:

```python
def cluster_bootstrap(clusters, statistic, resamples=2000, seed=0, confidence=0.95):
    keys = list(clusters)
    point = statistic([item for k in keys for item in clusters[k]])
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        pick = rng.integers(0, len(keys), size=len(keys))
        value = statistic([item for i in pick for item in clusters[keys[i]]])
        if value is not None:
            values.append(value)
    lo, hi = np.percentile(values, [2.5, 97.5])
    return Interval(mean=point, lo=min(lo, point), hi=max(hi, point), n=len(keys))
```

`grader_report()` builds one `GraderReport` per grader from the measurement rows (pairs of
scores per question, covered-point agreement, ladder violations per (question, repeat),
test-retest pairs, calls, dropped citations, latency) and `report_table()` prints them side
by side; `paired_bootstrap()` from `src/slop_academy/evals/stats.py` gives the per-question
difference in absolute score error between the tuned and the base grader.

## Measurement

(to be written)

## Gotchas

(to be written)

## What to try next

(to be written)
