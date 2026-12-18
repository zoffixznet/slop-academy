# Lab 46 solution notes: fine-tuning a small screener grader with LoRA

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
   grade as JSON with its keys in the order Ollama's schema-constrained decoding forces at
   serving time, which is not the order `Grade` declares them in (see Gotchas: the first
   training run got this wrong and paid for it).
4. **QLoRA on Qwen3-1.7B**, rank 16, alpha 32, every linear layer, completion-only loss,
   two epochs, the held-out rows as the trainer's eval set, the process capped at 41% of the
   card (`torch.cuda.set_per_process_memory_fraction`), then the adapter merged into the
   bf16 base on the CPU. The merged model goes through `convert_hf_to_gguf.py` to f16 and
   `ollama create -q q4_K_M` into `slop-grader-1.7b`. The untuned base goes through the same
   conversion and quantization into `slop-qwen3-1.7b-base` with the same Modelfile, so the
   two tags differ in the adapter and, it turned out, one tensor layout detail (Gotchas).
5. **Measurement is lab 29's harness with the grader as a parameter.** Each of the three
   graders (the default 4B, the base 1.7B, the tuned 1.7B) grades every held-out
   (question, rung) item three times through `grade_answer()`. Agreement with the default
   grader is the mean over every (student repeat, teacher repeat) pair of an item; the
   default grader's own row pairs its repeats with each other, which is its test-retest
   agreement and the ceiling for a student trained on its grades. Intervals are a cluster
   bootstrap over held-out questions, not over grades: the five rungs of one question share
   its rubric and documents.

## The code

The branch `solutions/lab-46` holds the full change (about 2,000 lines over seven files with
the tests); the snippets below are the parts that carry the design.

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
        "completion": [{"role": "assistant", "content": grade_json(grade)}],  # decoder's order
        "chat_template_kwargs": {"enable_thinking": False},
        "question_id": turn.question_id, "rung": rung, "score": grade.score,
        "heldout": heldout, "llm_calls": llm_calls, "dropped_citations": dropped_citations,
    }
```

The completion's key order is the decoder's, not the schema's. Ollama turns the JSON schema
into a grammar through a sorted map, so a constrained object comes out with its required keys
in alphabetical order and then its optional ones, also alphabetical; `grade_json()` writes the
target the same way, nested citations included:

```python
def constrained_key_order(schema):
    props = sorted(schema.get("properties", {}))
    required = set(schema.get("required", ()))
    return [p for p in props if p in required] + [p for p in props if p not in required]

# Grade: covered, feedback, missed, model_answer, score, summary, citations, follow_up
```

The export grades each (turn, rung) once with `settings.grader` (the chat model unless
`SLOP_GRADER_MODEL` says otherwise), appends one line per grade and skips what is on file, so
the hour of teacher time can be taken in chunks (`--limit`, `--heldout-first`).
`--reorder` rewrites the completions already on file in the decoder's order without grading
anything, which is how the second training run reused the first run's teacher grades.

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
                   warmup_steps=warmup_steps(len(train), 8, 2),  # 3% of the steps, whole
                   bf16=True, gradient_checkpointing=True, max_length=4096,
                   completion_only_loss=True, eval_strategy="steps", eval_steps=31,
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
    tail = (1.0 - confidence) / 2.0 * 100.0
    lo, hi = np.percentile(values, [tail, 100.0 - tail])
    return Interval(mean=point, lo=min(lo, point), hi=max(hi, point), n=len(keys))
```

The measurement script writes one line per grade. A grade that never matches the schema
after every retry (`ScreenerGenerationError`) is a line with a null score and the error: a
measured failure of that grader, counted in the table's "grades with no valid output" row and
left out of every agreement figure, not a crash that loses the run and not something a
resumed run grades again.

`grader_report()` builds one `GraderReport` per grader from the measurement rows (pairs of
scores per question, covered-point agreement, ladder violations per (question, repeat),
test-retest pairs, calls, dropped citations, latency) and `report_table()` prints them side
by side; `paired_bootstrap()` from `src/slop_academy/evals/stats.py` gives the per-question
difference in absolute score error between the tuned and the base grader.

## Measurement

### Training set and training

661 teacher grades from the default grader (`slop-qwen3-4b-instruct`): 501 training rows
over 101 bank questions and 160 held-out rows, the full ladder of all 32 held-out questions.
The teacher averaged 1.51 model calls and 14.0 s per grade while recording (the slow chunk
behind the rate guard included). Training scores: 229 zeros, 18 ones, 23 twos, 54 threes,
50 fours, 127 fives; mean teacher score per rung: strong 4.93, half 3.63, neighbour 1.29,
weak 0.38, empty 0.33. Prompts run up to 3,945 tokens (median 2,212, 95th percentile
3,135), so `max_length=4096` dropped nothing; a completion averages 373 tokens.

QLoRA on Qwen3-1.7B, 17.4M trainable parameters, 126 optimizer steps (two epochs of 63, 4
warmup steps): 17.4 minutes of training with a peak of 2.55 GB allocated (2.66 GB reserved)
under the 41% cap, so the chunked loss the lab suggests was not needed at this length. Two
runs, identical but for the key order of the targets (see Gotchas):

| step | epoch | eval loss, run 1 | eval loss, run 2 | eval token accuracy, run 2 |
|---|---|---|---|---|
| 31 | 0.5 | 0.604 | 0.594 | 0.832 |
| 62 | 1.0 | 0.548 | 0.541 | 0.843 |
| 93 | 1.5 | 0.532 | 0.526 | 0.848 |
| 124 | 2.0 | 0.530 | 0.523 | 0.848 |

Training loss went from 1.78 at step 5 to about 0.6 by step 30 and between 0.41 and 0.58
after that. The held-out loss is still falling slowly at the end of the second epoch and
never turns up, so two epochs did not overfit by this measure; the measure is per token,
though, and a grade is 370 tokens of which the score is one (next section).

### Held-out comparison

Each grader graded every held-out (question, rung) three times through `grade_answer()`, 480
grades per grader; the default grader's first repeat is the export's held-out grades. Every
interval is a 95% cluster bootstrap over the 32 held-out questions. "Tuned" is the second run;
the first run's column is below.

| metric | default 4B (ceiling) | base 1.7B | tuned 1.7B |
|---|---|---|---|
| grades with no valid output | 0 | 0 | 0 |
| exact agreement with the default grader | 0.82 [0.77, 0.86] | 0.24 [0.22, 0.26] | 0.45 [0.40, 0.50] |
| within one point | 0.94 [0.91, 0.97] | 0.39 [0.35, 0.43] | 0.56 [0.51, 0.61] |
| quadratic-weighted kappa | 0.92 [0.86, 0.96] | 0.13 [0.09, 0.18] | 0.29 [0.23, 0.35] |
| mean absolute score error | 0.30 [0.20, 0.41] | 2.50 [2.34, 2.67] | 1.90 [1.73, 2.07] |
| rubric-point agreement (covered) | 0.89 [0.85, 0.92] | 0.48 [0.45, 0.51] | 0.57 [0.53, 0.61] |
| ladder-order violations (share of pairs) | 0.01 [0.00, 0.02] | 0.11 [0.08, 0.15] | 0.22 [0.18, 0.26] |
| test-retest exact agreement | 0.82 [0.77, 0.86] | 0.84 [0.79, 0.89] | 0.89 [0.85, 0.93] |
| test-retest score SD | 0.60 | 0.57 | 0.67 |
| model calls per grade | 1.46 | 1.37 | 1.66 |
| citations dropped per grade | 0.29 | 0.00 | 0.56 |
| latency per grade (s) | 9.6 | 2.3 | 4.2 |

The default grader's column against itself is its test-retest agreement: 0.82 exact, kappa
0.92. That is the ceiling for anything trained on its grades, and the tuned grader is far
under it.

Mean score per rung:

| rung | default 4B | base 1.7B | tuned 1.7B |
|---|---|---|---|
| strong | 4.89 | 4.88 | 4.99 |
| half | 3.46 | 4.92 | 4.04 |
| neighbour | 1.48 | 4.50 | 3.73 |
| weak | 0.12 | 2.93 | 1.17 |
| empty | 0.05 | 4.81 | 4.98 |

Paired over the 32 questions (`paired_bootstrap()` on the per-question mean absolute score
error): tuned minus base is -0.61 [-0.82, -0.41], so the tuned grader is closer to the default
one than the untuned base, and the second run minus the first is -0.36 [-0.58, -0.16], so the
key-order fix is a real improvement too. The first run's column for the record: exact 0.36
[0.31, 0.40], within one 0.47 [0.42, 0.53], kappa 0.20 [0.14, 0.27], absolute error 2.25
[2.05, 2.48], covered agreement 0.44 [0.41, 0.47], ladder violations 0.14 [0.10, 0.17],
1.86 calls and 1.06 dropped citations per grade, empty rung 5.00.

What the rows say:

- The base model is a rubber stamp: everything from the strong answer down to an empty one
  scores between 4.5 and 4.9, except the "it depends" dodge at 2.9. Its 0.24 exact agreement
  is the strong rung (0.88 exact there, 0.00 to 0.14 on the others).
- Fine-tuning moved the half, neighbour and weak rungs the right way (4.92 to 4.04, 4.50 to
  3.73, 2.93 to 1.17; exact agreement on the dodge went from 0.14 to 0.67), but the empty
  answer still scores 4.98 (0.01 exact). The grader writes `covered`
  first (the decoder's order) and fills it with every rubric point, and the prompt carries
  the bank's model answer as its last document: a small model "finds" the points in the
  documents, not in the candidate's answer.
- The ladder violations went up, from 0.11 to 0.22, and that is the same failure. A grader
  that gives every rung a 5 violates nothing (ties are not violations); an empty answer
  scored 5 outranks the half answer, the neighbour's answer and the dodge, and each of those
  pairs is a violation.
- Test-retest of 0.89 is higher than the teacher's own 0.82. Consistency is not accuracy:
  the tuned grader reliably gives an empty answer full marks.
- It retries more than the teacher (1.66 calls per grade against 1.46): its grades fail the
  grade validation more often and get the problems fed back, and 0.56 citations per grade
  are still unverifiable and dropped in the end, against the teacher's 0.29. It is still
  twice as fast as the teacher, 4.2 s against 9.6 s, and the
  base is faster again because its grades are short.

### Where the empty-answer failure comes from

Eight held-out questions, three rungs each (24 prompts), greedy, scored against the teacher's
grade; each cell is exact matches out of 8:

| model | empty | half | neighbour |
|---|---|---|---|
| merged bf16 model in transformers, no grammar | 1 | 3 | 3 |
| f16 GGUF in Ollama, schema-constrained | 3 | 3 | 3 |
| q8_0 GGUF in Ollama, schema-constrained | 1 | 4 | 3 |
| q4_K_M GGUF (the served tag), schema-constrained | 0 | 3 | 3 |
| q4_K_M, raw prompt rendered by the training template | 0 | 3 | 5 |

The unquantized merged model already scores most empty answers 3 or 5, so the failure is in
what the model learned, not in the conversion or the quantization; q4_K_M makes the empty
rung uniformly 5 where higher precisions occasionally get it right, a difference eight items
cannot resolve. Sending the training template's own rendering through `raw` gives the same
prompt token count as the served chat template on all 24 prompts; the outputs differ on four
of them, all at a near tie between scores, which is in line with greedy decoding on 4-bit
weights rather than a template mismatch. Up to two of each eight ran to the 900-token limit
without closing the JSON (counted as misses).

### VRAM and the screener end to end

`./slop vram` with `SLOP_GRADER_MODEL=ollama:slop-grader-1.7b` puts the grader at 2,202 MB
(1,056 MB weights, 896 MB KV cache at 8K context, 250 MB buffers) next to the chat model's
3,784 MB: 6,297 MB with the embedder, over the 5,000 MB budget, so the two never stay loaded
together and the screener needs `SLOP_OLLAMA_KEEP_ALIVE=0`. `ollama ps` with the grader alone
shows 2.16 GB, 100% on the GPU; the same weights at q8_0 take 2.89 GB and at f16 4.50 GB.
The untuned base tag is 1.3 GB on disk against the tuned tag's 1.1 GB (Gotchas).

`./slop screener --bank -q 3` with the tuned grader and keep-alive 0, sampling `/api/ps` every
half second: the grader was the only model resident whenever it was loaded (2.16 GB at peak),
and nothing was co-resident with it at any sample. The first run's session finished three
questions with scores 0, 2 and 5; its 0 came with all five rubric points in `covered` and
none in `missed`, a grade that contradicts itself, which is the covered-first order showing
in the product. The second run's session paused waiting for a fourth scripted answer the
answers file did not have, so it gives the memory samples and no session score.

### Verdict

Not good enough to replace the default grader. The tuned 1.7B is better than the untuned one
on every agreement number (absolute error 0.61 points lower, paired), twice as fast as the
default grader and 2.2 GB of VRAM against its 3.8 GB, but its kappa is 0.29 against a ceiling
of 0.92, its ladder is worse than the base's, and it gives an empty answer full marks. For the
screener, a grader that rewards silence is worse than a slow one.

## Gotchas

- Ollama's schema-constrained decoding does not keep the schema's key order. Its grammar
  converter holds the schema in a sorted map, so a constrained `Grade` comes out as
  `covered`, `feedback`, `missed`, `model_answer`, `score`, `summary` (the required keys,
  alphabetical), then `citations` and `follow_up`. The first training run used the declared
  order, score first; served with the schema, the tuned model was forced to write the rubric
  points, the feedback and the model answer before the score it had learned to open with,
  went off its training distribution and looped to the token limit on half the spot checks.
  Without the schema it wrote score first and graded those same neighbour answers 0. Check
  the order by sending one prompt with and without `format`, and train on the order the
  decoder forces; the second run, on the same grades re-serialized, is 0.36 points of
  absolute error better, paired.
- transformers 5 removed `warmup_ratio` from the training arguments, and a fractional
  `warmup_steps` is read as a ratio in the newest versions and rejected in older ones, so
  the script computes 3% of the optimizer steps itself and passes a whole number
  (`warmup_steps(501, 8, 2)` is 4).
- The stock `qwen3:1.7b` template appends ` /no_think` to the last user turn when thinking
  is off. The training rendering never contains it, so a Modelfile copied from that tag
  serves a prompt the model was not trained on. The Modelfile above renders exactly what
  `apply_chat_template(..., enable_thinking=False)` does, and the prompt check compares
  the token counts on held-out prompts (identical on every one).
- Teacher grading once crawled at 139 s per grade, against 10 to 14 s normally, while another
  model shared the card and the teacher was partly off the GPU. The export runs under a guard
  that stops it when the rate stays above 40 s per grade or `ollama ps` shows the model not
  fully on the GPU; the export resumes from its file, so stopping costs nothing.
- A small grader can fail to produce a valid grade after every retry: the untuned base did
  it twice during its 480 grades, and the first
  version of the measurement script let `ScreenerGenerationError` end the run (the
  traceback shows JSON that parsed and did not validate). It is a
  measured outcome of that grader, so the script records it as a row with a null score and
  the error, the table counts it, and a resumed run does not retry it. Both items graded
  fine when the run resumed, which is why the final table shows none.
- `convert_hf_to_gguf.py` on the Hugging Face snapshot keeps a separate `output.weight`
  (the snapshot stores `lm_head` even though the embeddings are tied), while the merged
  model saved by transformers drops it. The two GGUFs differ by that one 622 MB tensor in
  f16, and after `-q q4_K_M` the base tag is 1.3 GB against the tuned one's 1.1 GB: the
  output projection's values are the same, but the quantizer treats a tied embedding and a
  separate output tensor differently. Convert both from a `save_pretrained()` copy if you
  want byte-for-byte like with like.
- Token-level eval loss is a weak guide for a grader. It fell steadily and never turned up,
  while the one token that matters, the score, is a fraction of a percent of a 370-token
  completion; the held-out grades are the measurement, not the loss.
- The base model's ladder looks better than the tuned one's (0.11 against 0.22 violations)
  only because it scores every rung alike. Read the per-rung means next to the violation rate.

## What to try next

- Put the decision where the loss sees it. A grade is 370 tokens of prose and a one-token
  score; train a target with the score and the covered list weighted up (a per-token loss
  weight), or train on a short target (score, covered, missed) and let the app fill the prose
  from a second, cheaper call. Measure the empty rung first: it is the cheapest symptom.
- Train on more empty and off-topic answers. About 100 empty answers among 501 rows did not
  teach the model to look at the candidate's turn instead of the model answer in the
  documents; a few hundred more rows of empty, one-line and neighbour answers cost teacher
  time only, and the ladder makes them free to label.
- Try Qwen3-4B with QLoRA. Peak training memory was 2.55 GB for the 1.7B; the 4B's 4-bit
  weights add about 1.5 GB, which may still fit the 41% cap at batch size 1, and a 4B student
  of a 4B teacher is a fairer test of whether the data or the size is the limit.
- Serve at q8_0 and measure the same table: 2.89 GB resident, still a single-model fit, and
  the spot check hints the empty rung is a little less broken above 4 bits.
- The stretch goal: regrade the training turns with a stronger judge, which needs a cloud
  key, and measure against hand labels on the held-out set rather than against the default
  grader.
- Compare the unmerged adapter served through llama-server's `--lora` on the base GGUF with the
  merged model, as the lab's stretch goal suggests, on the 24 spot-check prompts above (Ollama
  0.40 and later reject an `ADAPTER` line, so this runs outside Ollama).
