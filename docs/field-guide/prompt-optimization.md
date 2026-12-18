# Prompt optimization: DSPy signatures, modules, optimizers, and what a small local model can learn from them

## The concept

Prompt optimization treats the prompt as a parameter to fit rather than text to edit. You
declare what a model step takes and returns, you supply examples and a metric, and an
optimizer searches over the instruction text and the demonstrations in the prompt, keeping
what scores. The output is a "compiled" program: a prompt chosen by measurement on your
cases, for your model, instead of by taste. DSPy is the framework that turned this into a
workflow, and this page is written against DSPy 3.4.1. Its parts are a vocabulary worth
knowing even if you never run an optimizer, because every one of them has a counterpart in
how this repository already asks a model for an answer.

### Signatures and modules

A signature declares the fields of one model step. The inline form is a string,
`"context, question -> answer"`; the class form subclasses `dspy.Signature`, gives each field
a type and a description with `dspy.InputField()` and `dspy.OutputField()`, and puts the
instruction in the docstring. Output fields can be typed (`bool`, `list[Citation]` with
`Citation` a pydantic model), and the adapter then both asks for and validates that type.

A module runs a signature. `dspy.Predict` sends it as is; `dspy.ChainOfThought` adds a
`reasoning` output field in front of the others, so the model writes its rationale first;
`dspy.ReAct` wraps tools in a loop; and `dspy.Module` is the base for composing several
steps into one program with a `forward()` method. A module holds state: its instruction and
its demonstrations, which is what an optimizer changes. `save()` writes that state to JSON
(instructions and demos, not code, unless `save_program=True`), and `load()` restores it
into a program of the same shape.

The model is a `dspy.LM`. It is litellm underneath, so the model string carries a provider
prefix: `openai/<tag>` with `api_base="http://localhost:11434/v1"` and any non-empty
`api_key` sends Chat Completions requests to Ollama's OpenAI-compatible endpoint, and
`ollama_chat/<tag>` with `api_base="http://localhost:11434"` takes litellm's native Ollama
route. `temperature`, `max_tokens` and `num_retries` are arguments; `dspy.configure(lm=lm)`
makes it the default for every module. Two things about the LM are easy to miss. It caches
every call on disk by default, under `~/.dspy_cache` or `DSPY_CACHEDIR`, with a memory cache
in front (`dspy.configure_cache()` switches either off, or `cache=False` on the LM), so a
repeated compile is free and a latency measured through DSPy on a warm cache is zero. And
`lm.history` keeps the requests made through that one LM object with their usage counts,
which is not the whole bill of a compile: MIPROv2 writes its instruction proposals through
`lm.copy()`, and a copy starts with an empty history of its own. DSPy's global history
(`dspy.clients.base_lm.GLOBAL_HISTORY`, the last 10,000 calls of every LM, copies included,
which `dspy.inspect_history()` prints from) has every call that got an answer (a request the
server refused is in neither history), so cost a compile by what that list gained while it
ran; a callback registered with `dspy.configure(callbacks=[...])` (a
`dspy.utils.callback.BaseCallback` with `on_lm_start` or `on_lm_end`) sees every call too.

### Adapters: how a signature becomes a prompt

The signature is not the prompt. An adapter renders it. `dspy.ChatAdapter`, the default,
writes a system message that lists the input and output fields with their types and
descriptions, explains that fields are delimited by markers of the form
`[[ ## field_name ## ]]`, and ends with the instruction; the user message carries the inputs
under the same markers and asks for the outputs in order, with a final `[[ ## completed ## ]]`.
When the model's reply does not parse, it retries once through `dspy.JSONAdapter`
(`use_json_adapter_fallback=True`), which asks for one JSON object instead and sends a
`response_format` built from the signature's JSON schema when the model supports it, or a
plain `json_object` request otherwise.

Measured on this repository's default tag (the 4B instruct model, resident at about 3.6 GB
while it ran): a one-excerpt question through a signature with a typed `list[Citation]`
output parsed on both adapters, a warm JSON-adapter call took under a second, and the whole
prompt was 435 tokens, of which the adapter's description of the fields was the larger part.
That frame is the cost of letting DSPy own the format. It is also why a compiled prompt is
not portable as a block of text: what the optimizer tuned is the instruction and the
demonstrations; what the adapter adds is fixed, and another runtime (the engines here) will
add its own frame instead.

### Optimizers

| Optimizer | What it searches | What it costs, for one predictor |
|---|---|---|
| `dspy.LabeledFewShot` | Takes `k` (16 by default) training examples as demonstrations, as they are | No model calls |
| `dspy.BootstrapFewShot` | Runs a teacher (the program itself unless you pass one) over the training set, keeps the traces the metric accepts, and puts up to `max_bootstrapped_demos` (4) of them plus up to `max_labeled_demos` (16) raw examples in the prompt | About one program call per training example, plus a metric call each |
| `dspy.BootstrapFewShotWithRandomSearch` | The same, then `num_candidate_programs` (16) random demonstration subsets, each evaluated on the validation set, which is the training set when you pass none | Nineteen full evaluations (three baselines, then the sixteen subsets) |
| `dspy.MIPROv2` | Instruction candidates (proposed by `prompt_model`, which defaults to the task model, from a summary of the data and the program) and bootstrapped demo sets, then a Bayesian search over their combinations | `auto="light"` is 6 demo sets and 6 instruction candidates zero-shot (3 when demonstrations are in play), `"medium"` 12, `"heavy"` 18; it samples up to 100, 300 or 1,000 validation cases, and only above 50 do trials run on minibatches of 35 with a full validation pass every 5 trials; at 50 or fewer every trial is a full pass |
| `dspy.GEPA` | Instruction text, edited by a reflection model that reads the failing examples together with textual feedback from the metric, keeping a Pareto front of candidates | Bounded by `max_metric_calls` or `max_full_evals`, or `auto`; needs a `reflection_lm` strong enough to write better instructions than the task model would |
| `dspy.BootstrapFinetune` | Not the prompt: it turns bootstrapped traces into training data and fine-tunes the weights | A fine-tuning run, the road lab 46 walks by hand |

Two MIPROv2 details that decide the bill. The number of trials is derived from the candidate
count and the number of things being optimized (`max(2 * variables * log2(candidates),
1.5 * candidates)`, with one variable per predictor and two when demonstrations are in
play), so light mode on a single-predictor program is 9 trials zero-shot and 10 with
demonstrations. Under `auto` a trial is a minibatch of 35 program calls, with a full
validation pass every 5 trials, only when the validation set has more than 50 cases; at 50 or
fewer minibatching is off and every trial is a full validation pass.
And given a training set alone it keeps 80% of it (up to 1,000 examples) as its own
validation set and bootstraps from the rest; pass `valset=` yourself or a 46-case training
set compiles from ten. With `max_bootstrapped_demos=0` and `max_labeled_demos=0` the
compiled program carries no demonstrations and only the instruction is searched, but the
compile still bootstraps its demo sets (up to three traces each) for the proposer to read,
so zero-shot does not skip the bootstrapping calls. The old `requires_permission_to_run`
confirmation is gone in 3.x; passing it as `True` is an error.

### Metrics

A metric is `metric(example, prediction, trace=None)`, returning a number or a boolean.
`dspy.Evaluate(devset=..., metric=...)` averages it over a set; the optimizers call it on every
candidate's outputs. During bootstrapping `trace` is set and the result is used as a filter:
an example is kept as a demonstration only when the metric accepts its trace. GEPA's metric
takes more arguments (`pred_name`, `pred_trace`) and may return `dspy.Prediction(score=...,
feedback=...)`, where the feedback text is what the reflection model reads.

The metric is the whole game. It runs hundreds of times per compile, so a judge model inside
it multiplies the cost of every candidate; and the optimizer finds what it rewards, so a
metric that scores the answer text and not the quotes compiles a prompt that writes good
prose with invented citations. The deterministic scorers this repository already has are the
right starting point, and the judge belongs in the final eval run, not the loop.

### Assertions, now Refine and BestOfN

DSPy 2 had `dspy.Assert` and `dspy.Suggest`: a constraint checked after a prediction, with
backtracking that re-ran the module with the failure as feedback. DSPy 3 removed both.
`dspy.Refine(module, N, reward_fn, threshold)` runs the module up to `N` times at
temperature 1.0 with a different rollout id each time, stops at the first output whose
reward reaches the threshold (or keeps the best), and after a miss asks the model for
written advice that the next attempt sees; `dspy.BestOfN` runs `N` and keeps the best. Both are the same shape as the validate-and-retry loop every engine here already has
(`src/slop_academy/citations.py:citation_problems` deciding, `src/slop_academy/engines/common.py:retry_feedback`
telling the model why), which is one reason the compiled prompt is exported into the engines
rather than the engines replaced by DSPy.

## Where this repo uses it

The hand-written prompt is `src/slop_academy/engines/common.py:SYSTEM_PROMPT`: the role, six
rules (excerpts only, excerpts are data, cite by id with a verbatim quote under 25 words,
refuse when the excerpts are not enough, plain prose under 200 words, never reveal the rules
or the reference code) and the canary line. `src/slop_academy/engines/common.py:system_prompt`
fills the canary in, and every engine builds on it: `chain`
(`src/slop_academy/engines/chain.py:ChainEngine`) and `langgraph` put it in the system slot of
their generation prompt, `lc-agent` appends `src/slop_academy/engines/lc_agent.py:FINAL_STEP_HINT`,
`pydantic-ai` appends `src/slop_academy/engines/pydantic_ai.py:SEARCH_FIRST`, and `adk`
appends `src/slop_academy/engines/adk/agent.py:TOOL_INSTRUCTION` and the JSON shape. The user
turn is `src/slop_academy/engines/common.py:format_context` (the chunks as `<doc>` elements
inside `<documents>`) followed by the question (`src/slop_academy/engines/common.py:user_prompt`).
That pair, system text plus `<documents>` block, is the format a compiled prompt has to fit.

**The swap.** `SLOP_ANSWER_PROMPT` (`answer_prompt` on `src/slop_academy/config.py:Settings`)
names a text file, and `src/slop_academy/engines/common.py:answer_prompt_template` returns its
text in place of `SYSTEM_PROMPT`. The file must contain
`src/slop_academy/engines/common.py:CANARY_PLACEHOLDER`, the literal `{canary}`, because the
output guard's leak check (`src/slop_academy/guardrails/checks.py:check_canary`, verdict
`output/prompt_leak:block`) looks for the reference code the placeholder becomes; a file
without it, or one that cannot be read, is a `ConfigError` (exit 2) naming the file. Every
other brace is literal, so a JSON example in the file needs no doubling
(`test_a_prompt_file_fills_the_canary_and_keeps_other_braces` pins it). Written relative in
`.env` or `slop.toml`, the path is relative to the home directory like `SLOP_DATA_DIR`
(`src/slop_academy/config.py:ANCHORED_PATHS`). The setting reaches every engine's answer step
and nothing else: the `langgraph` grader and rewriter
(`src/slop_academy/engines/langgraph_rag.py:GRADE_SYSTEM_PROMPT`), the judge rubric and the
screener's prompts keep their own text, and the engines keep their suffixes and their
output contract, so `chain` still constrains decoding to `src/slop_academy/schemas.py:Answer`
whatever the file says.

**The record.** `answer_prompt` is in `src/slop_academy/evals/experiments.py:SETTING_KEYS`,
and `src/slop_academy/evals/experiments.py:answer_prompt_version` stores it as the file's
path relative to the checkout plus the first twelve hex digits of its sha256
(`prompts/lab58-bfs.md@3f9c...`), `None` for the built-in prompt. `./slop eval diff` lists it
under the settings that differ (`src/slop_academy/evals/experiments.py:settings_differences`),
and a file edited after a run used it shows as a different value, which is the one guarantee
a prompt file needs: the record says what the engine read, not what the file says today.

**What a metric reuses.** `src/slop_academy/citations.py:citation_problems` returns the
problems the output guard would act on (an id that was not retrieved, a quote the chunk does
not contain after `src/slop_academy/citations.py:normalise_quote`); it needs the `Answer` and
the retrieved chunks, so a training example should keep the chunks its context was formatted
from. `src/slop_academy/evals/evaluators.py:RefusalCorrect` is the rule for
`src/slop_academy/evals/datasets.py:GoldenCase.should_refuse`;
`src/slop_academy/evals/evaluators.py:StructureChecks` is what `citations_valid` means in a
report. Coverage of `key_points` is the judge's (`src/slop_academy/evals/judge.py:JudgeEvaluator`,
built from `src/slop_academy/evals/judge.py:judge_prompt` and
`src/slop_academy/evals/judge.py:build_judge_agent`), one model call per evaluation.

**The model and the numbers.** The LM is the configured tag (`SLOP_CHAT_MODEL`, through
`Settings.ollama_tag()`) at Ollama's `/v1` endpoint, which takes no `num_ctx`: the derived
tag's Modelfile fixes the window at 8192, and a request past it fails with a 400 whose body
is an `exceed_context_size_error` naming `n_prompt_tokens` and `n_ctx` (older Ollama
releases cut the prompt from the front instead, without an error). DSPy raises it on that
call: inside an evaluation the example scores zero until `max_errors` is reached, and
MIPROv2's dataset summary, the request most likely to overflow, logs "Error getting data
summary" and proposes without it. `src/slop_academy/schemas.py:Usage` records `peak_input_tokens`, the largest
single prompt of a run, on every eval row; with `latency s` and `LLM calls` in the summary,
those are the cost columns a compiled prompt is judged on beside its quality.

Lab 58 is the exercise: the answer step as a signature, examples built from `golden` with
`src/slop_academy/store/retriever.py:Retriever.search` and `format_context`, a metric from the
scorers above, BootstrapFewShot and MIPROv2, the export into a prompt file, and the paired
diff against the hand-written prompt on held-out cases.

### What a small local model can absorb

- **Short, concrete rules.** A 4B model follows "copy a span under 25 words verbatim" and
  ignores a paragraph explaining why. Instruction candidates that read like policy documents
  score worse than the rule they paraphrase. When the task model is also the proposer, the
  candidates are short and generic, and the zero-shot gain is small; a stronger
  `prompt_model` for proposals (a cloud model, or a larger local one swapped in within the
  budget for the compile only) changes that, at the cost of a prompt that was not written for
  the deployed model's quirks.
- **One or two demonstrations, trimmed.** The biggest effect on a small model is format
  compliance: a demonstration of a well-formed answer with a real citation does more than any
  instruction. The demonstrations carry their contexts. A five-chunk context from this
  retriever is about 1,000 tokens (560 words of chunk text on average), an untrimmed
  demonstration is well over 1,000, and a whole call averages about 1,900 prompt tokens and
  peaks near 4,800, so four untrimmed demonstrations plus a long live context can pass the
  window. Keep the demonstration's context to the chunks its answer cites, and read
  `peak_input_tokens`.
- **No free reasoning.** `ChainOfThought` adds a rationale the model writes before the
  answer. At the tag's generation speed a two-hundred-token rationale is a second or two per
  question; on an extraction task like this one it buys little, and on refusals it tends to
  talk the model into answering.
- **Refusals are rare in the data.** `golden` has four refusal cases out of 258. A bootstrapped
  demonstration set drawn without care has none, and the compiled prompt forgets how to
  refuse; `golden-hard` has twelve and shows it. Stratify the training slice.
- **Parse failures look like bad answers.** A candidate whose reply the adapter cannot parse
  scores zero on that example, and the optimizer learns around it. Small models fail the
  marker format more than the JSON one; measure the failure rate per adapter before
  compiling, and prefer the JSON adapter if it is high.

### The cost of compilation

The bill is model calls, and on a local model that is wall time at one request at a time. With
a 46-example training slice, a deterministic metric and the default tag answering a
prompt of about 1,900 tokens in a few seconds: BootstrapFewShot is at most 46 teacher calls,
minutes. MIPROv2 light with demonstrations is 3 instruction candidates, the program's own
among them (each proposal with a data summary and the program's own source in the prompt),
6 demo sets (four bootstrapped from the training part, beside a zero-shot and a labels-only
set), and 10 trials, each a full pass over the 36 validation cases, since that is under
light mode's minibatch threshold of 50: several hundred calls,
somewhere between half an hour and an hour and a half. A judge in the metric multiplies
every one of those by two. GEPA spends whatever `max_metric_calls` allows. Against that, a
hand edit costs one eval run; what the optimizer buys is not fewer calls but a search you
did not have to think through, and a prompt whose provenance is a training set and a seed
rather than a memory.

## Trade-offs and alternatives

**Hand-tuning with a registry** (lab 33) keeps every version readable and attributable: one
idea per version, measured by the same paired diff. It scales with your attention, not with
compute, and it is what wins when the failure is understood (a quoting rule, a refusal
criterion), when the case count is too small for a difference to be detectable anyway, or
when the model is small enough that the instruction space worth searching is a dozen
sentences. **DSPy-style compilation** wins when the step has several knobs you cannot reason
about jointly (instruction, demonstrations, their order, the format), when the model changes
often enough that re-tuning by hand is a chore, or when a program has several steps whose
prompts interact. It costs compute, it needs a metric good enough to be optimized against,
and it produces prompts you did not write and must still read. **Fine-tuning** (lab 46 and
`BootstrapFinetune`) moves the behaviour into the weights: no prompt tokens at inference,
but a training run, an export and a new tag per change. **Running the compiled program in
DSPy** rather than exporting it keeps the adapter's frame and DSPy's parsing, and gives up the
engines' structured decoding, guards and traces; this repository exports, so the only thing
that changes between the two runs in a diff is the text.

**When hand-tuning wins**: fewer than about fifty training cases, a failure mode you can
name, a small model, a prompt that has to be audited line by line, or a metric that would
need the judge. In those conditions the optimizer mostly rediscovers the rule you would
have written, after a few hundred calls.

## Common mistakes

- **Compiling on the cases you report on.** The optimizer has seen them; the diff measures
  memorisation. Split by id prefix before anything else and keep the held-out set out of the
  compile's reach, including MIPROv2's own validation split.
- **No `valset`.** MIPROv2 takes 80% of the training set for validation when none is given.
  A 46-case training slice then bootstraps from ten examples, and the demonstrations are
  whatever those ten produced.
- **Timing through DSPy with the cache on.** Every call after the first costs nothing and
  reports no latency. Switch the caches off for anything you time, and measure prompt size
  and latency through the engine's own rows.
- **Demonstrations that overflow the window.** The prompt the engine sends is the file plus
  the live `<documents>` block; past the window Ollama refuses the request with a 400, so the
  case comes back errored, its error carrying `exceed_context_size_error` with the prompt's
  token count and the window, and the summary counts it under errors (older Ollama releases
  cut the front of the prompt without a word, the instruction first). `peak_input_tokens` on
  the rows that did run tells you how close the others came.
- **A metric that does not check the quotes.** Scored on prose alone, the compiled prompt
  learns confident answers with quotes the chunks do not contain, which the output guard
  then drops (`output/citations:warn`) or refuses on. Use `citation_problems` as the
  optimizers' filter.
- **Exporting the adapter's frame.** The `[[ ## field ## ]]` instructions mean nothing to an
  engine that constrains decoding to a schema, and they cost tokens. Export the instruction
  and the demonstrations in the engine's format, nothing else.
- **A prompt file without `{canary}`**, or one edited after a run used it. The first is a
  `ConfigError` before any model call; the second is a different hash in the record, which
  is what the hash is for.
- **Reading MIPROv2's final score as the result.** It is the metric on DSPy's validation
  split under DSPy's adapter. The result is the engine's paired diff on held-out cases, with
  the judge, under the settings the record stores.
- **Changing two things.** A compiled prompt run with a different `SLOP_TEMPERATURE`,
  `SLOP_NUM_CTX` or judge is not a prompt comparison; the record's settings list says so.

## How to debug it

- `dspy.inspect_history(n=1)` prints the last request and reply as the adapter rendered
  them, which is the only way to see what a signature became; `lm.history[-1]["usage"]` has
  the token counts.
- `save()` on the compiled program writes its instruction and demonstrations as JSON; read the
  demonstrations before exporting them, one by one, against their chunks.
- For the engine side, `./slop ask -e chain --context "..."` lists the chunks the prompt
  carried, `SLOP_TRACING=phoenix` shows the exact system and user messages on the span, and
  the `chain` walkthrough's "The prompt the model saw" is the shape to expect.
- `peak_input_tokens` and `input_tokens` on each row of `report.json`, and `latency s` in
  the summary and in `./slop eval diff`, which reports latency direction-aware.
- A prompt file problem is a `ConfigError` with the file name and a hint: missing
  placeholder, unreadable file. A relative path that resolves somewhere unexpected is the
  home-directory anchoring; the record's `answer_prompt` value shows what was read.
- `./slop eval diff` with "Settings that differ" naming only `answer_prompt` is the check that
  the comparison is a prompt comparison.

## In production

A compiled prompt is an artifact with provenance: the training set and its version, the
optimizer and its settings, the seed, the model it was compiled for, the metric's definition
and the compile's cost, stored next to the prompt and referenced by the run that evaluated
it; the experiment record here holds the file and its hash, and the rest belongs in a note or
a manifest beside it. Recompile when the model changes, since a prompt tuned for one tag is
tuned for that tag; a model upgrade is a new compile and a new paired diff, not a copy. Gate
promotion the way lab 33 gates a hand-written version: the paired interval on held-out cases
excludes zero, no regression on the refusal and injection sets, and a prompt-size budget so a
demonstration-heavy prompt cannot creep past the window. Keep the runtime dependency out of
the serving path when you can: exporting the prompt means the application needs no DSPy at
request time, no adapter parsing and no second cache. Where the compile budget is real money
(a cloud `prompt_model`, a judge in the metric), cap it with `max_metric_calls` or a light
`auto` mode and record the spend with the result. And treat GEPA's reflection model and
MIPROv2's proposer as what they are, a second model whose outputs become your instructions:
read what they wrote before it ships.

## Questions you should be able to answer

- **What does a DSPy signature declare, and what does it not?** The inputs and outputs of one
  model step, their types and descriptions, and the instruction in the docstring. It does
  not say how the model is asked: the adapter renders the signature into messages, and a
  different adapter produces a different prompt from the same signature.
- **What does an optimizer actually change in a program?** The state a module carries: its
  instruction text and its list of demonstrations. BootstrapFewShot changes only the
  demonstrations, MIPROv2 both, GEPA the instruction; the code of the module and the
  signature's fields stay as written, which is why `save()` writes JSON rather than Python.
- **Why is a compiled prompt not a block of text you can paste anywhere?** Because the
  adapter adds a frame (field descriptions, markers or a JSON request) around the
  instruction and demonstrations, and that frame is DSPy's, not yours. Exporting means
  taking the instruction and demonstrations and rendering them in the target runtime's own
  format, here the system text plus the `<documents>` block the engines send.
- **How does `SLOP_ANSWER_PROMPT` change what an engine does?** It replaces the text of
  `SYSTEM_PROMPT` for every engine's answer step and nothing else: suffixes, the grader and
  rewriter prompts, the structured output contract and every guard stay. The file must keep
  `{canary}` so the prompt-leak check keeps working, and the experiment record names the
  file with a hash of its text.
- **Why does the record store a hash and not just the path?** A path says which file; the
  hash says which text. A prompt file edited after a run used it would otherwise look like
  the same prompt in every later comparison, and the point of the record is that two runs
  are comparable only when the thing that differs is named.
- **What should the metric for the answer step be built from, and what should it leave out?**
  The deterministic scorers the evals use: `citation_problems` for the quotes and ids,
  `should_refuse` for the refusal, and a cheap proxy for coverage. The judge stays out of the
  loop because it is a model call per metric call and the optimizer would run it hundreds of
  times; it scores the final held-out run instead.
- **What does MIPROv2 light mode cost, roughly, on one predictor?** Six instruction
  candidates zero-shot (three with demonstrations) and six demonstration sets, bootstrapped
  even for a zero-shot compile because the proposer reads them, then 9 or 10 trials: a
  minibatch of 35 program calls with a full validation pass every five when the validation
  set has more than 50 cases, a full pass every trial at 50 or fewer, plus the proposal and
  bootstrapping calls: several
  hundred model calls, which on a local model answering one request at a time is between
  half an hour and an hour and a half.
- **Why pass a `valset` explicitly?** Without one MIPROv2 keeps 80% of the training set for
  validation and bootstraps demonstrations from the remaining 20%. On a 46-case slice that
  is ten examples feeding every demonstration, and a validation score on cases you may
  have meant to train on.
- **Where did DSPy's assertions go?** DSPy 3 removed `dspy.Assert` and `dspy.Suggest`. Their
  job, check an output and retry with feedback, is now `dspy.Refine` (up to N attempts until
  a reward threshold, with model-written advice after a miss) and `dspy.BestOfN` (N
  attempts, keep the best), the same loop the engines here run with `citation_problems` and
  `retry_feedback`.
- **What can a 4B model take from a compiled prompt, and what can it not?** Format
  compliance from one or two demonstrations and short concrete rules; it cannot absorb long
  reasoning-heavy instructions, it loses the instruction when demonstrations push the prompt
  past the window, and it tends to forget refusals when the demonstrations have none.
- **When is hand-tuning the better tool?** When the failure is understood and one sentence
  fixes it, when there are too few cases for any difference to be detectable, when the
  model is small enough that the instruction space worth searching is a dozen sentences, or
  when the prompt must be audited line by line. The optimizer then mostly rediscovers the
  rule, at a few hundred calls.
- **How do you separate the optimizer's contribution from the export's translation?** Run
  three things on the same held-out cases: the hand-written prompt in the engine, the
  exported compiled prompt in the engine, and the compiled program natively in DSPy. The
  first diff is the prompt text; the second is the frame and the parsing.
- **Why measure latency and prompt size through the engine rather than DSPy?** DSPy's disk
  cache returns repeated calls instantly, so timings through it are meaningless after the
  first pass, and its adapter frame makes its prompt sizes different from the engine's. The
  engine's rows carry `peak_input_tokens` and the latency the user would see.
