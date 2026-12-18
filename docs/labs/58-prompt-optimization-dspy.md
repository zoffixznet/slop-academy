# Lab 58: prompt optimization with DSPy, a compiled answer prompt against the hand-written one

## Goal

Stop editing the answer prompt by hand and let an optimizer write it. Express the study
agent's answer step as a DSPy program: a signature that takes the retrieved excerpts and the
question and returns the answer, its citations and the refusal flag, and a module that runs
it on the local chat model through Ollama's OpenAI-compatible endpoint. Build the metric from
the scorers the evals already use (valid citations, a correct refusal, coverage of the key
points). Compile with BootstrapFewShot and MIPROv2 on a training slice of `golden`, export
the compiled instructions and demonstrations into a prompt file, and run that file through
the unchanged `chain` engine with `SLOP_ANSWER_PROMPT`. Measure the compiled prompt against
the hand-written one as a paired `./slop eval diff` on cases the optimizer never saw, with
prompt size and latency next to the quality metrics, and report what the compilation cost in
model calls and minutes.

## Time and requirements

- About 6 hours hands-on. Unattended GPU time is about 2.5 hours: the compilations (a few
  dozen model calls for BootstrapFewShot, several hundred for MIPROv2 in its light mode) and
  four to six eval runs with the judge on.
- GPU: the budgeted chat model only. DSPy talks to the same Ollama server and the same tag, so
  nothing new is loaded, and its compile loops run one call at a time against a server that
  answers one request at a time. The embedder is resident while you build training examples
  from the retriever. Run `./slop vram` first and `ollama ps` after the first compile.
- Dependencies: DSPy, pinned, as an optional extra so the base install does not change:
  `uv add --optional dspy dspy==3.4.1 optuna==5.0.0`, then `uv sync --extra dspy`. MIPROv2
  imports `optuna` for its search, and DSPy declares it only as its own `optuna` extra, so
  without it the compile fails on the import after the proposer's calls are already spent.
  It resolves against the project's pins without moving any of them: DSPy calls models
  through `litellm` (already installed, above the floor DSPy asks for) and the `openai`
  client (installed with PydanticAI), and it brings five small packages: `diskcache` for its
  on-disk call cache, `cachetools`, `cloudpickle`, `json-repair` and `gepa`. `optuna` brings
  four more: `alembic`, `colorlog`, `mako` and `sqlalchemy`. DSPy 3 has no `dspy.Assert` or
  `dspy.Suggest`; what they did is now `dspy.Refine` and `dspy.BestOfN`.

## Before you start

- [Prompt optimization](../field-guide/prompt-optimization.md), the whole page: "Signatures
  and modules", "Adapters: how a signature becomes a prompt", "Optimizers", "Metrics", then
  "What a small local model can absorb" and "The cost of compilation", and in the
  trade-offs "When hand-tuning wins".
- [LLM evals](../field-guide/evals.md): "Paired differences" and "Experiment records,
  `./slop eval list` and `./slop eval diff`"; in "Common mistakes" the entries "Comparing two
  bare means" and "Comparing runs over different cases". A compiled prompt is one more A/B.
- [Judge statistics](../field-guide/judge-statistics.md): "Sampling noise" and "Paired
  differences", for how many held-out cases a difference of the size you hope for needs.
- [Context engineering](../field-guide/context-engineering.md): "The window" and "What gets
  measured". Few-shot demonstrations that carry their own retrieved context are the fastest
  way yet to fill an 8K window.
- [Structured output validation](../field-guide/structured-output.md): "Constrained decoding
  vs. tool calling vs. prompted JSON". DSPy's adapters ask for fields in prompted form; the
  engines constrain decoding to the `Answer` schema. The exported prompt has to live in the
  second world.
- Reading guide: [LiteLLM](../field-guide/reading-the-source/litellm.md), items 2, 3 and 4.
  `dspy.LM` is a litellm `completion()` call: the provider prefix in the model string decides
  which transformation the request goes through, and `openai/` means Chat Completions at
  whatever base URL you give it.
- Failure modes [2, paraphrased quotes](../field-guide/failure-modes.md#2-paraphrased-quotes)
  and [3, refusal when an answer existed](../field-guide/failure-modes.md#3-refusal-when-an-answer-existed):
  the two things the metric has to penalise, or the optimizer will happily learn them.
- Design rationale: [named experiments](../design-rationale.md#named-experiments) and
  [mechanically checked citations](../design-rationale.md#mechanically-checked-citations).
- Related labs: [33](33-prompt-management.md) runs the same A/B on two prompts written by
  hand, and if you built its registry, the file this lab produces is one more version in it;
  [19](19-judge-statistics.md) sizes the held-out set; [04](04-calibrate-the-judge.md) says
  whether the judge can see the difference you are after; [21](21-structured-output-modes.md)
  changes the output mode rather than the words.

## Background

DSPy separates what a model step does from how it is asked. A signature declares the inputs
and outputs (here `context, question -> answer, citations, refused`, with the citation list
typed as a pydantic model); a module such as `dspy.Predict` or `dspy.ChainOfThought` runs it;
an adapter turns the signature into the actual messages, either field markers of the form
`[[ ## answer ## ]]` or a JSON object; and an optimizer searches over the instruction text and
the demonstrations in the prompt, scoring candidates with a metric you write on training
examples you supply. The optimizers differ in what they search and what they cost.
BootstrapFewShot runs a teacher (by default the program itself) over the training set and
keeps the traces the metric accepts as demonstrations; MIPROv2 also proposes instruction
candidates and runs a Bayesian search over combinations of instructions and demonstration
sets, with `auto="light"` giving six demonstration sets and six instruction candidates
zero-shot, three when demonstrations are in play. The model is a `dspy.LM`, which is
litellm underneath, so `openai/<tag>` with `api_base` pointing at Ollama's `/v1` endpoint
and any non-empty `api_key` reaches the budgeted tag; the field guide page has the measured
behaviour of both adapters on the default 4B model. DSPy caches every model call on disk by
default (`~/.dspy_cache`, or `DSPY_CACHEDIR`), which makes a repeated compile free and makes
a latency measured through DSPy meaningless.

The side of this repository that the lab plugs into is small. Every engine builds its answer
instructions with `system_prompt(guardrails, settings)` in
`src/slop_academy/engines/common.py`: `SYSTEM_PROMPT` by default, or, when
`SLOP_ANSWER_PROMPT` names a file, that file's text (`answer_prompt_template()`), with the
guardrails' canary filled into the `{canary}` placeholder. The file has to keep that
placeholder (a file without it is a configuration error, because `check_canary()` in
`src/slop_academy/guardrails/checks.py` would otherwise have nothing to look for), and every
other brace in it is literal, so a JSON example needs no escaping. The engines keep their
suffixes (`SEARCH_FIRST`, `FINAL_STEP_HINT`, `TOOL_INSTRUCTION`) and their output contract:
`chain` still constrains decoding to the `Answer` schema, whatever the prompt says. The
experiment record names the prompt: `answer_prompt_version()` in
`src/slop_academy/evals/experiments.py` stores the file's path relative to the checkout and a
hash of its text under `answer_prompt` in `SETTING_KEYS`, so `./slop eval diff` lists it among
the settings that differ, and an edit to a file a run already used shows up as a different
hash. The scorers a metric can reuse are `citation_problems()` in
`src/slop_academy/citations.py` (every quote verbatim in its chunk, every id retrieved),
`RefusalCorrect` in `src/slop_academy/evals/evaluators.py` against the case's
`should_refuse`, and, for coverage, the judge in `src/slop_academy/evals/judge.py`
(`judge_prompt()` and `build_judge_agent()`), which costs a model call per evaluation.

The data is `golden.yaml`: 258 cases whose ids say where they came from (`lc-`, `lg-`, `pai-`,
`adk-`, `fg-`, `repo-`), and four `ref-` cases that expect a refusal. `golden-hard.yaml` has
63 more, twelve of them refusals, under a retrieval scope. Three things to watch. The engine's
user turn is `format_context()` of the retrieved chunks followed by `Question: ...`, so a
training example whose context is built the same way produces demonstrations that transfer
to the engine, and one built any other way does not. A demonstration carries its context:
five chunks from this retriever are about 1,000 tokens (560 words of chunk text on average),
an untrimmed demonstration is well over 1,000, and a whole call averages about 1,900 prompt
tokens and peaks near 4,800. Four untrimmed demonstrations plus a long live context can pass
the 8192-token window the tag pins, so trim them and read `peak_input_tokens`;
Ollama then refuses the request with a 400 (`exceed_context_size_error`, the prompt's token
count against the window), so the eval case comes back errored and a call inside a compile
fails the same way (older Ollama releases cut the prompt from the front without an error,
and the first thing to go was your instruction). And the optimizer's internal score is on its own validation split with
DSPy's adapter; the number that counts is the engine's, on cases the optimizer never saw.

## Where to work

- The DSPy program: a module of your own, under `src/slop_academy/evals/` (say
  `optimize.py`) or beside the repo. It holds the signature, the module, the `dspy.LM` built
  from the settings (`settings.chat.name` through `settings.ollama_tag()` and
  `settings.ollama_base_url`, in `src/slop_academy/config.py`), and the examples: each golden
  case with the context the engine would see, `format_context()` of
  `rt.retriever.search()` for its question, as `dspy.Example(...)` with the inputs marked by
  `with_inputs()`.
- The metric: a function of the example and the prediction that returns a score in 0 to 1,
  built from `citation_problems()` (it needs an `Answer` and the `RetrievedChunk` list the
  context was formatted from, so keep both on the example), the case's `should_refuse`, and
  coverage. Decide what coverage costs you: a lexical proxy over `key_points` is free; the
  judge through `build_judge_agent()` is a model call per metric call, times every
  candidate the optimizer tries.
- The export: from the compiled program (`save()` writes its instructions and
  demonstrations as JSON) to a prompt file with the optimized instruction, the
  demonstrations as worked examples in the engine's own format, the engine's rules the
  optimizer did not touch, and the `Reference code: {canary}` line. One file per variant,
  under a directory of your own, never edited after a run used it.
- The engine run: `SLOP_ANSWER_PROMPT=<file> ./slop eval run -e chain ...`. Nothing in the
  engines changes; `effective_settings()` records the file and its hash.
- Tests: the metric on canned predictions (a valid citation, a quote the chunk does not
  contain, a refusal where the case expects an answer); the exporter (the file keeps
  `{canary}`, holds every demonstration, leaves braces alone); a prompt file round trip
  through `system_prompt()` with a fake chat model from `tests/fakes.py`. None of them needs
  DSPy installed; keep the import inside the functions that compile.

## Hints

- Split before you compile. Train on `lc-*` and `ref-*` (46 cases, and the only refusals
  `golden` has); hold out `golden-hard` and the rest of `golden`. Never report on a case the
  optimizer saw. Pass `valset=` yourself: given a trainset alone, MIPROv2 takes 80% of it for
  validation and bootstraps from the ten cases left.
- Build the context the engine builds, and only that. Then read one bootstrapped
  demonstration end to end: the context it carries is what the engine will send in its
  system prompt on every question from then on.
- Measure latency and prompt size through the engine, never through DSPy. Switch the cache
  off while compiling anything you time (`configure_cache()` with both caches disabled, or
  `cache=False` on the LM), and read `peak_input_tokens` in every row of the run's
  `report.json`: that is the prompt that had to fit.
- Start zero-shot. MIPROv2 with `max_bootstrapped_demos=0` and `max_labeled_demos=0`
  optimizes the instruction alone, so the exported prompt is the size of the hand-written one
  and the diff isolates the wording. Add demonstrations as a second variant: two of them,
  each trimmed to the chunks its answer cites.
- The metric must punish what the output guard punishes. A quote the chunk does not contain
  fails `citations_valid` and gets dropped; a refusal on an answerable question fails
  `refusal_correct`. A metric that scores the answer text alone teaches the model to write
  nice prose with invented quotes.
- Count the compile. `lm.history` holds only the calls made through that LM object, and
  MIPROv2 proposes its instructions through copies of it (`lm.copy()`, each with an empty
  history), so count from DSPy's global history (what `dspy.inspect_history()` prints from)
  or with a callback registered through `dspy.configure(callbacks=[...])`. Record the
  number of calls, the wall time and the optimizer's settings and seed in the run's `--note`,
  because the experiment record cannot see them.
- A 4B model proposing instructions for a 4B model writes short, generic ones. If the
  zero-shot variant does not move, that is a finding about the proposer, not about prompt
  optimization; the field guide says what a stronger `prompt_model` would change.
- Watch the adapter's parse failures. A candidate whose output the adapter cannot parse
  scores zero on that example, and the optimizer learns around the failure rather than
  through it. If they are frequent, run the program under `dspy.JSONAdapter()` and compare.
- Prompts are model-specific, as in lab 33: a prompt compiled for the 4B tag is a prompt for
  the 4B tag. Record the chat model with the result.

## Eval command

```sh
./slop eval run -e chain -d golden-hard -x lab58-hand-hard --note "built-in prompt"
./slop eval run -e chain --case 'lg-*' --case 'pai-*' -x lab58-hand-golden --note "built-in prompt, held-out slice"
SLOP_ANSWER_PROMPT=prompts/lab58-mipro-zs.md ./slop eval run -e chain -d golden-hard -x lab58-mipro-zs-hard \
    --note "MIPROv2 light, zero-shot, trained on lc-* and ref-*; calls and minutes here"
SLOP_ANSWER_PROMPT=prompts/lab58-bfs.md ./slop eval run -e chain -d golden-hard -x lab58-bfs-hard \
    --note "BootstrapFewShot, two trimmed demonstrations; calls and minutes here"
./slop eval diff <lab58-hand-hard run> <lab58-mipro-zs-hard run>
./slop eval diff <lab58-hand-hard run> <lab58-bfs-hard run>
SLOP_ANSWER_PROMPT=prompts/lab58-best.md ./slop eval run -e chain --case 'lg-*' --case 'pai-*' -x lab58-best-golden
./slop eval diff <lab58-hand-golden run> <lab58-best-golden run>
./slop eval history -p lab58-
```

Report, per variant, `citations_valid`, `refusal_correct`, `faithfulness` and `coverage` with
their intervals on `golden-hard`, then the paired difference against the hand-written prompt
for each metric, with `latency s` and the mean of `peak_input_tokens` over the rows beside
them. Confirm the winner on the held-out `golden` slice. Then the bill: model calls and wall
time per compilation, and the size of each exported prompt in tokens. A variant that wins
on one metric inside its interval and loses on another is "no detectable difference at this
sample size", and the write-up says how many cases a real answer would need.

## Stretch goal

Compile the screener's grader. `_grade_system_prompt()` in `src/slop_academy/screener/graph.py`
is the hand-written prompt behind every grade; lab 29 built the harness that measures a
grader's agreement with itself and with hand labels, and lab 46 collected graded turns. Write
the grading step as a signature, use agreement with the hand labels as the metric, compile,
and measure the compiled grader with lab 29's test-retest numbers against the built-in one.
Then separate the optimizer's gain from the export's translation: register a `dspy` engine
(the cookbook's first recipe) that runs the compiled program natively through DSPy's adapter,
and diff it against both the exported prompt in `chain` and the hand-written one.

## Checkpoint questions

1. The compiled prompt beats the hand-written one on `golden-hard` by 0.06 on
   `citations_valid` with an interval of [0.00, 0.12] and loses 0.04 on `coverage` with
   [-0.09, 0.01]. Which prompt do you ship, what is the next experiment, and what did
   reaching this answer cost in model calls that a hand edit would not have?
2. A year from now someone reads the experiment record of your best run. What in it tells
   them which file the engine used and that it was not edited since, and what does the
   record not know about how that file came to be? Where did you put that?
3. BootstrapFewShot kept a demonstration because it scored 1.0 under your metric. Name two
   ways such a demonstration can still make the engine worse on new questions, and say what
   you would read by hand before exporting it.

---

Solution notes: [solutions/58-prompt-optimization-dspy.md](solutions/58-prompt-optimization-dspy.md). Open them only after attempting the lab.
