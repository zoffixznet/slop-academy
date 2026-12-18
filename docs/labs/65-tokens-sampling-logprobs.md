# Lab 65: tokens, sampling and logprobs, the model below the API

## Goal

Stop treating the model as a black box that takes text and returns text. Measure four things
about the default chat model that every later lab assumes. How many tokens a text really is,
by kind of text, and how wrong the four-characters rule gets against the 8,192-token window.
What the chat template adds to every call, token by token. What temperature, top-p and a seed
do to the engines' answers, in variety, schema validity and determinism across reruns, on 20
golden questions. And whether the model's own logprobs on a one-token decision (answer or
refuse) are a confidence you can trust: its accuracy next to the engines' `refusal_correct`,
and its calibration in a reliability table with an expected calibration error.

## Time and requirements

- About 5 hours hands-on: an hour for the token census, an hour for the template, two for the
  sampling sweep and its analysis, and an hour or more for the logprob classifier and its
  calibration. Unattended GPU time is about 45 minutes. The sweep below is fourteen 20-case
  runs of the `chain` engine without the judge (about 2 minutes each), two 20-case
  `pydantic-ai` runs, and one `golden-hard` run. The token counts and the one-token decisions
  are a few hundred calls of about a second or less.
- GPU: the budgeted chat model only, one call at a time. Counting tokens through Ollama loads
  the chat model; nothing else loads, and the embedder is needed only for the retrieval that
  feeds the classifier.
- Dependencies: nothing new. `jinja2` (3.1.6) is a project dependency. `tokenizers` (0.23.2),
  `huggingface-hub` (1.32.0) and `tiktoken` (0.14.0) are installed only because other
  packages depend on them; if your code imports one, add it to the project's dependencies.
  Logprobs need Ollama 0.12.11 or later (`ollama --version`). The behaviour described here was
  measured on Ollama 0.32.

## Before you start

- [Tokens, sampling and logprobs](../field-guide/tokens-and-sampling.md): the whole page, and
  "Where this repo uses it" twice. It says which engine path sends which sampling option, how
  `count_tokens()` counts, and which mistakes this lab is built to make visible.
- [Structured output validation](../field-guide/structured-output.md): "Design trade-offs and
  alternatives". The `chain` engine's JSON schema constrains what the sampler can pick, and the
  tool-calling engines have no such constraint.
- [LLM evals](../field-guide/evals.md): "Paired differences" and
  "Experiment records, `slop eval list` and `slop eval diff`". Every sweep arm here is a named
  run.
- [Judge statistics](../field-guide/judge-statistics.md): "Sampling noise" in "The concept",
  for why 20 questions give wide intervals and why two runs of the same setting are your
  noise floor.
- Reading the source: [Ollama](../field-guide/reading-the-source/ollama.md),
  "The model to hold while reading" for the request fields and the `options` object that
  carries the sampler, then "Where this repo meets it".
- Failure modes [4, answering when it should refuse](../field-guide/failure-modes.md#4-answering-when-it-should-refuse)
  and [6, malformed structured output after retries](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries),
  the two end-to-end symptoms this lab looks under.
- Related labs: [25](25-long-context-versus-rag.md) measured 3.95 to 4.5 characters per token
  on the corpus's own pages; [31](31-framework-migration.md)'s solution found the PydanticAI
  path sampling with another top-p; [61](61-reasoning-mode-control.md) varies temperature
  for a thinking model; [34](34-model-routing.md) can use the confidence you build here to
  route.

## Background

The engines see a model through a framework: messages in, a parsed object out, a token count
on the side. Below that the server renders the messages into one string with the model's chat
template, the tokenizer turns it into ids, and at each step the model gives a probability to
every one of 151,936 possible next tokens, of which the sampler picks one. Each layer changes
what you measure. A context budget in characters is wrong by the text's token density. A token
count that leaves out the template, the system prompt and the tool definitions is wrong by a
constant you can measure. Two engines compared with unequal sampling settings differ partly
because of the sampler. And the probability the model gave its own answer is available on
every call, unused.

These pieces exist:

- The sampler settings. `SLOP_TEMPERATURE` (0.1) as before, plus `SLOP_SAMPLING_TOP_P`,
  `SLOP_SAMPLING_TOP_K` and `SLOP_SAMPLING_SEED` (`sampling_top_p`, `sampling_top_k` and
  `sampling_seed` in `src/slop_academy/config.py`). Unset, they send nothing, so each path's
  default applies. `Sampling.from_settings()` in `src/slop_academy/llm.py` reads them, and
  every engine passes the result to its model factory as `sampling`. The LangChain engines and
  ADK send all three as Ollama options. The PydanticAI engine sends `top_p` and `seed` to the
  OpenAI-compatible `/v1`, which has no top-k, and logs `llm.settings_ignored` for
  `sampling_top_k`. The judge never gets them. Experiment records name all three, so `./slop
  eval diff` prints a sampling change between two runs.
- One native call. `OllamaClient` in `src/slop_academy/ollama_api.py` has `generate()` (with
  `raw` for no template), `chat_once()` (messages through the template) and `count_tokens()`
  (a raw call that stops after one token and reads `prompt_eval_count`). The first two return a
  `Generation`: the text, `prompt_tokens`, `output_tokens` and, with `logprobs` or
  `top_logprobs` (up to 20), a `TokenLogprob` per generated token, with its alternatives in
  `TokenLogprob.top` and `prob` for the probability.
- The engines' prompts: `system_prompt()`, `user_prompt()` and `format_context()` in
  `src/slop_academy/engines/common.py`, and the retriever behind them (`build_runtime()` in
  `src/slop_academy/runtime.py`, then `rt.retriever.search()`).
- Statistics: `bootstrap_mean()` and `paired_bootstrap()` in `src/slop_academy/evals/stats.py`.
  Calibration error is not there; you write it.

## Where to work

- The token census: a script of your own in `scripts/` (say `token_census.py`). Collect
  samples of at least four kinds: English prose from `docs/field-guide/`, Python from
  `src/slop_academy/`, JSON (an eval `report.json`, or an `Answer` as the engines return it)
  and non-English text you write or translate yourself, ten or more samples of a few hundred
  to a few thousand characters each. Count each with `count_tokens()` and report characters
  per token by kind with intervals. Then turn it into the number that matters: a prompt sized
  at four characters per token to fill 8,192 tokens is how many real tokens, per kind?
- The template: fetch the model's template (`ollama show slop-qwen3-4b-instruct --template`,
  or `template` in `/api/show`), render it yourself for a system and a user message, send the
  rendered string with `generate()` and `raw`, and compare `prompt_tokens` with `chat_once()`
  on the same messages. When they agree, list the tokens the template added. Then measure what the
  engines' own scaffolding costs: the system prompt, the excerpts block and the `search_docs`
  tool definition that the tool-calling engines send.
- The sampling sweep: the named runs under "Eval command", plus a short script that pairs two
  `report.json` files by case id and counts the cases whose `answer` text differs. That count,
  out of 20, is "distinct answers" for a setting.
- The classifier: a script (say `refusal_confidence.py`) that, for each case of `golden-hard`
  and the first 40 of `golden`, retrieves as the engines do, asks the model for one label
  token with `chat_once()` and `top_logprobs`, and writes one JSON line per case: the id,
  `should_refuse`, the label probabilities and the decision. Put the calibration code (a reliability table and
  the expected calibration error) in a module of your own under `src/slop_academy/evals/`, with
  tests on hand-made confidences whose answer you know.
- Tests: the calibration functions, and the label parsing on hand-written `TokenLogprob` lists
  (variants of a label, a label missing from the alternatives, the model answering with
  something else).

## Hints

- Count one character first. On a model whose tokenizer adds a BOS token, every count carries
  it; on Qwen3 (`tokenizer.ggml.add_bos_token` false in `/api/show`) it does not. Know your
  constant before you divide by it.
- Check the server against an independent tokenizer once. The base model's `tokenizer.json`
  (Qwen/Qwen3-4B-Instruct-2507 on the Hugging Face Hub) loads with `tokenizers` and gives the
  pieces, not only the count. If the counts disagree, find out why before trusting either.
  Count the same samples with `tiktoken`'s `o200k_base` too, to see how far another family's
  tokenizer is off.
- `num_predict` 0 is not "count only". Ollama reads it as no limit and generates until the
  context fills. `count_tokens()` uses 1.
- The two endpoints treat a prompt over `num_ctx` differently. `/api/chat`, which every
  engine uses, answers with a 400 error, "exceeds the available context size".
  `/api/generate` cuts the prompt, answers 200 and reports the length of what was left as
  `prompt_eval_count`, unless the request says `truncate` false. `count_tokens()` sends that,
  so a text that does not fit raises a `ValueError` with the server's message; `generate()`
  takes `truncate` too. Count window-sized texts with the offline tokenizer, and find the
  boundary with your census ratios before an engine finds it on a long excerpt.
- The template is Jinja. `jinja2` renders it with `messages` and `add_generation_prompt`.
  Tools change it completely: with tools, the system turn grows a block of JSON. Count that
  block for one tool and for five.
- There are two top-ks. `./slop eval run -k` and `SLOP_TOP_K` are retrieval's;
  `SLOP_SAMPLING_TOP_K` is the sampler's. Same for seeds: `SLOP_SAMPLING_SEED` seeds the model,
  `SLOP_BOOTSTRAP_SEED` the intervals.
- `SLOP_TEMPERATURE` also reaches the judge. That is why every sweep run below has
  `--no-judge`. The `sampling_` settings reach only the engines.
- Unset is not neutral. The native paths inherit the model's own top-k 20 and top-p 0.8
  (`ollama show ... --parameters`), while `/v1` fills in top-p 1.0. Look at what each engine
  sends before you compare them, with a recording transport inside `model_transport()` as the
  lab's tests do.
- Two runs at the same setting are the noise floor. Run every arm twice and read the flips
  between the twins in `./slop eval diff` before you read the flips between arms. With a seed,
  the twins should match; count the ones that do not, and think about what besides the draw
  can change between two calls.
- Pick labels that are one token each, and check with `count_tokens()`. "ANSWER" is not one
  on this model. Variants split the probability ("Yes", "yes", " yes"), so add up each label's
  variants among the alternatives and normalise over the labels. Record how often neither
  label is in the top 20 at all.
- Logprobs do not move with temperature, top-k, top-p or a seed: Ollama reports them before
  sampling. They can still differ a little between two calls that look identical, so before
  you blame an option, repeat the call and alternate the settings. Run the classifier at
  temperature 0 anyway, so the label it prints is the label with the highest probability.
- Only 16 of those 103 cases should be refused (12 in `golden-hard`, 4 in the first 40 of
  `golden`), and a reliability table on 16 refusals says little about refusals. Report accuracy per class, the count in every bin,
  and consider writing 20 more unanswerable questions into a dataset file of your own (`kind:
  golden`, with a card).
- Calibration is not accuracy. A classifier that is right 90% of the time and says 0.99 every
  time has a large calibration error. Ten equal-width bins are standard; with a hundred cases,
  five are more honest.

## Eval command

The sweep runs the `chain` engine on the first 20 golden questions, with the judge off, twice
per arm (`-a`, `-b`):

```sh
./slop eval run -n 20 --no-judge -x lab65-t01-a --note "temperature 0.1, sampler unset"
./slop eval run -n 20 --no-judge -x lab65-t01-b
SLOP_SAMPLING_SEED=1 ./slop eval run -n 20 --no-judge -x lab65-t01-seed-a
SLOP_SAMPLING_SEED=1 ./slop eval run -n 20 --no-judge -x lab65-t01-seed-b
SLOP_TEMPERATURE=0.7 ./slop eval run -n 20 --no-judge -x lab65-t07-a
SLOP_TEMPERATURE=0.7 ./slop eval run -n 20 --no-judge -x lab65-t07-b
SLOP_TEMPERATURE=0.7 SLOP_SAMPLING_SEED=1 ./slop eval run -n 20 --no-judge -x lab65-t07-seed-a
SLOP_TEMPERATURE=0.7 SLOP_SAMPLING_SEED=1 ./slop eval run -n 20 --no-judge -x lab65-t07-seed-b
SLOP_TEMPERATURE=1.0 SLOP_SAMPLING_TOP_P=1.0 ./slop eval run -n 20 --no-judge -x lab65-t10-p10-a
SLOP_TEMPERATURE=1.0 SLOP_SAMPLING_TOP_P=1.0 ./slop eval run -n 20 --no-judge -x lab65-t10-p10-b
SLOP_TEMPERATURE=1.0 SLOP_SAMPLING_TOP_P=0.8 ./slop eval run -n 20 --no-judge -x lab65-t10-p08-a
SLOP_TEMPERATURE=1.0 SLOP_SAMPLING_TOP_P=0.8 ./slop eval run -n 20 --no-judge -x lab65-t10-p08-b
SLOP_TEMPERATURE=1.5 ./slop eval run -n 20 --no-judge -x lab65-t15-a
SLOP_TEMPERATURE=1.5 ./slop eval run -n 20 --no-judge -x lab65-t15-b
SLOP_TEMPERATURE=1.0 ./slop eval run -e pydantic-ai -n 20 --no-judge -x lab65-pai-t10-unset
SLOP_TEMPERATURE=1.0 SLOP_SAMPLING_TOP_P=0.8 ./slop eval run -e pydantic-ai -n 20 --no-judge -x lab65-pai-t10-p08
./slop eval run -d golden-hard --no-judge -x lab65-hard-chain --note "refusal_correct to set the classifier beside"
./slop eval diff <lab65-t01-a run> <lab65-t01-b run>
./slop eval diff <lab65-t01-a run> <lab65-t15-a run>
./slop eval diff <lab65-t10-p10-a run> <lab65-t10-p08-a run>
./slop eval diff <lab65-pai-t10-unset run> <lab65-pai-t10-p08 run>
./slop eval history -p lab65-
```

Report four tables. The census: characters per token by kind with intervals, next to lab
25's 3.95 to 4.5, and the real token count of a prompt the four-characters rule sizes at
8,192. The template: the tokens it adds to a one-turn call, to the engines' system prompt and
excerpts, and per tool definition. The sweep: for each arm, distinct answers out of 20 between
its two runs, the flips between them in `./slop eval diff`, `schema_valid`, `citations_valid` and
`refusal_correct` with intervals, and mean latency and `output_tokens`; then the paired
differences above, saying which are clear of zero. The classifier: accuracy per class next to
`refusal_correct` of `lab65-hard-chain` on the same cases, the reliability table with counts,
and the expected calibration error.

## Stretch goal

Take the confidence from the engine's own answer instead of a separate call. The `chain`
engine's reply is JSON with a `refused` field; build its `ChatOllama` with `logprobs` on, find
the token where the reply says `true` or `false`, and read its probability. Is it better or
worse calibrated than the one-token classifier, and does the schema's constrained decoding
change what the number means? As a second stretch, fit a single temperature to the
classifier's logits on half the cases (temperature scaling) and report the calibration error
on the other half before and after.

## Checkpoint questions

1. Which kinds in your census run at clearly fewer characters per token than English prose,
   and by how much? What does that do to an engine that puts long JSON tool results back into
   the prompt, and where in this repository would you look first for the call that would
   fail?
2. The two runs of `lab65-t01-seed` differ on one case. Name two things other than the random
   draw that can change between two calls with the same seed, and how you would tell which
   one it was.
3. The classifier is right on 95% of the cases with a mean confidence of 0.99. Is it
   calibrated? What does the reliability table add, and would you put a threshold on that
   confidence to decide when the engine should refuse?

---

Solution notes: [solutions/65-tokens-sampling-logprobs.md](solutions/65-tokens-sampling-logprobs.md). Open them only after attempting the lab.
