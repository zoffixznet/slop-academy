# Tokens, sampling and logprobs: what the model reads, how it picks each token, and how sure it was

## The concept

A language model never sees characters. A **tokenizer** cuts the text into **tokens**, pieces
from a fixed vocabulary, and the model works on their ids. The tokenizers in common use are
byte-level BPE (byte-pair encoding): start from bytes and merge the most frequent pairs into
longer pieces, so every string can be encoded and common words become one token each. The
default chat model here, Qwen3 4B instruct, has a vocabulary of 151,936 entries. Text the
tokenizer saw a lot of while it was trained, such as English prose, packs about four characters
into a token. JSON full of ids and punctuation, numbers and most non-Latin scripts pack
fewer, sometimes one or two, and code falls anywhere between, depending on the code. Everything that has a size in an LLM system is counted in tokens:
the context window (`num_ctx`), the KV cache in VRAM, the output cap, the price of a cloud call
and its latency. So "four characters per token" is an estimate for English and nothing more.

A chat model is trained on conversations written in a fixed layout, its **chat template**.
Before the model runs, the server turns your list of messages into one string with special
tokens around each turn, and adds the opening of the assistant's turn at the end (the
"generation prompt"). For Qwen3 a user turn becomes `<|im_start|>user\n...<|im_end|>\n` and the
reply starts after `<|im_start|>assistant\n`. Tool definitions are rendered into the system
turn as JSON, so every tool you offer costs prompt tokens on every call. The template belongs
to the model: send a model text in another model's layout and it degrades, often without an
error.

At each step the model outputs a score (a logit) for every token in the vocabulary. A softmax
turns the scores into a probability distribution over the next token, and the **sampler**
picks one:

- **Temperature** divides the logits before the softmax. Below 1 it sharpens the distribution
  towards the most likely token, above 1 it flattens it. Temperature 0 means greedy decoding:
  always take the most likely token.
- **Top-k** keeps only the k most likely tokens and draws among them.
- **Top-p** (nucleus sampling) keeps the smallest set of most likely tokens whose
  probabilities add up to at least p, so the number of candidates adapts: one or two when the
  model is sure, hundreds when it is not.
- **Min-p** keeps the tokens whose probability is at least min_p times the top token's. Ollama
  accepts it as the `min_p` option; this repository does not set it.
- **Seed** fixes the random number generator behind the draw, so the same prompt, model,
  options and server give the same tokens.

A **logprob** is the natural log of the probability the model gave a token. Asked for them, the
server returns the logprob of each generated token and, with `top_logprobs`, the most likely
alternatives at each position. Logprobs are the model's own uncertainty, available for free on
every call. For a decision that fits in one token (answer or refuse, a routing label, yes or
no) the probability of the chosen label is a **confidence score**. A score is only useful if it
is **calibrated**: of the decisions made with confidence 0.8, about 80% should be right. A
reliability table bins decisions by confidence and puts each bin's accuracy beside its mean
confidence. The expected calibration error (ECE) is the average gap between the two, weighted
by how many decisions fall in each bin.

## Where this repo uses it

The default chat model is the derived tag `slop-qwen3-4b-instruct` from
`ollama/slop-qwen3-4b-instruct.Modelfile`, which pins `num_ctx 8192`: a window of 8,192
tokens, the system prompt, the template, the excerpts, the question and the answer all
included. The base model was trained on a much longer context (`qwen3.context_length` in
`/api/show` says 262,144); the Modelfile is what sizes the KV cache inside the VRAM budget.

Sampling for the engines' chat model comes from five settings:

- `SLOP_TEMPERATURE` (`Settings.temperature`, 0.1) reaches every model factory in
  `src/slop_academy/llm.py`, and through them the engines, the screener and the judge, which
  `src/slop_academy/cli.py:_judge_for` builds with `pydantic_ai_model(s.judge, s)`. A caller
  can override it: `src/slop_academy/evals/synth.py:synthesize` drafts cases at 0.4.
- `SLOP_SAMPLING_TOP_P`, `SLOP_SAMPLING_TOP_K` and `SLOP_SAMPLING_SEED` (lab 65) are read by
  `src/slop_academy/llm.py:Sampling.from_settings` and passed by every engine as the
  factories' `sampling` argument. The judge, the screener and the other helpers get no
  `sampling`, so a sweep over the engines' sampler keeps one judge. The names carry a
  `sampling_` prefix because `SLOP_TOP_K` is retrieval's top-k and `SLOP_BOOTSTRAP_SEED` the
  eval intervals' seed. All three are recorded in every experiment record
  (`src/slop_academy/evals/experiments.py:SETTING_KEYS`), so `./slop eval diff` lists a
  sampling change between two runs.

What reaches the server depends on the path:

| Engine path | Wire | `top_p` | `top_k` | `seed` | Unset means |
|---|---|---|---|---|---|
| `chain`, `langgraph`, `lc-agent` (`ChatOllama`) | `/api/chat` | option | option | option | the model's parameters |
| `adk` (LiteLLM `ollama_chat/`) | `/api/chat` | option | option | option | the model's parameters |
| `pydantic-ai` (`OllamaModel`) | `/v1/chat/completions` | field | dropped, with a warning | field | `/v1`'s defaults (top_p 1.0) |
| any cloud provider | the provider's | dropped, with a warning | dropped, with a warning | dropped, with a warning | the provider's |

"The model's parameters" are what `ollama show slop-qwen3-4b-instruct --parameters` prints:
temperature 0.7, top_k 20, top_p 0.8 for this model, inherited from the base model's
Modelfile. The engines always send their own temperature, so only top-k and top-p fall back to
those values. Ollama's OpenAI-compatible layer has no `top_k` field and ignores one sent as an
extra field, and it fills in `top_p` 1.0 when the request leaves it out (lab 31's solution
measured what that does to the PydanticAI engine). A dropped option is logged as
`llm.settings_ignored` with the path and the setting.

Token counts show up in three places:

- On every result and eval row as `input_tokens`, `output_tokens` and `peak_input_tokens`,
  from what each framework reports (`src/slop_academy/llm.py:usage_from_langchain` on the
  LangChain paths). These include the template and the system prompt, because the server
  counts the prompt after rendering it.
- `src/slop_academy/ollama_api.py:OllamaClient.count_tokens` counts a string with the model's
  own tokenizer. Ollama has no tokenize endpoint, so it sends the text to `/api/generate` with
  `raw` set (no template), stops after one generated token and reads `prompt_eval_count`. That
  loads the model, and the text has to fit the window: the call says `truncate` false, so a
  longer text is a `ValueError` with the server's message rather than a count of what was
  left after a cut.
- `src/slop_academy/ollama_api.py:OllamaClient.generate` and `OllamaClient.chat_once` make one
  native call and return a `Generation`: the text, `prompt_tokens`, `output_tokens` and, when
  asked with `logprobs` or `top_logprobs` (at most 20), one `TokenLogprob` per generated token
  with its alternatives in `TokenLogprob.top`. On the default model, "hello world" is 2 tokens
  raw and 10 through `generate()` without `raw`: the user turn's markers and the generation
  prompt add 8.

No engine asks for logprobs. The frameworks can: `ChatOllama` (`langchain-ollama` (1.1.0)) has
`logprobs` and `top_logprobs` fields and puts the result in the reply's
`response_metadata["logprobs"]`, and PydanticAI's OpenAI-compatible models take
`openai_logprobs` and `openai_top_logprobs` in their settings and return them in the
response's `provider_details`. Logprobs need Ollama 0.12.11 or later.

Structured output interacts with sampling. The `chain` and `langgraph` engines send the
answer's JSON schema as Ollama's `format`, and Ollama constrains decoding to tokens the schema
allows, so the sampler only ever chooses among continuations that keep the JSON valid. The
tool-calling engines get no such constraint: the call is text the server parses afterwards.

## Trade-offs and alternatives

- **Which knob.** Temperature changes every probability; top-k and top-p cut the tail; min-p
  cuts it relative to the top token, which keeps more candidates when the distribution is
  flat. Model cards publish the settings the model was tuned with (Qwen's say temperature 0.7,
  top-p 0.8, top-k 20 for this instruct model), and they are the place to start. Change one
  knob at a time and measure; the OpenAI and PydanticAI docs both advise against moving
  temperature and top-p together.
- **Greedy or sampled.** Grading, extraction, routing and anything with a schema want the most
  likely answer: low temperature, which is why the default is 0.1. Sampling pays when you want
  several different outputs: drafting eval cases, an attacker model generating attacks (lab
  57), or self-consistency, where several sampled answers vote.
- **A seed or temperature 0.** Both make a rerun repeatable on one server, and neither
  promises more. A seed fixes the draw, not the arithmetic: logits can move between runs
  (another batch size, a cached prompt prefix, another GPU or server version), and a near-tie
  then flips. For tests that must never vary, record the model's replies and replay them (lab
  51).
- **Counting tokens.** The model's own tokenizer through the server is exact and needs the
  model loaded. The same tokenizer offline (`tokenizers` (0.23.2) with the base model's
  `tokenizer.json` from the Hugging Face Hub) is exact if it really is the same tokenizer, and
  needs no GPU; check it against the server once. Another family's tokenizer (`tiktoken`
  (0.14.0) is OpenAI's) is an approximation: it can land within a few percent on English and
  a fifth off on another language, in either direction. Characters divided by four is free
  and wrong by text type.
- **Confidence from logprobs or from elsewhere.** Logprobs cost nothing extra but cover one
  token, and small models are often overconfident. Asking the model to state its confidence
  ("from 1 to 10") costs a few tokens and is usually worse calibrated. Sampling the answer
  several times and measuring agreement costs N calls and works on any API. A judge costs a
  second model. Recalibrating (fitting a temperature or a mapping on held-out labels) fixes
  overconfidence without changing the decision.

## Common mistakes

- **Budgeting a context window in characters.** A prompt sized as 8,192 × 4 characters of
  JSON, numbers or Chinese is well over 8,192 tokens. On `/api/chat`, which every engine
  uses, current Ollama refuses it with a 400 error ("request exceeds the available context
  size"), so the call fails instead of answering; older releases cut the prompt instead,
  without an error. `/api/generate` still cuts it and answers 200, with `prompt_eval_count`
  the length of what was left, unless the request says `truncate` false. Count with the
  model's tokenizer, or use a ratio measured on your own text type with a margin.
- **Counting the user's text and nothing else.** The template's markers, the system prompt and
  the tool definitions are tokens too. A single small tool definition costs over a hundred.
  `prompt_tokens` from `chat_once()` against `count_tokens()` of the parts shows where they go.
- **Treating `num_predict` 0 as "prompt only".** Ollama reads it as no limit and generates
  until the model stops or the context fills. Use 1 to evaluate a prompt and get its count.
- **Mixing up the two top-ks and the two seeds.** `SLOP_TOP_K` (and `./slop eval run -k`) is how
  many chunks retrieval returns; `SLOP_SAMPLING_TOP_K` is the sampler's. `SLOP_SAMPLING_SEED`
  seeds the model's draw, `SLOP_BOOTSTRAP_SEED` the resampling behind the eval intervals.
- **Comparing engines with their sampling unequal.** Left unset, the PydanticAI engine samples
  with top-p 1.0 and the others with 0.8, so part of an engine difference is the sampler. Set
  `SLOP_SAMPLING_TOP_P` for both arms, or say the difference is there.
- **Sweeping `SLOP_TEMPERATURE` with the judge on.** It changes the judge too. Run the sweep
  with `--no-judge`, or score every arm with a judge whose temperature you fixed yourself.
- **Reading one token's probability as the label's.** A label word can be several tokens: on
  the default model "ANSWER" starts with the token "ANS". Variants share the mass too ("yes",
  "Yes" and " yes" are different tokens). Pick labels that are one token each, check with
  `count_tokens()`, and add up the variants of each label in `TokenLogprob.top` before
  normalising over the labels.
- **Expecting the sampler in the logprobs.** Ollama reports them from the model's distribution
  before temperature, top-k and top-p: the same prompt at temperature 0.7 or 1.5, top-k 1 or
  top-p 0.5 gives the same numbers, and so does a seed. What does move them is the server's
  own state: the first call with a new prompt can come back a few hundredths away from every
  repeat of it, and a token the model finds very unlikely by much more. Repeat a call before
  blaming an option, and compare confidences in bins, not to the last digit.
- **Calling a model calibrated from accuracy alone.** A classifier that is right 90% of the
  time and says 0.99 every time is badly calibrated. Report the reliability table with the
  count in each bin, since a bin of three decisions says nothing.

## How to debug it

- `ollama show <tag> --parameters` lists the sampling defaults a request inherits, and
  `ollama show <tag> --template` the chat template. `/api/show` returns both, with the
  tokenizer's metadata under `model_info` (`tokenizer.ggml.model`, `tokenizer.ggml.pre`,
  `tokenizer.ggml.add_bos_token`).
- To see what a framework sent, wrap the model in `src/slop_academy/llm.py:model_transport`
  with a recording `httpx` transport, as `tests/test_lab_hooks_65.py` does, and read the
  request body: the `options` on `/api/chat`, the top-level fields on `/v1`.
- `llm.settings_ignored` in `<data dir>/logs/slop.log` names every sampling option a path
  dropped.
- `./slop eval diff` prints the settings that differ between two named runs before the metrics.
  If a sampling setting you changed is not there, it did not reach the run.
- To check that you render the template the way the server does, render it yourself (`jinja2`
  is a project dependency), send it raw with `generate()` and compare `prompt_tokens` with a
  `chat_once()` call of the same messages. Equal counts mean the same string.
- For repeatability, run the same named experiment twice and compare the `answer` of each case
  in the two `report.json` files. The flips between two identical runs are the noise floor
  for any comparison you make at that setting.

## In production

- Cloud models have their own tokenizers, and the same text costs a different number of
  tokens on each (lab 32). Count with the provider's own counter (token-counting endpoints, or
  `tiktoken` for OpenAI's encodings) rather than a local model's.
- Seeds on hosted APIs are best effort where they exist at all: the provider can change the
  hardware, the batching or the model behind a name. Continuous batching in serving engines
  such as vLLM can make even greedy outputs depend on what else was in the batch. Treat a seed
  as making a rerun likely to match, never as a guarantee, and pin the model version.
- Not every provider returns logprobs, and some cap `top_logprobs` or omit them for some
  models. A feature built on them needs a fallback (self-consistency, or a judge) and a test
  that the fallback runs.
- A confidence threshold is fitted to one model on one data distribution. Recalibrate it after
  every model or prompt change, on fresh labels, and watch the share of decisions that fall
  near the threshold in production.
- Expose the sampling settings in the experiment record and the trace, as this repository does
  with `SETTING_KEYS`. "We changed temperature last week" is a common and expensive answer to
  "why did quality move".

## Questions you should be able to answer

- **Why is "four characters per token" a poor way to size a prompt of code or JSON?** It is an
  average for English prose. Code, JSON with ids, numbers and non-Latin text pack fewer
  characters per token, so the same character count is more tokens, and a prompt sized at four
  characters per token can overflow `num_ctx`. Current Ollama then fails a chat call with a
  400 error, where older releases cut the prompt without saying so and `/api/generate` still
  does unless told `truncate` false.
- **What does a chat template add to a prompt, and how do you measure it here?** Special tokens
  around each turn, the role names and the opening of the assistant's turn, plus any system
  prompt and tool definitions. Compare `prompt_tokens` of a `chat_once()` or templated
  `generate()` call with `count_tokens()` of the raw text; on the default model a single user
  turn adds 8.
- **What do temperature, top-k and top-p each do to the next-token distribution?** Temperature
  scales the logits, sharpening or flattening every probability; top-k keeps the k most likely
  tokens; top-p keeps the smallest set of most likely tokens whose probabilities reach p.
  Temperature 0 is greedy decoding.
- **Which engines get `SLOP_SAMPLING_TOP_K`, and why not the others?** The LangChain-based
  engines and ADK, which call Ollama's native `/api/chat` where top_k is an option. The
  PydanticAI engine uses the OpenAI-compatible `/v1`, which has no top_k field and ignores an
  extra one, so the factory drops it and logs `llm.settings_ignored`; cloud providers get none
  of the three.
- **Two engines are compared with no sampling settings. Why might part of the difference be the
  sampler?** Unset, the native paths inherit the model's top_p 0.8 and top_k 20, while `/v1`
  fills in top_p 1.0 and has no top_k. Setting `SLOP_SAMPLING_TOP_P` makes the top-p equal;
  the top-k difference remains.
- **Does a fixed seed make an answer reproducible?** On the same server, model, prompt and
  options, usually yes. It fixes the random draw, not the arithmetic, so a change of server
  version, hardware, batch or cached prefix can move the logits and flip a near-tie. Recorded
  replies are the only reproducibility a test can rely on.
- **Are Ollama's logprobs affected by temperature or top-p?** No. They come from the model's
  distribution before the sampling options apply, so the same prompt gives the same logprobs at
  any temperature. They can still differ slightly between identical requests, most of all
  between the first call with a prompt and its repeats.
- **How do you turn logprobs into a confidence for an answer-or-refuse decision?** Ask for one
  label token with `top_logprobs`, add up the probabilities of each label's variants among the
  alternatives, and normalise over the labels. Check first that each label is a single token,
  because a multi-token label's first piece is not the label's probability.
- **What does a reliability table show that accuracy does not?** Whether confidence means what
  it says: per confidence bin, the accuracy beside the mean confidence and the count. A model
  that is 90% accurate and always says 0.99 has high accuracy and a large calibration error.
- **Why does the `chain` engine's schema-valid rate hold up at a high temperature better than a
  tool-calling engine's might?** It sends the JSON schema as Ollama's `format`, which constrains
  decoding to tokens that keep the JSON valid, so the sampler only chooses among valid
  continuations. A tool call is free text parsed afterwards, and nothing stops a flattened
  distribution from breaking it.
- **Why does a temperature sweep need `--no-judge` here, or a judge you pinned yourself?**
  `SLOP_TEMPERATURE` reaches every factory, the judge's included, so each arm would be scored
  by a judge at that arm's temperature. The `sampling_` settings do not have this problem,
  because only the engines get them.
