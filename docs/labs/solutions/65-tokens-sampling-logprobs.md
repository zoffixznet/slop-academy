# Lab 65 solution notes: tokens, sampling and logprobs

Open this only after attempting [the lab](../65-tokens-sampling-logprobs.md).

## Approach

One script with a subcommand per measurement, one module for the calibration arithmetic, and
the sweep as named eval runs. `scripts/lab65_tokens.py` does the census, the template check,
the sweep table, the one-token classifier, its calibration report, the stretch goal (the
confidence inside the `chain` engine's own answer) and one extra measurement the sweep
called for: why two runs with the same seed still differ. Every subcommand that calls the
model makes one call at a time on the budgeted chat model, and only the classifier, the
stretch and the determinism check need the retriever (and so the embedder) as well.

The census counts every sample three ways: the server (`OllamaClient.count_tokens()`, a raw
`/api/generate` that stops after one token), the base model's own `tokenizer.json`
(Qwen/Qwen3-4B-Instruct-2507 at a pinned revision, through `tokenizers`) and tiktoken's
`o200k_base`. The server and the Hub tokenizer agree on every one of the 84 samples, so the
Hub tokenizer is what gives the pieces and the long-text counts that the server cannot give
without loading a whole window. The JSON samples come from a `chain` engine `report.json`
(pretty, compact, the `Answer` as the model writes it, and the summary blocks of other
reports for number-heavy JSON). Non-English text is twelve passages in six languages written
for the census (`scripts/lab65_non_english.yaml`).

The template check renders the template the server itself carries. Current Ollama keeps the
GGUF's Jinja template (`template` in `/api/show` starts with `{%- if tools %}`), so `jinja2`
renders it directly; the script also renders the Hub's `chat_template` and records whether
the two give the same string for every call it makes, so a server that ships a Go template
instead still has a reference.

The classifier asks for one word, Yes or No, after the same retrieval and the same
`format_context()` the engines use, at temperature 0 with `top_logprobs` 20, and scores it
with `label_scores()`: every spelling of each label among the alternatives added up, then
normalised over the two labels. "Yes" and "No" are one token each on this model; "ANSWER" is
not. The 16 refusals the lab's 103 cases contain are too few, so a new dataset of 20
unanswerable questions (`evals/datasets/unanswerable.yaml`, with a card saying how each
invented identifier was checked against the corpus) brings the refusals to 36 of 123.

## The code

### Calibration

`src/slop_academy/evals/calibration.py` has two halves.

Label scoring. `normalise_label()` strips space, punctuation, quotes and markdown emphasis and
lower-cases, so "Yes", " yes" and "**Yes" are one spelling. `label_scores(position, labels)`
takes one `TokenLogprob` and a mapping from each label to its extra spellings, adds up the
probability of every alternative that spells a label, and returns a `LabelScore`: the raw
`mass` per label, `covered` (their total, the share of the model's probability the labels
hold), `probs` normalised over the labels, `emitted` (the label the sampled token spells, or
None), and `floor`, the probability of the least likely alternative listed, which bounds a
label missing from the list. `decision`, `confidence` and `log_odds()` read off it;
`log_odds()` uses `floor` for a missing label, so it stays finite and errs towards less sure.
The sampled token is added to the alternatives if the list leaves it out. A spelling claimed
by two labels is an error. `label_position()` skips up to three leading tokens that are only
whitespace or punctuation (a newline, a quote, `**`) to find the token to score.

Calibration. `reliability_table(confidences, outcomes, bins)` lists every equal-width bin
(empty ones included, with count 0) as a `Bin` with its mean confidence, accuracy and `gap`.
`expected_calibration_error()` is the count-weighted mean of |accuracy - confidence| over the
bins; `ece_interval()` adds a percentile bootstrap over cases with the repository's default
seed and resample count, the point estimate being the error of the cases as given.
`brier_score()` is the mean squared error of a probability. `fit_temperature(log_odds,
outcomes)` picks the temperature that minimises the negative log-likelihood from a log-spaced
grid between 0.05 and 50, and `scale()` applies it. One parameter can soften or sharpen the
confidences but never changes which label a case gets.

The tests (`tests/test_calibration.py`, 22 with the parametrised cases) use hand-made
`TokenLogprob` lists and confidences whose answer is known: variants of a label adding up, a
label missing from the alternatives and its floor, the model answering with something else,
filler tokens before the label, a perfectly calibrated set (ECE 0), a set that says 0.99 and
is right 90% of the time (ECE 0.09 at ten and at five bins), empty bins listed, each bin
weighted by its share, the bootstrap interval containing the point estimate and reproducible
with a seed, the Brier score's known values, and a temperature fitted on 4,000 log-odds made
four times too sharp coming back between 3.4 and 4.7.

### The script

`scripts/lab65_tokens.py`, run as `uv run python scripts/lab65_tokens.py <command>`:

```sh
uv run python scripts/lab65_tokens.py census --out lab65/census.jsonl
uv run python scripts/lab65_tokens.py template --out lab65/template.json
uv run python scripts/lab65_tokens.py sweep --out lab65/sweep.json
uv run python scripts/lab65_tokens.py classify --out lab65/classify.jsonl \
    --dataset golden-hard --dataset golden:40 --dataset unanswerable
uv run python scripts/lab65_tokens.py calibrate lab65/classify.jsonl \
    --engine-run lab65-hard-chain --engine-run lab65-golden40-chain \
    --engine-run lab65-unanswerable-chain
uv run python scripts/lab65_tokens.py answer-confidence --out lab65/answer-confidence.jsonl \
    --dataset golden-hard --dataset golden:40 --dataset unanswerable
uv run python scripts/lab65_tokens.py calibrate lab65/answer-confidence.jsonl --engine-run ...
uv run python scripts/lab65_tokens.py determinism --out lab65/determinism.json --cases 6 --skip 40
```

- `census` writes one JSON line per sample (characters, bytes, the three counts) and a
  `.summary.json` with characters per token by kind (mean of the per-sample ratios with a
  bootstrap interval, and the pooled ratio), the one-character check, a repeat of the same
  text (to rule out a count that shrinks when the prompt is cached), and every kind's first
  32,768 characters counted whole.
- `template` renders three calls (a user turn, a system and a user turn, the `chain`
  engine's real first call), counts each with `count_tokens()` of the rendered string and
  with `chat_once()` of the messages, and lists the pieces the template added. Then it records
  the `lc-agent` engine's first request through a recording transport inside
  `model_transport()` and counts the same messages with no tools, with `search_docs`, with
  the tools as sent and with five.
- `sweep` pairs the `lab65-*` runs: distinct answers and flips between each arm's twins,
  each assertion and latency and `output_tokens` per arm (the mean over the twins per case,
  with an interval), the paired differences between arms, and the two `pydantic-ai` runs.
- `classify` and `calibrate` are the classifier and its report: accuracy per class, the
  reliability tables at ten and five bins with counts, ECE with an interval, the Brier score,
  the classifier next to each engine run's `refusal_correct` on the same cases, temperature
  scaling fitted on one half of the cases (a fixed split by a hash of the id) and read on the
  other, and the accuracy above a few confidence thresholds.
- `answer-confidence` is the stretch: the `chain` engine's first call (system prompt,
  excerpts, question, the `Answer` schema as `format`) at temperature 0 with `top_logprobs`,
  then the probability of `true` at the token that starts the value of `"refused"`.
- `determinism` is the extra check, described under the sweep below.

The offline parts have tests in `tests/test_lab65_tokens.py` (17 tests): the sample
extraction, the template rendering with `tojson` and the generation prompt, the scaffold
pieces, the pairing of two reports by case id, the sweep table from fake named runs, the
classifier's scoring of a reply, the position of the `refused` value in a tokenised JSON
reply, the calibration report on hand-made rows (temperature scaling included, on either
kind of log-odds), and the first divergence and logprob drift between two replies.

The script imports `tokenizers`, `tiktoken` and `huggingface-hub`, which the project had only
as dependencies of other packages; the branch pins them in `pyproject.toml` at the versions
already locked. The census and the template check download the tokenizer files on first use
(a few megabytes from the Hub, and tiktoken's encoding).

The diff is about 2,200 lines (the script, the module, two test files, the dataset and the
non-English samples), so the branch `solutions/lab-65` holds the full change.

## Measurement

All of it ran on the default chat model (`slop-qwen3-4b-instruct`, `num_ctx` 8192, one
request slot) on Ollama 0.32.11, one call at a time, with the default hybrid index for the
retrieval. Intervals are the repository's 95% percentile bootstrap.

### The token census

84 samples, 12 per English kind and 12 non-English passages, each counted by the server, the
Hub tokenizer and `o200k_base`. Characters per token is the mean of the per-sample ratios;
"at 4 × 8192" is what a prompt the four-characters rule sizes at a full window (32,768
characters) really is, from the pooled ratio:

| kind | samples | mean chars | chars/token | at 4 × 8192 chars | `o200k_base` chars/token |
|---|---|---|---|---|---|
| prose (field guide) | 12 | 1947 | 4.18 [4.05, 4.29] | 7,863 tokens (0.96 ×) | 4.21 |
| Python (`src/slop_academy/`) | 12 | 1964 | 4.08 [3.90, 4.24] | 8,080 (0.99 ×) | 4.10 |
| JSON, indented (eval rows) | 12 | 1984 | 3.35 [3.25, 3.44] | 9,816 (1.20 ×) | 3.42 |
| JSON, compact | 12 | 1991 | 3.54 [3.48, 3.61] | 9,259 (1.13 ×) | 3.67 |
| `Answer` JSON as the model writes it | 12 | 652 | 4.10 [3.92, 4.27] | 8,094 (0.99 ×) | 4.24 |
| JSON of keys and numbers (report summaries) | 12 | 1162 | 2.12 [2.07, 2.15] | 15,351 (1.87 ×) | 2.33 |
| German, French, Spanish | 6 | 629 | 4.08 [3.92, 4.22] | 8,062 (0.98 ×) | 4.87 |
| Russian | 2 | 563 | 3.42 [3.39, 3.45] | 9,574 (1.17 ×) | 4.36 |
| Chinese, Japanese | 4 | 221 | 1.59 [1.48, 1.66] | 20,795 (2.54 ×) | 1.33 |

Counted whole, the first 32,768 characters of each kind's text come to 7,971 tokens of prose,
7,866 of code, 9,775 of indented JSON, 8,782 of compact JSON and 15,323 of the number-heavy
JSON, the same picture.

- Prose at 4.18 sits inside lab 25's 3.95 to 4.5 for the corpus pages. The rule is close for
  English prose, for this repository's Python and for the model's own `Answer` JSON (mostly
  prose inside two keys), each within 4% of the window.
- It fails for structured data. Indented JSON is 20% over the window, compact JSON 13% (the
  indentation costs tokens, but the quotes, braces and ids cost more), and JSON that is mostly
  keys and decimals is 87% over: numbers split into short pieces. The densest English kind is
  the one an agent puts back into its prompt as a tool result.
- Non-English text depends on the script. Latin-script languages match English on Qwen's
  tokenizer; Russian is 17% over; Chinese and Japanese are two and a half windows. The
  Cyrillic row is two passages, so its interval is decoration.
- The server and the Hub tokenizer agreed on all 84 samples; one character is one token (no
  BOS token on Qwen3, `tokenizer.ggml.add_bos_token` false); the same text counted twice gave
  474 both times, so a cached prompt is still counted whole; and the text with a sentence added
  gave 479 from both. `o200k_base` is within 1% of Qwen on English prose and code, makes 16%
  fewer tokens on the Latin-script languages and 22% fewer on Russian, and 18% more on Chinese
  and Japanese: a ratio measured with another family's tokenizer is only good for English.
- The window boundary, sent for real: the first 32,768 characters of the indented JSON
  (9,775 tokens by the Hub tokenizer) through each endpoint. `/api/chat` refused it with a 400
  ("request (9783 tokens) exceeds the available context size (8192 tokens)"), with or without
  `truncate`. `/api/generate`, raw or templated, answered 200 with `prompt_eval_count` 4,098
  and `done_reason` "length": it cut the prompt to about half the window without a word, and
  only `"truncate": false` turned that into the same 400. The engines all go through the chat
  endpoint, so they fail loudly. `count_tokens()` goes through `/api/generate`; without
  `truncate` it reported 4,098 for this 9,775-token text, which is why it now sends
  `"truncate": false` and raises instead (see Gotchas).

### The template

| call | rendered by hand (Hub tokenizer) | `count_tokens()` of the rendered string | `chat_once()` `prompt_tokens` | contents alone | added by the template |
|---|---|---|---|---|---|
| one user turn ("What is a token?") | 13 | 13 | 13 | 5 | 8 |
| a system and a user turn | 22 | 22 | 22 | 9 | 13 |
| the `chain` engine's first call (golden lc-01) | 1,949 | 1,949 | 1,949 | 1,936 | 13 |

The 8 tokens of a user turn are `<|im_start|>`, `user`, a newline, `<|im_end|>`, a newline and
the opening `<|im_start|>`, `assistant`, newline of the reply; a system turn adds five more.
All three ways of counting agree to the token. The server's Jinja template is not the Hub's
text character for character, but the two render the same string for every call here. The template is the small part:

| part of the `chain` engine's call | tokens |
|---|---|
| system prompt | 206 |
| excerpts block (5 chunks) | 1,702 |
| of which the chunk texts | 1,527 |
| of which the `<doc id=... source=... section=...>` markup | 175 |
| question | 26 |
| template | 13 |

The excerpt markup alone (35 tokens per chunk) costs more than the template, and the system
prompt sixteen times as much.

Tools, on the `lc-agent` engine's real first request (its system prompt and the question,
296 tokens with no tools):

| tools sent | `prompt_tokens` | over no tools | the tools' own JSON |
|---|---|---|---|
| none | 296 | | |
| `search_docs` | 435 | +139 | 61 |
| as the engine sends them (`search_docs` and the `Answer` output tool) | 642 | +346 | 267 |
| those two and three more | 875 | +579 | 500 |

One small tool costs 139 tokens, more than twice its JSON: the first tool brings the
template's whole tools block (the "# Tools" instructions and the `<tool_call>` format, about
78 tokens), and each further tool costs what its JSON does, to within a token. The output tool the engine
uses for structured answers is the expensive one, 207 tokens. With five tools the hand render
came out 2 tokens over the server's 877 against 875; the other sets matched exactly.

### The sampling sweep

The `chain` engine on the first 20 golden questions, judge off, two runs per arm. "Distinct"
is the number of the 20 cases whose answer text differs between the arm's two runs; flips are
the cases whose `citations_valid` differs between them (`schema_valid` never flipped in any
pair, `refusal_correct` once, at 1.5). The other columns are per case means over the two runs,
with intervals. "Unset" is the model's own top-k 20 and top-p 0.8:

| arm | distinct /20 | citation flips | `schema_valid` | `citations_valid` | `refusal_correct` | latency s | `output_tokens` |
|---|---|---|---|---|---|---|---|
| temperature 0.1, sampler unset | 12 | 5 | 1.00 | 0.61 [0.42, 0.79] | 0.95 [0.85, 1.00] | 6.3 [4.3, 8.9] | 645 [423, 925] |
| 0.1, seed 1 | 18 | 7 | 1.00 | 0.55 [0.37, 0.71] | 0.95 [0.85, 1.00] | 5.6 [4.4, 6.8] | 604 [456, 755] |
| 0.7 | 20 | 6 | 1.00 | 0.63 [0.45, 0.79] | 0.95 [0.85, 1.00] | 5.1 [4.3, 5.9] | 523 [437, 612] |
| 0.7, seed 1 | 18 | 3 | 1.00 | 0.55 [0.34, 0.74] | 0.95 [0.85, 1.00] | 6.1 [4.8, 7.8] | 594 [447, 784] |
| 1.0, top-p 1.0 | 19 | 6 | 1.00 | 0.68 [0.50, 0.84] | 0.95 [0.85, 1.00] | 5.5 [4.6, 6.7] | 543 [435, 674] |
| 1.0, top-p 0.8 | 17 | 6 | 1.00 | 0.63 [0.45, 0.79] | 0.95 [0.85, 1.00] | 5.0 [4.0, 6.0] | 513 [399, 636] |
| 1.5 | 18 | 4 | 1.00 | 0.58 [0.37, 0.76] | 0.93 [0.80, 1.00] | 5.2 [4.2, 6.2] | 560 [441, 687] |

Paired differences between arms (per case, the mean of each arm's two runs). The lab's two:
temperature 0.1 to 1.5, `citations_valid` -0.03 [-0.24, 0.16], `refusal_correct` -0.03
[-0.08, 0.00], latency -1.1 s [-3.5, 0.4], `output_tokens` -85 [-334, 83]; top-p 1.0 to 0.8 at
temperature 1.0, `citations_valid` -0.05 [-0.24, 0.11], latency -0.6 s [-1.5, 0.3],
`output_tokens` -30 [-136, 73]. And the rest: 0.1 to 0.7, `citations_valid` +0.03 [-0.16,
0.24], latency -1.2 s [-3.7, 0.6], `output_tokens` -122 [-393, 77]; 0.1 to 1.0 with top-p 1.0,
`citations_valid` +0.08 [-0.05, 0.21]; no seed to seed 1 at 0.1, -0.05 [-0.24, 0.13], and at
0.7, -0.08 [-0.26, 0.08]. None is clear of zero. Every answer was schema-valid at every
setting (the JSON schema constrains the draw, so a high temperature changes the words, not the
structure). The same case (`lg-01`) was refused wrongly in every run, and at 1.5 one twin
refused a second one (`lc-03`): the only `refusal_correct` flip in the sweep, and the reason
the 1.5 row and its paired interval touch zero from below.

What the sweep does show is that the answer text is not reproducible at any setting. At 0.1,
the nearest to greedy, 12 of 20 answers differ between two runs; with a seed, 18 of 20 at 0.1
and 18 at 0.7; at 1.0 and 1.5, 17 to 19. The seed made no run reproducible, and the twins'
differences in `citations_valid` (3 to 7 of 19 cases flipping) are as large as anything between
arms. With 20 questions and this much noise between identical settings, no sampler setting
here can be told apart from another on these metrics; the noise floor is the finding. Every
one of the 14 `chain` runs retrieved the same chunk ids for every case, so all of that noise is
in the generation.

The two `pydantic-ai` runs at temperature 1.0 (top-p unset, which `/v1` fills in as 1.0,
against top-p 0.8; one run each): `./slop eval diff` names `sampling_top_p: None -> 0.8` as the
only setting that changed and finds no detectable difference on any metric, `citations_valid`
0.00 [-0.21, 0.21], `schema_valid` -0.05 [-0.15, 0.00] (one case ran into the 120-second
timeout at top-p 0.8, the pair's only failure), latency -0.25 s [-1.71, 1.32]. All 20 answers
differ, which by itself says nothing: the `chain` twins at 1.0 differ in 19. What this engine
shows that `chain` cannot is the sampler reaching retrieval. The agent writes its own search
query, so 9 of the 20 cases retrieved different chunks between the two runs (`hit@5` changed
on two of the 19 that answered in both), and 10 of those 19 took a different number of output
retries (mean 1.16 against 1.00, paired -0.16 [-0.63, 0.26]). On a tool-calling engine a
sampling change moves the path as well as the words, so comparing it with `chain` "at the same
temperature" also compares top-p 1.0 with 0.8 unless you set it.

### Why two seeded runs differ

`determinism` takes the `chain` engine's first call for six golden questions not used
elsewhere in the lab (41 to 46), with one process and so one canary, and for each setting
(seed 1 at 0.7, and greedy at 0) sends it the first time, again straight after (warm), again
after an unrelated prompt (later), and once more with only the canary in the system prompt
changed. Half the cases run the seeded block first and half the greedy one.

| pair | seed 1 at 0.7 | greedy |
|---|---|---|
| warm against later | 6/6 the same, no logprob moved | 6/6 the same, no logprob moved |
| first against warm, when this setting sent the prompt first | 2/3 the same text | 1/3 the same text |
| first against warm, when the other setting had sent it first | 3/3 the same | 3/3 the same |
| later against the same prompt with another canary | 2/6 the same | 2/6 the same |

- The draw is not the cause: with a seed, and with greedy decoding, repeats of a call agree
  exactly, logprobs included, once the prompt has been through the server once.
- The first time a prompt is processed it can come out different, greedy included: the
  logprob of the forced first token moved by 0.02 to 0.55 nats on the first call against
  every later one, and the reply changed in 3 of 6 first calls. The unrelated prompt in between
  made no difference to the later call, which matched the warm one exactly; either the server
  kept the prompt cached anyway, so every call after the first reused it, or the first
  computation differs for another reason. This check cannot tell which, but both say the same
  thing about a rerun: the first pass over a prompt is not the same arithmetic as a repeat.
- The prompt matters more. A new process draws a new canary (`SLOP-CANARY-` and twelve hex
  digits) for the system prompt, so two eval runs never send the same prompt, and changing
  those twelve characters changed 8 of 12 replies, greedy included.

So a seeded eval run cannot be reproduced as things stand, and it is not the seed's fault. A
rerun with the same canary and a warm server would be, by these numbers; that needs the canary
to be injectable, which it is not.

### The classifier

The one-token classifier on 123 cases (`golden-hard`, the first 40 of `golden` and the 20
new unanswerable questions; 36 should be refused), against `refusal_correct` of the `chain`
engine's runs on the same cases (`lab65-hard-chain`, `lab65-golden40-chain`,
`lab65-unanswerable-chain`, no judge):

| | should refuse (36) | should answer (87) | all (123) |
|---|---|---|---|
| classifier, label with the higher probability | 1.00 (36) | 0.78 [0.69, 0.86] (68) | 0.85 [0.78, 0.90] |
| `chain` engine, `refusal_correct` | 1.00 (36) | 0.86 [0.79, 0.93] (75) | 0.90 |

Both refuse every unanswerable question, and every error of either is a false refusal. The
engine is right on 7 cases the classifier gets wrong and never the other way round; the
paired difference (engine minus classifier) is +0.06 [0.02, 0.11] over all cases and +0.08
[0.02, 0.14] over the answerable ones, clear of zero. The 12 cases both get wrong are mostly
retrieval misses: of the classifier's 16 errors in `golden-hard`, 10 had no gold source in
the top five (`hit@5` 0). A classifier that reads the excerpts says "No" correctly about what
it was shown.

Every reply was "Yes" or "No", the two labels held all of the probability at the label
position every time (`covered` 1.0, no case without a label in the top 20), and a call took
0.44 s on average for 838 to 1,940 prompt tokens.

Calibration, with the confidence the probability of the label chosen:

| confidence bin | cases | mean confidence | accuracy |
|---|---|---|---|
| 0.7 to 0.8 | 3 | 0.749 | 0.667 |
| 0.9 to 1.0 | 120 | 0.9994 | 0.850 |

(every other bin of ten is empty; at five bins the same two groups fall in 0.6 to 0.8 and 0.8
to 1.0). Mean confidence 0.993 against accuracy 0.85: ECE 0.148 [0.094, 0.216] at ten bins
and the same at five, Brier score 0.150. Twelve of the 19 errors were made at a confidence of
0.9999 or more, so no threshold separates them: keeping only the cases at 0.999 or more keeps
113 of 123 at an accuracy of 0.876, barely above the 0.846 of all of them.

Temperature scaling, fitted on the log-odds of one half of the cases (66, split by a hash of
the id) and read on the other (57): T = 8.1, ECE at five bins 0.122 before and 0.040 after,
Brier score 0.122 before and 0.088 after. Dividing the log-odds by eight is what it takes for
"0.9999" to mean what it says; it cannot fix the 19 wrong labels, since one temperature never
changes a decision.

### The stretch: the confidence inside the engine's answer

The `chain` engine's first call (its system prompt, the excerpts, the question, the `Answer`
schema as `format`) at temperature 0 with `top_logprobs` 20, on the same 123 cases, reading
the probability of `true` against `false` at the token that starts the value of `"refused"`.
One reply ran to the 1,024-token cap without closing the JSON (`hm-01`) and has no value to
read; the other 122:

| | should refuse (36) | should answer (86) | all (122) | mean confidence | ECE (10 bins) | Brier |
|---|---|---|---|---|---|---|
| one-token classifier (123) | 1.00 | 0.78 [0.69, 0.86] | 0.85 [0.78, 0.90] | 0.993 | 0.148 [0.094, 0.216] | 0.150 |
| `refused` inside the answer | 1.00 | 0.87 [0.80, 0.94] | 0.91 [0.86, 0.96] | 0.999 | 0.089 [0.041, 0.140] | 0.090 |

Better in every column, and the paired difference in accuracy (answer minus classifier) is
+0.07 [0.02, 0.11]: 8 cases the classifier gets wrong and the answer gets right, none the
other way. It is the engine's own decision, so it beats a second opinion by the same margin
the engine does. But as a confidence it says almost nothing: all 122 cases fall in the top
bin, the lowest confidence is 0.94, and the ECE is simply 0.999 minus the accuracy. Temperature
scaling fitted on half the cases wants T = 6.5 and brings the held-out ECE from 0.107 to 0.022,
while the Brier score moves only from 0.107 to 0.101, because a scaled confidence that is the
same for every case is calibrated on average and still cannot tell a right case from a wrong
one.

What the number means is the interesting part. The schema puts `answer` and `citations`
before `refused`, so by the time the model writes the value it has already written either an
answer or a refusal message, and `true` is the only consistent continuation of a refusal
message. The probability measures agreement with the text above it, not a decision under
uncertainty. Constrained decoding does not change the reported numbers: Ollama reports the
model's distribution before the schema's mask (the first token, the `{` the schema forces,
comes back at a logprob near -26), so the alternatives at the `refused` position are what the
model would have written unconstrained, and they put at least 0.992 on `true` and `false`
together anyway. To get a confidence about the decision itself, put `refused` first in the schema,
or read the probability at the first token of `answer` instead. That is a schema change on the
engine and was not measured here.

### GPU time

About 65 minutes of model time in all: the sweep's fourteen 20-case `chain` runs at about 2
minutes each and its two `pydantic-ai` runs at about 3, the three refusal runs (63, 40 and 20 cases, 8.5 minutes), the classifier (123 calls, under a
minute), the stretch (123 schema-constrained answers, 5 minutes), the census and the template
check (a few minutes), and the determinism checks (about 8 minutes). The chat model and the
embedder were the only models loaded.

### Checkpoint questions, briefly

1. JSON that is mostly keys and numbers runs at half the characters per token of prose (2.12
   against 4.18) and Chinese and Japanese at 0.38 of it; indented JSON is at 0.8 of prose,
   Russian at 0.82 and compact JSON at 0.85, while Python and the Latin-script languages are
   within 3%. An
   engine that puts JSON tool results back into its prompt grows faster than any character
   budget says, round after round, and on `/api/chat` the round that crosses `num_ctx` fails
   with a 400 rather than answering. The tool-calling engines are where to look: the
   `search_docs` tools in `engines/lc_agent.py`, `engines/pydantic_ai.py` and
   `engines/adk/agent.py` return excerpts that stay in the message history, and
   `peak_input_tokens` in a report row shows how close each case came (one earlier
   `pydantic-ai` golden run peaked at 8,180 tokens on a single case).
2. The prompt and the arithmetic. The prompt: every process draws a new canary for the system
   prompt, so two eval runs never send the same prompt, and a seed only fixes the draw for a
   given distribution. The arithmetic: the same prompt can come back with different logits
   from one call to the next (see the determinism check). Tell them apart by holding one
   fixed: the same process with the same canary and the cache replaced in between isolates
   the server; one process sending two canaries isolates the prompt. Retrieval was not it
   here (every `chain` run retrieved the same chunk ids for every case), and neither were
   retries, which only amplify a difference that already exists. On a tool-calling engine
   both of those do move: the `pydantic-ai` pair retrieved different chunks for 9 of 20 cases
   because the model writes the search query.
3. No. 0.85 right at a mean confidence of 0.99 is an ECE of 0.15, and the reliability table
   shows why: 120 of 123 cases sit in the top bin, so the confidence ranks nothing. Twelve of
   the 19 errors were at 0.9999 or more, so no threshold separates them; temperature scaling
   makes the number honest on average (ECE 0.04 held out) without making it useful for a
   decision. A threshold on it would refuse almost nothing or almost everything. The engine's
   own refusal is better (+0.06 accuracy, paired) and the `refused` value inside its answer is
   no better as a confidence.

## Gotchas

- A raw `/api/generate` call with a text longer than the window does not fail: the server
  cuts the prompt to about half the window and reports the cut length (4,098 for a
  9,775-token text). `count_tokens()` did exactly that when the census was first run. It now
  sends `"truncate": false` and turns the server's 400 into a `ValueError` whose message
  names the real count, so it can only count a text that fits `num_ctx`; the census records
  that error for its window-sized sample and counts the 32,768-character texts with the Hub
  tokenizer. Your own `generate()` calls still need `truncate=False` to get the refusal.
- `/api/chat` behaves the other way: a single message over the window is a 400 even with
  `"truncate": true`. The engines all use the chat endpoint, so an over-long excerpt block
  fails the call loudly instead of losing its start.
- A ratio is a property of the text, not of the format's reputation. This repository's
  Python tokenizes like English prose (4.08 characters per token), so the four-characters rule
  sizes it within 1% of the window; the JSON an agent gets back is what overflows.
- `o200k_base` agrees with Qwen within 1% on English and code and is 16 to 22% off on
  European languages and 18% the other way on CJK. Measure with the model's own tokenizer.
- The JSON rows depend on what is in the data directory: the indented, compact and `Answer`
  samples come from the newest `chain` report, and the JSON-numbers samples from the summary
  blocks of whatever reports are there. A second census after more runs gave 3.37, 3.53, 4.16
  and 2.14 where the table has 3.35, 3.54, 4.10 and 2.12; the prose, code and non-English rows
  came back identical.
- `./slop eval run` with `SLOP_SAMPLING_SEED` does not give reproducible runs (see above). If a
  test needs a reproducible answer, it needs a fixed prompt as well as a seed, and greedy
  decoding gets closer than a seed at 0.7.
- The logprobs Ollama returns are the model's distribution before the schema's mask, so a
  token the schema forces can come back at -26. The logprob of an unlikely token is also not
  stable: the forced `{` came back between -25.5 and -28.0 for the same prompt, a factor of
  ten in probability. Read logprobs for tokens the model actually considers.
- Logprobs looked as if they moved with the sampler options, and they do not. In one
  sequence the first token of a raw prompt came back at -1.4637 with the model's top-k 20 and
  top-p 0.8 and at -1.4369 with top-k 0 and top-p 1.0, and a seeded call put the forced `{`
  at -27.96 where the unseeded ones had -26.73. Each setting had been sent in a block of its
  own, so the option was confounded with the order of the calls. With the settings
  alternated (greedy, 0.7, 1.5, top-k 1, top-p 0.5, top-k 0 with top-p 1.0, top-k 20 with
  top-p 0.8, and seed 1, three or four rounds on each of two raw prompts, then five of them
  for four rounds on a free and a schema-constrained chat call with 40-token replies) every
  call reported the same first-token logprobs to five decimals, except the very first call
  with each prompt: 0.012 to 0.014 nats away for the likeliest token of the raw prompts, up
  to 0.22 for an alternative near -2.5 and up to 0.65 for one near -17. That is the
  first-pass effect of the determinism check, not the sampler. Repeat a call and alternate
  the settings before reading a difference in logprobs as an option's.
- The classifier and stretch numbers are one run each, and temperature 0 does not make them
  a fixed function: on a fresh run every prompt is a first pass, and the stretch's system
  prompt carries a new canary. A second run of the classifier gave the same accuracy per
  class, the same T = 8.1 and ECE 0.148 [0.093, 0.216], but its three low-confidence cases
  fell into other bins (one at 0.72, two between 0.8 and 0.9) and the held-out ECE after
  scaling was 0.060 where the first run had 0.040. A second run of the stretch got 109 of
  122 right where the first got 111 (ECE 0.107, T = 7.6, held-out ECE 0.107 to 0.009), again
  with every case in the top bin and `hm-01` cut off. The conclusions hold; the second
  decimals do not.
- The classifier's ten and five bins give the same ECE because only two bins are occupied.
  The interval on the ECE (a bootstrap over cases) is the honest number with 123 cases; the
  point estimate of one bin of three cases is not.
- One stretch reply (`hm-01`) ran to the 1,024-token cap without closing its JSON. Count the
  replies with no `refused` value instead of dropping them silently.
- `runs_by_experiment()` takes the latest run of each experiment name, so re-running an arm
  replaces it in the sweep table; give a repeat its own name (`-c`) if both should count.
- `SLOP_TEMPERATURE` reaches the judge; every sweep run here is `--no-judge`, and the
  `sampling_` settings never reach the judge.

## What to try next

- Put `refused` (or a short `decision` field) first in the `Answer` schema and repeat the
  stretch: the probability is then read before the model has committed in prose. Measure
  whether it separates right from wrong cases (AUROC, or accuracy against coverage as a
  threshold moves) and run a paired `./slop eval diff` on golden, since the field order may
  change the answers too.
- Agreement as the confidence: five answers per case at temperature 0.7 and the share that
  refuse, on the same 123 cases, against the one-token classifier and the tempered logprob.
  It costs five calls a case and works on any API, including ones without logprobs.
- A token budget in `format_context()`: drop the lowest-ranked excerpt while the prompt,
  counted with the measured ratio and a margin (or the real tokenizer), would exceed
  `num_ctx` minus the reply's room. Measure on long-chunk configurations where lab 60's
  contextual chunks make each excerpt longer.
- Make the canary injectable (a setting or a seed for it) and re-run the seeded twins: with
  the prompt fixed, how many of the 18 differences are left is what the server's arithmetic
  costs on its own.
