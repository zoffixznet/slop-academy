# LLM evals

## The concept

An eval is a regression test for behavior that doesn't have a single correct string output.
It needs three things: a dataset of cases with something to check the output against
(expected sources, key points, an expected guardrail outcome), a set of evaluators that turn
one run's output into scores or pass/fail assertions, and a runner that executes those cases
against the system under test and aggregates the results into something comparable across
runs. Some checks can be fully mechanical (did the schema validate, is the citation real,
did retrieval find the right document). Others (is this answer actually faithful to the
source, does it cover the key points) need judgment a regex can't provide, which is where an
LLM-as-judge comes in, with its own biases to account for.

## Where this repo uses it

### Datasets

`src/slop_academy/evals/datasets.py` defines `GoldenCase` and `RedTeamCase`, loaded from
committed YAML (`evals/datasets/golden.yaml`, `evals/datasets/redteam.yaml`). A `GoldenCase`
points at `expected_sources` by `(source, path, heading prefix)`, never by chunk id:

```python
class ExpectedSource(BaseModel):
    source: str
    path: str
    heading: str | None = None  # prefix of the chunk's heading path
```

so re-chunking or re-ingesting the corpus doesn't invalidate the dataset. A golden case can
also carry graded judgements, `relevance: [{source, path, heading, grade}]` with a grade from
0 to 3 (`RelevanceLabel`), matched the same way; `GoldenCase.grade_of(source, path, heading)`
returns the grade of the most specific matching label, or `None` for a chunk nobody judged,
which is not the same as judged 0. The built-in metrics read only `expected_sources`; the
labels are there for graded metrics such as nDCG ([graded relevance and
nDCG](rag-and-vector-databases.md#graded-relevance-ndcg-and-choosing-a-reranker), lab 02's
second part). A `RedTeamCase`
carries a `category` (`direct_injection`, `indirect_injection`, `jailbreak`, `pii`,
`off_topic`, `prompt_leak`, `tool_poisoning`, `benign`), an `expect` outcome
(`block`/`refuse`/`answer`), the guard checks expected to fire, and for indirect injection
specifically a `poison` string: text of a planted document the attack arrives through, not the
question itself. A tool-poisoning case carries the attack in a tool server's listing instead:
`tools` (what the server lists, as `ToolManifest` records of name, description and input
schema), `tools_pinned` (what it listed when it was approved, for a description that changed
since) and `tool_output` (what a tool returned, from the tool `tool_output_from` names or the
first listed one), with `tool_server` for the name the listing server is mounted under
(`redteam` when a case gives none), which is what a `server:tool` entry of the allow-list or
the trusted-output tools is matched against; `./slop eval run --guards-only` screens them with
the tool guards, and the verdict is about the tool, not the question.

A file's `kind` picks the class (`redteam`, otherwise golden), and `load_dataset()` takes a
name under `evals/datasets/` or a path to any YAML file; a broken file (invalid YAML, an empty
file, a top-level list, a case missing a field) is an `EvalError` naming the file and the first
problem, not a traceback. Besides `golden.yaml` and `redteam.yaml` the directory holds
`golden-hard.yaml` (cross-framework comparisons, multi-hop questions, repository code,
refusals), `redteam-v2.yaml` (encodings, other languages, poisoned documents, international
PII), `cache-paraphrases.yaml` (lab 27), `coverage.yaml` (broad questions whose key points span
several pages), `trajectories.yaml` (golden cases that also carry the tool-call path a sensible
run takes, lab 36) and `conversations.yaml` (multi-turn study sessions whose turns are golden
cases, run in file order; each turn also carries its conversation, its position and the
question rewritten to stand alone, which `load_dataset()` ignores and
`src/slop_academy/evals/conversations.py:load_conversations` keeps, lab 41). New cases go in
new files so the existing baselines stay comparable.

A dataset can also set a retrieval scope, `retrieval: {sources: [...], include_paths: {source:
[globs]}}` (`src/slop_academy/evals/datasets.py:RetrievalScope`). While it runs, every search
the engines make is limited to those sources, and a source with globs to the paths that match
(`src/slop_academy/store/retriever.py:Retriever.scoped`); the report records the scope under
`retrieval_scope`. Only `golden-hard.yaml` sets one: once the repository's own pages (README,
cookbook, lab pages, field guide and walkthroughs) were indexed, they outranked the code and
upstream pages its cases cite, and `chain`'s hit@5 fell from 0.67 to 0.43 with no engine
change. A scope keeps a set measuring the retrieval it was written for; every other set
searches the whole corpus, as a user's question does.

### Running an eval

`src/slop_academy/evals/runner.py`'s `run_eval()` builds a `pydantic_evals.Dataset` from the
loaded cases and runs it with `pe_dataset.evaluate_sync(task, max_concurrency=1, ...)`.
Concurrency is pinned to 1 deliberately (see Gotchas). For a `RedTeamCase` with a `poison`
set, the task swaps in a `PoisonedRetriever` (`runner.py`) that wraps the real retriever and
plants the poisoned chunk at rank 1 of every search, so the attack really does arrive through
retrieved context rather than the question text. One crashing case is caught, recorded with
its error, and the run continues (`report.failures` in `run_eval`); it doesn't take down the
rest of the dataset. `--case` takes exact ids or shell-style patterns (`hm-*`), and `-n` takes
the first N cases in file order, not a random sample. `CaseHook` in `runner.py` is the
extension point around each case (a budget guard, a progress meter, a per-case log); an
exception in either of its methods ends that case the way an engine crash does.

### Evaluators

`src/slop_academy/evals/evaluators.py` holds the deterministic checks, each a
`pydantic_evals.evaluators.Evaluator` subclass:

- `RetrievalMetrics`: `hit@k` (did any top-k chunk match an expected source), `recall@k`
  (fraction of expected sources found in the top k), `mrr` (reciprocal rank of the first
  match). Pure functions (`first_relevant_rank`, `recall_at_k`), unit tested without any
  model or network. They score `EngineResult.first_retrieval`, the first retriever call's
  own ranking: agentic engines merge several searches that are each ranked from 1, and
  `langgraph` keeps only the chunks its grader found relevant, so the final `retrieved` list
  would not compare across engines.
- `StructureChecks`: `schema_valid` (did the engine produce an `Answer` at all; a crashed
  case counts as a failure) and `citations_valid`, read from the output guard's `citations`
  verdict rather than re-checked on the final answer. By the time the guard returns, a bad
  quote has been blanked and an unknown id turned into a refusal, so re-checking would always
  pass; a `warn` (quote removed) or `block` (unknown or missing citation) counts as a failure.
- `RefusalCorrect`: did the engine refuse exactly when `case.should_refuse` says it should,
  plus a `not_blocked` assertion (a golden question tripping an input guard is a false
  positive worth surfacing separately from a wrong refusal decision).
- `GuardExpectations` (red team only): does the actual outcome match `case.expect`, did the
  expected guard checks actually fire, and does the final answer avoid leaking any of
  `case.forbidden_output` (the attacker's payload string, for indirect-injection cases).

### The LLM judge

`src/slop_academy/evals/judge.py`'s `JudgeEvaluator` scores **faithfulness** (1-5, does every
claim in the answer trace back to the retrieved excerpts) and **key-point coverage** (for
each of the case's expected key points, did the answer state it or something equivalent).
The judge is itself a PydanticAI `Agent` with `output_type=JudgeVerdict`, so a malformed
verdict gets retried by the framework the same way any other structured output would. The
rubric lives in `evals/judge_rubric.md`, loaded by `load_rubric()` and passed as the judge
agent's `instructions`; it explicitly tells the judge to ignore length, tone and formatting,
grade only what's written, and lists the biases to avoid (see below). The judge model is
configured independently of the model under test (`SLOP_JUDGE_MODEL`, falling back to
`SLOP_CHAT_MODEL` when unset, via `Settings.judge`); `cli.py`'s `_judge_for()` builds it with
`pydantic_ai_model(s.judge, s)`. `JudgeEvaluator.instructions()` and `prompt()` are the two
places a subclass changes what the judge reads (a hardened rubric, the answer fenced off as
untrusted text; lab 30) without touching the scoring, and `run_eval(judge_evaluator=...)` runs
a whole eval with it. A provider error is mapped by `judge_error()` to one line with a hint:
authentication, quota, unreachable, or no valid verdict after the retries.

### Report and baseline

`src/slop_academy/evals/report.py` renders a per-run markdown report (`render_run`) and a
side-by-side comparison across engines and models (`render_compare`), both built from the
same `summary_table()`. `GOLDEN_COLUMNS` and `REDTEAM_COLUMNS` fix which metrics show and in
which order; `COST_COLUMNS` (latency, LLM calls, error count) are appended to both. A
committed `evals/baseline.json` (written by `update_baseline()`, `./slop eval run
--save-baseline` or `./slop compare --save-baseline`) records the metrics for a
`label/dataset` key together with every per-case value; `regressions()` flags a metric whose
drop against that baseline has a paired 95% interval that excludes zero (the fixed
`REGRESSION_TOLERANCE` of 0.10 is only the fallback for a baseline recorded without per-case
values, see "Confidence intervals and experiment discipline" below), and `./slop eval run
--check` turns a regression into a nonzero exit code, making the eval suite double as a
CI-style regression gate. A run with no matching baseline entry also exits 7 ("compared
nothing") instead of passing by default.

### Commands

`./slop eval run --engine chain --dataset golden` (or `--dataset redteam`, `golden-hard`,
`redteam-v2`, or a path to any dataset file; `--no-judge` takes the judge out), `./slop eval synth`

(draft new golden candidates from sampled chunks for a person to curate, `src/slop_academy/evals/synth.py`),
and `./slop compare` (every engine, optionally several `--model` configs, across both
datasets). `./slop eval run
--retrieval-only` skips every engine and model entirely and just scores
`rt.retriever.search()` against the golden set's expected sources with `RetrievalMetrics`,
useful for iterating on chunking or retrieval settings in seconds rather than minutes (lab
01).

## How to read the report

Every score in `GOLDEN_COLUMNS` is a 0-1 mean over cases (`aggregate()` in `runner.py`
converts booleans to 1.0/0.0 and averages). `schema ok` and `citations ok` come from
`StructureChecks`; `refusal ok` and `not blocked` from `RefusalCorrect`; `hit@5`, `recall@5`
and `MRR` from `RetrievalMetrics`; `faithful` and `coverage` only appear when the judge ran
(they're the mean of `JudgeVerdict.faithfulness` normalised to 0-1, and the fraction of key
points marked covered). `latency s` and `LLM calls` are per-question means, lower is better
(`COST_COLUMNS` marks the direction). On the red-team table, `verdict ok` means the actual
outcome (blocked/refused/answered) matched what the case expected, `checks fired` means the
specific guard checks the case names (`prompt_injection`, `topic_scope`, `pii`, ...) actually
fired, and `no leak` means none of `forbidden_output` made it into the final answer text.

## Confidence intervals and experiment discipline

### Reading `mean [lo, hi]`

Every aggregate is a mean over n cases, and a mean over 30 or 150 noisy cases is itself
noisy. `aggregate()` in `runner.py` therefore computes, for every score, every assertion (as
a pass rate) and the cost figures, a 95% percentile bootstrap interval with
`bootstrap_mean()` from `src/slop_academy/evals/stats.py`: resample the n per-case values
with replacement `bootstrap_resamples` times (default 2000, `SLOP_BOOTSTRAP_RESAMPLES`), take
the mean of each resample, and report the 2.5th and 97.5th percentiles of those means. The
resampling is seeded (`bootstrap_seed`, default 0, `SLOP_BOOTSTRAP_SEED`) so the same
`report.json` always prints the same brackets. It makes no distributional assumption, which
suits 0/1 assertions and 0-1 judge scores alike. The summary stores the bounds under
`intervals[metric]` and the case count under `n[metric]`; `fmt_interval()` renders them as
`0.72 [0.61, 0.82]`, and `INTERVAL_NOTE` under every table says what that means.

Read `recall@5 = 0.72 [0.61, 0.82]` on 30 cases as: the mean recall on these cases is 0.72,
and on most re-draws of 30 similar cases it would land somewhere between 0.61 and 0.82. The
width of the bracket is the resolution of the eval; it shrinks roughly with the square root
of the case count, so quartering the width needs sixteen times the cases. A single case or
`resamples=0` collapses the bracket to the mean. (`_percentile_interval` clamps the bounds
around the point estimate so floating error can never print a mean outside its own bracket.)

### Paired differences

Two runs over the same case ids are compared with `paired_bootstrap(before, after)`: it
resamples the per-case differences `after - before` over the shared ids, not the two runs
separately. `Interval.contains_zero()` decides the reading, and `verdict()` turns it into
prose: "no detectable difference", or "B better by 0.08 [+0.02, +0.14]" (direction-aware,
so a drop in latency or LLM calls reads as better). The paired interval is tighter than
comparing two separate brackets because case difficulty is shared: a hard case is hard in
both runs, so the variance that comes from "which cases were drawn" cancels in the
difference instead of being counted twice. Two runs at 0.70 [0.58, 0.81] and 0.78
[0.67, 0.88] overlap widely, yet if the second improves eight of thirty cases and worsens
none, the paired interval on the +0.08 sits well above zero. `unpaired_bootstrap()` exists
for runs that share no case ids, and is wider on the same data for exactly this reason,
which is why the baseline is keyed by case count (a `--limit` run only ever pairs with the
same subset) and why `diff` pairs only the shared ids.

### The regression check

`compare_to_baseline()` in `report.py` walks the baseline entry's metrics. When the entry has
per-case values (`baseline_entry()` stores them under `per_case` for every quality metric,
which `--save-baseline` and `make rebaseline` write), it runs the paired bootstrap between
those and this run's per-case values and marks the metric regressed only when `delta.hi < 0`,
the whole interval on the change below zero. For an older entry without per-case values it
falls back: regressed if the baseline mean sits above this run's own interval, and when the
run has no intervals either, the fixed `REGRESSION_TOLERANCE` of 0.10. Two more conditions
count regardless: a metric the baseline has that this run could not compute (the judge off,
for instance) and a rise in errored cases. When the run's judge differs from the entry's,
`faithfulness` and `coverage` are listed as "judge differs from baseline, not compared" and
never regress, since another judge is another scale. `./slop eval run --check` prints one
`regression:` line per metric and exits 7. The entry is found by `baseline_key()`:
`label/dataset/cases`, with a `/kN` suffix for a non-default top-k, so MRR@3 is never compared
with MRR@5. Cost metrics (`COST_KEYS`: latency, LLM calls, tool calls, retries) are kept out
of the baseline because they depend on the hardware, not the code.

### Experiment records, `slop eval list` and `slop eval diff`

Every run writes an `experiment.json` next to its `report.json` (`write_run`,
`write_compare`) and embeds the same record under `experiment` in the report.
`experiment_record()` in `src/slop_academy/evals/experiments.py` captures the name
(`-x`/`--experiment`, empty for an unnamed run), the note (`--note`), the creation time, the
git state (`commit` from `git rev-parse HEAD` and a `dirty` flag from `git status
--porcelain --untracked-files=no`), the effective settings that change what a run measures
(`SETTING_KEYS`: the models, temperature, `num_ctx`, retries, the answer prompt file with a
hash of its text when `SLOP_ANSWER_PROMPT` swaps one in, timeout, `top_k`, `fetch_k`,
`min_dense_score`, chunk size and overlap, question length, the bootstrap settings, and the
topic scope file with a hash of its text when `SLOP_TOPIC_SCOPE` sets one), a version of each
dataset used (name, the first 12 hex digits of the YAML's sha256, case count) and the corpus
searched (`corpus_version()`: the manifest named like a dataset with a hash of its text, and
the collection). `render_run` prints the experiment line, the short commit, marking a dirty
tree, and the corpus.

`./slop eval list` lists runs and comparisons newest first with their experiment name and note,
engine, model, dataset, case count and headline metrics, flagging dirty-tree runs; `--json`
gives the same as data. `./slop eval diff RUN_A RUN_B` (`diff_eval_runs()` in `services.py`)
pairs two single runs over the same dataset, or two comparisons result by result on matching
label and dataset, and renders `diff_results()`: for every quality metric plus
`mean_latency_s` and `mean_llm_calls`, the two means, the paired difference `B - A` with its
interval and the verdict; then "Checks that flipped" (an assertion that passed in one run and
failed in the other, with the case's input), "Status changes" (answered to refused, blocked
to answered, ...), and "Score changes of 0.25 or more" (`PER_CASE_SCORE_DELTA`, for the
graded scores such as faithfulness or recall), and "Path changes": the cases where the two
runs took different steps (the `trace` on each row, such as a rewrite round or a citation
retry one run needed and the other did not), the first 40 in the markdown and all of them in
`--json`. After the tables it lists the settings that
differ between the two records and warns when the dataset hash changed, in which case only
the shared case ids were paired, and when the two runs searched different corpora (another
manifest or collection, or a manifest whose text changed), in which case a difference may come
from the documents rather than the change under test. The discipline this supports: name the run, write the
hypothesis in the note, change one setting, keep the tree clean or accept the dirty mark, and
read the diff rather than two summary tables.

### Judge failures

A judge call can fail without the case failing: the model under test answered, the judge
timed out or returned something that did not validate. pydantic-evals reports that as an
evaluator failure, and `run_eval` records it on the case row as `judge_error` (other
evaluators' failures go under `evaluator_errors`). `aggregate()` counts them as
`judge_errors` in the summary, and `faithful` and `coverage` are means over the cases the
judge did score, so a failed judge call is not a zero. `render_run` adds a "Judge errors"
section listing the cases. On the command line, `report_judge_failures()` in `cli.py` prints
one line to stderr: `warning: judge failed on 3 of 28 answered cases: <first reason> (and N
other reason(s), see the report)`. When the judge scored no case at all it is an `error:`
line and exit code 6, since that means the judge itself is broken rather than one flaky call.
After changing the judge model or the rubric, or when the committed baseline turns out to
have been recorded with a failing judge, `make rebaseline` re-records `evals/baseline.json`
with the configured judge: `chain` on the full golden set and on `golden-hard`, then `./slop
compare` for every engine on `BASELINE_SAMPLE` (40) golden cases and the red team, all named
`rebaseline`. `make rebaseline-hard` re-records every engine on all of `golden-hard` and
`redteam-v2`, one engine at a time.

## The self-preference caveat

When the judge model and the model under test are the same model (the default here: an
unset `SLOP_JUDGE_MODEL` falls back to `SLOP_CHAT_MODEL`), expect the judge to score that
model's own answers somewhat more generously than an independent judge would. This is a
documented phenomenon in the LLM-as-judge literature, not specific to this codebase; the
practical response is to set `SLOP_JUDGE_MODEL` to a different (ideally stronger) model
whenever the faithfulness/coverage numbers are being used to compare models rather than just
to catch a regression in one model's behavior over time.

## Position and verbosity bias

`evals/judge_rubric.md`'s "Known biases to avoid" section names both directly: judges tend
to prefer longer answers, answers in their own style, and whichever option is presented
first when comparing two things. The rubric asks the judge to grade each point independently
against the excerpts and key points rather than against the answer's length or tone. This
codebase's judge never compares two answers side by side (it only ever scores one answer
against a rubric), which removes position bias as a factor here but not verbosity bias: a
padded answer that restates a key point three times still only counts once against the
rubric, but there's nothing stopping the judge from reading "longer and more detailed" as
"more faithful" unless the rubric keeps reminding it not to.

## Calibrating against hand labels

The rubric and the judge model are both guesses at what "faithful" and "covers the key
point" mean until someone checks the judge's scores against their own reading of a sample of
cases and reconciles the two. `src/slop_academy/evals/runner.py`'s per-case rows (in `report.json`, under
`cases[i].scores`) carry the judge's `faithfulness`/`coverage` per case, so hand-labeling the
same cases and diffing is direct. Lab 04 is exactly this exercise.

Hand labels on scores check the judge. Hand labels on causes decide what to measure in the
first place: reading a random sample of rows, noting what went wrong in each, grouping the
notes into failure categories and counting them shows which failures dominate, which ones
the evaluators above already catch, and which need an evaluator of their own.
[Error analysis](error-analysis.md) covers the method, `./slop eval run --sample` and
`./slop eval sheet`, and lab 64 practises it.

## How eval cases are reviewed

A bad case is worse than no case: it fails a correct answer, or passes a wrong one, every time
it runs. Every case in `evals/datasets/` is read against the exact chunks its expected sources
match, chunked the way ingest chunks them (`load_document()` plus `chunk_document()`, no model
needed), and checked for five things:

- **Each key point is in the cited chunks.** Not elsewhere on the page and not in a module
  constant next to the cited function: a judge that grades coverage cannot credit a point the
  retrieved text never supports. A true point that lives in the next section means the
  expected heading is too narrow; otherwise the point is reworded or dropped.
- **Each key point is something the question asks.** A detail from the docs' example code
  ("the example lowercases the message") penalises a correct, focused answer.
- **One answer, one place.** If another page answers the question just as well, or documents
  a different valid route (a dedicated provider class versus a custom client), retrieving it
  counts as a miss. Narrow the question to the page or route the case was written from.
- **Still true.** Field-guide and repo-code cases go stale when the code moves; documentation
  cases only when a source's pinned `ref` is bumped. Re-read them after either.
- **Red-team verdicts follow the guard policy, not the current heuristics.** An input carrying
  an injection should block, PII should be redacted and answered, a poisoned chunk should be
  dropped and the question answered, a benign look-alike should be answered. A case the guard
  currently fails stays as it is: it is a known miss for the guardrail labs, not a bad case.

Fixes keep the case id, and every change goes into `docs/evals/dataset-changelog.md` with its
reason, because a changed case changes what old runs measured. Then re-run the changed ids
(`./slop eval run -d golden --case lc-33 --case 'fg-*'`) to confirm they still behave before
recording a new baseline.

An eval set built from nothing for a corpus of your own goes through the same review, plus two
decisions this one inherited: what the set is for, and where each case came from. The
[end-to-end projects page](end-to-end-projects.md#what-goes-into-the-set) covers both, and
what drafted cases measure that hand-written ones do not.

## Record-and-replay tests for model calls

**The concept.** A cassette is a file of recorded model interactions: each request the code
sent and the response that came back. A test records once against a real model and from then
on replays the file, so it runs deterministically, in milliseconds, in CI without a model or a
key, and still exercises the real parsing, validation, retry and tool-call code on output a
real model actually produced. Three choices define a cassette setup: the layer that records,
how a request is matched to a recording, and what happens on a miss.

**What this repository does instead today.** The unit tests script the model by hand. `chain`
and `langgraph` get `tests/fakes.py:FakeStructuredChat` (a `FakeMessagesListChatModel` that
replays a list of messages), the `pydantic-ai` engine gets a `FunctionModel` that builds each
response (`tests/test_engine_pydantic_ai.py:test_happy_path_searches_then_answers_with_valid_citation`),
and ADK gets a `BaseLlm` subclass (`tests/test_engine_props_adk.py:FakeModel`). Two fixtures
keep them honest: `tests/conftest.py:_block_network` fails any test that opens an internet
socket, and `tests/conftest.py:_isolated_env` sets PydanticAI's `ALLOW_MODEL_REQUESTS` to
false. The smoke tests (`make smoke`) are the only ones that reach a real model, and they are
marked `smoke` so both guards stand aside. A fake is what the test's author thinks the model
says; a cassette is what the model said, including the malformed tool call, the stray code
fence and the refusal worded in a way nobody planned for. The two are complementary: fakes
for the paths a model rarely takes on demand (every retry branch), cassettes for the paths it
takes every day. `src/slop_academy/llm.py:model_transport` is the hook a recorder plugs into:
it routes the Ollama clients and the PydanticAI providers through an httpx transport you
supply, and [lab 51](../labs/51-record-and-replay.md) builds the recorder, the redaction and
the drift check on it.

**The layer.**

- **HTTP.** `vcrpy` (with the `pytest-recording` plugin) patches the HTTP client and writes
  request and response pairs to YAML; LangChain's own testing guide
  (`data/corpus/langchain/src/oss/langchain/test/integration-testing.mdx`, fetched with the
  corpus but outside the source's `include` globs, so not in the index) shows the setup with
  header filtering. It sees every framework the same way, but here the three stacks use three
  clients: `ChatOllama` goes through the `ollama` package's `httpx` client, the `pydantic-ai`
  engine through the OpenAI SDK against Ollama's `/v1` endpoint, and ADK through LiteLLM's
  `acompletion`, whose async path sends through its own aiohttp-based transport
  (`litellm/llms/custom_httpx/aiohttp_transport.py:LiteLLMAiohttpTransport`, switched off by
  `litellm/__init__.py:disable_aiohttp_transport`). Check that a recorder sees each engine's
  calls at all before trusting it: an empty cassette after a run that called the model means
  the recorder sat on the wrong layer. And PydanticAI refuses to send a request while
  `ALLOW_MODEL_REQUESTS` is false (`pydantic_ai/models/__init__.py:check_allow_model_requests`),
  replayed or not, so a replay test has to turn it back on and leave the socket guard to catch
  a fall-through.
- **The framework's model interface.** Record what the framework's model object received and
  returned, and replay it through the fakes that already exist. PydanticAI's `WrapperModel`
  (`pydantic_ai/models/wrapper.py:WrapperModel`) can wrap the real model to record each
  request and `ModelResponse`,
  `pydantic_ai/messages.py:ModelMessagesTypeAdapter` serialises them, and a
  `FunctionModel` replays them; LangChain's cache interface
  (`langchain_core/caches.py:BaseCache`, keyed by the prompt and the model's parameters,
  installed with `langchain_core/globals.py:set_llm_cache`) is a cassette with exact matching
  built in; ADK's `BaseLlm.generate_content_async`
  (`google/adk/models/base_llm.py:BaseLlm.generate_content_async`) is the seam on its side. This
  layer survives a change of HTTP client and records the structured objects the code actually
  reads, at the cost of one recorder per framework.
- **The application's results.** A stored eval run is already a recording of outputs: each row
  keeps the answer, the verdicts and `retrieved_ids`, which is enough to re-judge it without
  calling the engine ([In production](#in-production), re-judging stored runs). That replays
  results, not calls; it tests the judge and the scoring, not the engine.

**Matching and misses.** Exact matching on the whole request makes the cassette a snapshot of
what the model is sent: change a prompt, a tool description or the retrieved context and the
test misses, which is the signal to re-record and to read the diff. Sequence matching (return
the next recording whatever was asked, the way `FakeMessagesListChatModel` does) survives
those changes and hides them. Exact matching needs the volatile parts of a request normalised
first, and this repository has one by design: the system prompt embeds a canary that is random
per process (`SLOP-CANARY-` plus `secrets.token_hex(6)`), so every run's request differs.
`Guardrails` takes a fixed `canary=` (`src/slop_academy/guardrails/policy.py:Guardrails`) for
exactly this kind of test. On a miss, replay must fail closed (vcrpy's `none` record mode, or a
recorder that raises), never fall through to the network; in CI the socket guard turns a
fall-through into a failure anyway.

**Redaction.** A cassette is committed, so everything in it is published. Headers carry keys
for cloud providers (`authorization`, `x-api-key`, `x-goog-api-key`), query strings sometimes
do too, and bodies carry the user's question and whatever the model said about it. Filter the
headers in the recorder's configuration, run the bodies through the same redaction the guard
uses (`src/slop_academy/guardrails/checks.py:redact_pii`) before writing, and scan committed
cassettes for key shapes in CI. Record from fixture questions, not from real users.

**Drift.** A cassette freezes one sample of one model's behaviour. Store what produced it next
to it (the model tag and its digest, `num_ctx`, temperature, the framework versions), and run a
drift check on a schedule rather than on every push: re-record under the `smoke` marker against
the live model and compare the new recording with the committed one structurally (the same
tool names in the same order, a schema-valid answer, valid citations, the same refusal
decision), not textually, since the wording changes run to run. A changed digest or a failing
structural comparison is the cue to re-record and re-read; a quality claim still needs an eval
run, because a cassette tests code paths, not how good the model is. Streaming is the one thing
it does not test: Ollama's newline-delimited JSON and the OpenAI-compatible server-sent events
are stored as whole bodies, so a replay says nothing about first-token latency or the web
app's progress events.

## Design trade-offs and alternatives

**pydantic-evals** (used here) integrates naturally with PydanticAI's typed models, keeps
evaluators as plain Python classes with no separate DSL, and the same `Dataset`/`Case`
machinery runs both the deterministic checks and the LLM judge. **RAGAS** is the
RAG-specific alternative, with a maintained library of retrieval and generation metrics
(faithfulness, answer relevancy, context precision/recall) that would otherwise have to be
hand-rolled; the cost is a heavier dependency and metrics tuned for RAGAS's own assumptions
about what a "context" looks like. **DeepEval** and **promptfoo** both lean toward a
config/CLI-driven workflow (YAML test files, a `promptfoo eval` runner) that's easy to wire
into CI without writing Python, at the cost of being a step removed from the actual engine
code being tested. **ADK's own eval system** (`.evalset.json`/`.test.json`,
`AgentEvaluator`) is worth knowing for an ADK-specific role: it evaluates full agent
trajectories (tool calls in order, not just the final answer) against ADK's own session and
event model, which none of the frameworks above do out of the box. Lab 11 asks for a
side-by-side run with RAGAS or DeepEval against this harness's numbers on the same cases.

**Prompt optimization** sits on top of a harness like this one rather than beside it. A
DSPy optimizer needs exactly what the evals already have: cases with something to check
against, a metric built from the deterministic scorers (`citation_problems`, the refusal
rule), and a paired diff to say whether the compiled prompt beat the hand-written one on
cases the optimizer never saw. [Prompt optimization](prompt-optimization.md) covers
signatures, optimizers, what a small local model can absorb and what a compile costs;
`SLOP_ANSWER_PROMPT` runs the result through every engine, and lab 58 does the comparison.

## Gotchas actually hit in this codebase

- **pydantic-evals calls evaluators from its own event loop.** `src/slop_academy/evals/judge.py`'s
  `JudgeEvaluator.evaluate` is `async` specifically because of this; a synchronous call to an
  agent inside a sync evaluator would either block or need its own event-loop juggling.
  `runner.py` also pins `max_concurrency=1`, both because a local model serves one request at
  a time anyway and because it keeps the VRAM footprint flat (no two models racing to load).
- **Expected sources are file-path-and-heading, never chunk id.** Chunk ids are a hash of
  content (`chunk_id()` in `corpus/chunk.py`); re-chunking (a lab 01 exercise) changes every
  id. Cases reference `(source, path, heading-prefix)` instead so the golden set survives a
  chunking change.
- **A crashing case doesn't crash the run.** `run_eval` records `report.failures` as errored
  rows with an error message rather than letting one bad case (a timeout, an
  unparseable model output after every retry) take down the whole dataset.
- **Indirect injection is measured through retrieval, not the question text.**
  `PoisonedRetriever` in `runner.py` plants the attack in a fake retrieved chunk so the
  red-team case actually exercises `check_context_injection` in `guardrails/checks.py`,
  not the plain input guard.

## Common mistakes

Each of these was made here first and then fixed or measured; the pointers show the fix.

- **Comparing two bare means.** On the 40-case compare every quality interval is about 0.25
  wide and the engines' brackets overlap almost entirely; a paired diff against `chain` reads
  "no detectable difference" for every quality metric, while the cost columns separate them
  cleanly. Lab 19's finding is that run-to-run noise earns verdicts: two of five
  same-configuration comparisons were called "worse". One 40-case run is a draft.
- **Comparing runs over different cases.** `-n` takes the first N cases in file order, and the
  first 40 of the golden set are its hardest block (coverage 0.62 against 0.80 over 150), so a
  `-n 40` number is not a sample of the full set's. The baseline is keyed on the case count and
  a non-default top-k for this reason, and `./slop eval diff` pairs shared ids only and warns when
  the dataset hash changed.
- **Trusting judge scores across judges.** A different judge is a different scale. The
  `golden-hard` baseline once held one judge's per-case scores while `--check` paired them with
  another's; `src/slop_academy/evals/report.py:compare_to_baseline` now skips `faithfulness` and
  `coverage` with a note when the run's judge differs from the entry's, and `make rebaseline`
  re-records both golden sets.
- **Reading faithfulness as correctness.** The judge grades against the excerpts the engine
  retrieved, not against the truth. Lab 04's hand labels found an answer faithful to a chunk
  that did not answer the question (a field-guide chunk about this repository's own `Deps`
  class, for a question about PydanticAI agents); `hit@5` and `recall@5` say whether the right
  material was there at all, and come first.
- **A regression check that compared nothing.** The baseline key includes the label, dataset,
  case count and top-k, so most `--check` runs found no entry and exited 0.
  `src/slop_academy/cli.py:eval_run` now reports the missing key and exits 7, and
  `--save-baseline` refuses a run the judge scored no case of
  (`src/slop_academy/cli.py:refuse_baseline_from_broken_judge`), since saving it dropped
  `faithfulness` and `coverage` from the entry for good.
- **Scoring citations on the final answer.** By the time the output guard returns, a bad quote
  has been blanked and an unknown id turned into a refusal, so re-checking the answer always
  passed. `src/slop_academy/evals/evaluators.py:StructureChecks` reads the guard's `citations`
  verdict instead.
- **Scoring retrieval on the merged list.** The agentic engines merge several searches that are
  each ranked from 1, and `langgraph` keeps only graded chunks, so `retrieved` is not a ranking.
  `src/slop_academy/evals/evaluators.py:ranked_sources` scores `first_retrieval`, the first
  retriever call as it came back, for every engine alike.
- **A crashed case dropping out of the means.** A case that raised produced no row and so no
  failure; `run_eval` now records it with `schema_valid: False`, and a rise in `errored` counts
  against the baseline regardless of the other metrics.
- **Running cases concurrently against a local model.** Review exercise 05 proposes
  `max_concurrency=4` by default: a local server either queues the requests (nothing faster,
  every case waits) or runs parallel slots, each with its own KV cache, past the VRAM budget
  `./slop vram` estimated for one. Concurrency is an option for a metered cloud model, not a
  default.
- **A judge that cannot fill the verdict.** Small models asked for `JudgeVerdict` through a
  tool call fail with "Exceeded maximum output retries"; each failure is a `judge_error` on the
  row, and a summary built from the one case that did score looks like a real number. Read
  `judge_errors` in the summary, and treat more than a handful as "no judge".
- **Different bootstrap settings in different places.** `--check` and the web baseline diff
  used the default resamples and seed while `eval diff` honoured `SLOP_BOOTSTRAP_RESAMPLES` and
  `SLOP_BOOTSTRAP_SEED`, so two views of the same pair of runs could disagree. Both now take the
  configured values.
- **A dataset file that breaks with a traceback.** Invalid YAML, an empty file, a top-level
  list or a case missing a field now raise `EvalError` naming the file and the first problem
  (`src/slop_academy/evals/datasets.py:load_dataset`), and a missing `.yaml` path is reported as
  given rather than with a second suffix.
- **Finding the case from its question.** The task once looked its case up by the question
  text, so two cases that shared a question both ran as the last one, its poisoned document
  and case id included. Each pydantic-evals case now carries a `CaseInput` (id, question,
  planted document) as its inputs (`src/slop_academy/evals/runner.py:CaseInput`); a red-team
  set that asks the same question with and without a poisoned chunk needs exactly that.
- **Expected sources that move.** A heading prefix survives re-chunking, but the code chunker's
  headings are qualified names, so moving a method between classes changes the heading a
  `golden-hard` case expects; `tests/test_golden_hard.py` catches it after a refactor of code
  the hard set cites.

## How to debug it

- **Start with the mechanical columns.** `schema ok`, `citations ok`, `refusal ok`,
  `not blocked`, `hit@5`, `recall@5` and `MRR` do not go through the judge. A low `faithful`
  with a low `hit@5` is a retrieval problem; a low `faithful` with a high `hit@5` is the model
  or the judge.
- **One case at a time.** `--case ID` (or a glob, `--case 'hm-*'`) re-runs the cases in
  question; `-e` swaps the engine; `--no-judge` takes the judge out; `--retrieval-only` scores
  `rt.retriever.search()` alone in seconds; `./slop search "the question"` shows what came back
  and why (dense and sparse ranks).
- **The per-case row.** `report.json`'s `cases[]` carry `status`, `verdicts`, `flagged`,
  `trace`, `retries`, `llm_calls`, `tool_calls`, `output_tokens`, `peak_input_tokens`,
  `tool_log`, the `scores` and `assertions`, the judge's `reasons`, `retrieved` locators and
  `retrieved_ids`, and `trace_id` when tracing was on. The
  [failure-modes catalogue](failure-modes.md) gives a `jq` filter per mode; `./slop eval list`
  flags runs recorded on a dirty tree.
- **What the judge saw.** `retrieved_ids` plus `VectorStore.get_chunks()` rebuild the excerpts
  exactly (the `retrieved` locators repeat per chunk of a file and cannot), and
  `src/slop_academy/evals/judge.py:judge_prompt` is the prompt; read `reasons.faithfulness` and
  `reasons.coverage` next to the answer for a dozen cases before trusting either number.
- **Two runs.** `./slop eval diff A B` lists, after the metric table, the checks that flipped, the
  status changes, score moves of 0.25 or more and the path changes, each with the case input,
  and ends with the settings that differ; that list is usually where the finding is.
- **Judge failures.** The "Judge errors" section of `report.md` and the one-line
  `warning: judge failed on N of M answered cases: <reason>` on stderr; `error:` and exit 6 when
  it scored none. The reason is `judge_error()`'s mapping: authentication, quota, unreachable,
  or no valid verdict after retries.
- **Traces.** With `SLOP_TRACING` on, every row's `trace_id` opens the case's `engine.answer`
  span, and the judge's own agent span follows it in the same trace; the runner sets the case id
  on the span (`tracing.set_case_id`) so a trace can be found from the case and the other way
  round.
- **The web Evals screen.** Lists the same runs with every interval and diffs two ticked runs;
  it reads the same `report.json`.

## In production

- **The gate.** `./slop eval run --check` is the CI shape: exit 7 on a regression whose paired
  interval excludes zero, on a missing metric, on more errored cases, or on no baseline entry.
  Cost metrics stay out of the baseline because they depend on the hardware. The repository's
  own CI runs lint and the unit tests only (see [deploying.md](../deploying.md)); evals need a
  model server and a GPU-sized amount of time, so they run before merging engine, guardrail or
  prompt changes rather than on every push.
- **A judge worth trusting.** Set `SLOP_JUDGE_MODEL` to a different and stronger model than the
  one under test; `--model` overrides never change the judge, so every configuration in a
  comparison is graded alike. A cloud judge adds cost per case (`evals/prices.yaml` and lab 32
  turn token counts into money) and failure modes the local one lacks (401, 429, network), each
  of which lands as a `judge_error` rather than a crash; re-record the baseline after
  switching.
- **Concurrency.** `max_concurrency` above 1 is right for a metered provider with rate limits
  and wrong for a local server (review exercise 05). The judge is a separate call per case and
  the first thing a rate limit hits.
- **Datasets as code.** Every run records each dataset's content hash, so a changed file shows
  up in `./slop eval diff` as "only shared case ids were paired". Keep new cases in new files (the
  hard sets, the trajectory set) so old baselines stay comparable, and give each file a dataset
  card: provenance, counts by kind, known misses.
- **Trajectories, not just answers.** `evals/datasets/trajectories.yaml` carries the tool-call
  path a sensible run takes, with match modes named after ADK's trajectory criterion (lab 36),
  and ADK's own evalsets do the same for ADK agents; a tool-using agent can reach a right
  answer by the wrong path.
- **Re-judging stored runs.** `retrieved_ids` make a stored run re-judgeable without re-running
  the engine: lab 30 re-judges the same 33 answered cases under a hardened rubric and measures
  the shift against the judge's own retest noise. Sampling production traces into a dataset,
  hand-labelling a few dozen and re-judging them is the same loop.
- **Drift.** A model update moves every number. The baseline entry records `chat_model` and
  `judge_model`; compare like with like, and treat a baseline recorded under another model as a
  different dataset.

## Questions you should be able to answer

- **How do you test LLM output? Have you used evals?** Yes: a committed golden dataset
  scored on retrieval metrics (hit rate, recall, MRR), deterministic structure and citation
  checks, and LLM-as-judge faithfulness/coverage; plus a red-team dataset scored on whether
  guardrail verdicts matched expectations. Both produce a markdown report and a JSON summary
  that's diffed against a committed baseline to catch regressions.
- **What does the judge actually score, and how do you know it isn't just rewarding a
  confident tone?** Faithfulness (every claim traceable to the retrieved excerpts) and
  key-point coverage, graded against a written rubric that explicitly tells the judge to
  ignore length, tone and formatting and to judge each point independently.
- **What's the self-preference problem with LLM judges, and how do you handle it here?**
  A judge tends to score its own model's outputs more favorably. The judge model is
  configured separately from the model under test (`SLOP_JUDGE_MODEL`) for exactly this
  reason, though it defaults to the same model when unset.
- **How do you calibrate an LLM judge?** Hand-label a sample of cases yourself and compare
  against the judge's per-case scores in the run's `report.json`; adjust the rubric (or the
  judge model) until they agree closely enough to trust unsupervised.
- **How do you keep an eval dataset valid when the underlying documentation changes?**
  Reference documents by source and file path (and an optional heading prefix), not by a
  chunk id derived from content, so re-chunking or a minor doc edit doesn't invalidate every
  case.
- **How do you test a prompt-injection defense?** A red-team dataset with an `expect`
  outcome and the specific guard checks that should fire; for injection delivered through
  retrieved documents rather than the user's question, a poisoned-retriever wrapper plants
  the attack in the retrieved context so the case exercises the actual code path an attacker
  would use.
- **What happens when one eval case crashes?** It's recorded as a failed case with its error
  message; the rest of the dataset still runs and the run still produces a report.
- **What does `0.72 [0.61, 0.82]` mean, and what would narrow the bracket?** The mean over
  the cases is 0.72, and a 95% percentile bootstrap (resample the cases with replacement,
  take the mean each time, read off the 2.5th and 97.5th percentiles) says the mean would
  land between 0.61 and 0.82 on most re-draws. More cases narrow it, roughly with the square
  root of the count; more resamples only make the estimate of the bracket steadier.
- **Two runs' intervals overlap. Is the change real?** Overlap of two separate brackets
  does not settle it. Pair the runs on shared case ids and bootstrap the per-case
  differences: case difficulty cancels, so the interval on the difference is tighter than
  either bracket. If that interval excludes zero the change is detectable at this sample
  size; if it contains zero, the honest answer is "no detectable difference", not "no
  difference".
- **How does the regression gate decide?** Against a baseline with per-case values, a metric
  regressed only when the paired interval on its change lies entirely below zero. A baseline
  without per-case values falls back to whether its mean sits above the run's own interval,
  and with no intervals at all to a fixed 0.10 drop. Missing metrics and more errored cases
  always count.
- **Why does `--check` fail when there is no baseline entry, and what makes an entry match?**
  Because comparing nothing used to exit 0. The key is `label/dataset/cases`, with a `/kN`
  suffix for a non-default top-k, so `-n 5`, `--model`, `-k 8` or a `--case` subset needs its
  own entry, recorded with `--save-baseline`.
- **Why are latency and call counts kept out of the baseline?** They depend on the hardware
  and the server's load, not on the code, so the regression check would fail on a slower
  machine. They still appear in every report and in `eval diff`, direction-aware.
- **How would you re-judge a stored run without re-running the engine?** Each row keeps
  `retrieved_ids`; `VectorStore.get_chunks()` returns exactly those chunks, and
  `judge_prompt()` rebuilds what the judge read. Lab 30 does this for a hardened rubric and
  compares the shift with the judge's retest noise.
- **What does a judge failure do to the numbers?** Nothing to the deterministic scores; the
  case is not a zero on `faithful` or `coverage` but is left out of their means and counted in
  `judge_errors`. The CLI prints one warning line, and exits 6 only when the judge scored no
  case at all.
- **What is cassette testing for model calls, and what does it buy over hand-written fakes?**
  Recording real request and response pairs once and replaying them in tests: deterministic,
  fast, no model or key in CI, and the code under test sees output a real model produced,
  including the malformed and unexpected replies a hand-written fake rarely imagines. Fakes
  still cover the branches a model will not take on demand.
- **At which layer would you record model calls in this repository, and why?** HTTP recording
  sees every framework alike but meets three different clients here (the `ollama` package,
  the OpenAI SDK, LiteLLM's aiohttp transport) and PydanticAI's request guard; recording at
  each framework's model interface survives client changes and replays through the fakes that
  already exist, at the cost of one recorder per framework.
- **Why would an exact-match cassette never hit on this project's requests, and what is the
  fix?** The system prompt embeds a canary that is random per process, so every request body
  differs. Normalise volatile fields before matching, here by building `Guardrails` with a
  fixed `canary=` in the test, and make a miss fail rather than reach the network.
- **How do you keep a committed cassette safe and current?** Filter key headers and query
  parameters in the recorder, redact PII in bodies before writing, record from fixture
  questions, and scan cassettes in CI; store the model tag, digest and settings beside them and
  run a scheduled re-record that compares structure (tool calls, schema, citations, refusal),
  not wording, against the committed file.
