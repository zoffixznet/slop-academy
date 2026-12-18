# Command-line reference

Every `slop` command, with what it is for, realistic examples, its exit codes, the settings it
reads, and where the field guide and the labs go deeper. The README's
[command table](../README.md#commands) is the one-screen summary; this page is the full
reference.

Each command section has two parts. The prose and the examples at the top are written by hand.
The block after them (usage, arguments, options with their types and defaults, and the examples
from `--help`) is generated from the CLI itself, so it always matches what `slop COMMAND --help`
prints. Do not edit the generated blocks by hand: after changing a command, run

```sh
uv run python scripts/cli_reference.py
```

and commit the result. `tests/test_cli_reference.py` fails when a block no longer matches the
CLI, when a command has no section, and when a section names a command that is gone.

`./slop`, `uv run slop` and `slop` (after `make install-cli`) are the same program; the
examples use `slop`.

## Contents

- [Conventions](#conventions)
- [Exit codes](#exit-codes)
- [Settings every command reads](#settings-every-command-reads)
- [slop](#slop) (global options)
- Setup and health: [doctor](#slop-doctor), [corpus](#slop-corpus),
  [corpus fetch](#slop-corpus-fetch), [corpus list](#slop-corpus-list),
  [ingest](#slop-ingest), [vram](#slop-vram)
- Asking: [search](#slop-search), [ask](#slop-ask), [explain](#slop-explain),
  [study](#slop-study)
- Practice: [screener](#slop-screener), [progress](#slop-progress),
  [curriculum](#slop-curriculum)
- Evals: [eval](#slop-eval), [eval run](#slop-eval-run), [eval list](#slop-eval-list),
  [eval history](#slop-eval-history), [eval diff](#slop-eval-diff),
  [eval sheet](#slop-eval-sheet), [eval synth](#slop-eval-synth), [compare](#slop-compare)
- Web: [serve](#slop-serve)
- Lab tools: [token](#slop-token), [proxy](#slop-proxy)

## Conventions

- **Same flag, same meaning.** `-e/--engine` picks the engine, `-n/--limit` caps how many
  cases or runs, `-k/--top-k` sets how many chunks retrieval returns (default `SLOP_TOP_K`),
  `-x/--experiment` names a run, and `--json` prints machine-readable output on stdout.
- **Engines** are a closed set: `chain`, `langgraph`, `pydantic-ai`, `adk`, `lc-agent`. A
  wrong name is a usage error (exit 2) that lists the valid ones, and the shell completes them
  once `slop --install-completion` has run.
- **Help everywhere.** `slop` on its own, `slop eval`, `slop corpus`, and any command with
  `--help` print usage with examples, and exit 0.
- **stdout is the result, stderr is everything else.** Warnings (VRAM over budget, judge
  failures, regressions), notes and the one-line error messages go to stderr, so
  `slop ask --json "..." | jq .` and `slop eval run --json | jq .summary` stay parseable.
- **One line per predictable failure.** Ollama down, a model not pulled, the index missing or
  locked, a timeout: the command prints `error: <what happened> (<what to run>)` and exits with
  the code below. `--debug` shows the traceback instead.
- **One process per embedded index.** The embedded Qdrant store allows one `slop` process at a
  time. While `slop study` (for the whole session), an eval or a comparison (for the whole run),
  or the web app (while a job runs) has it open, a second command that opens the index exits 4
  with a hint; a Qdrant server (`make qdrant-up`, then
  `SLOP_QDRANT_URL=http://localhost:6333` and `slop ingest`) lifts the limit.
- **Placeholders** in this page are written in capitals: `RUN_A`, `SESSION_ID`, `COMMAND`.

## Exit codes

| Code | Meaning | Raised by |
|---|---|---|
| 0 | Success. Also: an answer that was refused or blocked by a guardrail (both are results, not failures), help output, and a scripted screener session that ran out of answers. | |
| 1 | `slop doctor` found a required check failing. An unexpected Python exception also exits 1, with a traceback. | `SlopError` |
| 2 | Usage error: an unknown command or option, a bad choice, a missing argument, an empty question. Also an invalid setting, an unknown engine, a lab number that does not exist, a question bank with no question left for a running session, or a change of embedder or chunking that needs a full rebuild while `-s` leaves sources out. | `ConfigError`, `CurriculumError`, `QuestionBankError` |
| 3 | A model cannot be reached: Ollama is down, a model is not pulled, or a cloud provider is configured without its API key or integration package. Also `slop serve` when its port is already taken. | `OllamaUnavailable`, `ModelNotPulled`, `ProviderUnavailable` |
| 4 | The index cannot be used: not built yet, locked by another `slop` process, or built with a different embedding model. Also `slop ingest` when there is nothing to ingest. | `StoreNotBuilt`, `StoreLocked`, `StoreMismatch` |
| 5 | The corpus: a source failed to fetch (git missing, a timeout, a bad ref), or `slop explain` cannot find the file, symbol or line range it was given. | `CorpusError` |
| 6 | A model call failed: a timeout, output that stayed invalid after every retry, an `ask` or `explain` result with status `error`, or an eval judge that scored no case at all. | `LLMError`, `LLMTimeout`, `LLMOutputError`, `JudgeError`, `ScreenerGenerationError` |
| 7 | Evals: `--check` found a regression or had no baseline entry to compare with, a dataset is missing or invalid, or `slop eval diff` cannot find or pair the runs. | `EvalError` |
| 8 | The screener: no session with that id, an unknown topic, style or difficulty, a combination no question fits, a question bank that does not load when a bank session starts, or a session with no question waiting. | `SessionNotFound`, `ScreenerError` |
| 9 | VRAM: `slop vram` found a problem (over budget, a model partly in system RAM, a configured model missing), or a model-loading command ran over budget with `SLOP_VRAM_STRICT=true`. | `VramBudgetExceeded` |
| 130 | Interrupted with Ctrl-C. An interactive screener session is saved first; the message says how to resume it. | |

In scripts, branch on the code rather than the message:

```sh
slop doctor --json > doctor.json || echo "doctor found a problem (exit $?)"
slop eval run -e chain -n 20 --check; status=$?
[ "$status" -eq 7 ] && echo "a metric regressed against the baseline"
```

## Settings every command reads

Settings come from `SLOP_*` environment variables, then the `.env` file, then `slop.toml`, all
in the app's home directory (the README's [Configuration](../README.md#configuration) section
has the full table and the defaults). Every command, before it does anything else, reads:

- `SLOP_HOME` and `SLOP_DATA_DIR`: where `.env`, `slop.toml` and all state live. Logs go to
  `<data dir>/logs`, whatever the command.
- `SLOP_TRACING`, with `SLOP_PHOENIX_URL`, `SLOP_OTEL_ENDPOINT` and `SLOP_TRACE_PROJECT`:
  when tracing is on, every command that runs an engine sends spans
  ([tracing](field-guide/tracing.md)).
- Every other setting is validated on start-up, so one bad value (for example a
  `SLOP_CHAT_MODEL` without a `provider:` prefix) makes every command exit 2, naming the
  setting.

The sections below list the settings each command reads on top of these. "The model
settings" means `SLOP_OLLAMA_BASE_URL`, `SLOP_CHAT_MODEL`, `SLOP_OLLAMA_DEVICE`,
`SLOP_OLLAMA_KEEP_ALIVE`, `SLOP_TEMPERATURE`, `SLOP_SAMPLING_TOP_P`, `SLOP_SAMPLING_TOP_K` and
`SLOP_SAMPLING_SEED` (the engines' sampler, lab 65), `SLOP_REASONING` (the engines' thinking mode,
lab 61), `SLOP_NUM_CTX`, `SLOP_LLM_TIMEOUT_S`, `SLOP_OUTPUT_RETRIES`, `SLOP_ANSWER_PROMPT`
(a file that replaces the answer instructions every engine shares, lab 58) and
`SLOP_OPENAI_BASE_URL` (an OpenAI-compatible server for `openai:` models, lab 50); "the
retrieval settings" means `SLOP_EMBED_MODEL`,
`SLOP_EMBED_PROVIDER`, `SLOP_EMBED_TIMEOUT_S`, `SLOP_QDRANT_URL`, `SLOP_QDRANT_API_KEY`, `SLOP_COLLECTION`,
`SLOP_VECTOR_CONFIG`, `SLOP_TOP_K`, `SLOP_FETCH_K` and `SLOP_MIN_DENSE_SCORE`; "the guardrail settings" means
`SLOP_MAX_QUESTION_CHARS`, `SLOP_GUARD_CLASSIFIER`, `SLOP_GUARD_MODEL`, `SLOP_TOOL_PINNING`,
`SLOP_TOOL_PINNING_MODE` (`strict`, the default, blocks a listed tool the pins do not know until
the listing is pinned again; `permissive` only warns), `SLOP_TOOL_ALLOWLIST` and
`SLOP_TOOL_TRUSTED_OUTPUT` (in both, `server:tool` binds an entry to the server mounted under
that name and a bare `tool` matches the name on any server); "the VRAM check"
means `SLOP_VRAM_BUDGET_MB` and `SLOP_VRAM_STRICT`, checked before any model loads.

## slop

The root command. Its options go before the command name, as in `slop --verbose ask "..."`;
placed after it, they are rejected as unknown options.

```sh
slop --verbose ask "What does reciprocal rank fusion do?"
slop --debug eval run -n 2
slop --install-completion
```

`--verbose` mirrors the structured log (retrieval, guard verdicts, timings) to stderr while the
command runs; it is the quickest way to see why an answer was refused. `--debug` turns the
one-line error into a full traceback and keeps framework warnings visible. `--install-completion`
installs tab completion for the current shell (bash, zsh or fish), including engine names; open
a new shell afterwards.

<!-- cli-reference: slop -->
```text
Usage: slop [OPTIONS] COMMAND [ARGS]...
```

Slop Academy: a local-first lab for RAG, agents, evals and guardrails.

| Option | Value | Default | Help |
|---|---|---|---|
| `--verbose`, `-v` | flag |  | Log to stderr. |
| `--debug` | flag |  | Show tracebacks and debug logs. |
| `--install-completion` | flag |  | Install completion for the current shell. |
| `--show-completion` | flag |  | Show completion for the current shell, to copy it or customize the installation. |

| Command | What it does |
|---|---|
| [`slop doctor`](#slop-doctor) | Check Ollama, models, the vector store and the data dir. |
| [`slop ingest`](#slop-ingest) | Chunk, embed and index the fetched docs. Re-running only re-embeds what changed. |
| [`slop search`](#slop-search) | Show the ranked chunks hybrid retrieval returns for a query. |
| [`slop vram`](#slop-vram) | Estimate each configured model's VRAM, compare with what is loaded and the budget. |
| [`slop ask`](#slop-ask) | Ask one question and get a cited answer. |
| [`slop explain`](#slop-explain) | Explain a piece of this repository's code, with path:Lx-Ly citations. |
| [`slop study`](#slop-study) | Interactive study REPL with cited answers. Switch engines on the fly. |
| [`slop screener`](#slop-screener) | Mock screener: questions weighted toward your weak topics, graded against the docs. |
| [`slop progress`](#slop-progress) | Per-topic screener scores and the weakest topics. |
| [`slop curriculum`](#slop-curriculum) | The labs in recommended order, your status on each, and the experiments named after them. |
| [`slop compare`](#slop-compare) | Run engines (and optionally several chat models) over the eval sets side by side. |
| [`slop serve`](#slop-serve) | Run the web app: study, compare, screener, progress, curriculum, evals and system screens. |
| [`slop token`](#slop-token) | Mint a signed access token (a JWT) from the local token issuer, for the remote MCP lab. |
| [`slop mcp`](#slop-mcp) | Serve search_docs as an MCP server: stdio by default (for clients that spawn it), or Streamable HTTP as an OAuth resource server that needs a scoped token from `slop token`. |
| [`slop proxy`](#slop-proxy) | Forward each HTTP request to the next replica in turn, with no session affinity. |
| [`slop corpus`](#slop-corpus) | Fetch and inspect documentation sources. |
| [`slop eval`](#slop-eval) | Run evals, list, chart, diff and annotate runs, draft cases, manage the baseline. |

Examples from `slop --help`:

```sh
slop ask "How do I resume a LangGraph graph after an interrupt?"
slop serve
slop COMMAND --help
```
<!-- /cli-reference -->

## Setup and health

### slop doctor

Checks everything the other commands depend on and says what to run to fix each failure: the
data dir is writable, Ollama answers, the embedding, chat and judge models are pulled (and the
chat model has the `tools` capability the agent engines need), the guard classifier when it is
switched on (its Ollama model, or one request to `SLOP_GUARD_URL` for the `http` provider), the
vector store, and which optional cloud API keys are set. When `SLOP_TOOL_ALLOWLIST` or
`SLOP_TOOL_TRUSTED_OUTPUT` is set, it also lists each entry that names no server: a bare tool
name matches that tool on any server, where `server:tool` binds it to one. Run it after setup,
after changing models, and first whenever something else fails.

```sh
slop doctor
slop doctor --json | jq -r '.checks[] | select(.required and (.ok | not)) | .name + ": " + .detail'
```

The second form prints only the failing required checks, one per line, which is what a CI
step or a setup script wants. The JSON is `{"ok": bool, "checks": [{"name", "ok", "detail",
"required"}]}`; optional checks (API keys, the guard classifier when it is off, the bare tool
entries) never fail the command.

- **Exit codes:** 0 when every required check passes, 1 when one fails. An unreachable Ollama
  is reported as a failed check, not as exit 3.
- **Reads:** `SLOP_OLLAMA_BASE_URL`, `SLOP_CHAT_MODEL`, `SLOP_JUDGE_MODEL`,
  `SLOP_EMBED_MODEL`, `SLOP_GUARD_MODEL`, `SLOP_GUARD_CLASSIFIER`, `SLOP_OLLAMA_DEVICE`,
  `SLOP_QDRANT_URL`, `SLOP_COLLECTION`, `SLOP_TOOL_ALLOWLIST`, `SLOP_TOOL_TRUSTED_OUTPUT`, and
  the presence (never the value) of `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`.
- **See also:** [first hour, step 1](first-hour.md#1-set-up-20-to-60-minutes-mostly-downloads),
  [deploying](deploying.md) (doctor inside the container),
  [VRAM budget](field-guide/vram-budget.md).

<!-- cli-reference: slop doctor -->
```text
Usage: slop doctor [OPTIONS]
```

Check Ollama, models, the vector store and the data dir.

| Option | Value | Default | Help |
|---|---|---|---|
| `--json` | flag |  | Machine-readable JSON output. |

Examples from `slop doctor --help`:

```sh
slop doctor
slop doctor --json
```
<!-- /cli-reference -->

### slop corpus

The documentation sources: the official LangChain (with LangGraph), PydanticAI and Google ADK
docs at pinned git refs, plus this repository's own field guide and code. The list lives in
the packaged `sources.yaml`; `SLOP_CORPUS_MANIFEST` points at another one.

<!-- cli-reference: slop corpus -->
```text
Usage: slop corpus [OPTIONS] COMMAND [ARGS]...
```

Fetch and inspect documentation sources.

| Command | What it does |
|---|---|
| [`slop corpus fetch`](#slop-corpus-fetch) | Fetch the pinned documentation sources (sparse, shallow git checkouts). |
| [`slop corpus list`](#slop-corpus-list) | Show the sources in the manifest and how many documents each has locally. |

Examples from `slop corpus --help`:

```sh
slop corpus fetch
slop corpus list
```
<!-- /cli-reference -->

### slop corpus fetch

Clones each source as a shallow, sparse git checkout under `<data dir>/corpus`, at the ref the
manifest pins, so everyone indexes the same text. A source already at its pinned ref is left
alone, which makes re-running cheap. One failing source does not stop the others.

```sh
slop corpus fetch
slop corpus fetch -s adk -s pydantic-ai --force
```

The second form re-clones two sources from scratch, which is the fix for a checkout that was
interrupted or edited by hand. A `-s` name that is not in the manifest fetches nothing; check
the names with `slop corpus list`.

- **Exit codes:** 0 when every selected source is fetched or already current; 5 when any
  failed (the per-source lines say which and why); 2 for an unreadable manifest.
- **Reads:** `SLOP_CORPUS_MANIFEST` (environment only), `SLOP_DATA_DIR`. Needs `git` and the
  network.
- **See also:** [RAG and vector databases](field-guide/rag-and-vector-databases.md),
  [lab 20, dependency refresh](labs/20-dependency-refresh.md) (moving a pinned ref).

<!-- cli-reference: slop corpus fetch -->
```text
Usage: slop corpus fetch [OPTIONS]
```

Fetch the pinned documentation sources (sparse, shallow git checkouts).

| Option | Value | Default | Help |
|---|---|---|---|
| `--source`, `-s` | text |  | Only these sources. Repeatable. |
| `--force` / `--no-force` | flag | `--no-force` | Re-fetch even if already at the pinned ref. |

Examples from `slop corpus fetch --help`:

```sh
slop corpus fetch
slop corpus fetch -s adk --force
```
<!-- /cli-reference -->

### slop corpus list

One row per source: its name (the value `-s` takes everywhere), kind, pinned ref, license, and
how many documents are on disk. Zero documents means the source has not been fetched.

```sh
slop corpus list
```

- **Exit codes:** 0; 2 for an unreadable manifest.
- **Reads:** `SLOP_CORPUS_MANIFEST` (environment only), `SLOP_DATA_DIR`.
- **See also:** [slop ingest](#slop-ingest), [explain](explain.md) (the `repo` source).

<!-- cli-reference: slop corpus list -->
```text
Usage: slop corpus list [OPTIONS]
```

Show the sources in the manifest and how many documents each has locally.

Examples from `slop corpus list --help`:

```sh
slop corpus list
```
<!-- /cli-reference -->

### slop ingest

Chunks the fetched documents, embeds them, and writes dense and BM25 sparse vectors to the
vector store. Ingest is incremental: documents are compared by content hash, so only new and
changed ones are re-embedded and removed ones are deleted. Changing the embedding model, the
chunking settings (the chunk transform included) or the vector config (`SLOP_VECTOR_CONFIG`,
the extra vectors a chunk carries) rebuilds the whole index, which needs every indexed source
loaded.

```sh
slop ingest
slop ingest -s repo
SLOP_CHUNK_SIZE=800 SLOP_CHUNK_OVERLAP=100 SLOP_DATA_DIR=chunks-800 slop ingest
```

The second form refreshes only this repository's code and docs after editing them, which is
what `slop explain` suggests when it notices a file changed since the last ingest. The third
builds a second index with smaller chunks in `./chunks-800` (a relative `SLOP_DATA_DIR` in the
environment is taken from the current directory), leaving the default index intact; link the
fetched `corpus` directory into it first. [Lab 01](labs/01-tune-chunking-and-recall.md) works
this way.

- **Exit codes:** 0; 4 when nothing was ingested (no source fetched, or `-s` matched nothing),
  or when another process holds the index; 2 when a rebuild is needed but `-s` left sources
  out; 3 when the embedding model is not pulled; 9 over budget with `SLOP_VRAM_STRICT=true`.
- **Reads:** the retrieval settings, `SLOP_CHUNK_SIZE`, `SLOP_CHUNK_OVERLAP`,
  `SLOP_CHUNK_TRANSFORM` (an ingest stage between chunking and embedding, lab 60),
  `SLOP_OLLAMA_BASE_URL`, `SLOP_OLLAMA_KEEP_ALIVE`, the VRAM check. The BM25 model downloads
  once into `~/.cache/fastembed` (or `FASTEMBED_CACHE_PATH`).
- **See also:** [RAG and vector databases](field-guide/rag-and-vector-databases.md),
  [lab 01](labs/01-tune-chunking-and-recall.md),
  [lab 03, pgvector store](labs/03-pgvector-store.md).

<!-- cli-reference: slop ingest -->
```text
Usage: slop ingest [OPTIONS]
```

Chunk, embed and index the fetched docs. Re-running only re-embeds what changed.

| Option | Value | Default | Help |
|---|---|---|---|
| `--source`, `-s` | text |  | Only these sources. Repeatable. |
| `--json` | flag |  | Machine-readable JSON output. |

Examples from `slop ingest --help`:

```sh
slop ingest
slop ingest -s field-guide
slop ingest --json | jq .timings
```
<!-- /cli-reference -->

### slop vram

Estimates what each configured model needs on the GPU (weights, KV cache at its context
length, compute buffers), lists what Ollama has loaded right now (including models other
applications loaded), and compares both with the budget. A model partly offloaded to system
RAM is flagged: that is the silent slowdown to look for.

```sh
slop vram
SLOP_CHAT_MODEL=ollama:qwen3:8b SLOP_VRAM_BUDGET_MB=6000 slop vram --json | jq .problems
```

The second form asks "would this bigger chat model fit in 6 GB?" without loading it (the model
has to be pulled, so its size and context length are known), which is how
[lab 12](labs/12-vram-budget-bigger-model.md) starts. `problems` is an empty list when it
fits.

- **Exit codes:** 0 when everything fits; 9 when there is any problem (estimate or loaded
  models over budget, a model partly in system RAM, a configured model not in Ollama); 3 when
  Ollama cannot be reached.
- **Reads:** `SLOP_VRAM_BUDGET_MB`, `SLOP_OLLAMA_BASE_URL`, `SLOP_CHAT_MODEL`,
  `SLOP_JUDGE_MODEL`, `SLOP_EMBED_MODEL`, `SLOP_GUARD_CLASSIFIER`, `SLOP_GUARD_MODEL`,
  `SLOP_OLLAMA_DEVICE`, `SLOP_NUM_CTX` (chat model only), and the server's
  `OLLAMA_KV_CACHE_TYPE` from the environment.
- **See also:** [VRAM budget](field-guide/vram-budget.md),
  [lab 12](labs/12-vram-budget-bigger-model.md), the README's
  [GPU sharing](../README.md#sharing-the-gpu-with-other-applications) section.

<!-- cli-reference: slop vram -->
```text
Usage: slop vram [OPTIONS]
```

Estimate each configured model's VRAM, compare with what is loaded and the budget.

| Option | Value | Default | Help |
|---|---|---|---|
| `--json` | flag |  | Machine-readable JSON output. |

Examples from `slop vram --help`:

```sh
slop vram
SLOP_VRAM_BUDGET_MB=4000 slop vram --json
```
<!-- /cli-reference -->

## Asking

### slop search

Runs hybrid retrieval alone, with no model: the dense and BM25 legs, fused with reciprocal rank
fusion. Each hit shows its fused score, its dense similarity, and its rank in each leg, so you
can see which leg found it. It is the first tool when an answer looks wrong: if the right chunk
is not in the top `-k`, no engine can cite it.

```sh
slop search -k 10 "how do I resume a graph after interrupt"
slop search --json -s field-guide "reciprocal rank fusion" | jq -r '.[] | "\(.rank) \(.chunk.path)"'
```

A hit with `dense#-` came from BM25 only (a rare term or an exact name), `sparse#-` from the
embedding only (a paraphrase). The `--json` form is one object per hit with `rank`, `score`,
`dense_score`, `dense_rank`, `sparse_rank` and the whole `chunk`.

- **Exit codes:** 0 (also when nothing matches); 4 when the index is missing or locked; 3 when
  the embedding model is not available.
- **Reads:** the retrieval settings.
- **See also:** [RAG and vector databases](field-guide/rag-and-vector-databases.md),
  [first hour, step 3](first-hour.md#3-see-what-retrieval-returned),
  [lab 02, reranker](labs/02-cross-encoder-reranker.md),
  [lab 24, metadata filters](labs/24-metadata-filters-and-source-routing.md).

<!-- cli-reference: slop search -->
```text
Usage: slop search [OPTIONS] QUERY
```

Show the ranked chunks hybrid retrieval returns for a query.

| Argument | Required | Help |
|---|---|---|
| `QUERY` | yes | Search query. |

| Option | Value | Default | Help |
|---|---|---|---|
| `--top-k`, `-k` | integer |  | Chunks to retrieve (default: SLOP_TOP_K). |
| `--source`, `-s` | text |  | Only this source. |
| `--json` | flag |  | Machine-readable JSON output. |
| `--full` | flag |  | Print whole chunks. |

Examples from `slop search --help`:

```sh
slop search "interrupt and Command resume"
slop search -k 10 -s pydantic-ai --full "output validators"
slop search --json "hybrid retrieval" | jq ".[0].chunk.path"
```
<!-- /cli-reference -->

### slop ask

One question through one engine: input guards, retrieval, a structured answer with citations,
citation checking against the retrieved chunks, output guards. The answer panel is followed by
the sources (chunk id, page, heading, the verbatim quote), any guard verdict that did not pass,
and the run's LLM calls, tool calls, retries, tokens, latency and the engine's path.

```sh
slop ask -e langgraph --context "How does LangGraph persist state between steps?"
slop ask -e pydantic-ai -k 8 - < question.txt
slop ask --json "What is an output validator?" | jq '{status, calls: .usage.llm_calls, steps: .trace}'
```

`--context` adds the ranked chunks the engine retrieved, so you can tell a retrieval miss from a
generation miss. The second form reads the question from a file through stdin (a bare
`slop ask` with piped input does the same), which saves quoting a long, multi-line question.
The third pulls the fields an engine comparison needs out of the full result; the JSON also
carries `answer` (with `citations`), `retrieved`, `verdicts`,
`tool_log`, `error` and `trace_id` when tracing is on.

Every answer is also appended to `<data dir>/answers/answers.jsonl` under an id, which the
output prints last (`answer id: ...`) and the JSON carries as `answer_id`; the web Study screen
logs its answers the same way. The log is what feedback on an answer refers to
([lab 45](labs/45-data-flywheel.md)).

- **Exit codes:** 0 for `answered`, `refused` and `blocked` (check `status` in the JSON); 6
  for `error` (the model failed after its retries) or a model timeout; 2 for an empty question
  or an unknown engine; 3, 4 and 9 as in the table above.
- **Reads:** the model settings, the retrieval settings, the guardrail settings, the VRAM
  check.
- **See also:** the [engine walkthroughs](field-guide/walkthroughs/README.md),
  [structured output](field-guide/structured-output.md),
  [guardrails](field-guide/guardrails-and-safety.md),
  [framework comparison](field-guide/framework-comparison.md),
  [first hour, step 2](first-hour.md#2-ask-your-first-question).

<!-- cli-reference: slop ask -->
```text
Usage: slop ask [OPTIONS] [QUESTION]
```

Ask one question and get a cited answer.

| Argument | Required | Help |
|---|---|---|
| `QUESTION` | no | Your question. Omit it (or use -) to read stdin. |

| Option | Value | Default | Help |
|---|---|---|---|
| `--engine`, `-e` | `chain`, `langgraph`, `pydantic-ai`, `adk`, `lc-agent` | `chain` | Which engine answers. |
| `--top-k`, `-k` | integer |  | Chunks to retrieve (default: SLOP_TOP_K). |
| `--json` | flag |  | Print the full engine result as JSON. |
| `--context` | flag |  | List retrieved chunks. |

Examples from `slop ask --help`:

```sh
slop ask "How do I resume a LangGraph graph after an interrupt?"
slop ask -e pydantic-ai --context "What does an output validator do?"
echo "What is reciprocal rank fusion?" | slop ask --json -k 8
```
<!-- /cli-reference -->

### slop explain

Explains a piece of this repository's code. The target is read from disk (so it is always
current), related code (definitions it uses, its callers, search hits) comes from the `repo`
source in the index, and the answer cites `path:Lx-Ly`. A target is a file, `path:symbol`,
`path:Class.method`, or `path:L10-L40`.

```sh
slop explain src/slop_academy/guardrails/policy.py:Guardrails.check_output -q "When does it block an answer?"
slop explain src/slop_academy/store/retriever.py:rrf_fuse --context
```

`-q` narrows the explanation to one question. `--context` lists every excerpt the model saw
and why it was included (the target, a definition, a caller, a search hit), which is how to
check that a citation points at the right lines.

- **Exit codes:** 0; 5 when the file, symbol or line range does not exist (an ambiguous symbol
  lists the candidates); 6 when the model fails; 2 for an empty `-q`; 3, 4 and 9 as above.
- **Reads:** the model settings, the retrieval settings, the guardrail settings, the VRAM
  check.
- **See also:** [docs/explain.md](explain.md) (what the model sees, citation rules),
  [the source reading guides](field-guide/reading-the-source/README.md).

<!-- cli-reference: slop explain -->
```text
Usage: slop explain [OPTIONS] TARGET
```

Explain a piece of this repository's code, with path:Lx-Ly citations.

| Argument | Required | Help |
|---|---|---|
| `TARGET` | yes | A file, path:symbol (Class.method for a method) or path:L10-L40. |

| Option | Value | Default | Help |
|---|---|---|---|
| `--question`, `-q` | text |  | Ask something specific about the code. |
| `--source`, `-s` | text | `repo` | Corpus source the file belongs to. |
| `--json` | flag |  | Print the explanation, context and result as JSON. |
| `--context` | flag |  | List the excerpts the model saw, and why. |

Examples from `slop explain --help`:

```sh
slop explain src/slop_academy/store/retriever.py:rrf_fuse
slop explain src/slop_academy/engines/chain.py:ChainEngine.answer -q "When does it stop retrying?"
slop explain src/slop_academy/corpus/chunk.py:L120-L160 --context
slop explain src/slop_academy/citations.py --json
```
<!-- /cli-reference -->

### slop study

A REPL over the same pipeline as `slop ask`, with the index and the engine kept open between
questions, so follow-ups skip the start-up cost. Inside it: `/engine NAME` switches engines
(`/engines` lists them), `/context` shows the chunks behind the last answer, `/help`, and
`/quit` (or Ctrl-D). A failed question prints its error and keeps the session going.

```sh
slop study -e lc-agent
```

- **Exit codes:** 0 when the session ends; 2 for an unknown engine; 3, 4 and 9 as above at
  start-up. It holds the embedded index for the whole session.
- **Reads:** the model settings, the retrieval settings, the guardrail settings, the VRAM
  check.
- **See also:** [slop ask](#slop-ask), [learning path](learning-path.md).

<!-- cli-reference: slop study -->
```text
Usage: slop study [OPTIONS]
```

Interactive study REPL with cited answers. Switch engines on the fly.

| Option | Value | Default | Help |
|---|---|---|---|
| `--engine`, `-e` | `chain`, `langgraph`, `pydantic-ai`, `adk`, `lc-agent` | `chain` | Which engine answers. |

Examples from `slop study --help`:

```sh
slop study
slop study -e langgraph
```
<!-- /cli-reference -->

## Practice

### slop screener

A mock technical screen. Questions are picked toward your weakest topics and question styles,
at a difficulty that follows each topic's level; the grader scores each typed answer against a
rubric grounded in the docs (or, for code-reading questions, the code), then asks a follow-up.
Every step is checkpointed, so Ctrl-C saves the session and `--resume` picks it up.

```sh
slop screener -q 5 --topic rag --topic evals --style debugging
slop screener --bank -q 2 --answers-file answers.txt --json | jq .mean_score
```

The first is a focused practice round. The second is non-interactive: it answers bank
questions from a file (a YAML or JSON list, or plain text with answers separated by lines
holding only `---`), which is how the grader is tested for consistency in
[lab 29](labs/29-screener-grader-consistency.md). When the file runs out first, the session is
saved and the output says how to resume it.

- **Exit codes:** 0 when the session completes or the scripted answers run out; 130 when an
  interactive session is interrupted (saved); 8 for an unknown session id, topic, style or
  difficulty, a topic and style no question fits, or a question bank that does not load; 6
  when question generation or grading fails; 3, 4 and 9 as above.
- **Reads:** the model settings, the retrieval settings, the VRAM check,
  `SLOP_SCREENER_QUESTIONS`, `SLOP_QUESTION_BANK`. Sessions are checkpointed in
  `<data dir>/checkpoints.sqlite` and scores go to `<data dir>/progress.sqlite`.
- **See also:** [docs/screener.md](screener.md) (topics, styles, difficulty, the bank),
  [walkthrough of a screener step](field-guide/walkthroughs/screener.md),
  [LangGraph](field-guide/langgraph.md) (`interrupt()` and the checkpointer),
  [lab 07](labs/07-adk-workflow-screener.md), [lab 37](labs/37-simulated-users.md).

<!-- cli-reference: slop screener -->
```text
Usage: slop screener [OPTIONS]
```

Mock screener: questions weighted toward your weak topics, graded against the docs.

Question styles: recruiter, technical, debugging (a symptom or trace, find the cause),
design (under stated constraints) and code-reading (a function in this repository).
Sessions are checkpointed after every step: Ctrl-C, then `slop screener --resume ID`.

| Option | Value | Default | Help |
|---|---|---|---|
| `--resume`, `-r` | text |  | Continue a saved session. |
| `--questions`, `-q` | integer | `3` | Questions in a new session. |
| `--answers-file` | path |  | Scripted answers instead of typing them: a .yaml, .yml or .json list, or any other file with the answers separated by lines holding only ---. |
| `--list` | flag |  | List saved sessions. |
| `--topic`, `-t` | text |  | Only these topics (repeatable). Default: all. |
| `--style`, `-s` | text |  | Only these question styles (repeatable): recruiter, technical, debugging, design, code-reading. Default: all. |
| `--difficulty`, `-d` | text | `auto` | basic, intermediate or advanced; auto follows each topic's level. |
| `--bank` / `--generate` | flag |  | Draw hand-written questions from the question bank, or have the model write them (default: SLOP_SCREENER_QUESTIONS, normally generate). |
| `--json` | flag |  | Machine-readable JSON output. |

Examples from `slop screener --help`:

```sh
slop screener
slop screener --list
slop screener --resume SESSION_ID
slop screener -q 2 --answers-file answers.txt --json
slop screener --style debugging --style design --difficulty advanced
slop screener --topic tracing --topic vram --style code-reading
slop screener --bank --topic rag --difficulty advanced
```
<!-- /cli-reference -->

### slop progress

Your screener record from the progress database: per topic the current difficulty level,
attempts, mean and last score; per question style the same; and the weak spots the screener
will favour next.

```sh
slop progress
slop progress --json | jq -r '.weak_spots[]'
```

- **Exit codes:** 0 (an empty database prints zero attempts).
- **Reads:** `SLOP_DATA_DIR` (`progress.sqlite`).
- **See also:** [docs/screener.md](screener.md#choosing-what-to-practice),
  [slop curriculum](#slop-curriculum).

<!-- cli-reference: slop progress -->
```text
Usage: slop progress [OPTIONS]
```

Per-topic screener scores and the weakest topics.

| Option | Value | Default | Help |
|---|---|---|---|
| `--json` | flag |  | Machine-readable JSON output. |

Examples from `slop progress --help`:

```sh
slop progress
slop progress --json
```
<!-- /cli-reference -->

### slop curriculum

The labs in recommended order, grouped into levels and optional tracks with a time estimate on
each, and your status on each (not started, attempted, done) and how many experiments you have run for it. Any eval run named
`labNN-something` counts as an experiment for lab NN. With a lab number it shows that lab's
page, its field-guide and source-reading pages, its experiments, and (once you have attempted
it) its solution notes.

```sh
slop curriculum 12
slop curriculum lab01 --set done
```

The lab number can be written `7`, `07` or `lab07`. `--set` stores the status in the progress
database, the same one the web app's Curriculum screen writes.

- **Exit codes:** 0; 2 for a lab that does not exist or `--set` without a lab number.
- **Reads:** `SLOP_DATA_DIR` (`progress.sqlite` and the run records under `runs/`), and
  `docs/labs/curriculum.yaml` from the checkout.
- **See also:** [labs](labs/README.md), [learning path](learning-path.md),
  [slop eval history](#slop-eval-history).

<!-- cli-reference: slop curriculum -->
```text
Usage: slop curriculum [OPTIONS] [LAB]
```

The labs in recommended order, your status on each, and the experiments named after them.

Name an eval run `labNN-something` (`slop eval run -x lab07-first-try`) and it is listed
under lab NN.

| Argument | Required | Help |
|---|---|---|
| `LAB` | no | A lab number (7, 07 or lab07) to show or update. |

| Option | Value | Default | Help |
|---|---|---|---|
| `--set`, `-s` | `not-started`, `attempted`, `done` |  | Mark the lab with this status. |
| `--json` | flag |  | Machine-readable JSON output. |

Examples from `slop curriculum --help`:

```sh
slop curriculum
slop curriculum 7
slop curriculum 7 --set attempted
```
<!-- /cli-reference -->

## Evals

### slop eval

Running engines over the committed datasets, and reading the results. Every run writes a
directory under `<data dir>/runs/` named `<timestamp>-<label>-<dataset>` with `report.json`,
`report.md` and an `experiment.json` record of what produced it (git commit, settings, dataset
version). The run name is what `slop eval diff` takes.

<!-- cli-reference: slop eval -->
```text
Usage: slop eval [OPTIONS] COMMAND [ARGS]...
```

Run evals, list, chart, diff and annotate runs, draft cases, manage the baseline.

| Command | What it does |
|---|---|
| [`slop eval run`](#slop-eval-run) | Run one engine over an eval dataset and write JSON and markdown reports. |
| [`slop eval list`](#slop-eval-list) | List eval runs and comparisons (newest first) with their headline metrics. |
| [`slop eval history`](#slop-eval-history) | Named experiments over time, per dataset and engine, against the committed baseline. |
| [`slop eval diff`](#slop-eval-diff) | Compare two runs: paired metric differences with intervals, and the checks that flipped. |
| [`slop eval sheet`](#slop-eval-sheet) | Write an annotation sheet for error analysis: one run's rows to read and label. |
| [`slop eval synth`](#slop-eval-synth) | Draft golden-set candidates from sampled chunks, for you to curate. |

Examples from `slop eval --help`:

```sh
slop eval run -e langgraph -n 5
slop eval list
slop eval history -p lab01-
slop eval diff RUN_A RUN_B
slop eval sheet RUN
slop eval synth -n 10
```
<!-- /cli-reference -->

### slop eval run

One engine over one dataset: retrieval metrics, deterministic structure and citation checks,
refusal correctness, guard verdicts, and (on golden datasets) an LLM judge for faithfulness and
key-point coverage. Every metric comes with a bootstrap 95% interval. `-d` takes `golden`,
`golden-hard`, `redteam`, `redteam-v2`, any other file name in `evals/datasets/`, or a path to
a `.yaml` file.

```sh
slop eval run -e chain -d golden-hard -x lab23-multi-query --note "three rewrites, RRF over all"
slop eval run --retrieval-only -k 8 -x lab01-top-k-8
slop eval run -e adk -d redteam --case "ii-*" --json | jq .summary
```

The first is a lab experiment: named, with a note, so `slop eval history -p lab23-` and the
Curriculum screen find it. The second scores retrieval on the golden set without calling a
model, in seconds; it is the inner loop for chunking and ranking work. The third reruns only
the indirect-injection red-team cases (ids `ii-01` and up) through ADK's callbacks and prints
the summary for a script.

`--repeat N` runs every case N times with one row per trial (`repeat` numbers them 1 to N),
pass by pass: every case once, then every case again. The summary averages each case's trials
before it averages over cases, so `n` and the intervals stay over cases; `slop eval diff` and
`--check` pair the per-case means, and a repeated run has its own baseline entry (`/r5` at the
end of the key). Repeats measure sampling only when the model samples: the engines send no
seed, so at the default `SLOP_TEMPERATURE` (0.1) the trials can differ; at 0 decoding is
greedy, and what still differs is numerical noise. [Lab 36](labs/36-trajectory-evals.md) turns the trials into
pass^k and a per-case flake rate.

`--sample N` runs N cases picked at random instead of the first N, which on the golden set
means every topic rather than the LangChain and LangGraph cases that fill most of its first
hundred. The pick depends only
on `--sample-seed` and the case ids, so two runs with the same size and seed pair up case for
case in `slop eval diff`. `--sample-offset K` skips the first K cases of the seed's order, so
`--sample 100 --sample-seed 1 --sample-offset 100` is a second sample with none of the first
one's cases, for holding out. Cases added to the dataset later change a sample only where a new
case ranks in. The report records the size, seed and offset. `--sample` and `-n` both choose
which cases run, so they cannot be combined.

- **Exit codes:** 0; 7 when `--check` finds a metric whose drop against `evals/baseline.json`
  has a paired 95% interval excluding zero, or when there is no baseline entry to check, or
  when the dataset is missing or invalid, when `--sample` and `-n` are both given, or when
  `--sample-offset` is given without `--sample` or skips every case; 6 when the judge scored
  no case at all (a judge that
  failed on some cases only prints a warning); 2 for a malformed `--model`; 3, 4 and 9 as
  above.
- **Reads:** the model settings, the retrieval settings, the guardrail settings, the VRAM
  check, `SLOP_JUDGE_MODEL`, `SLOP_BOOTSTRAP_RESAMPLES`, `SLOP_BOOTSTRAP_SEED`. `--model`
  replaces `SLOP_CHAT_MODEL` for this run only; the judge stays what it was. `--save-baseline`
  writes `evals/baseline.json` in the checkout.
- **See also:** [LLM evals](field-guide/evals.md),
  [judge statistics](field-guide/judge-statistics.md),
  [failure modes](field-guide/failure-modes.md), the README's
  [Experiments and intervals](../README.md#experiments-and-intervals),
  [lab 01](labs/01-tune-chunking-and-recall.md), [lab 04](labs/04-calibrate-the-judge.md),
  [lab 19](labs/19-judge-statistics.md), [lab 36](labs/36-trajectory-evals.md).

<!-- cli-reference: slop eval run -->
```text
Usage: slop eval run [OPTIONS]
```

Run one engine over an eval dataset and write JSON and markdown reports.

Every report carries a record of what produced it (git commit, settings, dataset version);
--experiment names it. --check fails only when a metric's drop against the baseline has a
paired 95% interval that excludes zero. --repeat N runs every case N times, pass by pass;
a repeated run's baseline entry is kept apart from the single-run one.

| Option | Value | Default | Help |
|---|---|---|---|
| `--engine`, `-e` | `chain`, `langgraph`, `pydantic-ai`, `adk`, `lc-agent` | `chain` | Which engine answers. |
| `--dataset`, `-d` | text | `golden` | golden, redteam, another dataset name or a path. |
| `--limit`, `-n` | integer |  | Only the first N cases. |
| `--case` | text |  | Only these case ids (repeatable; globs like 'hm-*' work). |
| `--repeat` | integer | `1` | Run every case this many times, one row per trial; the summary averages each case's trials. |
| `--sample` | integer |  | Run N cases picked at random by --sample-seed instead of the first N. |
| `--sample-seed` | integer | `0` | Seed for --sample; the same seed, the same cases. |
| `--sample-offset` | integer | `0` | Skip the first K cases of the seed's order: a second sample with none of the first's. |
| `--judge` / `--no-judge` | flag | `--judge` | Score faithfulness and coverage with the LLM judge. |
| `--model` | text |  | Override the chat model (provider:model). |
| `--check` | flag |  | Fail if metrics regressed vs the baseline. |
| `--save-baseline` | flag |  | Record this run as the baseline. |
| `--retrieval-only` | flag |  | Score retrieval only; no model calls. |
| `--guards-only` | flag |  | Red-team sets: score the input, context and tool guards only; no chat model calls. |
| `--top-k`, `-k` | integer |  | Chunks to retrieve (default: SLOP_TOP_K). |
| `--experiment`, `-x` | text |  | Name this run so `slop eval list` can find it. |
| `--note` | text |  | What this run tries (stored with the report). |
| `--json` | flag |  | Print the run's summary and report paths as JSON. |

Examples from `slop eval run --help`:

```sh
slop eval run
slop eval run -e langgraph -n 5
slop eval run -e lc-agent -d trajectories --repeat 5 --no-judge
slop eval run -d redteam -e adk
slop eval run --retrieval-only -k 8
slop eval run -d redteam-v2 --guards-only
slop eval run --model ollama:qwen3:8b -n 10 --json
slop eval run -x reranker-v1 --note "cross-encoder on top of RRF"
slop eval run --sample 100 --sample-seed 1 -x lab64-baseline
slop eval run --sample 100 --sample-seed 1 --sample-offset 100 -x lab64-holdout
```
<!-- /cli-reference -->

### slop eval list

Every run and comparison under the data dir, newest first: run name, experiment name and note
(`dirty` when the working tree had uncommitted changes), engine, model, dataset, case count,
and the headline metrics.

```sh
slop eval list -n 5
slop eval list --json | jq -r '.[] | select(.experiment != null) | .name'
```

The second form prints the names of named runs only, ready for `slop eval diff`.

- **Exit codes:** 0 (also when there are no runs yet).
- **Reads:** `SLOP_DATA_DIR` (`runs/`).
- **See also:** [slop eval diff](#slop-eval-diff), [slop eval history](#slop-eval-history).

<!-- cli-reference: slop eval list -->
```text
Usage: slop eval list [OPTIONS]
```

List eval runs and comparisons (newest first) with their headline metrics.

| Option | Value | Default | Help |
|---|---|---|---|
| `--limit`, `-n` | integer |  | Only the newest N runs. |
| `--json` | flag |  | Machine-readable JSON output. |

Examples from `slop eval list --help`:

```sh
slop eval list
slop eval list -n 10
slop eval list --json
```
<!-- /cli-reference -->

### slop eval history

Named experiments over time: one table per engine and dataset, oldest to newest, each metric as
its mean with the 95% interval underneath, and the committed baseline as the first row. It is
the CLI version of the web app's Experiments screen.

```sh
slop eval history -p lab01- -d golden
slop eval history -e chain -n 3 --json | jq '.groups[0].points[-1]'
```

`-e` and `-d` match the engine label and dataset exactly as `slop eval list` shows them (a run
with `--model` is labelled `engine@model`).

- **Exit codes:** 0 (also when nothing matches).
- **Reads:** `SLOP_DATA_DIR` (`runs/`), `evals/baseline.json` from the checkout.
- **See also:** [judge statistics](field-guide/judge-statistics.md),
  [slop curriculum](#slop-curriculum).

<!-- cli-reference: slop eval history -->
```text
Usage: slop eval history [OPTIONS]
```

Named experiments over time, per dataset and engine, against the committed baseline.

| Option | Value | Default | Help |
|---|---|---|---|
| `--prefix`, `-p` | text |  | Only experiments whose name starts with this. |
| `--dataset`, `-d` | text |  | Only this dataset (as listed). |
| `--engine`, `-e` | text |  | Only this engine (the run's label, as listed). |
| `--limit`, `-n` | integer |  | Only the newest N runs of each engine and dataset. |
| `--json` | flag |  | Machine-readable JSON output. |

Examples from `slop eval history --help`:

```sh
slop eval history
slop eval history -p lab01-
slop eval history -d golden -e chain -n 10
slop eval history -p lab13- --json
```
<!-- /cli-reference -->

### slop eval diff

A paired comparison of two runs on the cases they share: for each metric the difference, its
95% interval and a verdict, the deterministic checks that flipped between the runs, status
changes (answered to refused and so on), the cases whose score on a metric moved by 0.25 or
more, the cases where the engine took a different path, and the settings that differ between
the two experiment records. A setting a record from an older version lacks counts as the
value runs had before the setting existed, so only real changes are listed.

```sh
slop eval diff 20261001-090000-chain-golden 20261001-093000-chain-golden
slop eval diff RUN_A RUN_B --json | jq '.diffs[0].metrics'
```

Run A is the before, run B the after, and the verdicts read "B better by ...", "B worse by
..." or "no detectable difference". Two single runs are paired whatever their engines, as long
as they ran on the same dataset; a comparison run (from `slop compare`) is paired with another
run engine by engine and dataset. A dataset file that changed between the runs is flagged, and
only the case ids both runs have are compared.

- **Exit codes:** 0; 7 when a run name does not exist, a run has no report, two single runs
  are on different datasets, or two comparisons share no engine and dataset.
- **Reads:** `SLOP_DATA_DIR` (`runs/`), `SLOP_BOOTSTRAP_RESAMPLES`, `SLOP_BOOTSTRAP_SEED`.
- **See also:** [LLM evals](field-guide/evals.md),
  [judge statistics](field-guide/judge-statistics.md),
  [first hour, step 7](first-hour.md#7-the-first-lab-measure-a-chunking-change).

<!-- cli-reference: slop eval diff -->
```text
Usage: slop eval diff [OPTIONS] RUN_A RUN_B
```

Compare two runs: paired metric differences with intervals, and the checks that flipped.

| Argument | Required | Help |
|---|---|---|
| `RUN_A` | yes | Run name from `slop eval list` (the before). |
| `RUN_B` | yes | Run name from `slop eval list` (the after). |

| Option | Value | Default | Help |
|---|---|---|---|
| `--json` | flag |  | Machine-readable JSON output. |

Examples from `slop eval diff --help`:

```sh
slop eval diff 20260101-120000-chain-golden 20260102-090000-chain-golden
slop eval diff RUN_A RUN_B --json | jq .diffs[0].metrics
```
<!-- /cli-reference -->

### slop eval sheet

Writes an annotation sheet for error analysis: one stored run's rows as a YAML file, one row
per case, for a person to read and judge. Each row carries the question, the status, the
answer, its quotes with where they came from, the sources retrieved, the guard verdicts that
fired, what the dataset case expected (reference answer, key points, expected sources, or a
red-team case's category and expected verdict), the trace id with a Phoenix link when
`SLOP_TRACING=phoenix`, and, unless `--blind` is given, the checks that failed, the scores and
the evaluators' reasons. Three fields are left for the reader: `judgement` (`pass` or
`fail`), a free-text `note`, and `labels`, the failure categories the row belongs to, each
declared once under `categories` with a one-line definition.

```sh
slop eval sheet 20261001-090000-chain-golden --answers 20
slop eval sheet 20261001-090000-chain-golden --sample 30 --sample-seed 2 --blind -o retest.yaml
```

The first writes `<data dir>/annotations/20261001-090000-chain-golden.yaml` with the run's rows
and the 20 newest answers from the answer log (ids `answer:<id>`, with no expectations or
scores, since nothing scored them). A run made with `--repeat` gives one row per trial, with the
trial number after the case id (`lc-01#2`). The second writes 30 of the rows, picked by seed 2,
with the run's own verdicts left out: a sheet for labelling the same answers a second time
without seeing the first labels or the checks. A sheet someone has written in is never replaced
unless `--force` is given; a sheet nobody has touched is. `read_sheet()` in
`src/slop_academy/evals/annotations.py` loads a sheet back and rejects a label that is not
declared, a label on a row not judged `fail`, a judgement other than `pass` or `fail`, and a
repeated row id.

- **Exit codes:** 0; 7 when the run does not exist, is a comparison (make the sheet from a
  single run), or the output file already has annotations.
- **Reads:** `SLOP_DATA_DIR` (`runs/`, `answers/answers.jsonl`, `annotations/`),
  `SLOP_TRACING`, `SLOP_PHOENIX_URL`, `SLOP_TRACE_PROJECT`.
- **See also:** [error analysis](field-guide/error-analysis.md),
  [lab 64](labs/64-error-analysis.md).

<!-- cli-reference: slop eval sheet -->
```text
Usage: slop eval sheet [OPTIONS] RUN
```

Write an annotation sheet for error analysis: one run's rows to read and label.

| Argument | Required | Help |
|---|---|---|
| `RUN` | yes | Run name from `slop eval list`. |

| Option | Value | Default | Help |
|---|---|---|---|
| `--output`, `-o` | path |  | Where to write the sheet (default: annotations/RUN.yaml under the data dir). |
| `--answers` | integer | `0` | Add the newest N answers from the answer log as rows. |
| `--sample` | integer |  | Keep N rows picked at random by --sample-seed. |
| `--sample-seed` | integer | `0` | Seed for --sample; the same seed, the same rows. |
| `--blind` | flag |  | Leave out the run's failed checks, scores and evaluator reasons. |
| `--force` | flag |  | Replace a sheet that already has annotations. |

Examples from `slop eval sheet --help`:

```sh
slop eval sheet 20260101-120000-chain-golden
slop eval sheet RUN --answers 20 -o notes/first-pass.yaml
slop eval sheet RUN --sample 30 --sample-seed 2 --blind -o notes/retest.yaml
```
<!-- /cli-reference -->

### slop eval synth

Drafts golden-set candidates: samples chunks from the index and has the chat model write a
question, key points and a reference answer for each. The drafts go to
`<data dir>/runs/drafts-seed<SEED>[-<source>].yaml`, each with the excerpt it came from, for you
to review. Nothing is added to a dataset automatically.

```sh
slop eval synth -n 20 -s field-guide --seed 11
```

A different `--seed` samples different chunks; the same seed over the same index gives the
same sample.

- **Exit codes:** 0; 6 when the model keeps producing invalid drafts; 3, 4 and 9 as above.
- **Reads:** the model settings, the retrieval settings, the VRAM check.
- **See also:** [how eval cases are reviewed](field-guide/evals.md#how-eval-cases-are-reviewed),
  [dataset changelog](evals/dataset-changelog.md).

<!-- cli-reference: slop eval synth -->
```text
Usage: slop eval synth [OPTIONS]
```

Draft golden-set candidates from sampled chunks, for you to curate.

| Option | Value | Default | Help |
|---|---|---|---|
| `--limit`, `-n` | integer | `10` | How many chunks to sample (one draft each). |
| `--seed` | integer | `7` | Sampling seed. |
| `--source`, `-s` | text |  | Only sample chunks from this source. |

Examples from `slop eval synth --help`:

```sh
slop eval synth
slop eval synth -n 20 -s langchain
```
<!-- /cli-reference -->

### slop compare

Several engines, and optionally several chat models, over the same datasets in one go, with one
combined report (`compare.md`) and summary tables per dataset kind. With several `--model`
values, each model is unloaded before the next one loads, so two chat models are never in VRAM
together, and all of them are graded by the same judge. Red-team datasets always run in full;
`-n` caps the golden cases.

```sh
slop compare -e chain -e langgraph -e pydantic-ai -n 20 -x lab02-baseline
slop compare -e chain -d golden-hard --model ollama:slop-qwen3-4b-instruct --model ollama:qwen3:8b --no-judge
```

The first records a named starting point for [lab 02](labs/02-cross-encoder-reranker.md),
whose reranker sits under every engine. The second compares two chat models on the hard set;
check `slop vram` with the bigger model first.

- **Exit codes:** 0; 6 when the judge scored no case; 7 for a missing or invalid dataset; 2
  for a malformed `--model`; 3, 4 and 9 as above. An engine that cannot be built (a missing
  optional package) is skipped with a warning.
- **Reads:** the same as `slop eval run`.
- **See also:** [framework comparison](field-guide/framework-comparison.md),
  [cost and routing](field-guide/cost-and-routing.md),
  [lab 17, provider swap](labs/17-provider-swap.md),
  [lab 26, tool-calling reliability](labs/26-tool-calling-reliability.md).

<!-- cli-reference: slop compare -->
```text
Usage: slop compare [OPTIONS]
```

Run engines (and optionally several chat models) over the eval sets side by side.

| Option | Value | Default | Help |
|---|---|---|---|
| `--engine`, `-e` | `chain`, `langgraph`, `pydantic-ai`, `adk`, `lc-agent` |  | Engines to include (repeatable; default: all). |
| `--dataset`, `-d` | text |  | Datasets: golden, redteam, another dataset name or a path (repeatable; default: golden and redteam). |
| `--limit`, `-n` | integer |  | Golden cases per engine. |
| `--judge` / `--no-judge` | flag | `--judge` | Use the LLM judge on the golden set. |
| `--model` | text |  | Chat model configs to compare (repeatable). |
| `--save-baseline` | flag |  | Record these runs as the baseline. |
| `--experiment`, `-x` | text |  | Name this run so `slop eval list` can find it. |
| `--note` | text |  | What this run tries (stored with the report). |

Examples from `slop compare --help`:

```sh
slop compare -n 8
slop compare -e chain -e langgraph -d golden --no-judge
slop compare -n 5 --model ollama:slop-qwen3-4b-instruct --model ollama:qwen3:8b
```
<!-- /cli-reference -->

## Web

### slop serve

Starts the web app (Study, Compare, Screener, Progress, Curriculum, Evals, Experiments and
System screens) on `http://127.0.0.1:8420`. It calls the same services as the CLI. All model
work goes through one queue, so any number of tabs stays inside the VRAM budget. The server
answers only to localhost, 127.0.0.1, `SLOP_WEB_HOST` and the names in
`SLOP_WEB_ALLOWED_HOSTS`, and refuses state-changing requests from other sites.

```sh
slop serve -p 9000
SLOP_WEB_ALLOWED_HOSTS=studybox.lan slop serve --host 0.0.0.0
```

The second form makes it reachable from other machines on the network under one host name;
it prints a reminder of which names it answers to.

- **Exit codes:** 0 when stopped with Ctrl-C; 3 when the port is already taken.
- **Reads:** `SLOP_WEB_HOST`, `SLOP_WEB_PORT`, `SLOP_WEB_ALLOWED_HOSTS`,
  `SLOP_WEB_JOB_TIMEOUT_S`, and everything the screens use: the model, retrieval and guardrail
  settings and the VRAM check.
- **See also:** [the serving layer](field-guide/serving-layer.md),
  [streaming](field-guide/streaming.md), [deploying](deploying.md),
  [lab 09, FastAPI streaming](labs/09-fastapi-streaming.md).

<!-- cli-reference: slop serve -->
```text
Usage: slop serve [OPTIONS]
```

Run the web app: study, compare, screener, progress, curriculum, evals and system screens.

| Option | Value | Default | Help |
|---|---|---|---|
| `--host` | text |  | Interface to bind (default: 127.0.0.1). |
| `--port`, `-p` | integer |  | Port (default: 8420). |

Examples from `slop serve --help`:

```sh
slop serve
slop serve --port 9000
SLOP_WEB_PORT=9000 slop serve
```
<!-- /cli-reference -->

## Lab tools

Two stand-ins for infrastructure a lab needs and the repository does not otherwise run:
an authorization server that issues access tokens, and a load balancer. Lab 10's remote part
uses both to test an MCP server it puts behind Streamable HTTP.

### slop token

Mints a signed access token (a JWT, RS256) from a local issuer, the way an OAuth authorization
server would after a client asked for a token for one resource and some scopes. The first run
creates the issuer's key pair in `<data dir>/auth` (`issuer-private.pem`, readable by you only,
`issuer-public.pem` and `jwks.json`); a resource server validates tokens with the public key or
the key set. The token carries `iss` (`https://issuer.slop.localhost` unless `--issuer` says
otherwise), `sub`, `client_id`, `aud` (from `--audience`), a space-separated `scope`, `iat`,
`exp` and `jti`, with `typ: at+jwt` in the header. Without `--audience` it has no `aud` claim,
and the command says so on stderr.

```sh
slop token -a http://127.0.0.1:8430/mcp -s docs:search
slop token -a http://127.0.0.1:8430/mcp -s docs:search --json | jq .claims
slop token -a http://other.example/mcp -s docs:search
slop token -a http://127.0.0.1:8430/mcp -s docs:search --untrusted-key
slop token --public-key > issuer-public.pem
```

The last three lines make tokens a server must refuse: one for another resource, one signed by
a key the issuer never published (under the published key's id, so only the signature check
catches it), and `--expired`, `--issuer` and leaving out `-s` give the expired, wrong-issuer and
missing-scope cases. Deleting `issuer-private.pem` rotates the key: every token signed before
then stops verifying.

- **Exit codes:** 0; 2 for a lifetime that is not positive, an unreadable key file, or
  `--public-key` with `--jwks`.
- **Reads:** `SLOP_DATA_DIR`.
- **See also:** [lab 10, part 2](labs/10-mcp-search-docs.md),
  [remote MCP in the tool-protocols page](field-guide/tool-protocols.md#remote-mcp-streamable-http-and-authorization).

<!-- cli-reference: slop token -->
```text
Usage: slop token [OPTIONS]
```

Mint a signed access token (a JWT) from the local token issuer, for the remote MCP lab.

| Option | Value | Default | Help |
|---|---|---|---|
| `--audience`, `-a` | text |  | The resource the token is for (the MCP server's URL); none leaves `aud` out. |
| `--scope`, `-s` | text |  | A scope to grant (repeat for more); none grants none. Repeatable. |
| `--ttl` | integer | `300` | Lifetime in seconds. |
| `--subject` | text | `lab-client` | The `sub` claim. |
| `--client-id` | text | `slop-lab` | The `client_id` claim. |
| `--issuer` | text |  | Put another `iss` in this token (a wrong-issuer test). |
| `--expired` | flag |  | Back-date the token so it has already run out. |
| `--untrusted-key` | flag |  | Sign with a throwaway key the issuer never published. |
| `--public-key` | flag |  | Print the issuer's public key (PEM) instead. |
| `--jwks` | flag |  | Print the issuer's public key set (JWKS) instead. |
| `--json` | flag |  | Machine-readable JSON output. |

Examples from `slop token --help`:

```sh
slop token --audience http://127.0.0.1:8430/mcp --scope docs:search
slop token --audience http://127.0.0.1:8430/mcp --scope docs:search --expired
slop token --audience http://127.0.0.1:8430/mcp --scope docs:search --json
slop token --public-key
```
<!-- /cli-reference -->

### slop proxy

A round-robin reverse proxy on `http://127.0.0.1:8430`: each request goes to the next upstream
in the order given, with its method, path, query, body and end-to-end headers, whatever session
id or token it carries. Responses stream back unbuffered with an `X-Upstream` header naming the
replica that answered. Nothing is retried, so a replica that is down costs exactly the requests
sent to it (a 502 each). A request body over 1 MiB is refused with a 413 and reaches no
replica. `GET /_proxy/stats` returns the requests, failures and status codes per upstream, and
the counts are printed when the proxy stops.

```sh
slop proxy http://127.0.0.1:8431 http://127.0.0.1:8432
curl -s http://127.0.0.1:8430/_proxy/stats | jq .
```

- **Exit codes:** 0 when stopped with Ctrl-C; 2 for an upstream that is not an http(s) URL with
  a host, has a query, or is listed twice.
- **Reads:** nothing beyond the settings every command reads.
- **See also:** [lab 10, part 2](labs/10-mcp-search-docs.md),
  [remote MCP in the tool-protocols page](field-guide/tool-protocols.md#remote-mcp-streamable-http-and-authorization).

<!-- cli-reference: slop proxy -->
```text
Usage: slop proxy [OPTIONS] UPSTREAMS...
```

Forward each HTTP request to the next replica in turn, with no session affinity.

| Argument | Required | Help |
|---|---|---|
| `UPSTREAMS` | yes | Base URLs of the replicas, in the order to cycle through. |

| Option | Value | Default | Help |
|---|---|---|---|
| `--host` | text | `127.0.0.1` | Interface to bind. |
| `--port`, `-p` | integer | `8430` | Port. |

Examples from `slop proxy --help`:

```sh
slop proxy http://127.0.0.1:8431 http://127.0.0.1:8432
slop proxy http://127.0.0.1:8431 http://127.0.0.1:8432 --port 9000
```
<!-- /cli-reference -->

### slop mcp

Serves `search_docs` (and `check_query`, the input guards on their own) as an MCP server.
Without `--http` it speaks stdio, for a client that spawns it; nothing else is printed to
stdout. With `--http` it serves Streamable HTTP at the path of `--resource` as an OAuth resource
server: every request to the endpoint needs a bearer token from `slop token` whose `aud` is the
`--resource` URI and whose `iss` is the local issuer, a tool call needs that tool's scope
(`docs:search`, `guard:check`), a foreign `Host` gets 421 and a foreign `Origin` 403. The body
is read only once the token holds, and one over 1 MiB gets 413. A handshake-era session answers
only the client and subject whose token opened it. The Protected Resource Metadata is at
`/.well-known/oauth-protected-resource/mcp`, and `/_mcp/stats` counts searches and refusals by
check. Behind `slop proxy`, give every replica the proxy's URI as `--resource`.

```sh
slop token --public-key > /dev/null
slop mcp --http --port 8431 --resource http://127.0.0.1:8430/mcp
curl -si -X POST http://127.0.0.1:8431/mcp
```

The `curl` comes back 401 with
`WWW-Authenticate: Bearer scope="docs:search", resource_metadata="..."`.

- **Exit codes:** 0; 2 when the index is missing or the issuer's key set has not been created.
- **Reads:** `SLOP_DATA_DIR` (the key set in `auth/jwks.json`), `SLOP_QDRANT_URL` (two
  replicas need the Qdrant server: the embedded index admits one process).
- **See also:** [lab 10, part 2](labs/10-mcp-search-docs.md), [`slop token`](#slop-token),
  [`slop proxy`](#slop-proxy).

<!-- cli-reference: slop mcp -->
```text
Usage: slop mcp [OPTIONS]
```

Serve search_docs as an MCP server: stdio by default (for clients that spawn it), or
Streamable HTTP as an OAuth resource server that needs a scoped token from `slop token`.

| Option | Value | Default | Help |
|---|---|---|---|
| `--http` | flag |  | Serve Streamable HTTP with token checks, not stdio. |
| `--host` | text | `127.0.0.1` | Interface to bind (HTTP). |
| `--port`, `-p` | integer | `8421` | Port (HTTP). |
| `--resource` | text |  | The canonical URI clients use and tokens must name in `aud` (behind a proxy, the proxy's URL with /mcp). Default: this replica's own http://HOST:PORT/mcp. |
| `--stateless` | flag |  | Give handshake-era clients no session (HTTP). |
| `--allow-origin` | text |  | A browser origin to serve (repeat); none by default. Repeatable. |

Examples from `slop mcp --help`:

```sh
slop mcp
slop mcp --http --port 8431 --resource http://127.0.0.1:8430/mcp
slop mcp --http --port 8432 --resource http://127.0.0.1:8430/mcp --stateless
```
<!-- /cli-reference -->
