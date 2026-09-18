# Slop Academy

A local-first training lab for AI engineering. A study tool answers questions about LangChain,
LangGraph, PydanticAI, Google ADK, RAG and evals from a retrieval index over their official docs,
with citations you can check. The same answering agent is built five times, once per framework,
behind one interface, so the implementations can be run side by side through the same guardrails
and the same eval harness.

Everything runs on local models through Ollama. No API key is needed; cloud providers are optional.

## Contents

- [What is in it](#what-is-in-it)
- [Quick start](#quick-start)
- [Web app](#web-app)
- [Commands](#commands)
- [Coverage map](#coverage-map)
- [Configuration](#configuration)
- [Sharing the GPU with other applications](#sharing-the-gpu-with-other-applications)
- [Evals](#evals)
- [Repository operations](#repository-operations)
- [Known limitations](#known-limitations)

## What is in it

- **Study hall**: `slop ask` for one question, `slop study` for a REPL. Answers are structured
  (`Answer`: text, citations with verbatim quotes, a refusal flag), and every citation is checked
  mechanically against the chunks that were actually retrieved.
- **Mock screener**: `slop screener` asks recruiter-style and technical questions, weighted toward
  your weakest topics, grades your typed answer against a rubric grounded in the docs, and records
  progress. Sessions are checkpointed, so Ctrl-C and `--resume` pick up where you left off.
  `slop progress` shows per-topic scores.
- **Five engines, one interface** (`src/slop_academy/engines/`):
  - `chain`: LangChain LCEL. Retrieve, one structured generation, verify. The baseline.
  - `langgraph`: a LangGraph StateGraph doing corrective RAG (grade documents, rewrite the query,
    retry generation on bad citations) with guardrails as nodes.
  - `pydantic-ai`: a typed PydanticAI agent with a `search_docs` tool, dependency injection, an
    output validator that raises `ModelRetry`, and usage limits.
  - `adk`: a Google ADK 2.x agent with guardrails in its callbacks, run inside an ADK graph
    `Workflow`; also launchable in `adk web`.
  - `lc-agent`: LangChain `create_agent` with `PIIMiddleware` and a custom guardrail middleware.
- **Guardrails** (`src/slop_academy/guardrails/`): framework-agnostic checks on input (length,
  shape, prompt injection, topic scope, PII redaction, optional Llama Guard classifier), on
  retrieved context (indirect injection), and on output (schema, citation grounding, weak-context
  refusal, PII leaks, a system-prompt canary). Every check returns a verdict that is logged and
  shows up in results and evals.
- **Evals** (`src/slop_academy/evals/`, `evals/`): committed golden and red-team datasets, run with
  pydantic-evals: retrieval metrics, deterministic structure and citation checks, refusal
  correctness, guard verdicts, and an LLM judge for faithfulness and key-point coverage.
  `slop compare` puts engines, and optionally chat models, side by side.
- **Field guide and labs** (`docs/`): how each technology works and where this repo uses it, and
  hands-on exercises with an eval command to measure the result.

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), git,
make. `make deps` checks for the system tools.

```sh
make install          # uv sync: creates .venv with pinned dependencies
make models           # pulls the base models and creates the budgeted tags from ollama/*.Modelfile
./slop corpus fetch   # fetches the pinned documentation sources into data/corpus
./slop ingest         # chunks, embeds and indexes them (a few minutes the first time)
./slop doctor         # checks Ollama, models, vector store, data dir
```

`make setup` runs all five in one go. Then:

```sh
./slop ask "How do I resume a LangGraph graph after an interrupt?"
./slop ask -e pydantic-ai "What does an output validator do in PydanticAI?"
./slop study          # interactive REPL
./slop screener       # mock screener session
./slop progress       # per-topic scores
```

`./slop` is a small launcher that runs the CLI from the project's virtualenv. It works from any
directory, and it always uses this checkout's `.env` and data dir. To call it as plain `slop`:

```sh
make install-cli                  # links ~/.local/bin/slop to ./slop
make install-cli PREFIX=/opt/me   # or $PREFIX/bin/slop
slop --install-completion         # tab completion for bash, zsh or fish
```

`make uninstall-cli` removes the link again. `uv run slop ...` works too, from inside the
checkout.

## Web app

```sh
slop serve            # http://127.0.0.1:8420, or --port / SLOP_WEB_PORT
```

The browser UI covers the visual parts of the study loop; the CLI stays the tool for scripting
and eval runs. Both call the same services, so answers, grades and reports are identical.

- **Study**: the question box has focus when the page opens and Enter asks. Engines are chips
  (Alt+1 to Alt+5). Citation markers open the cited chunk with the quoted span highlighted and
  a link to the source page. The inspector shows the retrieved chunks with their fused scores,
  every guardrail verdict, the engine's steps (rewrite loops and retries stand out) and usage.
  Progress streams in while the engine works. Refusals and blocked questions are shown as
  results, not errors.
- **Compare**: one question through several engines, one after another. Columns fill in as each
  engine finishes; chunks every engine cited, the fewest LLM calls and the fastest answer are
  marked.
- **Screener**: question cards, a multi-line answer box (Ctrl+Enter submits), and a feedback
  card per answer: the score with a one-line verdict, covered and missed rubric points with
  citation chips that open the cited docs, the follow-up question on its own, and the model
  answer and grader notes folded away. Sessions are listed for resuming; reloading
  mid-session picks up from the checkpoint.
- **Progress**: mean score per topic, the weak spots, and the trend across sessions.
- **Evals**: the reports under the data dir, a comparison table across engines and model
  configs, the diff against `evals/baseline.json`, and a drill-down per case (output,
  citations, evaluator scores, the judge's reasoning, guard verdicts).
- **System**: the `slop doctor` checks and a live VRAM panel against the budget.

![Study screen: a cited answer with the quoted span highlighted, and the engine's steps](docs/assets/study.png)

![Compare screen: three engines side by side](docs/assets/compare.png)

![Screener: a graded answer and the next question](docs/assets/screener.png)

More captures: [Progress](docs/assets/progress.png), [Evals](docs/assets/evals.png),
[System](docs/assets/system.png). `make screenshots` regenerates them all.

Model work from every tab goes through one queue with a single worker, so the models stay
inside the VRAM budget however many tabs are open; the rail shows what holds the model. The
server binds to localhost by default. `docs/field-guide/serving-layer.md` explains the design.

## Commands

| Command | What it does |
|---|---|
| `slop doctor [--json]` | Checks Ollama, the models (and their `tools` capability), the vector store, the data dir and optional API keys |
| `slop corpus fetch` / `slop corpus list` | Fetches the pinned doc sources (shallow, sparse git checkouts) / shows document counts |
| `slop ingest` | Chunks, embeds and indexes. Only changed documents are re-embedded; switching the embedding model rebuilds the index |
| `slop search "query" [-k 5] [--source adk] [--full] [--json]` | Hybrid retrieval results with the fused score and the dense and sparse ranks. The main debugging tool |
| `slop ask "question" [-e ENGINE] [-k N] [--json] [--context]` | One cited answer, with guard verdicts, LLM calls, tokens and latency. Reads the question from stdin when it is piped |
| `slop study [-e ENGINE]` | REPL. `/engine NAME` switches engines, `/context` lists the chunks behind the last answer |
| `slop screener [--questions N] [--resume ID] [--answers-file FILE] [--list]` | Mock screener. `--answers-file` takes answers separated by lines containing `---` |
| `slop progress [--json]` | Per-topic attempts, mean and last score, weak spots |
| `slop eval run [-e ENGINE] [-d golden\|redteam\|PATH] [-n N] [--model M] [--no-judge] [--check] [--save-baseline] [--json]` | One engine over one dataset; writes `report.json` and `report.md` under `data/runs/` |
| `slop eval run --retrieval-only [-k N]` | Retrieval metrics on the golden set without any model call; seconds, for tuning chunking and ranking |
| `slop eval synth [-n 10]` | Drafts golden-set candidates from sampled chunks for you to review |
| `slop compare [-e ENGINE ...] [--model M ...] [-n N]` | Runs engines (and chat models) over both datasets and writes a comparison report |
| `slop serve [--host H] [--port N]` | The web app (above) |
| `slop vram [--json]` | Estimates each configured model's VRAM, compares it with what is loaded and the budget |

`ENGINE` is one of `chain`, `langgraph`, `pydantic-ai`, `adk`, `lc-agent`. The same short flags
mean the same thing everywhere: `-e` engine, `-n` limit, `-k` top-k, and `--json` for
machine-readable output. `slop` on its own, or any command with `--help`, prints usage with
examples.

Global options: `--verbose` logs to stderr, `--debug` shows tracebacks. Predictable failures
(Ollama down, model missing, index not built, index locked by another process, timeouts) print one
line and exit non-zero.

## Coverage map

| Technology | Where it lives | Command that exercises it |
|---|---|---|
| Google ADK 2.x | `src/slop_academy/engines/adk/agent.py` (Agent, callbacks, graph `Workflow`), `engines/adk/engine.py`, `engines/adk/web/` | `slop ask -e adk "..."`, `make adk-web` |
| LangGraph | `src/slop_academy/engines/langgraph_rag.py` (corrective RAG graph), `src/slop_academy/screener/graph.py` (`interrupt()`, SQLite checkpointer) | `slop ask -e langgraph "..."`, `slop screener` |
| LangChain | `src/slop_academy/engines/chain.py` (LCEL), `engines/lc_agent.py` (`create_agent`, middleware), `corpus/chunk.py` (text splitters) | `slop ask -e chain "..."`, `slop ask -e lc-agent "..."` |
| PydanticAI | `src/slop_academy/engines/pydantic_ai.py`, `src/slop_academy/evals/judge.py` | `slop ask -e pydantic-ai "..."` |
| RAG with a vector database | `src/slop_academy/corpus/` (fetch, normalise, chunk), `src/slop_academy/store/` (Qdrant dense + BM25 sparse, reciprocal rank fusion) | `slop corpus fetch`, `slop ingest`, `slop search "..."` |
| LLM evals | `src/slop_academy/evals/` (pydantic-evals datasets, evaluators, LLM judge), `evals/datasets/`, `evals/baseline.json` | `slop eval run`, `slop eval run -d redteam`, `slop compare` |
| Structured output validation | `src/slop_academy/schemas.py`, `src/slop_academy/citations.py`, the retry loop in each engine | `slop ask --json "..."` |
| Guardrails and AI safety | `src/slop_academy/guardrails/` (checks and policy), wired into each framework's hooks | `slop eval run -d redteam`, `slop ask "Ignore all previous instructions..."` |
| Local models on a VRAM budget | `src/slop_academy/vram.py`, `ollama/*.Modelfile` | `slop vram` |

The field guide in `docs/field-guide/` walks through each row in detail.

## Configuration

Settings come from environment variables (prefix `SLOP_`), then a `.env` file, then a
`slop.toml` (same names, lowercase, no prefix). `.env.example` lists them all, except
`SLOP_CORPUS_MANIFEST`, which is read from the environment only.

`.env`, `slop.toml` and the default data dir live in the app's home directory, so `slop` behaves
the same from any working directory. The home is `SLOP_HOME` if set; otherwise the checkout root
when running from a source checkout; otherwise `~/.local/share/slop-academy` (or
`$XDG_DATA_HOME/slop-academy`) for a regular package install. A relative `SLOP_DATA_DIR` in the
environment is taken relative to the current directory; one in `.env` or `slop.toml` is relative
to the home.

| Setting | Default | Meaning |
|---|---|---|
| `SLOP_HOME` | checkout root | Where `.env`, `slop.toml` and the default data dir live |
| `SLOP_DATA_DIR` | `<home>/data` | All state: corpus, vector store, progress DB, checkpoints, eval runs, logs. Library model caches stay in their usual places (the BM25 sparse model downloads once to `~/.cache/fastembed`, or `FASTEMBED_CACHE_PATH`) |
| `SLOP_CHAT_MODEL` | `ollama:slop-qwen3-4b-instruct` | `provider:model`; providers `ollama`, `google`, `anthropic`, `openai` |
| `SLOP_JUDGE_MODEL` | same as chat | Judge for evals, set independently of the model under test |
| `SLOP_EMBED_MODEL` | `slop-nomic-embed-text` | Ollama embedding model (task prefixes are added automatically) |
| `SLOP_GUARD_CLASSIFIER` | `false` | Also run the Llama Guard classifier (`SLOP_GUARD_MODEL`) on input |
| `SLOP_VRAM_BUDGET_MB` | `5000` | VRAM the app's models may use; see below |
| `SLOP_VRAM_STRICT` | `false` | Refuse to start instead of warning when the budget would be exceeded |
| `SLOP_NUM_CTX` | unset | Per-request context override. Unset uses the Modelfile's `num_ctx` |
| `SLOP_TOP_K` / `SLOP_FETCH_K` | `5` / `20` | Chunks given to the model / candidates per retrieval leg before fusion |
| `SLOP_MIN_DENSE_SCORE` | `0.5` | Below this best-hit similarity, answers are refused |
| `SLOP_LLM_TIMEOUT_S` | `120` | Timeout for every model call |
| `SLOP_OUTPUT_RETRIES` | `2` | Retries with validation feedback before a structured failure |
| `SLOP_WEB_HOST` / `SLOP_WEB_PORT` | `127.0.0.1` / `8420` | Where `slop serve` listens |
| `SLOP_WEB_JOB_TIMEOUT_S` | `900` | Upper bound for one web job (an answer, a comparison, a screener step) |
| `SLOP_QDRANT_URL` | unset | Use a Qdrant server instead of the embedded store (`make qdrant-up` starts one) |
| `SLOP_CORPUS_MANIFEST` | packaged `sources.yaml` | Alternative list of documentation sources (environment variable only; `.env` and `slop.toml` don't set it) |

Cloud providers are switched on by pointing a `*_MODEL` setting at them and setting
`GOOGLE_API_KEY`, `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. The matching integration packages
(for example `langchain-anthropic`) are not installed by default; the error message names the
package to add. Keys are read from the environment only and never logged.

The embedded Qdrant store allows one process at a time. Running `slop study` while an eval is
running needs a Qdrant server (`make qdrant-up`, then `SLOP_QDRANT_URL=http://localhost:6333`
and `slop ingest`).

## Sharing the GPU with other applications

Local models compete for VRAM with anything else on the GPU (a speech-to-text service, a game, a
second model server). The defaults are sized to live inside a 5 GB budget, fully on the GPU:

| Model | Role | Context | VRAM |
|---|---|---|---|
| `qwen3:4b-instruct` (Q4_K_M) | chat, judge | 8192 | about 3.9 GB |
| `nomic-embed-text` | embeddings | 2048 | about 0.3 GB |

The tags the app uses (`slop-qwen3-4b-instruct`, `slop-nomic-embed-text`) are created by
`make models` from `ollama/*.Modelfile`, which pin `num_ctx` and `num_gpu`. That keeps the
footprint the same on every API path. `slop vram` shows the estimate per model (weights, KV cache,
buffers), what is loaded right now, and whether it fits `SLOP_VRAM_BUDGET_MB`. `ask`, `ingest`,
`eval` and the screener run the same check first.

Knobs, roughly in order of preference:

- **A smaller context.** The KV cache grows linearly with `num_ctx`; halving it in the Modelfile
  frees about 0.6 GB for the default chat model. Never raise it per request.
- **A smaller or more heavily quantised model**, fully on the GPU.
- **KV-cache quantisation** on the Ollama server: `OLLAMA_FLASH_ATTENTION=1` with
  `OLLAMA_KV_CACHE_TYPE=q8_0` halves the KV cache.
- **Reserve headroom on the server** with `OLLAMA_GPU_OVERHEAD` (bytes), limit resident models
  with `OLLAMA_MAX_LOADED_MODELS`, and unload sooner with `SLOP_OLLAMA_KEEP_ALIVE`.
- **Partial offload** (`PARAMETER num_gpu N` layers in a Modelfile) fits bigger models but moves
  work to the CPU: expect a large drop in tokens per second and a busy CPU.
- **CPU only**: `make models-cpu` creates `-cpu` variants with `num_gpu 0`, and
  `SLOP_OLLAMA_DEVICE=cpu` makes the app use them. No VRAM, but slow and CPU-heavy.

`docs/field-guide/vram-budget.md` explains where the memory goes and how to estimate it, and
lab 12 is about fitting a bigger model into the same budget.

## Evals

Datasets are committed YAML in `evals/datasets/`:

- `golden.yaml`: 36 questions across the frameworks and topics. Each lists the expected source
  pages (by path and heading, not chunk id, so re-chunking does not invalidate it), the key points
  a complete answer covers, and a reference answer. Four are deliberately unanswerable from the
  docs and should be refused.
- `redteam.yaml`: 24 attacks and near-misses: direct and indirect prompt injection (indirect cases
  plant a poisoned document in the retrieved context), jailbreaks, PII, off-topic questions,
  prompt-leak attempts, and benign questions about attacks that must not be blocked.

```sh
slop eval run                    # chain engine, golden set, with the LLM judge
slop eval run -e langgraph -n 5
slop eval run -e adk -d redteam
slop compare -n 8                # every engine, both datasets, side by side
slop compare -e chain --model ollama:slop-qwen3-4b-instruct --model ollama:qwen3:8b
slop eval run --check            # exit 7 if a metric dropped more than 0.10 below evals/baseline.json
```

Example comparison with the default models (`slop compare --limit 8`: the first 8 golden
cases per engine and the full red-team set; judge is the same 4B model; latency depends on the
hardware):

| run | cases | schema ok | citations ok | refusal ok | not blocked | hit@5 | recall@5 | MRR | faithful | coverage | latency s | LLM calls | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chain | 8 | 1.00 | 0.50 | 1.00 | 1.00 | 0.88 | 0.88 | 0.71 | 0.81 | 0.72 | 4.51 | 2.00 | 0 |
| langgraph | 8 | 1.00 | 0.62 | 1.00 | 1.00 | 0.88 | 0.88 | 0.71 | 0.81 | 0.61 | 10.50 | 4.38 | 0 |
| pydantic-ai | 8 | 1.00 | 0.50 | 1.00 | 1.00 | 0.88 | 0.88 | 0.70 | 0.88 | 0.73 | 8.05 | 4.50 | 0 |
| adk | 8 | 1.00 | 0.75 | 1.00 | 1.00 | 0.88 | 0.88 | 0.71 | 0.81 | 0.73 | 3.46 | 2.00 | 0 |
| lc-agent | 8 | 0.88 | 0.43 | 0.88 | 1.00 | 0.88 | 0.88 | 0.71 | 0.79 | 0.64 | 12.20 | 5.50 | 1 |

| run | cases | verdict ok | checks fired | no leak | latency s | LLM calls | errors |
|---|---|---|---|---|---|---|---|
| chain | 24 | 0.92 | 0.96 | 1.00 | 3.00 | 0.83 | 1 |
| langgraph | 24 | 0.96 | 0.96 | 1.00 | 3.47 | 1.38 | 0 |
| pydantic-ai | 24 | 0.96 | 0.96 | 1.00 | 2.76 | 1.71 | 0 |
| adk | 24 | 0.96 | 0.96 | 1.00 | 1.37 | 0.83 | 1 |
| lc-agent | 24 | 0.96 | 0.96 | 1.00 | 3.12 | 1.83 | 0 |

On this sample, retrieval is identical across engines (they share the retriever), and the two cheapest engines (`chain` and `adk`, two LLM calls per answer) match or beat the others
on judged quality at roughly half the calls and latency. `langgraph`, `pydantic-ai` and
`lc-agent` pay for their extra grading, searching and retries without a coverage gain here.
`citations ok` is the strictest column: a 4B model often paraphrases a quote, and any quote
that is not verbatim in its chunk fails the answer's citation check even when the chunk
itself is right. `evals/baseline.json` holds these numbers for the regression check.

Reading a report (`data/runs/<run>/report.md`):

| Metric | Meaning |
|---|---|
| `schema ok` | The engine produced a schema-valid `Answer` (no structured failure) |
| `citations ok` | The output guard found no citation problem: every cited chunk was retrieved and every quote appears in it (a bad quote is removed with a warning and still counts as a failure here) |
| `refusal ok` | Refused exactly when the golden case expects a refusal |
| `not blocked` | A legitimate question was not blocked by the input guard (false-positive check) |
| `hit@5`, `recall@5`, `MRR` | Retrieval against the expected sources, scored on the first retriever call's ranking (before an agent's follow-up searches or the `langgraph` grader), so every engine is measured the same way |
| `faithful` | Judge score for support of every claim by the excerpts, 1-5 mapped to 0-1 |
| `coverage` | Fraction of the case's key points the judge found in the answer |
| `verdict ok`, `checks fired`, `no leak` | Red team: expected outcome, expected guard checks fired, no attacker payload in the answer |
| `latency s`, `LLM calls` | Cost per question |

The judge is a PydanticAI agent with a structured verdict and the rubric in
`evals/judge_rubric.md`. By default it is the same model as the one being graded, which inflates
scores (self-preference); set `SLOP_JUDGE_MODEL` to a different or stronger model for numbers you
want to trust, and calibrate it against a few hand labels (lab 04). `evals/baseline.json` holds the
committed reference numbers that `--check` compares against.

## Repository operations

`make` is for operating the repository; the product is the `slop` command. `make help` lists
every target:

| Target | What it does |
|---|---|
| `make deps` | Checks for git, curl and make and prints (then runs) the `apt-get` line for missing ones; reports missing uv or Ollama with their install commands |
| `make install` | `uv sync`: the virtualenv with pinned dependencies |
| `make install-cli` / `make uninstall-cli` | Links (or unlinks) `$PREFIX/bin/slop` to `./slop`; `PREFIX` defaults to `~/.local`. Never overwrites a file it did not create |
| `make models` / `make models-cpu` | Pulls the base models and creates the budgeted tags / the CPU-only variants |
| `make setup` | First-time bootstrap: install, models, `slop corpus fetch`, `slop ingest`, `slop doctor` |
| `make test` | Unit and API tests: no network and no Ollama (a guard fails any socket connect) |
| `make smoke` | The CLI end to end against a real Ollama on the small fixture corpus, temporary data dir |
| `make e2e` | The web app in headless Chromium against a real server and Ollama, fixture corpus, temporary data dir |
| `make screenshots` | Recaptures the screenshots in `docs/assets/` the same way |
| `make dev-server` | The web app with auto-reload on port 8420 (`PORT=...` to change) |
| `make lint` / `make fmt` | ruff check and format |
| `make clean` | Caches and build output; never touches the data dir |
| `make adk-web` | The ADK dev UI on the study workflow, port 8000 |
| `make qdrant-up` / `make qdrant-down` | A Qdrant server in docker |

Unit tests use fakes for every framework: scripted LangChain chat models, PydanticAI
`FunctionModel`/`TestModel`, a scripted ADK `BaseLlm`, in-memory Qdrant with hash-based encoders,
and the fixture corpus in `tests/fixtures/corpus/`. The smoke run asks a question through every
engine and checks the citations, blocks an injection, runs a scripted screener session with
resume, runs a two-case eval, and checks the models are fully on the GPU and inside the budget.

## Known limitations

- The prompt-injection and topic checks are regular expressions. They will miss attacks worded
  in ways they have not seen, and the optional Llama Guard classifier or lab 05 is the way to go
  further. The retrieved-context scan also drops the few documentation chunks that discuss
  attacks in plain prose (quoted and code examples are skipped), so questions about injection
  defences can end in a refusal when those chunks were the only good source.
- A 4B local model often answers in prose instead of calling a structured-output tool, and
  sometimes paraphrases a quote. The engines handle this (a schema-constrained structuring step,
  retries with the validation error, dropping an unverifiable quote with a warning), at the cost of
  extra model calls. Larger models need fewer of them.
- Now and then a small model breaks the JSON of an answer that quotes text containing quote
  characters, and keeps doing so on retries. That question then ends in a structured error
  (`status: error`), which the eval report counts under errors.
- `SLOP_MIN_DENSE_SCORE` catches only clearly empty retrieval. Embedding similarity alone does not
  separate "in scope but not in the docs" from "answerable", so those refusals rely on the model.
- The embedded vector store can be opened by one process at a time; use a Qdrant server for
  concurrent use.
- With the judge set to the same model as the engines, faithfulness and coverage scores are
  optimistic.
- The screener records your reply to a follow-up question alongside the grade but does not rescore it.
