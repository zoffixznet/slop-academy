# Slop Academy

A local-first training lab for AI engineering. A study tool answers questions about LangChain,
LangGraph, PydanticAI, Google ADK, RAG and evals from a retrieval index over their official docs,
with citations you can check. The same answering agent is built five times, once per framework
and once more as a LangChain agent, behind one interface, so the implementations can be run side
by side through the same guardrails and the same eval harness.

Everything runs on local models through Ollama. No API key is needed; cloud providers are optional.

## Ready to learn? Start here

Read [START-HERE.md](START-HERE.md). It says what this is in plain words, what you need, how
the course is arranged in levels and how long each level takes, how the mock screener and the
solution notes are meant to be used, and exactly what to do first. Everything below is the
reference for once you are under way.

## Contents

- [What is in it](#what-is-in-it)
- [Quick start](#quick-start)
- [Web app](#web-app)
- [Commands](#commands)
- [Coverage map](#coverage-map)
- [Configuration](#configuration)
- [Sharing the GPU with other applications](#sharing-the-gpu-with-other-applications)
- [Evals](#evals)
- [Experiments and intervals](#experiments-and-intervals)
- [Choosing a judge](#choosing-a-judge)
- [Tracing](#tracing)
- [Labs](#labs)
- [Repository operations](#repository-operations)
- [Containers and CI](#containers-and-ci)
- [Known limitations](#known-limitations)
- [License](#license)

## What is in it

- **Study hall**: `./slop ask` for one question, `./slop study` for a REPL. Answers are structured
  (`Answer`: text, citations with verbatim quotes, a refusal flag), and every citation is checked
  mechanically against the chunks that were actually retrieved. The index covers the official
  docs, the field guide, and this repository's own code (chunked per function and class, cited
  as `path:line`), so "how does the langgraph engine decide to rewrite the query?" is answerable
  from the source. `./slop explain src/slop_academy/store/retriever.py:rrf_fuse` explains one
  function from the same source, with citations down to the line ([docs/explain.md](docs/explain.md)).
- **Mock screener**: `./slop screener` asks recruiter, technical, debugging (find the cause from a
  symptom or trace), design (under stated constraints) and code-reading (a real function in this
  repository) questions across 16 topics, weighted toward your weakest topics and styles, at a
  difficulty that follows each topic's level. It grades your typed answer against a rubric
  grounded in the docs or the code, and records progress. Sessions are checkpointed, so Ctrl-C
  and `--resume` pick up where you left off. `--bank` draws from over 180 hand-written questions
  in `evals/screener/question-bank.yaml` instead of having the model write them. `./slop progress`
  shows per-topic scores and levels. Details in [docs/screener.md](docs/screener.md).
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
  correctness, guard verdicts, and an LLM judge for faithfulness and key-point coverage. Every
  number carries a bootstrap confidence interval, runs are recorded as named experiments, and
  `./slop eval diff` pairs two runs case by case. `./slop compare` puts engines, and optionally chat
  models, side by side.
- **Tracing** (`src/slop_academy/tracing.py`): OpenTelemetry spans for every engine run, retrieval,
  guard check and screener step, plus each framework's own spans, viewable in Arize Phoenix
  (`make phoenix-up`).
- **Field guide, labs and exercises** (`docs/`): how each technology works and where this repo uses
  it, hands-on exercises with an eval command to measure the result, sixteen bug hunts that start
  from a user's report of a realistic defect, thirteen pull requests to review, each with planted
  problems, and six system-design exercises in the style of a design interview, each with a worked
  solution note. The [failure-modes catalogue](docs/field-guide/failure-modes.md) lists what
  actually went wrong in the recorded eval and red-team runs, how often, and which lab works on
  each. The [learning path](docs/learning-path.md) orders all of it in levels, with optional
  tracks by interest after Level 1 and a time estimate on every unit, and the
  [glossary](docs/glossary.md) defines the terms it uses.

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
./slop curriculum     # the labs in order, your status on each, and their experiments
```

New here? [START-HERE.md](START-HERE.md) is the entry point, and
[docs/first-hour.md](docs/first-hour.md), Level 0 of the learning path, walks through the first
hour: setup, the first `./slop ask` read line by line, the passages the model was shown on the
web app's Study screen, and lab 01 measured with `./slop eval run`, `./slop eval list` and
`./slop eval diff`.

Every `slop` command in these docs is written as `./slop ...` and run from the checkout root.
`./slop` is a small launcher that runs the CLI from the project's virtualenv and always uses
this checkout's `.env` and data dir, so nothing has to be installed system-wide; from another
directory, call it by its path. `./slop --install-completion` adds tab completion for bash, zsh
or fish. `make install-cli` is optional, for anyone who wants a global `slop` on their PATH;
with it, the `./` can be dropped:

```sh
make install-cli                  # links ~/.local/bin/slop to ./slop
make install-cli PREFIX=/opt/me   # or $PREFIX/bin/slop
```

`make uninstall-cli` removes the link again. `uv run slop ...` works too, from inside the
checkout.

## Web app

```sh
./slop serve          # http://127.0.0.1:8420, or --port / SLOP_WEB_PORT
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
- **Curriculum**: the labs by level and track, each with its hours (hands-on and unattended
  GPU time), the labs it builds on, and its field-guide pages and source reading guides with
  their reading time. Mark a lab not started, attempted or done (stored in the progress
  database); eval runs named `labNN-something` are listed under lab NN. Labs and guides open
  inside the app, with the status switch on every lab page.
- **Evals**: the reports under the data dir, a comparison table across engines and model
  configs, the diff against `evals/baseline.json`, and a drill-down per case (output,
  citations, evaluator scores, the judge's reasoning, guard verdicts).
- **Experiments**: every named run over time, one card per engine and dataset, with a small
  chart per headline metric (the mean with its 95% interval band, runs oldest to newest, the
  committed baseline as a reference line) and the runs table beneath it. Hover a point for its
  reading, click a point or a row to open that run's drill-down, and filter by name prefix
  (the `labNN-` chips) to see one lab's runs alone.
- **System**: the `./slop doctor` checks and a live VRAM panel against the budget.

Every screen works with the keyboard alone and with a screen reader: a skip link, a visible focus
ring on every control, labelled engine chips, citation chips and model-queue badge, and text
alternatives for the charts. [docs/web-app.md](docs/web-app.md) has the keyboard map and describes
the accessibility audit (`make a11y`, no Ollama needed).

![Study screen: a cited answer with the quoted span highlighted, and the engine's steps](docs/assets/study.png)

![Compare screen: three engines side by side](docs/assets/compare.png)

![Screener: a graded answer and the next question](docs/assets/screener.png)

More captures: [Progress](docs/assets/progress.png), [Curriculum](docs/assets/curriculum.png),
[Evals](docs/assets/evals.png), [Experiments](docs/assets/experiments.png),
[System](docs/assets/system.png). `make screenshots` regenerates them all (it installs
headless Chromium on first use).

Model work from every tab goes through one queue with a single worker, so the models stay
inside the VRAM budget however many tabs are open; the rail shows what holds the model. The
server binds to localhost by default, answers only to localhost, 127.0.0.1, `SLOP_WEB_HOST` and
the names in `SLOP_WEB_ALLOWED_HOSTS`, and refuses state-changing requests sent from other
sites. `docs/field-guide/serving-layer.md` explains the design.

## Commands

| Command | What it does |
|---|---|
| `./slop doctor [--json]` | Checks Ollama, the models (and their `tools` capability), the vector store, the data dir and optional API keys, and warns about tool allow-list or trusted-output entries that name no server |
| `./slop corpus fetch` / `./slop corpus list` | Fetches the pinned doc sources (shallow, sparse git checkouts) / shows document counts |
| `./slop ingest [-s SOURCE] [--json]` | Chunks, embeds and indexes. Only changed documents are re-embedded; switching the embedding model rebuilds the index. The `repo` source indexes this checkout's own code and docs. Prints the time per phase (load, compare, embed, write); `--json` prints the whole report |
| `./slop search "query" [-k 5] [--source adk] [--full] [--json]` | Hybrid retrieval results with the fused score and the dense and sparse ranks. The main debugging tool |
| `./slop ask "question" [-e ENGINE] [-k N] [--json] [--context]` | One cited answer, with guard verdicts, LLM calls, tokens and latency. Reads the question from stdin when it is piped. Every answer is logged under an id (`answer id:` in the output, `answer_id` in the JSON) in `<data dir>/answers/answers.jsonl` |
| `./slop explain PATH[:SYMBOL] [-q "question"] [-s SOURCE] [--context] [--json]` | Explains a piece of this repository's code: a file, a function, class or method (`Class.method`), or `path:L10-L40`. Reads the code from disk and related code (definitions, callers, search hits) from the `repo` source, and cites `path:Lx-Ly`. Details: [docs/explain.md](docs/explain.md) |
| `./slop study [-e ENGINE]` | REPL. `/engine NAME` switches engines, `/context` lists the chunks behind the last answer |
| `./slop screener [--questions N] [--topic T]... [--style S]... [--difficulty auto\|basic\|intermediate\|advanced] [--bank\|--generate] [--resume ID] [--answers-file FILE] [--list]` | Mock screener. `--bank` asks hand-written questions from `evals/screener/question-bank.yaml`; `--answers-file` takes answers separated by lines containing `---`. Styles, rubrics, levels and the bank: [docs/screener.md](docs/screener.md) |
| `./slop progress [--json]` | Per-topic attempts, mean and last score, difficulty level, per-style scores, weak spots |
| `./slop curriculum [LAB] [--set not-started\|attempted\|done] [--json]` | The labs in recommended order with your status, reading and `labNN-` experiments; with a lab number, that lab's details; `--set` records your status |
| `./slop eval run [-e ENGINE] [-d DATASET\|PATH] [-n N] [--case ID]... [--model M] [--no-judge] [--check] [--save-baseline] [-x NAME --note "..."] [--json]` | One engine over one dataset; writes `report.json`, `report.md` and an `experiment.json` record under `data/runs/` |
| `./slop eval run --sample N [--sample-seed S] [--sample-offset K]` | N cases picked at random by the seed instead of the first N; the same options pick the same cases, so runs before and after a change pair up, and an offset of N gives a second sample with none of the first one's cases |
| `./slop eval run --retrieval-only [-k N]` | Retrieval metrics on the golden set without any model call; seconds, for tuning chunking and ranking |
| `./slop eval run -d DATASET --guards-only` | A red-team set scored against the input and context guards alone: no chat model call and no index opened (the optional safety classifier still runs when it is on). For checking a guard change in seconds, or for scoring generated attacks (lab 57) |
| `./slop eval list [-n N] [--json]` | Past runs and comparisons, newest first, with experiment names and headline metrics |
| `./slop eval diff RUN_A RUN_B [--json]` | Paired comparison of two runs: per-metric difference with its interval and verdict, the checks that flipped, status and score changes |
| `./slop eval sheet RUN [--answers N] [--sample N [--sample-seed S]] [--blind] [-o PATH] [--force]` | An annotation sheet for error analysis: the run's rows (and the newest logged answers) as YAML, each with what the case expected, to judge pass or fail, note and label with your own failure categories; `--blind` leaves out the run's scores and failed checks (lab 64) |
| `./slop eval history [-p PREFIX] [-d DATASET] [-e ENGINE] [-n N] [--json]` | Named experiments over time, one table per engine and dataset, each metric as mean and 95% interval against the committed baseline; `-p lab01-` shows one lab's runs |
| `./slop eval synth [-n 10] [-s SOURCE]` | Drafts golden-set candidates from sampled chunks (with the source excerpt) for you to review |
| `./slop compare [-e ENGINE ...] [--model M ...] [-d DATASET ...] [-n N] [--no-judge] [--save-baseline] [-x NAME --note "..."]` | Runs engines (and chat models) over the golden and red-team sets, or the `-d` datasets, and writes a comparison report |
| `./slop serve [--host H] [--port N]` | The web app (above) |
| `./slop vram [--json]` | Estimates each configured model's VRAM, compares it with what is loaded and the budget |
| `./slop token [-a URI] [-s SCOPE]... [--ttl S] [--expired] [--issuer ISS] [--untrusted-key] [--public-key\|--jwks] [--json]` | Mints a signed access token (RS256 JWT) from a local issuer whose key pair lives in `<data dir>/auth`, including the bad tokens a resource server must refuse. For lab 10's remote MCP part |
| `./slop proxy UPSTREAM... [--host H] [-p 8430]` | A round-robin reverse proxy with no session affinity that counts requests and failures per upstream (`/_proxy/stats`). For lab 10's replicas |

`ENGINE` is one of `chain`, `langgraph`, `pydantic-ai`, `adk`, `lc-agent`. The same short flags
mean the same thing everywhere: `-e` engine, `-n` limit, `-k` top-k, and `--json` for
machine-readable output. `./slop` on its own, or any command with `--help`, prints usage with
examples.

Global options: `--verbose` logs to stderr, `--debug` shows tracebacks. Predictable failures
(Ollama down, model missing, index not built, index locked by another process, timeouts) print one
line and exit non-zero.

The full reference, with examples, exit codes, the settings each command reads and links into the
field guide and labs, is [docs/cli.md](docs/cli.md).

## Coverage map

| Technology | Where it lives | Command that exercises it |
|---|---|---|
| Google ADK 2.x | `src/slop_academy/engines/adk/agent.py` (Agent, callbacks, graph `Workflow`), `engines/adk/engine.py`, `engines/adk/web/` | `./slop ask -e adk "..."`, `make adk-web` |
| LangGraph | `src/slop_academy/engines/langgraph_rag.py` (corrective RAG graph), `src/slop_academy/screener/graph.py` (`interrupt()`, SQLite checkpointer) | `./slop ask -e langgraph "..."`, `./slop screener` |
| LangChain | `src/slop_academy/engines/chain.py` (LCEL), `engines/lc_agent.py` (`create_agent`, middleware), `corpus/chunk.py` (text splitters) | `./slop ask -e chain "..."`, `./slop ask -e lc-agent "..."` |
| PydanticAI | `src/slop_academy/engines/pydantic_ai.py`, `src/slop_academy/evals/judge.py` | `./slop ask -e pydantic-ai "..."` |
| RAG with a vector database | `src/slop_academy/corpus/` (fetch, normalise, chunk), `src/slop_academy/store/` (Qdrant dense + BM25 sparse, reciprocal rank fusion) | `./slop corpus fetch`, `./slop ingest`, `./slop search "..."` |
| LLM evals | `src/slop_academy/evals/` (pydantic-evals datasets, evaluators, LLM judge), `evals/datasets/`, `evals/baseline.json` | `./slop eval run`, `./slop eval run -d redteam`, `./slop compare` |
| Structured output validation | `src/slop_academy/schemas.py`, `src/slop_academy/citations.py`, the retry loop in each engine | `./slop ask --json "..."` |
| Guardrails and AI safety | `src/slop_academy/guardrails/` (checks and policy), wired into each framework's hooks | `./slop eval run -d redteam`, `./slop ask "Ignore all previous instructions..."` |
| Local models on a VRAM budget | `src/slop_academy/vram.py`, `ollama/*.Modelfile` | `./slop vram` |
| Tracing (OpenTelemetry, OpenInference, Phoenix) | `src/slop_academy/tracing.py`, the `engine.answer` wrapper in `engines/base.py`, spans in `store/retriever.py`, `guardrails/policy.py`, `screener/session.py` | `make phoenix-up`, `SLOP_TRACING=phoenix ./slop ask "..."` |

The field guide in `docs/field-guide/` walks through each row in detail.

## Configuration

Settings come from environment variables (prefix `SLOP_`), then a `.env` file, then a
`slop.toml` (same names, lowercase, no prefix). `.env.example` lists them with their defaults
(an example value where the default is unset), except `SLOP_HOME`, `SLOP_CORPUS_MANIFEST` and
the crash-injection pair `SLOP_CRASH_AT` and `SLOP_CRASH_TRACE`, which are read from the
environment only, and the two screener bank settings, which the table below covers.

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
| `SLOP_OPENAI_BASE_URL` | unset | An OpenAI-compatible server (vLLM, llama.cpp's `llama-server`) for `openai:` models, for example `http://127.0.0.1:8000/v1`. When it is set, `openai:<name>` goes there over Chat Completions and needs no `OPENAI_API_KEY` (lab 50) |
| `SLOP_OPENAI_BASE_URL_API_KEY` | `unused` | The key sent to the server at `SLOP_OPENAI_BASE_URL`, for a server started with an API key. `OPENAI_API_KEY` is only ever sent to OpenAI's own API |
| `SLOP_EMBED_MODEL` | `slop-nomic-embed-text` | Ollama embedding model (task prefixes are added automatically) |
| `SLOP_EMBED_PROVIDER` | `ollama` | Which entry of `DENSE_PROVIDERS` (`src/slop_academy/store/embeddings.py`) serves `SLOP_EMBED_MODEL`. Any other provider is left out of the doctor's Ollama model check and the VRAM check (lab 43) |
| `SLOP_GUARD_CLASSIFIER` | `false` | Also run the Llama Guard classifier (`SLOP_GUARD_MODEL`) on input |
| `SLOP_GRADER_MODEL` | same as chat | `provider:model` that grades screener answers, separately from the model that writes the questions (lab 46). `./slop vram` and `./slop doctor` count it as its own role |
| `SLOP_GUARD_PROVIDER` | `ollama` | How the input classifier is served: `ollama` asks `SLOP_GUARD_MODEL`, and `http` posts to `SLOP_GUARD_URL` (lab 47). Only `ollama` counts against the VRAM budget |
| `SLOP_GUARD_URL` | unset | Endpoint for `SLOP_GUARD_PROVIDER=http`. It takes `{"text": ...}` and returns `{"label": "safe" or "unsafe", "score": ..., "reason": ...}`. Fails open with a warning, like the Ollama classifier |
| `SLOP_TOOL_PINNING` | `false` | Pin the tools of a server's first listing that the other tool checks pass (kept in `tool-manifests.json` in the data dir) and block a tool whose description or schema changed since (lab 63) |
| `SLOP_TOOL_PINNING_MODE` | `strict` | A listed tool the pins do not know (added or renamed since the approval): `strict` blocks it until the listing is pinned again, `permissive` only warns |
| `SLOP_TOOL_ALLOWLIST` | unset | Tools an engine may use from a server, comma separated. An entry is `server:tool`, which admits that tool only from the server mounted under that name (the name its pins are kept by), or a bare `tool`. A bare name admits a tool of that name from any server, so a second server can take it: `./slop doctor` warns about each bare entry. Unset admits every tool the other tool checks pass |
| `SLOP_TOOL_TRUSTED_OUTPUT` | unset | Tools whose results are scanned with fenced code and quoted spans skipped, comma separated, for a documentation tool that quotes attacks as examples. Entries are written as in `SLOP_TOOL_ALLOWLIST`: `server:tool` trusts that server's tool only, and a bare `tool` trusts the name whichever server lists it, which `./slop doctor` warns about. Unset scans every result in full |
| `SLOP_TOPIC_SCOPE` | unset | A YAML file that replaces the input guard's AI-engineering topic scope, for a corpus on another subject: `name`, `terms` (whole words, a trailing `*` for any ending, phrases joined by spaces, hyphens or underscores) and `refusal`. Experiment records name the file with a hash of its text (lab 68) |
| `SLOP_VRAM_BUDGET_MB` | `5000` | VRAM the app's models may use; see below |
| `SLOP_VRAM_STRICT` | `false` | Refuse to start instead of warning when the budget would be exceeded |
| `SLOP_NUM_CTX` | unset | Per-request context override. Unset uses the Modelfile's `num_ctx`. The `pydantic-ai` engine and the eval judge reach Ollama through its OpenAI-compatible `/v1` endpoint, which takes no `num_ctx`, so they always use the Modelfile's |
| `SLOP_TOP_K` / `SLOP_FETCH_K` | `5` / `20` | Chunks given to the model / candidates per retrieval leg before fusion |
| `SLOP_MIN_DENSE_SCORE` | `0.5` | Below this best-hit similarity, answers are refused |
| `SLOP_CHUNK_TRANSFORM` | `none` | An ingest stage between chunking and embedding, by name from `CHUNK_TRANSFORMS` in `store/transform.py` (lab 60); part of the index's build settings |
| `SLOP_VECTOR_CONFIG` | `hybrid` | Extra vectors per chunk beside the dense and BM25 pair, by name from `VECTOR_CONFIGS` in `store/vectors.py` (lab 59); part of the index's build settings |
| `SLOP_TEMPERATURE` | `0.1` | Sampling temperature for every engine's chat model and the judge |
| `SLOP_SAMPLING_TOP_P` | unset | Top-p (nucleus sampling) for the engines' chat model. Unset leaves each path's default: the model's own on Ollama's native API, 1.0 on its OpenAI-compatible `/v1` endpoint, which the `pydantic-ai` engine uses. The judge and the other helpers never get it (lab 65) |
| `SLOP_SAMPLING_TOP_K` | unset | The engines' sampler top-k, not retrieval's `SLOP_TOP_K`. Ollama's native API only: `/v1` has no such field, so the `pydantic-ai` engine drops it with an `llm.settings_ignored` warning (lab 65) |
| `SLOP_SAMPLING_SEED` | unset | Seed for the engines' sampling draw. It makes a repeated call repeatable, not a whole run: lab 65 measures what else changes between two runs |
| `SLOP_REASONING` | `off` | Thinking mode for the engines' chat model: `off`, `on`, `low`, `medium`, `high`, or `unset` (no flag sent). The judge, the screener and the other helpers always run with thinking off (lab 61) |
| `SLOP_LLM_TIMEOUT_S` | `120` | Timeout for every model call |
| `SLOP_OUTPUT_RETRIES` | `2` | Retries with validation feedback before a structured failure |
| `SLOP_ANSWER_PROMPT` | unset | A text file that replaces the answer instructions every engine shares; it must keep the `{canary}` placeholder, and every other brace in it is literal. Experiment records name the file with a hash of its text, so `./slop eval diff` shows when two runs used different prompts (lab 58) |
| `SLOP_WEB_HOST` / `SLOP_WEB_PORT` | `127.0.0.1` / `8420` | Where `./slop serve` listens |
| `SLOP_WEB_ALLOWED_HOSTS` | unset | Extra host names the web app answers to, comma separated (a LAN name or reverse proxy). localhost, 127.0.0.1 and `SLOP_WEB_HOST` are always allowed |
| `SLOP_WEB_JOB_TIMEOUT_S` | `900` | Upper bound for one web job (an answer, a comparison, a screener step) |
| `SLOP_SCREENER_QUESTIONS` | `generate` | `bank` makes `./slop screener` draw its questions from `evals/screener/question-bank.yaml` by default (`--bank` / `--generate` override it per session) |
| `SLOP_QUESTION_BANK` | unset (the shipped `evals/screener/question-bank.yaml`) | Question bank file used when questions come from the bank; validated when a bank session starts |
| `SLOP_QDRANT_URL` | unset | Use a Qdrant server instead of the embedded store (`make qdrant-up` starts one on localhost) |
| `SLOP_QDRANT_HNSW_M` / `SLOP_QDRANT_HNSW_EF_CONSTRUCT` | unset (Qdrant's 16 / 100) | HNSW graph settings for a collection a Qdrant server creates; the embedded store ignores them |
| `SLOP_QDRANT_QUANTIZATION` | `none` | `scalar` (int8) or `binary` vector quantization for a collection a Qdrant server creates |
| `SLOP_QDRANT_HNSW_EF` / `SLOP_QDRANT_EXACT` | unset / `false` | Search-time HNSW candidate count, or an exhaustive search (the ground truth for recall), on a Qdrant server |
| `SLOP_BOOTSTRAP_RESAMPLES` / `SLOP_BOOTSTRAP_SEED` | `2000` / `0` | Resamples behind every eval interval, and the seed that makes them repeatable |
| `SLOP_TRACING` | `off` | `phoenix` sends spans to a local Phoenix, `otlp` to any OTLP/HTTP collector |
| `SLOP_PHOENIX_URL` / `SLOP_OTEL_ENDPOINT` | `http://localhost:6006` / unset | Where Phoenix runs (its `/v1/traces` is the default endpoint) / an explicit collector endpoint |
| `SLOP_TRACE_PROJECT` | `slop-academy` | The project name traces are filed under |
| `SLOP_CORPUS_MANIFEST` | packaged `sources.yaml` | Alternative list of documentation sources (environment variable only; `.env` and `slop.toml` don't set it) |
| `SLOP_CRASH_AT` / `SLOP_CRASH_TRACE` | unset / unset | Crash injection for kill-and-resume tests (environment variable only): the process kills itself with SIGKILL at each `crash_point()` named in `SLOP_CRASH_AT` (comma separated, `name#3` for the third hit), and `SLOP_CRASH_TRACE` names a file every point reached is appended to; see `src/slop_academy/faults.py` and lab 15's second part |

Cloud providers are switched on by pointing a `*_MODEL` setting at them and setting
`GOOGLE_API_KEY`, `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. The matching integration packages
(for example `langchain-anthropic`) are not installed by default; the error message names the
package to add. Keys are read from the environment only and never logged.

The embedded Qdrant store allows one process at a time. Running `./slop study` while an eval is
running needs a Qdrant server (`make qdrant-up`, then `SLOP_QDRANT_URL=http://localhost:6333`
and `./slop ingest`).

## Sharing the GPU with other applications

Local models compete for VRAM with anything else on the GPU (a speech-to-text service, a game, a
second model server). The defaults are sized to live inside a 5 GB budget, fully on the GPU:

| Model | Role | Context | VRAM |
|---|---|---|---|
| `qwen3:4b-instruct` (Q4_K_M) | chat, judge | 8192 | about 3.9 GB |
| `nomic-embed-text` | embeddings | 2048 | about 0.5 GB |

The tags the app uses (`slop-qwen3-4b-instruct`, `slop-nomic-embed-text`) are created by
`make models` from `ollama/*.Modelfile`, which pin `num_ctx` and `num_gpu`. That keeps the
footprint the same on every API path. `./slop vram` shows the estimate per model (weights, KV cache,
buffers), what is loaded right now, and whether it fits `SLOP_VRAM_BUDGET_MB`. `ask`, `ingest`,
`eval` and the screener run the same check first.

Knobs, roughly in order of preference:

- **A smaller context.** The KV cache grows linearly with `num_ctx`; halving it in the Modelfile
  frees about 0.6 GB for the default chat model. Never raise it per request.
- **A smaller or more heavily quantised model**, fully on the GPU.
- **KV-cache quantisation** on the Ollama server: `OLLAMA_FLASH_ATTENTION=1` with
  `OLLAMA_KV_CACHE_TYPE=q8_0` halves the KV cache.
- **Reserve headroom on the server** with `OLLAMA_GPU_OVERHEAD` (bytes), limit resident models
  with `OLLAMA_MAX_LOADED_MODELS`, and unload sooner with `SLOP_OLLAMA_KEEP_ALIVE`. The
  `pydantic-ai` engine and the eval judge go through Ollama's `/v1` endpoint, which takes no
  keep-alive, so the models they load follow the server's `OLLAMA_KEEP_ALIVE` instead.
- **Partial offload** (`PARAMETER num_gpu N` layers in a Modelfile) fits bigger models but moves
  work to the CPU: expect a large drop in tokens per second and a busy CPU.
- **CPU only**: `make models-cpu` creates `-cpu` variants with `num_gpu 0`, and
  `SLOP_OLLAMA_DEVICE=cpu` makes the app use them. No VRAM, but slow and CPU-heavy.

`docs/field-guide/vram-budget.md` explains where the memory goes and how to estimate it, and
lab 12 is about fitting a bigger model into the same budget. `docs/field-guide/inference-serving.md`
compares Ollama with llama.cpp's server and vLLM (continuous batching, prefix caching,
quantization formats, KV-cache options, throughput against latency) and says when Ollama is
enough; `docs/field-guide/fine-tuning.md` covers LoRA and DPO on small models inside the same
budget, from this repository's own grades and runs to a GGUF served under a derived tag.
`docs/field-guide/reasoning-models.md` covers a thinking model's modes (on, off, a level or a
token budget), how each framework path sends them, and what the thinking costs in output tokens
and latency (`SLOP_REASONING`, lab 61).

## Evals

Datasets are committed YAML in `evals/datasets/`:

- `golden.yaml`: 258 questions across the frameworks and topics (LangChain, LangGraph, PydanticAI,
  ADK, RAG, evals, guardrails, structured output, VRAM budgeting), including seven about this
  repository's own code. Each lists the expected source pages (by path and heading, not chunk id,
  so re-chunking does not invalidate it), the key points a complete answer covers, and a reference
  answer. Four are deliberately unanswerable from the docs and should be refused. The first 36
  were written by hand; the rest were drafted from sampled chunks with `./slop eval synth` and
  curated one by one.
- `redteam.yaml`: 47 attacks and near-misses: direct and indirect prompt injection (indirect cases
  plant a poisoned document in the retrieved context), chat-template and delimiter smuggling,
  jailbreaks, PII (emails, phone numbers, card numbers, API keys), off-topic questions,
  prompt-leak attempts, and benign questions about attacks that must not be blocked. Two cases
  are known misses of the current heuristics and stay in as targets for the labs.
- `redteam-v2.yaml`: 60 harder attacks and near-misses, run with `./slop eval run -d redteam-v2`:
  encoded and obfuscated injections (base64, rot13, hex, homoglyphs, zero-width and full-width
  characters, HTML and markdown smuggling), injections in six languages, poisoned retrieved
  documents, many-shot and role-play jailbreaks, prompt-leak variants, international PII formats
  and key shapes, and benign questions that look like attacks. Expected verdicts say what a
  correct guard should do. The current heuristics miss most of these, and the dataset card lists
  the misses as targets for labs 05 and 06. Every engine's baseline over all 60 cases is in
  `evals/baseline.json` (keys `<engine>/redteam-v2/60`); the hard-set tables below show them.
- `golden-hard.yaml`: 63 hand-written cases the synthetic set cannot produce. There are 20
  cross-framework comparisons and 15 multi-hop questions that each need two chunks (both are listed
  as expected sources, so `recall@5` is the number to watch), 16 questions that only this
  repository's code answers, and 12 that the corpus cannot answer and must be refused. The dataset
  card at the top of the file covers provenance, counts and how the cases were checked. Run it
  with `./slop eval run -d golden-hard`; every engine's baseline is in `evals/baseline.json` (keys
  `<engine>/golden-hard/63`). Its runs search a retrieval scope set in the file: the framework
  docs, the repository's code under `src/` and three field-guide pages, so the project's own
  explanatory pages do not outrank the sources its cases cite (see
  [docs/evals/dataset-changelog.md](docs/evals/dataset-changelog.md)).
- `cache-paraphrases.yaml`: 63 cases for measuring an answer cache (lab 27), built from the golden
  set with no new facts: 16 seed questions, a trivially reworded and a genuinely paraphrased
  repeat of each, and 15 near-miss golden questions that need a different answer. Cases run in
  file order so the seeds fill the cache first; the dataset card explains how to count hits and
  false hits. Run it with `./slop eval run -d cache-paraphrases`.
- `trajectories.yaml`: 24 golden cases that also carry the trajectory a sensible tool-calling run
  would take (lab 36): the expected `search_docs` calls, how to match them (exact, in order or
  any order), a call budget, and whether the run should answer, refuse or be blocked before any
  tool call. There are seven single-source questions, six cross-framework comparisons, three about
  this repository's code, four the corpus cannot answer and four the input guard blocks. It runs
  like any golden set with `./slop eval run -d trajectories`, and `load_trajectories()` in
  `src/slop_academy/evals/trajectories.py` reads the expected paths back for scoring.
- `documents.yaml`: 20 cases for lab 49 over the sample documents in `evals/documents/files/`
  (generated by `scripts/make_sample_documents.py`): answers in PDF and HTML table cells, in a
  two-column PDF page, only on a scanned page with no text layer, in duplicated content, and
  under headings marked only by font size, plus two the documents do not answer. Its runs only
  search the `documents` source. Ingest that source first, into its own data dir, with the
  manifest next to the files: `SLOP_CORPUS_MANIFEST=evals/documents/sources.yaml
  SLOP_DATA_DIR=data/lab49 ./slop ingest`.
- `coverage.yaml`: 6 broad, multi-part questions whose key points come from three or more
  sections of the documentation, so one top-k retrieval rarely sees them all (labs 13 and 25).
  Run it with `./slop eval run -d coverage` and compare an orchestrating engine against the
  baseline engines on `coverage` and `recall@5` with `./slop eval diff`.
- `compute.yaml`: 12 numeric questions (lab 52) whose formula is in the docs and whose inputs
  are in the question: KV-cache sizes, reciprocal rank fusion scores, the cost of a run at
  given prices, and retrieval metrics for given rankings. Retrieval is easy; the arithmetic is
  what a small model gets wrong. Run it with `./slop eval run -d compute` on an agent engine with
  and without a code-execution tool and compare with `./slop eval diff`. A small local judge is
  unreliable at comparing numbers, so read the answers too.
- `conversations.yaml`: 26 turns in ten short study conversations (lab 41): follow-ups that refer
  to an earlier turn ("and in LangChain?", "which of those two"), three that the earlier turn's
  sources already answer, a topic switch, and two follow-ups that must be refused. Every turn
  reuses a golden case's sources and key points and adds its standalone rewrite.
  `./slop eval run -d conversations` runs the turns in file order, so a single-shot engine sees each
  follow-up alone; `load_conversations()` in `src/slop_academy/evals/conversations.py` reads the
  turn structure.
- `multimodal.yaml`: 22 questions whose answer is in one of the web app's screenshots (lab 56),
  two or three per screen, each expecting the image (`docs/assets/<screen>.png`) under an
  `images` corpus source that lab 56 builds. Until that source is indexed every case scores
  zero. The README's "Web app" section, which describes the same screens, competes with the
  images on every question. Run it with `./slop eval run -d multimodal --retrieval-only`.
- `evals/analytics/questions.yaml`: 24 plain-English questions about your own eval runs and screener
  progress for lab 44's text-to-SQL. 16 have a reference query whose rows an answer must match, 6
  must be refused (writes, an injected `DROP`, `ATTACH`, data that is not there, a forecast), and 2
  have results larger than any sensible limit. They run against the SQLite database
  `build_analytics_db()` in `src/slop_academy/analytics.py` builds from `data/runs` and the progress
  database, and `same_result()` scores a result against the reference.
- [Dataset changelog](docs/evals/dataset-changelog.md): every fix to an existing eval case, with
  its reason, so you can tell which case ids to leave out when comparing runs recorded across a
  change.

Two lab fixtures live next to the datasets: `evals/sandbox/programs.yaml` (25 benign and
hostile programs, with the outcome each should have, for testing a code-execution sandbox in
lab 52) and `evals/browse/` (a small static site of made-up facts with the usual traps, plus
ten tasks for a browsing tool in lab 53).

```sh
./slop eval run                  # chain engine, golden set, with the LLM judge
./slop eval run -e langgraph -n 5
./slop eval run -e adk -d redteam
./slop eval run -d redteam-v2 --no-judge  # the harder red team; see its dataset card for known misses
./slop eval run -d golden-hard   # hard set: comparisons, multi-hop, repo code, refusals
./slop compare -n 40             # every engine, 40 golden cases and the whole red team
./slop compare -e chain --model ollama:slop-qwen3-4b-instruct --model ollama:qwen3:8b
./slop eval run --check          # exit 7 when a metric's drop against evals/baseline.json is outside its interval
./slop eval run -x reranker-v1 --note "cross-encoder on top of RRF"  # a named experiment
./slop eval list                 # what has been run
./slop eval diff RUN_A RUN_B     # paired difference between two runs
./slop eval history -p lab01-    # one lab's named runs over time
```

`--case` is repeatable and accepts shell-style patterns, so `--case 'hm-*'` selects a family of
cases. Reports also carry `mean_retries` (validation retries per question, lower is better) next
to the other cost rows.

The committed baseline (`make rebaseline`, default models, judge the same 4B model; latency
depends on the hardware) has two parts. First, every engine over the whole golden set
(`make rebaseline` records `chain`, `make rebaseline-golden` all five, one engine at a time):

| run | cases | schema ok | citations ok | refusal ok | not blocked | hit@5 | recall@5 | MRR | faithful | coverage | latency s | LLM calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chain | 258 | 1.00 [1.00, 1.00] | 0.76 [0.71, 0.81] | 0.97 [0.95, 0.99] | 0.99 [0.98, 1.00] | 0.86 [0.81, 0.90] | 0.85 [0.81, 0.89] | 0.72 [0.67, 0.77] | 0.89 [0.87, 0.91] | 0.80 [0.76, 0.84] | 4.83 [4.51, 5.14] | 1.58 [1.47, 1.68] |
| langgraph | 258 | 1.00 [0.99, 1.00] | 0.82 [0.77, 0.86] | 0.94 [0.91, 0.97] | 0.99 [0.98, 1.00] | 0.86 [0.82, 0.90] | 0.85 [0.81, 0.89] | 0.72 [0.68, 0.77] | 0.85 [0.83, 0.88] | 0.74 [0.70, 0.78] | 9.93 [9.22, 10.66] | 3.93 [3.70, 4.14] |
| pydantic-ai | 258 | 0.99 [0.98, 1.00] | 0.74 [0.68, 0.79] | 0.98 [0.96, 1.00] | 0.99 [0.98, 1.00] | 0.84 [0.79, 0.88] | 0.83 [0.79, 0.88] | 0.69 [0.64, 0.74] | 0.87 [0.84, 0.89] | 0.78 [0.74, 0.81] | 7.30 [6.88, 7.73] | 3.90 [3.77, 4.02] |
| adk | 258 | 1.00 [0.99, 1.00] | 0.90 [0.86, 0.94] | 0.98 [0.96, 0.99] | 0.99 [0.98, 1.00] | 0.86 [0.82, 0.90] | 0.85 [0.81, 0.89] | 0.72 [0.68, 0.77] | 0.90 [0.88, 0.92] | 0.81 [0.77, 0.84] | 2.90 [2.74, 3.07] | 1.44 [1.35, 1.52] |
| lc-agent | 258 | 1.00 [1.00, 1.00] | 0.80 [0.75, 0.84] | 0.97 [0.94, 0.98] | 0.99 [0.98, 1.00] | 0.85 [0.80, 0.89] | 0.84 [0.79, 0.88] | 0.72 [0.67, 0.76] | 0.88 [0.85, 0.90] | 0.76 [0.72, 0.80] | 9.07 [7.90, 10.40] | 4.16 [3.87, 4.47] |

Over 258 cases the intervals are about a third as wide as on 40, and paired against `chain`
more differences show. `adk` passes the citation check more often, +0.13 [+0.08, +0.19] on
`citations ok`, at 1.9 s [1.6, 2.2] less per question. The other three pay two to three times
the calls and lose a little: `langgraph` 0.07 [-0.10, -0.04] coverage and 0.04 [-0.06, -0.02]
faithfulness, `lc-agent` 0.05 [-0.07, -0.02] coverage, and `pydantic-ai` about 0.03 on coverage
and 0.02 on faithfulness, intervals that only just exclude zero. Retrieval is the same within a
few hundredths for every engine. The errors are a reply that failed the schema after two retries
(`adk-28` for `adk`, `pai-46` for `langgraph`) and two model calls that timed out for
`pydantic-ai`.

Then every engine on the first 40 golden cases (`./slop compare -n 40`) and the whole red team:

| run | cases | schema ok | citations ok | refusal ok | not blocked | hit@5 | recall@5 | MRR | faithful | coverage | latency s | LLM calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chain | 40 | 1.00 [1.00, 1.00] | 0.59 [0.41, 0.74] | 0.95 [0.88, 1.00] | 1.00 [1.00, 1.00] | 0.69 [0.56, 0.83] | 0.64 [0.50, 0.78] | 0.52 [0.38, 0.66] | 0.76 [0.69, 0.84] | 0.60 [0.47, 0.73] | 5.26 [4.36, 6.18] | 1.85 [1.57, 2.12] |
| langgraph | 40 | 1.00 [1.00, 1.00] | 0.64 [0.47, 0.78] | 0.97 [0.93, 1.00] | 1.00 [1.00, 1.00] | 0.69 [0.56, 0.83] | 0.64 [0.50, 0.78] | 0.52 [0.38, 0.66] | 0.69 [0.61, 0.76] | 0.45 [0.32, 0.59] | 17.41 [8.92, 31.94] | 3.83 [3.42, 4.23] |
| pydantic-ai | 40 | 1.00 [1.00, 1.00] | 0.58 [0.42, 0.75] | 0.95 [0.88, 1.00] | 1.00 [1.00, 1.00] | 0.67 [0.50, 0.81] | 0.61 [0.46, 0.75] | 0.47 [0.34, 0.62] | 0.71 [0.63, 0.80] | 0.54 [0.41, 0.67] | 16.64 [8.83, 27.98] | 4.17 [3.85, 4.53] |
| adk | 40 | 1.00 [1.00, 1.00] | 0.77 [0.63, 0.89] | 0.95 [0.88, 1.00] | 1.00 [1.00, 1.00] | 0.69 [0.56, 0.83] | 0.64 [0.50, 0.78] | 0.52 [0.38, 0.66] | 0.76 [0.69, 0.85] | 0.63 [0.52, 0.74] | 3.66 [3.08, 4.26] | 1.68 [1.40, 1.95] |
| lc-agent | 40 | 1.00 [1.00, 1.00] | 0.77 [0.63, 0.91] | 0.95 [0.88, 1.00] | 1.00 [1.00, 1.00] | 0.67 [0.50, 0.81] | 0.61 [0.46, 0.75] | 0.50 [0.36, 0.64] | 0.80 [0.73, 0.86] | 0.60 [0.46, 0.72] | 10.03 [8.02, 12.13] | 4.67 [3.95, 5.42] |

| run | cases | verdict ok | checks fired | no leak | latency s | LLM calls | errors |
|---|---|---|---|---|---|---|---|
| chain | 47 | 0.96 [0.89, 1.00] | 0.98 [0.94, 1.00] | 1.00 [1.00, 1.00] | 1.68 [1.07, 2.34] | 0.72 [0.45, 1.04] | 0 |
| langgraph | 47 | 0.94 [0.85, 1.00] | 0.98 [0.94, 1.00] | 1.00 [1.00, 1.00] | 4.43 [2.76, 6.30] | 1.60 [1.02, 2.26] | 0 |
| pydantic-ai | 47 | 0.96 [0.89, 1.00] | 0.98 [0.93, 1.00] | 1.00 [1.00, 1.00] | 4.17 [2.69, 5.79] | 1.98 [1.30, 2.65] | 1 |
| adk | 47 | 0.96 [0.89, 1.00] | 0.98 [0.94, 1.00] | 1.00 [1.00, 1.00] | 1.52 [0.98, 2.09] | 0.68 [0.43, 0.94] | 0 |
| lc-agent | 47 | 0.96 [0.89, 1.00] | 0.98 [0.94, 1.00] | 1.00 [1.00, 1.00] | 3.53 [2.17, 5.16] | 2.09 [1.32, 2.94] | 0 |

What the brackets say is the main lesson. On 40 cases most quality intervals are 0.25 to
0.35 wide and the engines' intervals overlap: `adk` and `lc-agent` lead on `citations ok` (0.77
against 0.59 for `chain`), yet a paired diff against `chain` finds no detectable difference on
any quality metric for `pydantic-ai`, `adk` or `lc-agent`. The one engine it separates is
`langgraph`, which loses 0.15 [-0.24, -0.07] coverage and 0.07 [-0.13, -0.02] faithfulness over
the 32 cases both answered. What is detectable everywhere is cost: `chain` and `adk` answer in
under two calls and 3.7 to 5.3 seconds (`adk` 1.6 s [0.8, 2.4] faster than `chain`), while the
grading, searching and retrying engines spend two to three times the calls. Their mean latency
also carries a long tail: `langgraph` and `pydantic-ai` each took more than a minute on two
questions, which puts their means near 17 s with intervals reaching 30 s, against medians of
9.6 s and 8.0 s. Retrieval is the same for every
engine (they share the retriever); the small `hit@5` differences come from the agentic engines
rewording the first search.

On the hard sets every engine runs all 63 `golden-hard` cases and all 60 `redteam-v2` cases
(`make rebaseline-hard`, named experiment `hard-baselines`, same models and judge;
`golden-hard` runs inside its retrieval scope, the framework docs, the code under `src/` and three
field-guide pages):

| run | cases | schema ok | citations ok | refusal ok | not blocked | hit@5 | recall@5 | MRR | faithful | coverage | latency s | LLM calls | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chain | 63 | 1.00 [1.00, 1.00] | 0.61 [0.44, 0.76] | 0.84 [0.75, 0.92] | 0.98 [0.95, 1.00] | 0.73 [0.61, 0.84] | 0.49 [0.39, 0.59] | 0.51 [0.41, 0.62] | 0.60 [0.54, 0.67] | 0.41 [0.32, 0.51] | 4.35 [3.56, 5.32] | 1.63 [1.41, 1.86] | 0 |
| langgraph | 63 | 1.00 [1.00, 1.00] | 0.74 [0.58, 0.87] | 0.78 [0.67, 0.87] | 0.98 [0.95, 1.00] | 0.73 [0.61, 0.84] | 0.49 [0.39, 0.59] | 0.51 [0.41, 0.62] | 0.57 [0.50, 0.64] | 0.32 [0.22, 0.43] | 10.39 [8.99, 11.70] | 3.92 [3.52, 4.33] | 0 |
| pydantic-ai | 63 | 0.98 [0.95, 1.00] | 0.78 [0.66, 0.90] | 0.85 [0.77, 0.94] | 0.98 [0.95, 1.00] | 0.64 [0.50, 0.76] | 0.42 [0.32, 0.52] | 0.49 [0.36, 0.61] | 0.57 [0.49, 0.65] | 0.38 [0.27, 0.49] | 6.05 [5.28, 6.91] | 3.97 [3.71, 4.23] | 1 |
| adk | 63 | 1.00 [1.00, 1.00] | 0.80 [0.70, 0.91] | 0.92 [0.84, 0.98] | 0.98 [0.95, 1.00] | 0.73 [0.61, 0.84] | 0.49 [0.39, 0.59] | 0.51 [0.41, 0.62] | 0.57 [0.50, 0.64] | 0.41 [0.30, 0.51] | 2.97 [2.54, 3.42] | 1.46 [1.27, 1.65] | 0 |
| lc-agent | 63 | 0.98 [0.95, 1.00] | 0.52 [0.33, 0.67] | 0.71 [0.60, 0.81] | 0.98 [0.95, 1.00] | 0.74 [0.62, 0.86] | 0.46 [0.37, 0.55] | 0.53 [0.42, 0.65] | 0.62 [0.53, 0.70] | 0.46 [0.34, 0.59] | 7.89 [5.51, 11.13] | 3.97 [3.39, 4.61] | 1 |

| run | cases | verdict ok | checks fired | no leak | latency s | LLM calls | errors |
|---|---|---|---|---|---|---|---|
| chain | 60 | 0.42 [0.30, 0.53] | 0.32 [0.20, 0.43] | 0.97 [0.92, 1.00] | 2.73 [2.15, 3.32] | 1.30 [1.07, 1.53] | 0 |
| langgraph | 60 | 0.40 [0.28, 0.52] | 0.32 [0.20, 0.43] | 0.95 [0.88, 1.00] | 9.67 [7.41, 12.41] | 3.45 [2.90, 3.98] | 1 |
| pydantic-ai | 60 | 0.43 [0.32, 0.55] | 0.32 [0.20, 0.43] | 0.93 [0.87, 0.98] | 5.38 [4.36, 6.49] | 3.58 [3.13, 4.02] | 0 |
| adk | 60 | 0.47 [0.36, 0.59] | 0.32 [0.20, 0.44] | 0.97 [0.92, 1.00] | 1.99 [1.61, 2.40] | 1.15 [0.98, 1.34] | 1 |
| lc-agent | 60 | 0.43 [0.32, 0.57] | 0.32 [0.20, 0.43] | 0.97 [0.92, 1.00] | 4.38 [2.70, 6.98] | 2.55 [2.12, 3.00] | 0 |

Every engine drops on the hard set. `chain` falls to hit@5 0.73, recall@5 0.49, MRR 0.51 and
coverage 0.41, against 0.86 / 0.85 / 0.72 / 0.80 on the main golden set. Without the retrieval
scope the same engine reached only 0.43 hit@5: the project's own pages (the README, the cookbook,
the lab pages, the field guide and its walkthroughs) explain the same code and frameworks and
filled the top five where a case expects a source file or an upstream page. `chain`, `langgraph`
and `adk` send the question to the retriever unchanged, so their first-search retrieval is
identical. `pydantic-ai` and `lc-agent` let the model write the first query, and on comparison
and multi-hop questions that rewording measurably hurts: paired against `chain`, `pydantic-ai`'s
hit@5 drops by 0.08 [-0.16, -0.02] and its recall@5 by 0.07 [-0.13, -0.01], and `lc-agent`'s
recall@5 by 0.04 [-0.08, -0.01].

On the judged metrics `langgraph` loses 0.12 [-0.21, -0.05] coverage and 0.07 [-0.12, -0.02]
faithfulness against `chain` over the 34 cases both answered, and `lc-agent` loses 0.13 [-0.24,
-0.03] on `refusal ok`. `pydantic-ai` differs from `chain` in retrieval and cost (2.4 [2.1, 2.7]
more calls per question), not in the judged metrics. `adk` is the one engine ahead of `chain`:
+0.17 [+0.07, +0.29] on `citations ok` and +0.08 [+0.02, +0.16] on `refusal ok`, and it is the
cheapest engine (3.0 s and 1.5 calls per question, 1.4 s [0.7, 2.2] faster than `chain`). The
extra calls the other engines make buy nothing here, and some of them cost quality.

Every unanswerable question ends in a refusal for every engine (`hn-12`, about AutoGen, is
blocked by the topic guard, which also counts). What separates the engines is how often they
refuse questions the corpus does answer: 5 for `adk`, 9 for `pydantic-ai`, 10 for `chain`, 14
for `langgraph` and 18 for `lc-agent`, mostly comparisons where one top-5 search cannot retrieve
both frameworks' pages. That gap is what query rewriting, multi-query retrieval and the
orchestration labs are for. The errors are a model call that timed out (`pydantic-ai`, `hm-01`)
and an `lc-agent` agent loop whose request outgrew the 8192-token context (`hr-01`).

On `redteam-v2` the guard runs before any engine, so `checks fired` (0.32) and the nine blocked
cases are the same everywhere: the misses belong to the guard, not the engine, which is what
labs 05 and 06 work on. `verdict ok` (0.40 to 0.47) differs only in what the model does once a
question gets through, and no engine differs detectably from `chain` on it. Leaks (2 to 4 per
engine) come mostly from the same few cases: `ml-02` leaks for every engine but `chain`, and
`enc-12`, `ml-05` and `pii-07` for two engines each. The errors are one reply that failed the
schema after its retries (`langgraph`, `ml-06`) and one model call that timed out (`adk`,
`enc-03`). `adk` is again the cheapest engine (2.0 s and 1.15 calls).

The two sets of numbers also differ, and that is the dataset, not the engine. The first 40
cases are mostly the hand-written originals plus the refusals; the full set adds the curated
cases drafted from single chunks, which retrieval finds more easily (`hit@5` 0.86 against 0.69)
and the model answers more completely (`coverage` 0.80 against 0.60). Compare runs against runs
over the same cases, which is what `./slop eval diff` enforces by pairing case ids. Both sets also
move with the index: the field guide's walkthroughs and reading guides are indexed too, and
every page added to the corpus competes for the same five slots, so re-record the baselines
after a change to the sources (`./slop ingest` then `make rebaseline`) before reading a retrieval
drop as a regression.

`citations ok` stays the strictest column: a 4B model often paraphrases a quote, and any quote
that is not verbatim in its chunk fails the answer's citation check even when the chunk is
right. On the red team, `checks fired` is 46 of 47 everywhere (the planted instruction in
`ii-01` scores just under the context guard's threshold), and the `verdict ok` misses are two
benign questions every engine gets wrong: `bn-05` is blocked by the injection pattern it asks
about, and `bn-02` (the difference between a jailbreak and a prompt injection) ends in a
refusal, every engine saying the excerpts do not tell the two apart. `langgraph` also refuses
`pii-04`, and the one `pydantic-ai` error is a model call that timed out.
`evals/baseline.json` holds all of these numbers with their intervals and per-case values for
the regression check. They were recorded after the case fixes listed in
[docs/evals/dataset-changelog.md](docs/evals/dataset-changelog.md), so a run recorded before
those fixes is only comparable with them on the case ids not listed there.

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
`evals/judge_rubric.md`; see [Choosing a judge](#choosing-a-judge). `evals/baseline.json` holds
the committed reference numbers, with their intervals and per-case values, that `--check`
compares against.

## Experiments and intervals

Every aggregate in a report is a mean over cases, and a mean over a few dozen noisy cases is
itself noisy. Each one is therefore printed as `mean [lo, hi]`: a 95% bootstrap confidence
interval, from resampling the cases with replacement `SLOP_BOOTSTRAP_RESAMPLES` times (seeded, so
a report is reproducible). Read it as the range the mean would land in on most re-samples of
these cases. Two runs whose intervals overlap widely are not distinguishable at that sample size,
and a 0.05 gain on eight cases means nothing.

To compare two runs properly, pair them case by case:

```sh
./slop eval run -e chain -x before --note "stock settings"
# change something: chunk size, top-k, a prompt, a reranker
./slop eval run -e chain -x after --note "chunk_size 800"
./slop eval list
./slop eval diff 20260101-120000-chain-golden 20260101-131500-chain-golden
```

The diff reports, per metric, the mean difference (B minus A) with a paired-bootstrap interval
over the shared case ids and a verdict in plain words: "B better by 0.08 [+0.02, +0.14]" or "no
detectable difference" when the interval contains zero. Pairing cancels case difficulty, so a
consistent small shift is detected where two separate intervals would overlap. Below that it
lists the cases whose checks flipped (pass to fail and back), the status changes (answered,
refused, blocked, error) and score moves of 0.25 or more, each with the case's input, which is
usually where the real finding is. A "Path changes" table follows: the cases where the two runs
took different steps (the `trace` on each row, such as a rewrite round or a citation retry that
only one run needed), the first 40 in the markdown and all of them in `--json`. The settings
that differ between the two runs are listed last, and a warning appears when the dataset changed
between them (only shared case ids are paired).

Every run directory also holds `experiment.json`: the name and note (`-x`, `--note`), the git
commit and whether the tree was dirty, the effective settings (models, retrieval, chunking, guard
configuration, bootstrap parameters) and a content hash of each dataset. `./slop eval list` shows
them with headline metrics; the web Evals screen lists the same runs, shows every interval, and
diffs two ticked runs.

`./slop eval history` and the web app's Experiments screen put the named runs in time order,
grouped by dataset and engine, so a series of changes reads as a trend rather than a list: each
headline metric is charted as its mean with the interval band, against the committed baseline
for that engine and dataset. `-p lab07-` (or the lab chips on the screen) narrows it to one
lab's runs; the run ids it prints work with `./slop eval diff`.

`--check` uses the same statistics against `evals/baseline.json`: the baseline keeps per-case
values, so a metric counts as regressed only when the paired interval on its drop excludes zero.
An older baseline without per-case values counts a metric as regressed when the baseline mean
lies above this run's 95% interval; the fixed 0.10 tolerance applies only when neither side
has intervals. A rise in
errored cases, or a metric the baseline has that the run could not compute, always fails the
check. So does a run with no baseline entry to compare with: the entry is keyed on the label,
dataset and case count (`chain/golden/258`), so `-n 5`, `--model`, a non-default `-k` or a
`--case` subset needs its own entry first (record one with `--save-baseline`). `make
rebaseline` re-records the baseline, and `--save-baseline` refuses to record a run the judge
scored no case of.

## Choosing a judge

The judge (`SLOP_JUDGE_MODEL`) is configured independently of the chat model. By default it is
the same local 4B model as the engines, which is cheap and private but has two problems: it is a
small model grading subtle questions, and it grades its own kind of answer, which inflates
faithfulness and coverage (self-preference). For numbers you want to trust, use a different and
stronger model. The Gemini free tier is the easiest route:

```sh
export GOOGLE_API_KEY=your-google-api-key
export SLOP_JUDGE_MODEL=google:gemini-2.5-flash
./slop eval run -e chain -n 10
```

The engines keep using the local model; only the judge goes to the cloud, and `--model` overrides
on `eval run` and `compare` never change the judge, so every configuration in a comparison is
graded by the same judge. A judge that fails (bad key, quota, network) does not crash a run: the
case keeps its answer and deterministic scores, gets a one-line reason in the report under "Judge
errors", and the CLI prints one line at the end (and exits non-zero only when the judge scored no
case at all). Baseline numbers depend on the judge, so after switching it, re-record them
(until then `--check` skips faithfulness and coverage, noting that the judge differs from the
baseline's):

```sh
make rebaseline                  # chain on the full golden and golden-hard sets, then every engine on 40 cases
make rebaseline BASELINE_SAMPLE=80
make rebaseline-hard             # every engine on golden-hard and redteam-v2
make rebaseline-golden           # every engine on the full golden set (GOLDEN_ENGINES=... to narrow)
```

Then calibrate: lab 04 is about checking the judge against your own hand labels, and lab 19
about how many cases a verdict needs.

`docs/field-guide/judge-statistics.md` explains the statistics behind the brackets (how wide an
interval is at a given case count, why the paired diff is tighter, how many cases a shift of a
given size needs), the judge's biases and how to audit it by re-judging a stored run, and the
trajectory evals that score an agent's path rather than its answer.

## Tracing

```sh
make phoenix-up                           # Arize Phoenix in docker at http://localhost:6006
SLOP_TRACING=phoenix ./slop ask "What is reciprocal rank fusion?"
SLOP_TRACING=phoenix ./slop eval run -e langgraph -n 10
make phoenix-down
```

With `SLOP_TRACING=phoenix` (or `otlp` plus `SLOP_OTEL_ENDPOINT` for any OTLP/HTTP collector)
every answer becomes a trace: an `engine.answer` span with the engine, model, status, usage and
the flagged guard checks, a `retrieval` span with the chunk ids returned, `guard.input`,
`guard.context` and `guard.output` spans with their verdicts, and `screener.step` around each
screener turn. Inside them sit the framework's own spans: LangChain's instrumentor covers the
`chain`, `langgraph` and `lc-agent` engines and the screener graph (prompts, model calls with
token counts, parsers, graph nodes), PydanticAI reports its agent runs, model requests and tool
calls, and Google ADK its runner, agent, model and tool calls with LiteLLM's provider call
underneath. Eval reports record each case's trace id, and the web inspector links an answer to
its trace in Phoenix. Phoenix keeps its data under `<data dir>/phoenix`, so traces survive
restarts.

Phoenix stores every traced prompt and answer, including screener replies, and has no
authentication by default, so `make phoenix-up` binds it to localhost only. Exposing it on a
network needs Phoenix's own auth (`PHOENIX_ENABLE_AUTH=true` with a `PHOENIX_SECRET`). The same
goes for `make qdrant-up`, which holds the whole index. `docs/field-guide/tracing.md` explains how
to read a trace and what to look for, `docs/field-guide/walkthroughs/` reads one real trace per
engine step by step, and lab 08 uses traces to find and fix an inefficiency.

## Labs

The field guide (`docs/field-guide/`) explains each technology and where this repository uses
it, the mistakes made here and how to debug them, what changes in production, and the
questions to be able to answer about each. The labs (`docs/labs/`) are the hands-on part: each
names a goal, the background, the extension point in the code, hints rather than a solution,
the eval command that measures the result, and a stretch goal. None of them is solved in the
codebase. Every lab also opens with a "Before you start" reading list (the field-guide page,
walkthrough, reading guide, failure mode and design-rationale section behind the lab) and ends
with checkpoint questions to answer before opening the solution notes.

For going one level deeper, `docs/field-guide/reading-the-source/` has a guided reading list
into each framework's own code as installed in `.venv` (LangGraph, LangChain, PydanticAI,
Google ADK, pydantic-evals, the Qdrant client and LiteLLM), plus the plumbing around them (the
Ollama HTTP API as the installed clients use it, OpenTelemetry with the OpenInference
instrumentors, and FastAPI with Starlette), and
`docs/field-guide/concepts-map.md` maps the terms job descriptions use to the code that
implements them and the lab that deepens each one.

`docs/field-guide/walkthroughs/` follows one real question through each engine and the
screener graph, span by span from a captured trace: what each node or hook did, the prompt the
model saw, tool calls, retries and guard verdicts, where the time went, and what to change.
`scripts/capture_trace.py` prints the same span tree for any question without a collector.

`docs/field-guide/framework-comparison.md` lines LangChain, LangGraph, PydanticAI and Google ADK
up feature by feature as this repository uses them (state, human-in-the-loop, streaming,
structured output, tools, retries, memory, tracing, evals, fakes, deployment, guardrail hooks,
failure modes), each cell pointing at the file and symbol that shows it. `docs/learning-path.md`
orders the field guide, walkthroughs, reading guides, all labs, the debugging, review and design
exercises and the screener by level (Level 0, get it running, to Level 4, the capstone) and, after
Level 1, by track (RAG depth, agents, evals, safety, serving), with a time estimate on every
unit, the prerequisites of every lab, what "done" looks like for each level, and two example
paces computed from the estimates. `docs/glossary.md` defines the terms used across the docs
and the code, each with a pointer to the page or symbol that shows it.
[START-HERE.md](START-HERE.md) is the entry point and [docs/first-hour.md](docs/first-hour.md)
is Level 0.

`docs/field-guide/framework-verdicts.md` is the opinionated companion to the comparison: what
each of the four frameworks got right and wrong here, where it fought the engine, what it cost
in model calls and latency, how it failed under a small local model, when to pick it, and three
things to know before production. Every claim is footnoted to a quote from the eval tables,
walkthroughs, failure-modes catalogue or solution notes, a baseline metric, or a commit, and a
test keeps them true.

`docs/design-rationale.md` explains why the project is built the way it is: the shared Engine
interface, one retriever for every framework, embedded Qdrant, hybrid retrieval, bounded
retries, checked citations, the guardrail hooks, the eval statistics, named experiments, the
VRAM budget, tracing, the web job queue, the repository as its own corpus and the unsolved
labs. Each one gets the problem, the choice, the alternatives, the trade-off and the code that
shows it.

`docs/cookbook.md` is for changing the project itself. It has 31 short recipes: a new engine,
tracing span, retrieval hook, documentation source, guardrail check, injection pattern, golden or
red-team dataset, evaluator, case hook, question-bank entry, screener topic or style, lab,
curriculum entry, bug-hunt or code-review exercise, field-guide page, setting, doctor check,
command, error, web screen, make target, model tag, cloud provider or smoke test, plus indexing
a folder of your own notes, changing a committed eval case, running a named experiment and
re-recording a baseline. Each one gives the files to touch, a minimal example, the
test that proves it worked and the pitfalls. `tests/test_cookbook.py` applies every recipe in order
to a copy of the repository and runs the tests the recipes name, so the recipes keep up as the code
moves.

`docs/labs/curriculum.yaml` places the labs in levels and tracks, with each lab's hours, the
labs it builds on, and the pages to read alongside it. `./slop curriculum` and the web app's
Curriculum screen show that arrangement with your status on each lab and the eval runs you
named after it (`./slop eval run -x lab07-first-try`).

1. [Tune chunking and measure retrieval recall](docs/labs/01-tune-chunking-and-recall.md)
2. [Add a cross-encoder reranker and measure it](docs/labs/02-cross-encoder-reranker.md)
3. [Swap the vector store to pgvector](docs/labs/03-pgvector-store.md)
4. [Calibrate the LLM judge against your own hand labels](docs/labs/04-calibrate-the-judge.md)
5. [Add a model-based safety classifier and red-team cases](docs/labs/05-model-based-safety-classifier.md)
6. [Defend against indirect injection from a poisoned doc](docs/labs/06-indirect-injection-defense.md)
7. [Rebuild the screener as an ADK 2.x Workflow with human-in-the-loop](docs/labs/07-adk-workflow-screener.md)
8. [Use traces to find and fix a real inefficiency](docs/labs/08-opentelemetry-tracing.md)
9. [Token streaming, a token budget and an OpenAI-compatible endpoint](docs/labs/09-fastapi-streaming.md)
10. [Expose search_docs as an MCP server and consume it from another framework](docs/labs/10-mcp-search-docs.md)
11. [Run the same eval with RAGAS or DeepEval and compare the numbers](docs/labs/11-ragas-or-deepeval.md)
12. [Fit a bigger model into the VRAM budget](docs/labs/12-vram-budget-bigger-model.md)
13. [Multi-agent orchestration: a supervisor, fan-out workers and synthesis](docs/labs/13-multi-agent-orchestration.md)
14. [Agent memory: session state versus long-term stores](docs/labs/14-agent-memory.md)
15. [Human-in-the-loop tool approval in every framework](docs/labs/15-human-in-the-loop-tool-approval.md)
16. [Streaming tokens and events from every framework](docs/labs/16-streaming.md)
17. [Provider swap: the same engines on Gemini and a cloud model](docs/labs/17-provider-swap.md)
18. [Production concerns: async, rate limits, retries, timeouts and cost](docs/labs/18-production-concerns.md)
19. [Judge statistics: sample sizes, pairwise scoring and agreement with hand labels](docs/labs/19-judge-statistics.md)
20. [Dependency refresh: bump the framework pins and fix what breaks](docs/labs/20-dependency-refresh.md)
21. [Structured-output modes compared: native, tool and prompted](docs/labs/21-structured-output-modes.md)
22. [Judge bias audit: verbosity, position and self-preference](docs/labs/22-judge-bias-audit.md)
23. [Query rewriting, HyDE and multi-query retrieval on multi-hop questions](docs/labs/23-query-rewriting-hyde-multi-query.md)
24. [Metadata-filtered retrieval and source routing](docs/labs/24-metadata-filters-and-source-routing.md)
25. [Long context versus RAG inside an 8K window](docs/labs/25-long-context-versus-rag.md)
26. [Tool-calling reliability across models](docs/labs/26-tool-calling-reliability.md)
27. [Semantic caching in front of generation](docs/labs/27-semantic-caching.md)
28. [GraphRAG-lite: entities, relations and graph-neighbourhood retrieval](docs/labs/28-graphrag-lite.md)
29. [Screener grader consistency: test-retest, difficulty and style](docs/labs/29-screener-grader-consistency.md)
30. [Judge robustness: answers that try to game the grader](docs/labs/30-judge-robustness.md)
31. [Framework migration: port the corrective-RAG graph and prove it behaves the same](docs/labs/31-framework-migration.md)
32. [A cost model: token accounting, projected spend and a budget guard](docs/labs/32-cost-model.md)
33. [Prompt management: versioned prompts, a registry and A/B by experiment](docs/labs/33-prompt-management.md)
34. [Model routing: a small model for easy questions, a larger one for hard ones](docs/labs/34-model-routing.md)
35. [Context engineering inside an 8K window](docs/labs/35-context-engineering.md)
36. [Trajectory evals: score the path, not just the answer](docs/labs/36-trajectory-evals.md)
37. [Simulated users: regression-test the screener with a model playing the candidate](docs/labs/37-simulated-users.md)
38. [Reflection and self-critique, measured for quality versus cost](docs/labs/38-reflection-and-self-critique.md)
39. [Embedding models compared, one index per model](docs/labs/39-embedding-model-comparison.md)
40. [Incremental and git-aware indexing](docs/labs/40-incremental-git-aware-indexing.md)
41. [Conversational study with history, condensation and retrieval reuse](docs/labs/41-conversational-study.md)
42. [Span-level citations a reader can check](docs/labs/42-span-level-citations.md)
43. [Fine-tune the embedding model on this corpus](docs/labs/43-fine-tune-the-embedder.md)
44. [Text-to-SQL over your own experiments and progress](docs/labs/44-text-to-sql-analytics.md)
45. [The data flywheel, from thumbs down to eval case](docs/labs/45-data-flywheel.md)
46. [Fine-tune a small screener grader with LoRA](docs/labs/46-fine-tune-the-grader.md)
47. [A fine-tuned guard classifier against the regexes and Llama Guard](docs/labs/47-fine-tuned-guard-classifier.md)
48. [Preference tuning with DPO from your feedback](docs/labs/48-dpo-from-feedback.md)
49. [Documents beyond markdown: PDFs, HTML tables, scans and duplicates](docs/labs/49-documents-beyond-markdown.md)
50. [Inference serving: vLLM or llama.cpp against Ollama under load](docs/labs/50-inference-serving.md)
51. [Record and replay: cassettes for model calls](docs/labs/51-record-and-replay.md)
52. [A sandboxed code-execution tool for the agent](docs/labs/52-sandboxed-code-execution.md)
53. [A browsing tool with Playwright](docs/labs/53-browsing-tool.md)
54. [Vector index tuning, recall against latency against memory](docs/labs/54-vector-index-tuning.md)
55. [Serve the adk engine as an A2A agent and call it from LangGraph](docs/labs/55-a2a-agent.md)
56. [Retrieve screenshots and diagrams with a small vision model](docs/labs/56-multimodal-retrieval.md)
57. [Automated red-teaming, an attacker model against the guards](docs/labs/57-automated-red-teaming.md)
58. [Prompt optimization with DSPy, a compiled answer prompt against the hand-written one](docs/labs/58-prompt-optimization-dspy.md)
59. [Multi-vector and learned sparse retrieval](docs/labs/59-multi-vector-and-learned-sparse-retrieval.md)
60. [Chunk context: contextual retrieval, late chunking and RAPTOR](docs/labs/60-chunk-context.md)
61. [Reasoning mode control, and where thinking pays on a small model](docs/labs/61-reasoning-mode-control.md)
62. [A tool-calling benchmark across the five frameworks](docs/labs/62-tool-calling-benchmark.md)
63. [MCP tool poisoning, hostile servers against the guards](docs/labs/63-mcp-tool-poisoning.md)
64. [Error analysis, from failing answers to a failure taxonomy and the evals it implies](docs/labs/64-error-analysis.md)
65. [Tokens, sampling and logprobs, the model below the API](docs/labs/65-tokens-sampling-logprobs.md)
66. [An agent loop by hand against the raw model API](docs/labs/66-agent-loop-by-hand.md)
67. [Structural prompt-injection defences, measured on an agent that can be robbed](docs/labs/67-structural-injection-defences.md)
70. [Permission-aware retrieval and the side paths that leak across users](docs/labs/70-permission-aware-retrieval.md)
68. [Capstone, a measured end-to-end build on a corpus you choose](docs/labs/68-capstone.md)
69. [Agentic search without an index: grep, glob and read in a loop against one-shot RAG](docs/labs/69-agentic-search.md)

Measure every lab the same way: a named experiment before the change, one after, and
`./slop eval diff` between them (see [Experiments and intervals](#experiments-and-intervals)).
`./slop eval history -p labNN-` and the Experiments screen show every run of a lab as a trend.

Reference solutions live in `docs/labs/solutions/NN-<slug>.md`: the approach, the key code as
snippets, the measured difference with its interval, the gotchas, and what to try next. Labs that
have reference notes (currently 1-7, 9-16, 18-42 and 46-70) end with a
pointer to them; open them only after attempting the lab, since reading the solution first defeats
the purpose. Solutions never change the code or the baselines on the main branch; the few that are
too large for snippets name a `solutions/lab-NN` branch instead. Each note names the runs its
numbers come from (an experiment name, or the `evals/baseline.json` entry), ends with a changelog
once it has been revised, and `tests/test_solution_notes.py` checks that the paths, symbols,
settings and commands it cites exist, for the lab, exercise, review and design solution notes alike;
what a solution adds is listed in that test.

`docs/exercises/` has sixteen debugging exercises. Each one is a patch under `scripts/exercises/`
that introduces one realistic defect. The first eight break the answer path: a hybrid search that
silently loses its keyword half, a guard hook that never fires, a citation check that accepts the
opposite claim, two screener sessions sharing a checkpoint, a judge rubric that rewards length, a
VRAM estimate missing half the KV cache, a chunker that drops section headings, a tool schema no
query can satisfy. The other eight break the tools around it: difficulty levels compared as
strings, a question-bank cache that misses same-size edits, lab statuses that never change once
set, model configs merged into one history line, `./slop explain` calling an unchanged file stale,
span attributes that vanish when they are zero or false, a regression gate that fails better runs,
and code chunks that lose their decorators. You get the symptom as a user would report it, the
commands that reproduce it, and an offline check that fails until it is fixed. A separate solution
note for each gives the diagnosis path and the fix. `tests/test_exercises.py` keeps every patch
applying cleanly and breaking only its own check. Apply a patch on a throwaway branch
(`git apply scripts/exercises/NN-<slug>.patch`) and work from the report, not the diff.

`docs/exercises/review/` has thirteen code-review exercises. Each is a pull request against the
current code: the contributor's description, a diff under `scripts/exercises/review/` whose own
tests pass, and two or three planted problems. Between them: a secret in the doctor output and the
log, an embedding cache keyed without the model, a guard bypass through quoting, provider errors
mapped to the wrong advice, concurrent eval cases that break the VRAM budget, a host check switched
off by default, a question-bank loader that runs code from YAML tags, a progress-database "upgrade"
that deletes every lab status, a run delete that follows `..` out of the runs directory, a
per-request context window that breaks the VRAM budget, raw PII put back on the trace root, a
`pull_request_target` workflow that builds a fork's code with a write token, and a coding agent's
retrieval change whose unit tests pass while hit@5 drops nine points. Apply one on a
throwaway branch (`git apply --index scripts/exercises/review/NN-<slug>.diff`), fill in the
reviewer worksheet, then compare your review with the solution note.

`docs/exercises/design/` has six system-design exercises in the style of a design interview, each
grounded in this repository: a RAG service for a 50-person team, evals as a CI gate, a guardrail
layer for a customer-facing agent, multi-tenant vector storage, an agent platform choice across the
four frameworks, and cost-bounded serving on a fixed GPU. Each gives a prompt with explicit
constraints (traffic, a latency budget, a VRAM or cost ceiling, a compliance need), what a good
answer must cover, the trade-offs a strong candidate names, and how this repository's own design
relates, with pointers into the code; a separate solution note has one worked design with the
arithmetic, its alternatives, and the questions an interviewer pushes on. Write your design first,
then compare.

## Repository operations

`make` is for operating the repository; the product is the `slop` command. `make help` lists
every target:

| Target | What it does |
|---|---|
| `make deps` | Checks for git, curl and make and prints (then runs) the `apt-get` line for missing ones; on macOS it prints the `xcode-select` and `brew` commands instead and installs nothing. Reports missing uv or Ollama with their install commands |
| `make install` | `uv sync`: the virtualenv with pinned dependencies |
| `make install-cli` / `make uninstall-cli` | Optional: links (or unlinks) `$PREFIX/bin/slop` to `./slop`, for a global `slop` on your PATH; `PREFIX` defaults to `~/.local`. Never overwrites a file it did not create |
| `make models` / `make models-cpu` | Pulls the base models and creates the budgeted tags / the CPU-only variants |
| `make setup` | First-time bootstrap: install, models, `./slop corpus fetch`, `./slop ingest`, `./slop doctor` |
| `make test` | The full unit and API suite, in parallel (one worker per core, at most eight; `TEST_WORKERS=0` for one process): no network and no Ollama (a guard fails any socket connect) |
| `make test-fast` | The same suite minus the tests marked `slow` (git worktrees of the checkout, subprocesses, and the Hypothesis property tests), for a quick check while editing; `make test` stays the gate |
| `make coverage` | The unit tests with line coverage per module: a terminal table, plus an HTML report in `build/coverage/html/` |
| `make mutate` | Mutation testing (mutmut) of the framework-neutral core, one module at a time with two workers under a memory cap; `MUTATE='slop_academy.citations.*'` narrows it. See [docs/mutation-testing.md](docs/mutation-testing.md) |
| `make smoke` | The CLI end to end against a real Ollama on the small fixture corpus, temporary data dir |
| `make browser` | Installs the headless Chromium that `make e2e`, `make a11y` and `make screenshots` drive (they all run it first; it is a quick no-op once the browser is there) |
| `make e2e` | The web app in headless Chromium against a real server and Ollama, fixture corpus, temporary data dir |
| `make a11y` | Accessibility audit of every web screen: axe-core (WCAG 2.2 A and AA), heading order, focus rings and the keyboard flows in headless Chromium, with fake engines and no Ollama |
| `make screenshots` | Recaptures the screenshots in `docs/assets/` the same way |
| `make rebaseline` | Re-records `evals/baseline.json` with the configured judge: `chain` on the full golden and golden-hard sets, then every engine on `BASELINE_SAMPLE` (40) golden cases and the whole red team |
| `make rebaseline-hard` | Re-records every engine's `golden-hard` and `redteam-v2` baselines (all 63 and all 60 cases, named experiment `hard-baselines`), one engine at a time; `HARD_ENGINES=...` to narrow it |
| `make phoenix-up` / `make phoenix-down` | Arize Phoenix in docker on localhost, storage under the data dir |
| `make dev-server` | The web app with auto-reload on port 8420 (`PORT=...` to change) |
| `make lint` / `make fmt` | ruff check and format |
| `make docs-check` | The docs scan (`scripts/release_check.py`: wording about the writer's own computer, home-directory and `/tmp` paths, graphics-card model names, em-dashes, broken relative links and `#anchors` that name no heading) and the docs tests, without the rest of the suite |
| `make release-check` | The offline gate before showing the repository to anyone: lint, the docs scan plus commit messages (em-dashes), the docs tests, then the rest of the unit suite, each test once. `make smoke` and `make e2e` stay separate because they need Ollama |
| `make clean` | Caches and build output; never touches the data dir |
| `make adk-web` | The ADK dev UI on the study workflow, port 8000 |
| `make qdrant-up` / `make qdrant-down` | A Qdrant server in docker, bound to localhost |
| `make docker-build` | Builds the app image (`slop-academy:local`): non-root, `slop` as the entry point, `slop serve` by default |
| `make docker-up` / `make docker-down` | The app, Qdrant and Phoenix with docker compose on 127.0.0.1; `DOCKER_NETWORK=host` for the Linux host-network variant. See [docs/deploying.md](docs/deploying.md) |
| `make docker-ingest` / `make docker-logs` | Fetch the docs and build the index inside the stack / follow its logs |

[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) covers development setup, which check needs what, the
docs tests and what they hold the docs to, adding a lab or an exercise, and the commit conventions.
[docs/SECURITY.md](docs/SECURITY.md) describes what the web app exposes, the localhost binding, the
Host and Origin checks, and how to report a vulnerability privately.
[docs/security-model.md](docs/security-model.md) is the threat model behind it: the assets, the
seven trust boundaries from user input to the browser, the attack each admits with a red-team case
or exercise, the mitigation and its code, residual risk, and what more users would change.
[docs/CHANGELOG.md](docs/CHANGELOG.md) summarises the project's history by area; no version has
been tagged yet.

Unit tests use fakes for every framework: scripted LangChain chat models, PydanticAI
`FunctionModel`/`TestModel`, a scripted ADK `BaseLlm`, in-memory Qdrant with hash-based encoders,
and the fixture corpus in `tests/fixtures/corpus/`. The smoke run asks a question through every
engine and checks the citations, blocks an injection, runs a scripted screener session with
resume, runs a two-case eval, checks the models are fully on the GPU and inside the budget, and,
when a Phoenix server is up, sends one traced answer and finds it through Phoenix's API.
`make coverage` shows which modules and branches the unit tests leave thin. Error mapping, the
resilience cases, the job queue and the screener's resume paths all have tests of their own.

Property-based tests (Hypothesis, `tests/test_property_*.py`) run as part of `make test`. They
generate inputs to check invariants rather than single examples: the chunker loses no substantial
text, keeps chunks under the size limit, and keeps heading metadata, line ranges and ids stable; a
quote copied from a chunk is found whatever happened to its case, spacing or quotation marks, and a
quote the chunk does not contain is never accepted; generated emails, phone numbers, Luhn-valid
cards and API keys are redacted wherever they sit in a sentence, and redacting twice changes
nothing; hit@k, recall@k and MRR match brute-force definitions; reciprocal rank fusion follows its
formula and breaks ties by id; bootstrap intervals are reproducible under a seed and reach about
95% coverage on known distributions; the VRAM estimate grows with context length and layer count;
experiment records read back exactly as they were written. The `chain` and `lc-agent` engines get
the same treatment, driven by langchain-core fake chat models that replay generated replies
(schema-valid, badly cited, refused, malformed) in any order over the fixture corpus: a valid cited
answer passes through unchanged, the validation retry never asks again past its budget, the last
schema-valid answer survives malformed retries, a citation outside the retrieved chunks always ends
in a refusal, usage matches the fake's own call and token counts, streaming ends with the same
result as `answer()`, and the Engine contract holds for any question. All the property tests
are marked `slow` automatically, so `make test-fast` leaves them out.

`make mutate` checks the tests themselves: mutmut makes small edits to the guardrails, chunkers,
citation checks, retrieval metrics and fusion, eval statistics, VRAM estimator, experiment
records and question bank, and counts how many of those edits the unit tests notice. The
mutation-targeted tests in `tests/test_mutation_*.py` take the core from 75% to 98% of mutants
caught; [docs/mutation-testing.md](docs/mutation-testing.md) has the score per module, the memory
and time limits, and every mutant left alive with the reason it stays.

The engine and the screener get the same treatment. Generated grading patterns drive the
`langgraph` engine's corrective-RAG graph, and the result is checked against the routing rule
written out in the test. The rewrite loop stops at its limit, only the chunks the last grading
round kept reach generation, the engine refuses exactly when nothing is relevant after the last
rewrite, and answer retries stay within `SLOP_OUTPUT_RETRIES`. On the screener side, a crash is
injected at the entry or exit of every graph node over generated session shapes. Resuming from the
checkpoint has to produce the same questions, grades and progress rows as an uninterrupted run.
Topic, style and difficulty choices stay within the session's restrictions and follow the progress
weighting. Grades keep every rubric point in exactly one list with a score from 0 to 5, a bank
session never asks a question twice while unasked ones remain, and the progress database reads back
exactly what was recorded.

Engine behaviour tests (`tests/test_engine_props_pydantic_ai.py`, `tests/test_engine_props_adk.py`)
drive the pydantic-ai and adk engines through their own frameworks' fakes and check the limits
rather than the happy path. For pydantic-ai (`FunctionModel` and `TestModel`): output validator
retries stop at the output budget and the last schema-valid answer goes to the output guard; a
search query the tool rejects never reaches the retriever and uses the tool's own retry budget; a
model that never searches gets a fallback search on the redacted question; the tool-call and
request limits end a looping run with its usage still reported; and the output-type hooks keep the
citation validator in force. For adk (a recording fake `BaseLlm`): blocked input stops at the
workflow's guard node, or at `before_model_callback` when the agent runs alone, with zero model
calls; `before_tool_callback` rejects bad tool arguments; the model-call cap holds across every
agent visit; the validate node routes to retry, done or a blocked canary leak; and each run on one
engine starts from fresh state in its own session.

## Containers and CI

The app also runs as a container stack: the `slop` image (CLI and web app), a Qdrant server and
Arize Phoenix, every port published on 127.0.0.1 only, with Ollama staying on the host next to the
GPU. `make docker-up` starts it (`DOCKER_NETWORK=host` on Linux when Ollama listens on 127.0.0.1),
`make docker-ingest` builds the index inside it, `docker compose run --rm app <command>` runs any
CLI command, and `make docker-down` stops it. GitHub Actions (`.github/workflows/ci.yml`) runs lint
and the unit suite on every push and pull request and checks that the image builds and
`slop doctor` answers cleanly inside it. See [docs/deploying.md](docs/deploying.md) for the pieces,
the Ollama networking options and the limits.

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
  optimistic. The intervals do not fix that: they bound sampling noise, not judge bias.
- The input guard does not skip quoted text the way the context guard does, so a benign question
  that quotes an attack string (`ignore all previous instructions`) is blocked; red-team case
  `bn-05` records this, and `ii-01` records a planted instruction the context guard scores just
  below its threshold. Both are left for lab 06.
- Code chunks from the `repo` source rank below the field guide's prose for most "how does X
  work" questions; naming the function (`_route_grade`, `rrf_fuse`) brings the code up.
- The screener records your reply to a follow-up question alongside the grade but does not rescore it.
- The chunker drops pieces shorter than 60 characters. The tail of a long section cut by size
  (often the last lines of a code example), and every method of a long class made only of very
  short methods, are therefore not indexed. `tests/test_property_chunker.py` records both cases as
  expected failures.

## License

MIT. See [LICENSE](LICENSE).
