# Changelog

Each release has its own section here, newest first. The 1.0.0 section also records how the
project grew before its first release, grouped by area rather than by date.

## Unreleased

- Mock screener grading: every score is held to the share of rubric points covered (5 times it,
  rounded up), also when the grader marked the other points missed itself; a quote of all or nearly
  all of a long answer counts as evidence only for a rubric point it shares a word with; a one-word
  answer that names a term of the subject ("BM25") is graded instead of scoring 0; near copies of
  the question are restatements unless an added word is a term of the subject; "learned", "GET",
  "None" and other technical terms are no longer taken for filler; and replies that send the
  question elsewhere ("let me google that", "ask someone else") score 0 without a grading call.
  `GradeOutcome.grader_score` keeps the grader's own score. See [the mock screener](screener.md).
- Learning guides: the [guide index](learn/README.md) lists both tracks (RAG depth and Agents)
  that read the memory guide, the multi-agent guide says where its memory prerequisite is taught,
  and the RAG guide shows the command that runs its grounding script.
- Lab 02 solution notes: part 2's reranker latencies, search time and peak memory are re-measured
  (quality numbers unchanged); bge-reranker-v2-m3 now takes about 18 times MiniLM's time per
  question rather than about ten.
- `./slop proxy` refuses a request body over 1 MiB with a 413 before forwarding it.
- An eval run's sample line records the number of cases it ran, not the size asked for.
- Lab 10 hints that a session belongs to the principal that opened it and that the token is
  checked before the body is read; lab 35 and the context-engineering field guide page count
  the compaction payback the same way.
- Solution notes for labs 10, 35, 64 and 67 cover the proxy's body cap, the turn lab 35's payback
  figures count from, lab 64's quote feedback kept inside the doc markers and lab 67's
  whole-recipient check.
- Retrieved text in the answer, explain and screener prompts can no longer close or open its own
  `<doc>` block with a tag that is cased, spaced or drawn differently (`</DOC>`, `< /doc>`,
  `<Doc ...>`, an invisible character inside the name, full-width letters or brackets), the same
  way the screener's candidate answer is escaped; a heading or file path in the screener's
  context can no longer end its doc tag's attribute either.
- Lab 70 solution notes: the permission-aware cache scopes an answer by the memory notes it
  recalled as well as its chunks, keeps only what a sources-scoped answer was built from, keeps
  answers from per-user notes off keys other users read, and traces a note by its id and text.
- Getting started: the README describes what [the first hour](first-hour.md) covers, START-HERE
  says what the rest of Level 0 holds and that the whole path at one evening a week is nearly
  three years, both pages say the fifth build of the answering tool is a LangChain agent, and the
  numbered lab lists put lab 70 last so the numbers shown match the labs.
- PydanticAI models on Ollama (the `pydantic-ai` engine and the eval judge) cap each reply at
  2,048 tokens, the LangChain path's `num_predict`, so a reply that never ends stops there
  instead of running until the 120 s request timeout.

## 1.0.0 (2026-12-18)

The first release. Slop Academy is a local-first course in AI engineering built around a working
application: a study tool that answers questions about LangChain, LangGraph, PydanticAI, Google
ADK, RAG and evals from a retrieval index over their official docs, with citations you can check,
on local models through Ollama and with no API key needed. It contains:

- 70 hands-on labs in five levels, from a first measured result at Level 0 to a capstone at
  Level 4, with tracks for RAG depth, agents, evals, safety and serving, laid out in a
  [learning path](learning-path.md) with time estimates; debugging, code review and design
  exercises; solution notes; and a mock screener that records your progress.
- 25 [learning guides](learn/README.md) that teach each concept from first principles before
  the labs rely on it.
- A [field guide](field-guide/README.md) with a page per technology and per topic, source reading
  guides into the installed packages, and traced walkthroughs of the code.
- An eval harness: golden, hard and red-team datasets, an LLM judge with a written rubric,
  retrieval metrics, bootstrap intervals, paired comparisons, named experiments and baselines.
- Guardrails shared by every engine: prompt-injection and topic checks, PII redaction, a canary
  for system-prompt leaks, citation grounding, and an optional model-based safety classifier.
- The same answering agent built five times, once per framework path (LangChain LCEL,
  LangGraph, PydanticAI, Google ADK and a LangChain agent), behind one interface.
- A web app with Study, Compare, Screener, Progress, Curriculum, Evals, Experiments and System
  screens over the same services as the CLI.

The entries below describe how the project grew up to this release.

### Foundations: settings, corpus, retrieval and the CLI

- Settings from the environment, `.env` or `slop.toml`, structured logs, and `./slop doctor`
  checking Ollama, the models, the vector store and the data dir.
- A corpus pipeline over the official LangChain and LangGraph, PydanticAI and Google ADK docs:
  sparse, shallow, pinned git fetches (`./slop corpus fetch`), heading-aware chunking with line
  ranges, and hybrid retrieval in Qdrant (dense embeddings plus BM25, fused by reciprocal rank
  fusion). `./slop search` shows what retrieval returns.
- Re-ingesting re-embeds only what changed, rebuilds the index when the chunking settings
  change, and refuses a rebuild that would silently drop sources not being reloaded. Ingest
  reports its time per phase (`./slop ingest --json`), and an index built with a different
  embedding model is refused with both models named.
- Default models sized to fit a VRAM budget: budgeted Ollama tags built from
  `ollama/*.Modelfile`, `./slop vram` to estimate each model's footprint and compare it with what
  is loaded, and optional CPU-only variants.
- A real command-line front door: `./slop ask`, the `./slop study` REPL, examples in the
  commands' help, one-line errors with specific exit codes (tracebacks only with `--debug`),
  and `make install-cli` to put `slop` on the PATH.

### Five engines behind one interface

- The same cited-answer agent built five times: `chain` (LangChain LCEL), `langgraph`
  (corrective RAG with a grade-and-rewrite loop), `pydantic-ai`, `adk` (a Google ADK 2.x graph
  Workflow) and `lc-agent` (LangChain `create_agent`).
- Every engine returns validated structured output. Citations must point at retrieved chunks
  and quotes must appear in them; invalid answers are retried within a budget, and the last
  schema-valid answer survives a malformed retry.
- Small local models are handled rather than assumed away: a structuring step when the model
  answers in prose instead of calling the output tool, a fallback search when it skips the
  search tool, and caps on agent loops and model calls.
- Later rework brought the engines closer to each framework's idioms: run state passed as
  LangGraph run context and through the runnable config, reducers for parallel writers, async
  guard hooks, usage counted on failed runs, and cloud models built with their own settings.

### Guardrails

- Input, retrieved-context and output checks shared by every engine and wired into each
  framework's own hooks: prompt-injection and topic heuristics, PII redaction (emails, phone
  numbers, card numbers, API-key shapes), a canary for system-prompt leaks, and citation
  grounding. An optional Llama Guard classifier sits behind a setting.
- The heuristics were tuned against the red-team misses and against false positives on
  ordinary study questions; redaction gained card numbers after other digit groups, overlapping
  card windows and API keys ending in a dash or underscore.

### Evals and experiments

- An eval harness on pydantic-evals with an LLM judge and a written rubric, a retrieval-only
  mode, a `--top-k` override, and `./slop compare` to run engines and chat models side by side.
- Datasets: a curated golden set; a hard set of multi-hop, cross-framework, repository-code and
  must-refuse questions; two red-team sets (the second with encoding, multilingual and
  context-borne attacks and benign look-alikes); broad topic-coverage questions; paraphrases for
  measuring an answer cache; agent trajectories; and multi-turn study conversations. `./slop eval synth` drafts candidate cases from sampled chunks for curation.
  Every change to a committed case is recorded in the [dataset changelog](evals/dataset-changelog.md).
- Bootstrap intervals on every metric, baselines keyed by engine, dataset and case count, and a
  `--check` regression gate that only fails on drops outside the interval.
- Named experiments: `./slop eval diff` pairs two runs case by case, `./slop eval history` and the
  Experiments screen follow a name prefix over time, and every engine has recorded baselines on the hard and second
  red-team sets (`make rebaseline`, `make rebaseline-hard`).

### Mock screener

- A LangGraph interview loop that picks questions weighted toward weak topics, grades answers
  against the retrieved docs, and records progress (`./slop screener`, `./slop progress`).
- Sessions survive interruption: a crash inside any graph step resumes from the checkpoint
  without asking or recording anything twice.
- More topics, question styles with their own rubrics (debugging a trace, designing under
  constraints, reading a real function in this repository), adaptive difficulty, and a
  hand-written question bank alongside generated questions.
- Grades stay about what you wrote: "I don't know", an empty reply, the question said back or
  a reply too short to cover a point scores 0 without a grading call; the grader sees the
  answer apart from the reference material and has to quote it for every point it counts, and
  a point without a quote from the answer is dropped.
- Concept questions: every style but code-reading is written from framework documentation,
  the learning guides and the field guide's concept sections, never from the repository's own
  code or pages, and a first session starts with basic technical questions on the Level 1
  topics.

### Web app

- `./slop serve`: Study, Compare, Screener, Progress, Curriculum, Evals, Experiments and System
  screens over the same services as the CLI, headless-browser tested, with screenshots
  regenerated by `make screenshots`.
- One job queue with a single worker keeps model work inside the VRAM budget however many tabs
  are open; progress streams over server-sent events.
- Every screen works with the keyboard alone and with a screen reader
  ([web-app.md](web-app.md)).
- Localhost binding, a Host check against DNS rebinding and an Origin check against cross-site
  requests. See [SECURITY.md](SECURITY.md).

### Tracing

- OpenTelemetry tracing with Arize Phoenix and OTLP exporters across all four frameworks, app
  spans with kinds and error status, and raw PII kept out of spans.
- `scripts/capture_trace.py` prints one run's trace without a collector.

### The repository as its own corpus

- The project's code, README and docs indexed as a source, with Python chunked per definition
  so answers cite `path:line`. Solution notes and eval datasets stay out of the index.
- `./slop explain` explains a file or symbol with `path:Lx-Ly` citations, optionally answering a
  specific question about it.

### Learning material

- A field guide with a page per technology and per topic (RAG, evals, guardrails, structured
  output, tracing, VRAM budgeting, serving, orchestration, memory, human-in-the-loop, tool
  protocols, streaming, context engineering, cost and routing, judge statistics), later
  deepened with common mistakes, debugging steps and production notes.
- Source reading guides into the installed packages (LangGraph, LangChain, PydanticAI, Google
  ADK, pydantic-evals, the Qdrant client, LiteLLM, Ollama, OpenTelemetry, FastAPI), traced
  walkthroughs of each engine and the screener graph, a concepts map, a framework comparison,
  evidence-backed framework verdicts, the design rationale, a catalogue of observed failure
  modes, and a glossary.
- 70 labs, each with a reading list, the extension point it builds on, an eval command and
  checkpoint questions, ordered by a curriculum (`./slop curriculum` and the Curriculum screen)
  and a learning path in five levels and five tracks ([START-HERE.md](../START-HERE.md),
  [learning-path.md](learning-path.md)), with reference solution notes for
  many of them. Labs 39 to 42 (embedding models, incremental indexing, conversations, span
  citations) build on hooks in the code and the `conversations` eval dataset; labs 43 to 45
  (a fine-tuned embedder, text-to-SQL over your own runs, a feedback data flywheel) on the
  embedding provider registry, the analytics database and the answer log. Labs 46 to 63
  build on the eval harness, the guards, the settings for vector configs and the answer
  prompt, and the earlier labs' work: fine-tuning the grader and a guard classifier, DPO from
  feedback, documents beyond Markdown, inference serving, record and replay, sandboxed code
  execution, a browsing tool, vector index tuning, an A2A agent, multimodal retrieval,
  automated red-teaming, prompt optimization, multi-vector and learned sparse retrieval, chunk
  context, reasoning-mode control, a tool-calling benchmark and MCP tool poisoning. Labs 64 to
  70 add error analysis, tokens, sampling and logprobs, an agent loop written by hand,
  structural prompt-injection defences, a capstone on a corpus of your own as Level 4, agentic
  search without an index and permission-aware retrieval.
- A first-hour walkthrough, sixteen debugging exercises (a patch, a bug report and a check),
  thirteen code-review exercises with planted problems (the last one opened by a coding agent),
  and six system-design exercises. An AGENTS.md for coding assistants, kept runnable by its own
  test.
- A hand-written screener question bank grounded in the field guide and the labs, a cookbook of
  step-by-step recipes for extending the code, and a CLI reference ([cli.md](cli.md)) generated
  from the CLI itself.

### Testing and quality

- Unit and API tests that fake every model and refuse network access, run in parallel
  (`make test`, and `make test-fast` without the slow ones), smoke tests against a real Ollama,
  browser end-to-end tests, and an accessibility audit of every web screen (`make a11y`).
- Property-based tests (Hypothesis) for chunking, quotes, redaction, retrieval metrics,
  intervals, the VRAM estimate, experiment records, the engines and the screener graph,
  including crash-and-resume at every node.
- Docs tests that hold every page to the code: cited paths and symbols, documented commands and
  make targets, links and anchors, solution notes, the CLI reference, cookbook recipes,
  glossary pointers and verdict footnotes. `make coverage`, `make docs-check` and
  `make release-check`.
- Mutation testing of the framework-neutral core, one module at a time under a memory cap
  (`make mutate`, [mutation-testing.md](mutation-testing.md)).

### Containers and CI

- A non-root container image and a compose stack with Qdrant and Phoenix, every port published
  on 127.0.0.1, Ollama staying on the host ([deploying.md](deploying.md)).
- GitHub Actions running lint and the unit suite on every push and pull request, and checking
  that the image builds and `slop doctor` reports cleanly inside it.

### Repository

- [Contributing guide](CONTRIBUTING.md) and [security policy](SECURITY.md).
