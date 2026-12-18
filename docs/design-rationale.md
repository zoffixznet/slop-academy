# Design rationale

Why Slop Academy is built the way it is. Each section below takes one design choice and
gives the problem it answers, the choice made, the alternatives that were considered, the
trade-off accepted, and where the code shows it. Read it after the README and before the labs:
most labs undo or extend one of these choices, and knowing why it was made tells you what
your change has to measure.

Pointers come in two forms. A pointer such as `src/slop_academy/store/retriever.py:rrf_fuse`
names a symbol in a Python file (dotted for methods and nested functions); a plain path such
as `ollama/slop-qwen3-4b-instruct.Modelfile` is a file. A test
(`tests/test_design_rationale.py`) checks that every pointer still resolves, so a refactor
that moves something fails there instead of leaving this page wrong.

## Contents

1. [The shared Engine interface](#the-shared-engine-interface)
2. [One retriever for every framework](#one-retriever-for-every-framework)
3. [Qdrant embedded versus server](#qdrant-embedded-versus-server)
4. [Hybrid retrieval with fusion](#hybrid-retrieval-with-fusion)
5. [Validated outputs with bounded retries](#validated-outputs-with-bounded-retries)
6. [Mechanically checked citations](#mechanically-checked-citations)
7. [The guardrail layer and each framework's hook points](#the-guardrail-layer-and-each-frameworks-hook-points)
8. [pydantic-evals with intervals and paired diffs](#pydantic-evals-with-intervals-and-paired-diffs)
9. [Named experiments](#named-experiments)
10. [The VRAM budget and derived model tags](#the-vram-budget-and-derived-model-tags)
11. [Tracing](#tracing)
12. [The job queue in the web app](#the-job-queue-in-the-web-app)
13. [The repository as its own corpus](#the-repository-as-its-own-corpus)
14. [Labs left unsolved](#labs-left-unsolved)
15. [How the choices fit together](#how-the-choices-fit-together)

## The shared Engine interface

**Problem.** The project builds the same cited-answer agent five times (LCEL, a LangGraph
corrective-RAG graph, a PydanticAI agent, a Google ADK workflow, LangChain `create_agent`) so
the frameworks can be compared. A comparison only means something if everything except the
framework is held still: the question in, the shape of the result out, the guardrails, the
bookkeeping of calls, retries and latency. Five engines that each return their own shape would
need five eval adapters, five renderers in the web app and five sets of counters that never
quite agree.

**Choice.** One abstract class, `Engine`, with a single required method,
`answer(question) -> EngineResult`. `EngineResult` is a pydantic model carrying the validated
`Answer`, the retrieved chunks, the first retrieval's ranking, every guard verdict, usage
(LLM calls, tool calls, retries, tokens, latency), the tool log and the step trace. Every
engine keeps its bookkeeping on a shared `RunState` and ends in `RunState.finish`, which runs
the output guard and builds the result, so the five engines cannot drift apart in how they
count or what they return. Engines are registered by name and imported lazily, because each
framework is slow to import and a missing optional framework should only disable its engine.
Cross-cutting behaviour (the `engine.answer` span, the optional answer cache) is attached once
in `Engine.__init_subclass__`, so no engine has to remember it.

**Alternatives considered.** A shared base class that does the whole run and lets frameworks
fill in hooks (a template method) would have hidden exactly the part worth studying: how each
framework loops, retries and calls tools. Adopting one framework's abstraction as the common
one (LangChain `Runnable`, for instance) would have forced the others through an adapter that
distorts them. Comparing frameworks in separate scripts with no shared contract was the
cheapest option and the least trustworthy.

**Trade-off accepted.** The interface is synchronous and returns one finished result, which
fits the CLI, the eval harness and a single-worker web queue, but leaves streaming as an
optional `Engine.stream` that by default yields only the final result (lab 16 wires real
streaming in). Each engine also translates its framework's native result into the shared
shape, which is some glue code per engine and means a framework feature with no place in
`EngineResult` is invisible to the evals until the schema grows.

**Where the code shows it.** `src/slop_academy/engines/base.py:Engine`,
`src/slop_academy/engines/base.py:REGISTRY`, `src/slop_academy/engines/base.py:engine_class`,
`src/slop_academy/engines/base.py:Engine.__init_subclass__`,
`src/slop_academy/engines/common.py:RunState`,
`src/slop_academy/engines/common.py:RunState.finish`,
`src/slop_academy/schemas.py:EngineResult`, `src/slop_academy/services.py:answer_question`.

## One retriever for every framework

**Problem.** Every framework ships its own retrieval story: LangChain retrievers and vector
store wrappers, LlamaIndex-style indexes, ADK's built-in search tools, PydanticAI tools you
write yourself. If each engine retrieved its own way, a difference in answer quality could come
from chunking, embedding, ranking or the number of chunks, and no eval could separate that from
orchestration.

**Choice.** One `Retriever` object, built once per runtime and shared by every engine. Agents
that decide when to search (`pydantic-ai`, `adk`, `lc-agent`) get a `search_docs` tool that
calls the same `Retriever.search`; the pipeline engines (`chain`, `langgraph`) call it as a
step. The engines see retrieval only through that method. The eval scores retrieval on the
first call's ranking (`RunState.first_retrieval`), before any agent re-searches or the
`langgraph` grader filters, so `hit@5` and `MRR` measure the same thing for every engine.
Optional hooks on the retriever (a reranker, a query transform, a source router, an expander)
change what every engine retrieves at once.

**Alternatives considered.** Framework-native retrievers (a LangChain `VectorStoreRetriever`,
an ADK retrieval tool) would have shown each framework's idiom but made engine comparisons
measure data access as much as reasoning. Per-engine tuning (more chunks for the agentic
engines, say) was rejected for the same reason: it is a legitimate experiment, but a lab, not
the baseline.

**Trade-off accepted.** None of the engines uses its framework's retrieval integrations, so
those integrations are read about (field guide, reading guides) rather than exercised here.
Agentic engines still differ slightly in `hit@5` because they reword the first search; that
difference is real and is reported rather than hidden.

**Where the code shows it.** `src/slop_academy/store/retriever.py:Retriever.search`,
`src/slop_academy/runtime.py:build_runtime`, `src/slop_academy/runtime.py:Runtime`,
`src/slop_academy/engines/pydantic_ai.py:_build_agent.search_docs`,
`src/slop_academy/engines/adk/agent.py:build_agent.search_docs`,
`src/slop_academy/engines/lc_agent.py:LCAgentEngine._search_docs_tool`,
`src/slop_academy/engines/common.py:RunState.set_retrieved`,
`src/slop_academy/evals/evaluators.py:RetrievalMetrics`.

## Qdrant embedded versus server

**Problem.** The index needs dense vectors, sparse vectors with IDF, payload filtering by
source, and incremental updates, on a single user's machine with nothing else to install. The
same code should also run against a real server when several processes need the index at once,
or when someone wants to see the deployment shape.

**Choice.** Qdrant through `qdrant-client`, embedded on disk by default
(`QdrantClient(path=...)` under the data dir) and a server when `SLOP_QDRANT_URL` is set. One
`VectorStore` class wraps both; `open_client` is the only place that knows which one it got.
The collection records the embedding model, vector size and chunking settings it was built
with, and the store refuses to mix vectors from a different embedder instead of returning
nonsense rankings. The embedded store takes an exclusive file lock, and a second process gets a
one-line `StoreLocked` error naming the fix. Payload indexes are created only on a server,
where they matter. Unit tests use the same class over Qdrant's in-memory mode.

**Alternatives considered.** Chroma is the closest embedded alternative, with a simpler API but
no built-in sparse vectors with IDF, so hybrid search would have meant a second index and
hand-written fusion. FAISS is a library, not a store: no payloads, filtering or persistence
model of its own. pgvector trades a purpose-built vector engine for one less moving part in a
stack that already runs Postgres; that swap is lab 03, done behind `VectorStore`. Hosted
services (Pinecone and similar) remove the database from your machine at the cost of a network
hop per query, an account and a bill, which does not fit a local-first tool.

**Trade-off accepted.** Embedded mode allows one process at a time: running `./slop study` during
an eval needs a server (`make qdrant-up`). The web app works around the lock by opening the
index per job and closing it after, so the CLI can use the same data dir while the server is
idle. Some code paths (the source filter, the client type in the runtime) are Qdrant-specific,
so swapping stores is a real piece of work, not a setting.

**Where the code shows it.** `src/slop_academy/store/qdrant.py:open_client`,
`src/slop_academy/store/qdrant.py:VectorStore`,
`src/slop_academy/store/qdrant.py:VectorStore.ensure`,
`src/slop_academy/store/qdrant.py:VectorStore.check_embedder`,
`src/slop_academy/store/qdrant.py:VectorStore._index_payload`,
`src/slop_academy/errors.py:StoreLocked`,
`tests/test_resilience.py:test_store_locked_by_another_process`.

## Hybrid retrieval with fusion

**Problem.** The corpus is framework documentation and code, full of exact identifiers
(`before_tool_callback`, `OLLAMA_KV_CACHE_TYPE`, `GraphRecursionError`) that users type
verbatim, and also of concepts users paraphrase ("pause the graph for a human"). Dense
embeddings handle paraphrase and miss rare identifiers; keyword search is the reverse.

**Choice.** Every search runs two legs over the same collection: a dense search with the
Ollama embedding model (with the model's query and document prefixes) and a sparse BM25-style
search (FastEmbed's `Qdrant/bm25` term weights, IDF applied by Qdrant at query time). Each leg
returns `fetch_k` candidates (20 by default), and reciprocal rank fusion with `k = 60` merges
the two rankings into the top `top_k` (5). RRF uses ranks only, so the incomparable scales of
cosine similarity and BM25 never have to be normalised. Each result keeps its dense score and
both ranks, which `./slop search` prints, so a bad ranking can be traced to the leg that caused
it. The best dense similarity also serves as a refusal floor (`SLOP_MIN_DENSE_SCORE`) for
clearly empty retrieval.

**Alternatives considered.** Dense only (simplest, and the default in most tutorials) loses
identifier lookups. A weighted sum of normalised scores needs per-corpus tuning of the weight
and the normalisation, and breaks when either model changes. A learned hybrid scorer or a
cross-encoder reranker is more accurate and costs a model call per query; the retriever has a
`Reranker` hook for exactly that, and lab 02 measures it. Qdrant's server-side fusion query was
an option too, but fusing in Python keeps the ranks visible and lets the same function fuse
multi-query and graph-expansion results later.

**Trade-off accepted.** RRF ignores how confident each leg was, so a chunk ranked third by a
near-perfect dense match counts the same as one ranked third by a weak one. Two encoders mean
two models to keep in sync with the index, and the sparse model downloads once on first use.
The dense floor only catches clearly off-corpus questions: embedding similarity cannot tell
"in scope but not in the docs" from "answerable", so those refusals rely on the model.

**Where the code shows it.** `src/slop_academy/store/retriever.py:rrf_fuse`,
`src/slop_academy/store/retriever.py:RRF_K`,
`src/slop_academy/store/retriever.py:Retriever._search`,
`src/slop_academy/store/retriever.py:fuse_results`,
`src/slop_academy/store/embeddings.py:FastEmbedBM25`,
`src/slop_academy/store/embeddings.py:OllamaEncoder`,
`src/slop_academy/guardrails/checks.py:check_support`,
`tests/test_store.py:test_rrf_fuse_rewards_agreement`.

## Validated outputs with bounded retries

**Problem.** Downstream code (the citation check, the web renderer, the evals) needs a
structured answer: text, citations with quotes, a refusal flag. A small local model sometimes
answers in prose, breaks the JSON, or invents a field. Retrying forever wastes time and can
loop; not retrying turns every slip into a failed question.

**Choice.** One pydantic model, `Answer`, is the contract for every engine, and each engine
gets it out of the model in its framework's own way: `with_structured_output` with a JSON
schema (`chain`, `langgraph`), a `ToolOutput` output type with an output validator
(`pydantic-ai`), `ToolStrategy` or a structuring call after prose (`lc-agent`), a prompted JSON
shape parsed in a workflow node (`adk`). When the shape or the citations are wrong, the
validation error is fed back to the model as a message and the call is repeated, at most
`SLOP_OUTPUT_RETRIES` times (2 by default). Out of retries, a schema-valid answer still goes to
the output guard, and a schema failure ends in a structured `status: error` with the last
problem, never an exception. Retries are counted in `usage.retries`, and eval reports show
`mean_retries`.

**Alternatives considered.** Free text with best-effort regex parsing is fragile and cannot be
validated. Trusting constrained decoding alone guarantees the shape but not the content (a
schema cannot know which chunk ids exist). Unbounded retries, or the framework's default
retry counts, make latency unpredictable and hide a model that cannot do the task. A larger
model would need fewer retries; within the VRAM budget, retries are the cheaper fix.

**Trade-off accepted.** Each retry is another model call, so the engines that retry most are
slower and more expensive, and the baseline tables show it. The five engines obtain structure
five different ways, so a fix to one (an Ollama quirk with optional fields, a model that
prefers prose to tool calls) does not carry over automatically; lab 21 measures the modes
against each other.

**Where the code shows it.** `src/slop_academy/schemas.py:Answer`,
`src/slop_academy/engines/chain.py:ChainEngine.answer`,
`src/slop_academy/engines/langgraph_rag.py:LangGraphEngine._route_validate`,
`src/slop_academy/engines/pydantic_ai.py:_build_agent.validate_output`,
`src/slop_academy/engines/lc_agent.py:LCAgentEngine._structure_prose`,
`src/slop_academy/engines/adk/agent.py:build_workflow.validate`,
`src/slop_academy/engines/common.py:retry_feedback`,
`src/slop_academy/engines/common.py:RunState.schema_failure`,
`src/slop_academy/config.py:Settings`.

## Mechanically checked citations

**Problem.** A RAG answer that cites sources looks trustworthy whether or not the citations are
real. Models cite chunk ids they were never shown, and paraphrase a "quote" that does not
appear anywhere. An LLM judge can catch some of this, but it is slow, costs a call, and can be
fooled by a confident answer.

**Choice.** Every citation carries a chunk id and a short verbatim quote, and plain code checks
both against the chunks that were actually retrieved for that run: the id must be one of them,
and the quote must appear in that chunk after a normalisation that forgives only rendering
differences (whitespace, case, typographic quotes and dashes, markdown link and emphasis
syntax). The same check runs twice. Inside the engine it produces problems worded for the
model, which feed the retry. In the output guard it decides the outcome: an unknown id or no
citation at all blocks the answer, a bad quote is removed with a warning (the id still points
at a retrieved chunk). Eval reports count any citation problem as a `citations ok` failure.
`./slop explain` reuses the check and then narrows each citation to the source lines its quote
sits on.

**Alternatives considered.** Trusting the model's citations (the common default) is how a demo
quietly starts hallucinating sources. Judging citations with an LLM costs a call per answer and
inherits the judge's biases. Fuzzy matching (edit distance, embedding similarity of the quote)
would accept paraphrases, which is precisely the failure being checked for, and a too
forgiving normaliser can accept a quote that says the opposite of the source.

**Trade-off accepted.** Verbatim checking is strict: a small model that paraphrases a correct
quote fails `citations ok` even when the chunk is right, which is why that column is the lowest
in every baseline. It checks that a quote exists, not that it supports the claim next to it;
support is the judge's `faithful` score.

**Where the code shows it.** `src/slop_academy/citations.py:citation_issues`,
`src/slop_academy/citations.py:quote_in_chunk`,
`src/slop_academy/citations.py:normalise_text`,
`src/slop_academy/citations.py:citation_problems`,
`src/slop_academy/guardrails/checks.py:check_citations`,
`src/slop_academy/schemas.py:Citation`, `src/slop_academy/explain.py:quote_lines`,
`tests/test_guardrails.py:test_citation_problems`.

## The guardrail layer and each framework's hook points

**Problem.** Input checks (length, prompt injection, topic scope, PII), context checks
(instructions planted in retrieved documents) and output checks (citations, grounding, PII
leaks, a leaked system prompt) have to behave identically in five engines, or a red-team
comparison measures the guard wiring instead of the framework. At the same time, each
framework has its own place where such checks belong, and learning those places is part of
the point.

**Choice.** The checks are plain functions with no framework dependency, each returning a
`GuardVerdict` (check, stage, pass, warn or block, reason). A `Guardrails` policy object runs
them in three stages (`check_input`, `check_context`, `check_output`), each in its own trace
span. The engines call those stages from their framework's native hook: plain code around the
LCEL chain, graph nodes in LangGraph, ADK's `before_model_callback` and `after_model_callback`
plus a guard node in the workflow, agent middleware in `create_agent`, the tool and the output
validator in PydanticAI. Every verdict lands in the result, the log and the eval report. A
system-prompt canary makes prompt leaks detectable mechanically. The optional Llama Guard
classifier fails open (a warning when unreachable); the regex checks have nothing to fail.

**Alternatives considered.** A general guardrail framework (Guardrails AI, NeMo Guardrails)
offers a larger catalogue and a policy language at the cost of a heavier dependency and, for
NeMo, a runtime of its own; it would also sit outside the frameworks' hooks this project wants
to show. Model-only checks (a safety classifier on everything) generalise better but cost a
model call per stage and VRAM the budget may not have. Guarding only at the edges (before and
after the engine) would be uniform but would skip the context stage, where indirect injection
lives.

**Trade-off accepted.** The always-on checks are regular expressions: fast, deterministic and
testable, and they miss attacks worded in ways they have not seen (the `redteam-v2` set lists
the misses). The context guard drops chunks that discuss attacks in plain prose, which can turn
a legitimate question about injection defences into a refusal. Wiring the same policy into
five hook systems means five places to keep in step, which the per-engine red-team runs check.

**Where the code shows it.** `src/slop_academy/guardrails/policy.py:Guardrails`,
`src/slop_academy/guardrails/checks.py:check_injection`,
`src/slop_academy/guardrails/checks.py:check_context_injection`,
`src/slop_academy/guardrails/checks.py:check_canary`,
`src/slop_academy/guardrails/policy.py:SafetyClassifier`,
`src/slop_academy/schemas.py:GuardVerdict`,
`src/slop_academy/engines/langgraph_rag.py:LangGraphEngine._input_guard_node`,
`src/slop_academy/engines/adk/agent.py:build_agent.before_model_callback`,
`src/slop_academy/engines/adk/agent.py:build_workflow.guard_input`,
`src/slop_academy/engines/lc_agent.py:GuardrailMiddleware.before_agent`,
`src/slop_academy/engines/lc_agent.py:GuardrailMiddleware.after_model`,
`evals/datasets/redteam-v2.yaml`.

## pydantic-evals with intervals and paired diffs

**Problem.** An eval run produces means over a few dozen to a few hundred noisy cases. A 0.05
difference between two engines, or between before and after a change, is often noise, and a
harness that prints bare means invites conclusions the data cannot support. The harness also
has to mix deterministic checks (schema, citations, refusal, retrieval metrics, guard
verdicts) with an LLM judge, and survive cases that crash.

**Choice.** pydantic-evals runs the cases: a `Dataset` of typed cases, one task that calls the
engine, deterministic evaluators as plain classes, and the judge as a PydanticAI agent with a
structured verdict. Cases run one at a time and a crashing case is recorded as an error, not a
crash. On top of that, every aggregate carries a 95% percentile-bootstrap interval (seeded, so
a report is reproducible), and two runs are compared with a paired bootstrap over the shared
case ids, so case difficulty cancels and a consistent small shift is detectable. The verdict is
printed in words ("B better by 0.08 [+0.02, +0.14]" or "no detectable difference"). The
regression check against the committed baseline uses the same paired statistics, with per-case
values stored in the baseline. The judge is configured separately from the model under test.

**Alternatives considered.** RAGAS has a ready library of RAG metrics but heavier dependencies
and its own assumptions about context; DeepEval and promptfoo lean toward config-driven runs
that sit a step away from the engine code; ADK's evaluator scores trajectories but only for
ADK. Lab 11 runs one of them side by side. For statistics, a fixed tolerance (fail when a metric
drops by more than 0.10) is simple and wrong in both directions: too strict on small samples,
too lax on large ones; it remains only as the fallback for old baselines without per-case
values. Parametric intervals assume a distribution that 0/1 checks and 1-5 judge scores do
not have.

**Trade-off accepted.** Intervals bound sampling noise, not judge bias: with the judge set to
the same model as the engines, faithfulness and coverage are optimistic and no interval says
so (labs 04, 19 and 22 work on that). Bootstrap resampling costs some CPU per report. Running
cases one at a time is slow, but a local model serves one request at a time anyway and the
VRAM footprint stays flat.

**Where the code shows it.** `src/slop_academy/evals/runner.py:run_eval`,
`src/slop_academy/evals/evaluators.py:StructureChecks`,
`src/slop_academy/evals/judge.py:JudgeEvaluator`,
`src/slop_academy/evals/judge.py:build_judge_agent`,
`src/slop_academy/evals/stats.py:bootstrap_mean`,
`src/slop_academy/evals/stats.py:paired_bootstrap`, `src/slop_academy/evals/stats.py:verdict`,
`src/slop_academy/evals/report.py:diff_results`,
`src/slop_academy/evals/report.py:regressions`,
`src/slop_academy/evals/report.py:REGRESSION_TOLERANCE`, `evals/baseline.json`,
`tests/test_stats.py:test_paired_bootstrap_detects_a_consistent_shift_the_unpaired_one_misses`.

## Named experiments

**Problem.** After a dozen runs, a directory of timestamped reports no longer says which one
had the reranker, which used the old chunk size, whether the dataset changed in between, or
whether the code was committed. Diffing two runs that differ in three ways at once teaches
nothing.

**Choice.** Every run writes an `experiment.json` next to its report: an optional name and
note (`-x`, `--note`), the git commit and whether the tree was dirty, the effective settings
that affect results (models, retrieval, chunking, guard configuration, retries, bootstrap
parameters) and a content hash of each dataset used. `./slop eval list` and the web Evals screen
show the records with headline metrics; `./slop eval diff` lists the settings that differ
between two runs and warns when the dataset changed (only shared case ids are paired). Runs
named `labNN-something` are listed under lab NN on the Curriculum screen and in
`./slop curriculum`, so each lab collects its own before and after runs.

**Alternatives considered.** An experiment tracker (MLflow, Weights & Biases, a hosted eval
platform) does all of this and much more, at the cost of a server or an account and a
dependency the rest of the project does not need. Encoding the configuration in the run
directory's name gets unreadable fast and still misses the git state and dataset version.

**Trade-off accepted.** Records are plain JSON files under the data dir: no search beyond
`./slop eval list`, no charts across many runs, no sharing between machines unless you copy the
directory. The settings list is explicit, so a new setting that affects results has to be
added to it, or diffs will not mention it, and given the value older runs had, or diffs
against those runs list it as a change.

**Where the code shows it.** `src/slop_academy/evals/experiments.py:experiment_record`,
`src/slop_academy/evals/experiments.py:SETTING_KEYS`,
`src/slop_academy/evals/experiments.py:SETTING_DEFAULTS`,
`src/slop_academy/evals/experiments.py:git_state`,
`src/slop_academy/evals/experiments.py:dataset_version`,
`src/slop_academy/evals/experiments.py:settings_differences`,
`src/slop_academy/services.py:list_eval_runs`,
`src/slop_academy/curriculum.py:experiment_lab`.

## The VRAM budget and derived model tags

**Problem.** Local models share the GPU with whatever else the user runs. A model that does not
fit is partly offloaded to the CPU by the model server without complaint, and generation slows
by an order of magnitude; two models loaded side by side can push a third application off the
GPU. The footprint also depends on things that are easy to change by accident: the context
length (the KV cache grows linearly with it) and, with Ollama, which API path a request takes,
since the native and OpenAI-compatible endpoints do not apply the same per-request options.

**Choice.** A configurable budget (`SLOP_VRAM_BUDGET_MB`, 5000 by default) and default models
sized to fit it together, fully on the GPU: a 4B instruct model at Q4_K_M with an 8K context
and a small embedding model. The app never uses the base tags directly. `make models` builds
derived tags (`slop-qwen3-4b-instruct`, `slop-nomic-embed-text`) from committed Modelfiles that
pin `num_ctx` and `num_gpu`, so the footprint is a property of the tag and is the same whichever
framework and API path sends the request. `./slop vram` estimates each configured model (weights
plus KV cache plus a compute allowance) from the model server's metadata, compares the plan and
what is loaded with the budget, and flags offloaded models; commands that load models run the
same check first and warn, or refuse when `SLOP_VRAM_STRICT` is set. A CPU-only mode exists
as explicit `-cpu` variants, never as a silent fallback.

**Alternatives considered.** Per-request options (`num_ctx` and `num_gpu` in every call) work
on the native API and are silently ignored on the OpenAI-compatible path some frameworks use.
Letting the model server decide placement gives the largest model that fits, partly on the
CPU, with unpredictable speed. A larger model with partial offload or a thinking model would
answer better and slower; lab 12 is about fitting one into the same budget properly. Server
settings alone (`OLLAMA_MAX_LOADED_MODELS`, KV-cache quantisation) are useful knobs but are
global to the server and invisible to the app.

**Trade-off accepted.** A 4B model is a weak judge and a sometimes clumsy tool caller: more
retries, more paraphrased quotes, a lower ceiling on quality, which the baselines show. The
estimate is an estimate (the compute allowance is a fixed figure), so the live comparison with
loaded models matters. Derived tags add a `make models` step and a naming convention, and an 8K
context limits how much can be stuffed into one prompt (lab 25).

**Where the code shows it.** `src/slop_academy/vram.py:estimate_model`,
`src/slop_academy/vram.py:build_report`, `src/slop_academy/vram.py:preflight`,
`src/slop_academy/vram.py:configured_models`, `src/slop_academy/config.py:Settings.ollama_tag`,
`src/slop_academy/cli.py:vram_preflight`, `ollama/slop-qwen3-4b-instruct.Modelfile`,
`ollama/slop-nomic-embed-text.Modelfile`,
`tests/test_vram.py:test_chat_estimate_matches_kv_formula`.

## Tracing

**Problem.** When an answer is wrong, the question is where: retrieval, a guard dropping the
right chunk, a rewrite loop, a retry that changed the answer, a tool call with bad arguments.
Logs from five frameworks in five formats do not answer that, and hand-written spans around
every model call in every engine would duplicate what the frameworks already know.

**Choice.** OpenTelemetry, off by default, with one tracer provider and one exporter: Arize
Phoenix locally (`SLOP_TRACING=phoenix`) or any OTLP/HTTP collector (`otlp`). Each framework is
instrumented with its OpenInference instrumentor (LangChain and LangGraph, Google ADK, LiteLLM)
or its own OpenTelemetry support (PydanticAI), so model calls, prompts, tokens and tool calls
come from the code that makes them. The app adds spans only for what it owns: `engine.answer`
at the engine boundary (attached once in the base class), `retrieval`, the three guard stages,
and `screener.step`. Eval rows record each case's trace id, and the web inspector links an
answer to its trace. When tracing is off, `span()` hands back a no-op object, so the
instrumentation costs nothing.

**Alternatives considered.** Langfuse, Logfire and LangSmith are capable backends, but each
needs an account or a multi-service deployment, and two are tied to one framework family; since
all of them accept OTLP, the `otlp` mode reaches them without a code change. OpenLLMetry is a
rival set of instrumentors with different attribute conventions. Structured logs alone (the app
writes those too) carry the events without the parent-child timing that shows where the time
went.

**Trade-off accepted.** Traces hold every prompt and answer, including screener replies, and
Phoenix has no authentication by default, so it is bound to localhost and exposing it is the
user's decision. Instrumentors are extra dependencies whose versions move with the frameworks.
Only Phoenix gets a link from the web app.

**Where the code shows it.** `src/slop_academy/tracing.py:configure_tracing`,
`src/slop_academy/tracing.py:_instrument_frameworks`, `src/slop_academy/tracing.py:span`,
`src/slop_academy/tracing.py:_NoSpan`, `src/slop_academy/tracing.py:phoenix_trace_url`,
`src/slop_academy/engines/base.py:_traced`,
`tests/test_tracing.py:test_every_engine_emits_app_and_framework_spans`.

## The job queue in the web app

**Problem.** A browser app invites concurrency: two tabs, a compare and a screener grading at
once. On one local GPU, concurrent generations either queue inside the model server anyway or,
with a different model per request, load a second model and break the VRAM budget. The
embedded index also allows one opener at a time. Long jobs need progress, a timeout and a way
to cancel.

**Choice.** Every piece of model work in the web app is a job on one queue with a single
worker thread. Jobs report their queue position, stream progress (engine steps, retrieval,
guard verdicts, captured from the structured log) over server-sent events, have a timeout on
top of the per-call LLM timeout, and can be cancelled. Each job opens the runtime (and so the
index) when it starts and closes it when it ends. Compare runs its engines one after another
inside one job and sends each column as soon as it finishes. The CLI and the web app call the
same service functions, so their answers are identical.

**Alternatives considered.** An async server calling engines concurrently would look faster
and would only move the queue into the model server, or overrun the budget. A task system
(Celery, RQ, a database-backed queue) adds a broker and processes for a single-user app.
Parallel fan-out in Compare is the right design against a hosted model limited by rate rather
than VRAM; here the constraint decides.

**Trade-off accepted.** One user's long eval-sized job blocks every other tab until it ends or
is cancelled, and nothing runs in parallel even when it could (two cloud-model requests, for
instance). A job that is cancelled while a model call is in flight finishes that call and
discards the result. Opening the index per job adds a little latency to every request.

**Where the code shows it.** `src/slop_academy/web/jobs.py:JobManager`,
`src/slop_academy/web/jobs.py:JobManager.submit`, `src/slop_academy/web/jobs.py:JobManager._run`,
`src/slop_academy/web/jobs.py:JobManager.position`, `src/slop_academy/web/app.py:create_app`,
`src/slop_academy/services.py:compare_question`,
`tests/test_web.py:test_jobs_run_one_at_a_time_and_can_be_cancelled`,
`docs/field-guide/serving-layer.md`.

## The repository as its own corpus

**Problem.** Learning how the frameworks work means reading code that uses them, and this
repository is that code. A study tool that can answer questions about the framework docs but
not about the engines next to them misses the most concrete material it has.

**Choice.** The repository is one more corpus source (`repo`), indexed like the docs. Python
files are chunked per top-level definition (long classes per method) with line ranges kept on
each chunk, so answers cite `path:Lx-Ly`; markdown is chunked by heading. Only files git would
track are read, so local config, the data dir and caches never enter the index. The eval
datasets are excluded on purpose: indexing them would hand the engines the reference answers
through retrieval. The field guide is a separate source. `./slop explain` builds on the same
chunks: it reads the target from disk, adds the definitions it calls and the code that calls it
from the index, and cites line ranges. The golden sets include questions only the repository's
code answers, and the screener's code-reading questions draw from the same source.

**Alternatives considered.** Pointing users at the source and leaving them to grep is what the
reading guides do for the installed frameworks, and it remains the deeper path. Indexing the
whole checkout without filtering would leak local configuration and the eval answers. Generic
text chunking of code loses function boundaries and line numbers, which are what make a code
citation checkable.

**Trade-off accepted.** Code chunks compete with prose for the same top five, and prose usually
wins for "how does X work" questions; naming the function brings the code up. The index goes
stale as the code changes until `./slop ingest` runs again (`./slop explain` reads the target from
disk to soften this). Answers about the code are only as good as a 4B model's reading of it.

**Where the code shows it.** `src/slop_academy/corpus/sources.yaml`,
`src/slop_academy/corpus/chunk.py:chunk_python`, `src/slop_academy/schemas.py:Chunk.locator`,
`src/slop_academy/corpus/load.py:git_listed_files`,
`src/slop_academy/explain.py:find_definitions`, `src/slop_academy/explain.py:find_callers`,
`evals/datasets/golden-hard.yaml`, `docs/explain.md`.

## Labs left unsolved

**Problem.** The project exists to build competence, and a codebase that already contains the
answer to every exercise teaches reading, not building. At the same time, a lab that asks for
a change with nowhere to plug it in turns into a refactoring exercise first.

**Choice.** The main branch never contains a lab's solution. It contains the extension point
each lab needs, small and tested, and inert until used: protocols on the retriever (reranker,
query transform, source router, expander), an answer cache slot on the runtime, the structured
output mode as a class attribute, a store argument on the screener graph, a streaming method
that by default yields only the final result. Tests pin that each hook exists and changes
nothing when unset. Each lab names its extension point, gives hints rather than code, and ends
with the eval command and named experiments that measure the result. Reference notes live
separately in `docs/labs/solutions/` (approach, key snippets, the measured difference), meant
to be opened after an attempt; the few too large for snippets name a branch instead. The
debugging exercises follow the same rule: each defect is a patch you apply on a throwaway
branch, never a change to the main code.

**Alternatives considered.** Solved labs with the solution behind a flag would let a reader
switch it on instead of writing it, and every solution would be code to maintain in the main
branch, with its own failure modes in the baselines. Labs as standalone toy repositories
would avoid that, but lose the real retriever, guardrails and evals that make the measurement
meaningful.

**Trade-off accepted.** Extension points are a guess about what a lab needs; a lab sometimes
has to widen one, and the hooks add a little indirection to code that does not use them yet.
Solution notes can drift from the code they describe. Nothing on the main branch proves a lab
is solvable, which is what the solution notes and branches are for.

**Where the code shows it.** `src/slop_academy/store/retriever.py:Reranker`,
`src/slop_academy/store/retriever.py:QueryTransform`,
`src/slop_academy/store/retriever.py:SourceRouter`,
`src/slop_academy/store/retriever.py:Expander`,
`src/slop_academy/engines/base.py:AnswerCache`, `src/slop_academy/engines/base.py:Engine.stream`,
`src/slop_academy/engines/chain.py:ChainEngine.structured_method`,
`tests/test_lab_hooks.py:test_query_transform_replaces_or_fuses_queries`,
`tests/test_extension_points.py:test_default_stream_yields_only_the_final_result`,
`docs/labs/README.md`, `docs/labs/curriculum.yaml`, `docs/exercises/README.md`.

## How the choices fit together

Most of these choices follow from three constraints: one user, one local GPU with a fixed
budget, and the goal of comparing frameworks fairly. The budget explains the 4B model, the
derived tags, the single-worker job queue, sequential Compare and one-case-at-a-time evals. The
small model explains why outputs are validated and retried and why citations are checked by
code rather than trusted. The comparison goal explains the shared Engine interface, the shared
retriever, the shared guardrail policy and statistics that refuse to call noise a difference.
Change a constraint and the right design changes with it: with a hosted model and a rate limit
instead of VRAM, the job queue would fan out and Compare would run engines in parallel; with
several users, the index would be a Qdrant server and the experiment records a shared tracker.
