# Field guide

Each page covers one technology this codebase exercises: the concept in plain terms, exactly
where and how it's used here (file paths and real calls), the trade-offs against the usual
alternatives, gotchas actually hit while building it, the mistakes made in this repository's
own history, how to debug it (which command, log record, span or eval column shows the
problem), what changes in production, and a set of questions you should be able to answer,
with short answers, after reading the page and the code it points at.

If you have not used the tools yet, start with [../first-hour.md](../first-hour.md): a one-hour
walkthrough of the CLI and the web app that ends with your first measured lab result.

Every `slop` command, with its options, exit codes and the settings it reads, is in the
[command-line reference](../cli.md); the pages below link to the commands that show each concept
at work.

- [RAG and vector databases](rag-and-vector-databases.md): chunking, hybrid dense/sparse
  retrieval, Qdrant embedded vs. server, reciprocal rank fusion, the retrieval mistakes made
  here, and how to read `./slop search`, the retrieval span and the retrieval-only eval.
  - [Vector index tuning](rag-and-vector-databases.md#vector-index-tuning)
  - [Multimodal retrieval](rag-and-vector-databases.md#multimodal-retrieval)
  - [Multi-vector and learned sparse retrieval](rag-and-vector-databases.md#multi-vector-and-learned-sparse-retrieval)
  - [Chunk context: contextual retrieval, late chunking and RAPTOR](rag-and-vector-databases.md#chunk-context-contextual-retrieval-late-chunking-and-raptor)
  - [Graded relevance, nDCG and choosing a reranker](rag-and-vector-databases.md#graded-relevance-ndcg-and-choosing-a-reranker)
- [LangChain](langchain.md): LCEL runnables, `create_agent` and middleware, the agent-loop and
  output-mode mistakes made here, and what a cloud provider changes.
- [LangGraph](langgraph.md): the corrective-RAG `StateGraph`, and the mock screener's
  `interrupt()`-based, checkpointed session graph; replay, thread-id and checkpointer mistakes,
  and the checkpointer as the scaling decision.
- [PydanticAI](pydantic-ai.md): typed agents, dependency injection, output validators; the
  mistakes made here, how to debug a run, and what changes with a cloud provider.
- [Google ADK](google-adk.md): the `Agent`, native callbacks, and the 2.x graph Workflow
  runtime; the mistakes made here, how to read a run, and what changes in production.
- [Framework comparison](framework-comparison.md): LangChain, LangGraph, PydanticAI and
  Google ADK side by side as used here, from state and human-in-the-loop to retries, fakes,
  deployment and what each does when the model misbehaves, every cell pointing at the code.
- [Framework verdicts](framework-verdicts.md): what LangChain and `create_agent`, LangGraph,
  PydanticAI and Google ADK each got right and wrong here: where each shone and where it fought
  the engine, what it cost in calls and latency, how it failed on a small model, when to pick it
  and three things to know before production, every claim footnoted to a quote, metric or commit.
- [Design rationale](../design-rationale.md): why each major part of the project is built the
  way it is, with the alternatives, the trade-off and the code that shows it.
- [Cookbook](../cookbook.md): short, tested recipes for extending the project (engines, datasets,
  evaluators, guardrail checks, screener topics and styles, labs, exercises, web screens, commands,
  settings, model tags and providers), each with the files to touch, an example, the test that
  proves it and the pitfalls.
- [Structured output validation](structured-output.md): getting a schema-valid object out of
  a model, why that alone is never enough, the output modes that failed on a local model, and
  the verdicts and eval columns that show it.
- [LLM evals](evals.md): golden and red-team datasets, retrieval metrics, the LLM judge, how
  to read a report, how to calibrate one, the mistakes made here, and evals as a CI gate.
  - [How eval cases are reviewed](evals.md#how-eval-cases-are-reviewed)
  - [Record-and-replay tests for model calls](evals.md#record-and-replay-tests-for-model-calls)
- [Error analysis](error-analysis.md): reading a random sample of answers, open and axial
  coding into a failure taxonomy, counting categories with intervals, choosing between a
  fix and a new evaluator, test-retest and model-labeller agreement with Cohen's kappa, and
  the sample and annotation-sheet commands that support it.
- [Failure modes seen in the evals](failure-modes.md): unfounded citations, paraphrased
  quotes, wrong refusals both ways, skipped tool calls, malformed output, judge optimism,
  injection misses, over-blocking, multi-hop retrieval misses and latency outliers, each with a
  real case from the recorded runs, how often it showed up, what pushes back and the lab that
  works on it.
- [Guardrails and AI safety](guardrails-and-safety.md): input, context and output checks
  across every engine's native hook points, a real supply-chain lesson, the mistakes made
  here, and what a production guard layer adds.
  - [Automated red-teaming](guardrails-and-safety.md#automated-red-teaming)
- [Permission-aware retrieval](permission-aware-retrieval.md): who may read what in a shared
  index, the access list carried in every chunk's payload, pre-filtering against
  post-filtering, failing closed when no user reaches the retriever, the caches, memory,
  expansions, logs and citations that leak around a correct filter, and how to measure a leak
  per path.
- [Supply chain and governance](supply-chain-and-governance.md): what a lock's hashes protect
  against and which install commands enforce them, auditing the locked versions, `.pth` files
  that run at interpreter start, actions and images pinned by digest, pickle against
  safetensors and GGUF, model digests and licences, model cards and data sheets, and what the
  EU AI Act, the NIST AI RMF and ISO/IEC 42001 ask of someone who ships an AI application.
- [Security model](../security-model.md): the threat model for the app: what is worth
  protecting, the seven trust boundaries from user input to the browser, the attack each one
  admits with a red-team case or exercise, the mitigation and the code behind it, residual risk,
  and what more users or a public deployment would change.
- [Running local models on a VRAM budget](vram-budget.md): where VRAM goes, how to measure
  it, the knobs for fitting a model inside a fixed budget instead of spilling to CPU, which
  settings reach which API path, the estimator mistakes made here and how to spot them, and
  what replaces the budget with a cloud provider.
- [Tokens, sampling and logprobs](tokens-and-sampling.md): tokenizers and why characters per
  token depend on the text, what a chat template adds to every call, temperature, top-k,
  top-p and seeds and which engine path sends which, logprobs as a confidence and how to check
  its calibration, and the counting and sampling mistakes that skew a comparison.
- [Reasoning models](reasoning-models.md): hybrid, thinking-only and non-thinking models, the
  four thinking controls (flag, soft switch, level, token budget) and how each framework path
  sends them, where the thinking and its cost show up in results, eval rows and spans, the
  traps measured on a small Qwen3 (output caps, temperature, the soft switch, token counts
  that hide thinking), and when thinking pays.
- [The serving layer](serving-layer.md): how the web app wraps the engines, SSE progress,
  the job queue that keeps model work inside the VRAM budget, why Compare runs
  sequentially, how the app keeps other web pages out (Origin and Host checks), the two
  timeouts and shutdown, and what a login, a second worker or a shared queue would change.
- [Tracing with OpenTelemetry](tracing.md): spans from every engine, the retriever and the
  guardrails through one provider, Phoenix or any OTLP collector, trace ids on eval rows,
  how to read a trace to see where time and tokens go, how to debug the tracing itself, and
  sampling and content capture once real users are involved.
- [Multi-agent orchestration](multi-agent-orchestration.md): supervisor, fan-out and
  hand-off patterns in LangGraph (`Send`, reducers, `Command`) and ADK Workflows (tuple
  fan-out, `JoinNode`), shared state and cost, what the fan-out bought and cost on the
  coverage set, the worker and join mistakes made here, and how to prove a ported graph
  behaves the same.
- [Agent memory](agent-memory.md): session state, checkpointers and stores, what the
  screener persists today and what a long-term store adds, ADK's session and memory
  services, what to keep and what to forget, the store mistakes made here, and recalled
  memory as untrusted input.
- [Human-in-the-loop](human-in-the-loop.md): interrupts, approvals and resumption in every
  framework (LangGraph `interrupt()`, ADK request-input nodes and tool confirmation,
  PydanticAI deferred tools, LangChain middleware), what re-runs on resume, the pause
  mistakes made here, and what approvals need behind several web workers.
- [Tool protocols](tool-protocols.md): how a function becomes a tool schema in each
  framework and what happens to a bad call, MCP servers and clients, A2A, how reliably
  small models call tools and the fallbacks that forces, the mistakes made here, and the
  trajectory set that scores the path.
  - [A2A: delegating to a remote agent](tool-protocols.md#a2a-delegating-to-a-remote-agent)
  - [Benchmarking tool calling](tool-protocols.md#benchmarking-tool-calling)
  - [Many tools: schema budgets, tool search and code mode](tool-protocols.md#many-tools-schema-budgets-tool-search-and-code-mode)
  - [Tool poisoning: hostile servers and the guards for them](tool-protocols.md#tool-poisoning-hostile-servers-and-the-guards-for-them)
  - [Remote MCP: Streamable HTTP and authorization](tool-protocols.md#remote-mcp-streamable-http-and-authorization)
- [The agent loop by hand](agent-loop.md): the loop every agent framework runs, written
  without one against the raw model API: stop conditions, the Chat Completions and Responses
  shapes as Ollama serves them, what a thinking model's reasoning needs between tool calls and
  what each framework sends back, the wire-format mistakes that break a hand-written loop, and
  how to debug one from its requests.
- [Streaming](streaming.md): token and event streams, the `Engine.stream()` hook and the
  job queue's SSE channel, what time to first token is made of, what an output guard can
  check before the answer is complete, the streaming mistakes to avoid, and what proxies,
  disconnects and the OpenAI-compatible shape demand in production.
- [Context engineering](context-engineering.md): fitting retrieval and history into the 8K
  window, what each engine sends and where the agent loops fill up, the sum versus the peak
  of input tokens, trimming, editing and summarizing without losing the quotes the citations
  need, and what prompt caching and larger windows change.
- [Cost and routing](cost-and-routing.md): token accounting per run and per row, the
  committed price table, the guards that exist and the hook for one in tokens or money,
  routing and cascades between local models inside the VRAM budget, and answer caching
  measured on paraphrases and near misses.
- [Judge statistics](judge-statistics.md): bootstrap intervals and paired diffs, how many
  cases a verdict needs, absolute versus pairwise judging, judge bias, robustness and
  re-judging stored runs, the screener's grader, trajectory evals that score the path an
  agent took, and repeated trials: pass@k, pass^k and flaky cases.
- [End-to-end projects on a new corpus](end-to-end-projects.md): one user and one primary
  metric, how big an eval set has to be, answerable, unanswerable and red-team cases with a
  card and provenance, what drafted cases miss and how to measure it, error analysis before
  the change, and a write-up in which every figure names its experiment.
- [Fine-tuning small models](fine-tuning.md): SFT with LoRA and QLoRA, what training memory
  holds and which model sizes fit a 5 GB budget, training data from the screener's graded
  turns, eval rows and the answer log, DPO and KTO from feedback, merging and exporting to GGUF
  for an Ollama tag, and measuring the result with the eval harness.
- [Inference serving](inference-serving.md): prefill and decode, continuous batching, the KV
  cache and PagedAttention, prefix caching, quantization formats and KV-cache options,
  throughput against latency, Ollama, llama.cpp's server and vLLM side by side, and when
  Ollama is enough.
- [Document processing](document-processing.md): getting from PDFs, HTML, tables and scanned
  pages to chunks that retrieve. Covers extraction, layout-aware parsing, OCR, deduplication and
  chunking that survives bad extraction, with numbers measured on this corpus, the loaders and
  chunkers that exist here, and what adding a new format takes.
- [Agent tools and sandboxing](agent-tools-and-sandboxing.md): code-execution and browsing
  tools, the threat model of giving a model those abilities, sandboxes and resource limits from
  a subprocess up to a microVM, SSRF and the local services a tool could reach, what ADK's code
  executors and PydanticAI's fetch tool actually isolate, and the guard points `search_docs`
  already has. Its last section is about the coding agent you work with: instruction files such
  as AGENTS.md, skills and their supply-chain risk, and verifying a generated change with tests
  and evals instead of trusting a green suite.
- [Prompt optimization](prompt-optimization.md): DSPy signatures, modules and adapters, the
  optimizers (BootstrapFewShot, MIPROv2, GEPA) and what a compile costs, metrics built from the
  evals' own scorers, assertions as Refine and BestOfN, what a small local model can absorb
  from a compiled prompt, the `SLOP_ANSWER_PROMPT` hook that runs one through every engine,
  and when hand-tuning wins.
- [Engine walkthroughs](walkthroughs/README.md): one real question traced through each of the
  five engines and the screener graph, step by step: nodes and hooks, the prompt the model saw,
  tool calls, retries, guard verdicts, where the time went and what to change.
- [Explaining the code](../explain.md): `./slop explain path:symbol` explains any function in this
  repository with line-level citations, and `--context` shows which related code it picked and why.
- [Reading the source](reading-the-source/README.md): ordered reading lists into the
  installed LangGraph, LangChain, PydanticAI, Google ADK, pydantic-evals, Qdrant client and
  LiteLLM packages, and into the Ollama clients, OpenTelemetry with the OpenInference
  instrumentors, and FastAPI with Starlette, with what to look for and questions to answer
  after reading.
- [Concepts map](concepts-map.md): job-description terms mapped to the concept, where it
  lives in this repository, and the lab or reading guide that goes further.
- [Glossary](../glossary.md): the terms used across the field guide, labs and code, each
  defined in a sentence or two with a pointer to the page or symbol that shows it.
- [Running in containers, and CI](../deploying.md): the Docker image, the compose stack with
  Qdrant and Phoenix, how the containers reach Ollama on the host, the GitHub Actions
  workflow, and what the setup does not do.

See [`../labs/`](../labs/README.md) for hands-on exercises that build on the extension points
these pages describe, [`../exercises/`](../exercises/README.md) for debugging exercises that
break them in realistic ways, [`../exercises/review/`](../exercises/review/README.md) for
pull requests to review before they break anything, and
[`../exercises/design/`](../exercises/design/README.md) for system-design exercises that start
from a blank page and a set of constraints.

For an order to read all of this in, see the [learning path](../learning-path.md): four
levels, optional tracks by interest after Level 1, and a time estimate on every page and lab.
