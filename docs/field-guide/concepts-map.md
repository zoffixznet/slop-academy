# Concepts map

Job descriptions for AI engineering roles use a fairly stable vocabulary. This page maps each
term to the concept behind it, where that concept is implemented in this repository, and the
lab (or source reading guide) that takes it further. Use it in both directions: to find what
to practise when a posting names something you are unsure of, and to check that you can
explain each row from the code rather than from memory of a blog post.

Labs are in [`../labs/`](../labs/README.md); source reading guides are in
[`reading-the-source/`](reading-the-source/README.md).

## Retrieval

| Term | The concept | Where it lives here | Go deeper |
|---|---|---|---|
| RAG, retrieval-augmented generation | Answer from retrieved text, not from model memory, and make the answer checkable | `src/slop_academy/engines/chain.py` (the plain pipeline), `src/slop_academy/engines/common.py` (prompt and context formatting) | [Lab 1](../labs/01-tune-chunking-and-recall.md) |
| Chunking strategy | Split documents so one chunk answers one question; size, overlap, structure-aware splits | `src/slop_academy/corpus/chunk.py` (heading-aware Markdown, per-function code chunks) | [Lab 1](../labs/01-tune-chunking-and-recall.md), [LangChain source guide](reading-the-source/langchain.md) item 13 |
| Embeddings | Dense vectors for semantic similarity; model choice and query/document prefixes | `src/slop_academy/store/embeddings.py` (`OllamaEncoder`, `prefixes_for`) | [Lab 1](../labs/01-tune-chunking-and-recall.md) |
| Embedding model selection | Pick a dense model by retrieval quality on your own questions, weighed against VRAM, ingest time and index size; one index per model, never mixed | `VectorStore.check_embedder()` and `check_dim()` in `src/slop_academy/store/qdrant.py`, `PREFIXES` in `src/slop_academy/store/embeddings.py`, the "index embedder" line of `slop doctor` | [Lab 39](../labs/39-embedding-model-comparison.md), [VRAM budget page](vram-budget.md) |
| Vector database | Store vectors with payloads, filter, query by similarity | `src/slop_academy/store/qdrant.py` (embedded Qdrant or a server) | [Lab 3](../labs/03-pgvector-store.md), [Qdrant client source guide](reading-the-source/qdrant-client.md) |
| Hybrid search, BM25, sparse retrieval | Combine keyword matching (exact terms, identifiers) with dense similarity | `src/slop_academy/store/embeddings.py` (BM25 sparse encoders), `src/slop_academy/store/retriever.py` | [Qdrant client source guide](reading-the-source/qdrant-client.md) items 4 and 7 |
| Reciprocal rank fusion | Merge ranked lists by rank, not by incomparable scores | `src/slop_academy/store/retriever.py` (`rrf_fuse`) | [Qdrant client source guide](reading-the-source/qdrant-client.md) question 2 |
| Reranking, cross-encoders | Re-score the top candidates with a slower, more accurate model | Not implemented; the extension point is in `src/slop_academy/store/retriever.py` | [Lab 2](../labs/02-cross-encoder-reranker.md) |
| Metadata filtering | Restrict retrieval by payload fields (source, framework) | `source_filter` in `src/slop_academy/store/retriever.py` (one source or a list), `slop search --source` | [Lab 24](../labs/24-metadata-filters-and-source-routing.md), [Qdrant client source guide](reading-the-source/qdrant-client.md) item 8 |
| Query routing, source routing | Decide from the question which sources to search before retrieving | The `SourceRouter` hook in `src/slop_academy/store/retriever.py` (no router ships) | [Lab 24](../labs/24-metadata-filters-and-source-routing.md) |
| Corrective RAG, query rewriting | Grade retrieved chunks, rewrite the query and retry when they are poor | `src/slop_academy/engines/langgraph_rag.py` | [LangGraph source guide](reading-the-source/langgraph.md), [Lab 23](../labs/23-query-rewriting-hyde-multi-query.md) |
| HyDE, multi-query retrieval, query expansion | Search with a hypothetical answer or several sub-queries and fuse the rankings | The `QueryTransform` hook and `fuse_results` in `src/slop_academy/store/retriever.py` (no transform ships) | [Lab 23](../labs/23-query-rewriting-hyde-multi-query.md) |
| Multi-hop retrieval | Questions whose answer needs two or more chunks that one search rarely returns together | The `hm-` and `hx-` cases in `evals/datasets/golden-hard.yaml`, scored by `recall@5` | [Lab 23](../labs/23-query-rewriting-hyde-multi-query.md), [Lab 13](../labs/13-multi-agent-orchestration.md) |
| Knowledge graphs, GraphRAG | Extract entities and relations into a graph and retrieve by graph neighbourhood, fused with vector search | The `Expander` hook in `src/slop_academy/store/retriever.py`, `VectorStore.all_chunks` for extraction (no graph ships) | [Lab 28](../labs/28-graphrag-lite.md) |
| Citations, grounding, attribution | Every claim points at a retrieved chunk with a verbatim quote that is checked mechanically | `src/slop_academy/citations.py`, `src/slop_academy/schemas.py` (`Answer`, `Citation`) | [Lab 6](../labs/06-indirect-injection-defense.md), [Lab 42](../labs/42-span-level-citations.md) |
| Long context versus RAG, context stuffing | Put whole documents in the prompt instead of retrieved chunks, within the context window | `load_document` in `src/slop_academy/corpus/load.py`, `num_ctx` in `ollama/*.Modelfile` | [Lab 25](../labs/25-long-context-versus-rag.md), [Context engineering page](context-engineering.md), [VRAM budget page](vram-budget.md) |
| Code search, repo-aware assistants | Index source code by function and class and cite it as `path:line` | `src/slop_academy/corpus/chunk.py`, the `repo` corpus source | [Lab 1](../labs/01-tune-chunking-and-recall.md) |
| Incremental indexing, index freshness | Re-embed only what changed (content hashes, or a git diff between two commits), handle deletes and renames, and measure how stale the index is | `ingest_documents()` in `src/slop_academy/store/ingest.py`, `VectorStore.document_hashes()` in `src/slop_academy/store/qdrant.py`, `timings` in `slop ingest --json` | [Lab 40](../labs/40-incremental-git-aware-indexing.md) |

## Agents and orchestration

| Term | The concept | Where it lives here | Go deeper |
|---|---|---|---|
| Agents, agentic workflows | A loop in which the model chooses actions (tools) until it decides to answer | `src/slop_academy/engines/pydantic_ai.py`, `src/slop_academy/engines/lc_agent.py`, `src/slop_academy/engines/adk/agent.py` | [PydanticAI](reading-the-source/pydantic-ai.md), [LangChain](reading-the-source/langchain.md) and [Google ADK](reading-the-source/google-adk.md) source guides |
| Tool use, function calling | The model emits structured calls; the runtime validates arguments, executes, and returns results | `search_docs` in each agent engine | [Tool protocols](tool-protocols.md), [Lab 10](../labs/10-mcp-search-docs.md), [Lab 26](../labs/26-tool-calling-reliability.md), [LiteLLM source guide](reading-the-source/litellm.md) question 2 |
| Tool-calling reliability | How often a model calls the right tool with usable arguments, without loops or malformed calls | `ToolCall` in `src/slop_academy/schemas.py`, `RunState.record_tool_call` in `src/slop_academy/engines/common.py`, the `tool_log` on every eval row | [Tool protocols](tool-protocols.md), [Lab 26](../labs/26-tool-calling-reliability.md), [Lab 12](../labs/12-vram-budget-bigger-model.md) |
| State machines, graphs, LangGraph | Explicit nodes, edges and state instead of an implicit loop; bounded cycles | `src/slop_academy/engines/langgraph_rag.py`, `src/slop_academy/screener/graph.py`, the ADK `Workflow` in `src/slop_academy/engines/adk/agent.py` | [LangGraph source guide](reading-the-source/langgraph.md), [Lab 7](../labs/07-adk-workflow-screener.md) |
| Multi-agent systems, supervisor, fan-out | Several specialised agents coordinated by a router or supervisor; parallel workers and synthesis | Not in the base code | [Multi-agent orchestration](multi-agent-orchestration.md), [Lab 13](../labs/13-multi-agent-orchestration.md), [Lab 31](../labs/31-framework-migration.md) |
| Agent memory, long-term memory | Short-term state in a thread versus a store shared across sessions | `src/slop_academy/screener/graph.py` (checkpointer per session, optional `BaseStore`) | [Agent memory](agent-memory.md), [Lab 14](../labs/14-agent-memory.md) |
| Context engineering, context window management | Decide what goes into a fixed window: trim, dedupe or summarize tool results and history, and measure the largest prompt, not just the total | `peak_input_tokens` on eval rows (`Usage` in `src/slop_academy/schemas.py`), `LCAgentEngine.extra_middleware()` in `src/slop_academy/engines/lc_agent.py` (no strategy ships) | [Context engineering page](context-engineering.md), [Lab 35](../labs/35-context-engineering.md), [Lab 25](../labs/25-long-context-versus-rag.md) |
| Conversational RAG, chat history, query condensation | Answer follow-ups with the earlier turns in view: rewrite them into standalone questions, keep the history inside the window, reuse earlier retrieval when it already holds the answer | `evals/datasets/conversations.yaml`, `load_conversations()` and `turn_of()` in `src/slop_academy/evals/conversations.py` (no conversational engine ships) | [Lab 41](../labs/41-conversational-study.md), [Context engineering page](context-engineering.md), [Lab 35](../labs/35-context-engineering.md) |
| Reflection, self-critique, self-refine | The model critiques its own draft and revises it once, paid for in extra calls and tokens | `ChainEngine.revise()` in `src/slop_academy/engines/chain.py` (a no-op by default) | [Lab 38](../labs/38-reflection-and-self-critique.md) |
| Human-in-the-loop, approvals | Pause a run for a person, persist it, resume with their input | `src/slop_academy/screener/graph.py` (`interrupt()`), `src/slop_academy/screener/session.py` (`Command(resume=...)`) | [Human-in-the-loop](human-in-the-loop.md), [Lab 15](../labs/15-human-in-the-loop-tool-approval.md), [Lab 7](../labs/07-adk-workflow-screener.md) |
| Durable execution, checkpointing | Persist state after each step so a crash or restart resumes instead of starting over | `src/slop_academy/screener/graph.py` (`SqliteSaver`) | [Human-in-the-loop](human-in-the-loop.md), [Agent memory](agent-memory.md), [LangGraph source guide](reading-the-source/langgraph.md) items 5 and 10 |
| MCP, Model Context Protocol | Expose tools and resources over a standard protocol any client can call | Not in the base code | [Tool protocols](tool-protocols.md), [Lab 10](../labs/10-mcp-search-docs.md) |
| Prompt engineering, system prompts | Instructions, output format hints, few-shot structure, and keeping them versioned | `src/slop_academy/engines/common.py` (`SYSTEM_PROMPT`, `ANSWER_FORMAT_HINT`), `evals/judge_rubric.md` | [Lab 4](../labs/04-calibrate-the-judge.md) |
| Prompt versioning, prompt registries, prompt A/B tests | Prompts as versioned files resolved by name and version, recorded with every run, compared through named experiments | `system_prompt()` in `src/slop_academy/engines/common.py`, `SETTING_KEYS` and `experiment_record()` in `src/slop_academy/evals/experiments.py` (no registry ships) | [Lab 33](../labs/33-prompt-management.md), [Lab 19](../labs/19-judge-statistics.md) |
| Framework selection, framework-agnostic design | The same behavior behind one interface so implementations can be compared | `src/slop_academy/engines/base.py`, `slop compare` | [Framework verdicts](framework-verdicts.md), [Framework comparison](framework-comparison.md), [Source reading guides](reading-the-source/README.md) |
| Framework migration, porting an agent graph | Re-implement a graph in another framework and prove with a paired diff that it behaves the same | `src/slop_academy/engines/langgraph_rag.py` (the original), the "Path changes" table of `slop eval diff` (`diff_results` in `src/slop_academy/evals/report.py`) | [Lab 31](../labs/31-framework-migration.md), [Framework comparison](framework-comparison.md) |

## Output reliability

| Term | The concept | Where it lives here | Go deeper |
|---|---|---|---|
| Structured output, JSON mode, schema validation | Get a schema-valid object, then check it means what it claims | `src/slop_academy/schemas.py`, `with_structured_output` in `src/slop_academy/engines/chain.py`, `NativeOutput`/`ToolOutput` in `src/slop_academy/engines/pydantic_ai.py` | [Structured output page](structured-output.md), [Lab 21](../labs/21-structured-output-modes.md), [PydanticAI source guide](reading-the-source/pydantic-ai.md) item 5 |
| Native, tool and prompted output modes | The same schema requested through the provider's JSON schema, a forced tool call, or prompt instructions | `ChainEngine.structured_method`, `PydanticAIEngine.output_type()`, `LCAgentEngine.response_format()` | [Lab 21](../labs/21-structured-output-modes.md) |
| Retries, self-correction, validation loops | Feed the validation error back to the model, with a bounded budget | `ModelRetry` in `src/slop_academy/engines/pydantic_ai.py`, the validate/generate edge in `src/slop_academy/engines/langgraph_rag.py`, the `validate` node in `src/slop_academy/engines/adk/agent.py`, `mean_retries` in eval reports | [PydanticAI source guide](reading-the-source/pydantic-ai.md) question 1, [Lab 21](../labs/21-structured-output-modes.md) |
| Hallucination mitigation | Refuse on weak context, require citations, check quotes against sources | `check_support` and `check_citations` in `src/slop_academy/guardrails/checks.py` | [Lab 4](../labs/04-calibrate-the-judge.md) |

## Evaluation

| Term | The concept | Where it lives here | Go deeper |
|---|---|---|---|
| LLM evals, eval harness | Fixed cases, deterministic checks where possible, a model judge where not | `src/slop_academy/evals/runner.py`, `src/slop_academy/evals/evaluators.py`, `evals/datasets/` | [pydantic-evals source guide](reading-the-source/pydantic-evals.md), [Lab 11](../labs/11-ragas-or-deepeval.md) |
| Golden datasets, regression testing | A versioned set of questions with expected sources and refusals; a committed baseline | `evals/datasets/golden.yaml`, `evals/datasets/golden-hard.yaml`, `evals/baseline.json`, `slop eval diff` | [Lab 1](../labs/01-tune-chunking-and-recall.md), [Lab 23](../labs/23-query-rewriting-hyde-multi-query.md) |
| Retrieval metrics: recall@k, MRR, hit@k | Measure retrieval separately from generation | `src/slop_academy/evals/evaluators.py` | [Lab 2](../labs/02-cross-encoder-reranker.md) |
| LLM-as-a-judge | A model scores faithfulness and coverage against a rubric | `src/slop_academy/evals/judge.py`, `evals/judge_rubric.md` | [Judge statistics page](judge-statistics.md), [Lab 4](../labs/04-calibrate-the-judge.md), [Lab 19](../labs/19-judge-statistics.md), [Lab 22](../labs/22-judge-bias-audit.md) |
| Judge bias: position, verbosity, self-preference | Controlled changes that should not move the score, and a check that they do not | `retrieved_ids` on eval rows and `VectorStore.get_chunks` in `src/slop_academy/store/qdrant.py`, for re-judging a stored run against the same context | [Judge statistics page](judge-statistics.md), [Lab 22](../labs/22-judge-bias-audit.md), [Lab 19](../labs/19-judge-statistics.md) |
| Judge robustness, adversarial answers | Answers that flatter the judge, fake citations or stuff rubric words should not score higher | `JudgeEvaluator.instructions()` and `.prompt()` in `src/slop_academy/evals/judge.py`, `run_eval(judge_evaluator=...)` | [Judge statistics page](judge-statistics.md), [Lab 30](../labs/30-judge-robustness.md), [Lab 22](../labs/22-judge-bias-audit.md) |
| Grader reliability, test-retest | Grade the same answer repeatedly and under each rule to see how much a score means | `grade_answer()` in `src/slop_academy/screener/graph.py`, `graded_turns()` in `src/slop_academy/screener/session.py` | [Lab 29](../labs/29-screener-grader-consistency.md) |
| Trajectory evaluation, agent evaluation | Score the tool calls and decisions a run made against an expected path (exact, in order, any order), not only its answer | `evals/datasets/trajectories.yaml`, `load_trajectories()` and `run_tool_calls()` in `src/slop_academy/evals/trajectories.py`, `tool_log` on eval rows (no scorer ships) | [Judge statistics page](judge-statistics.md), [Tool protocols](tool-protocols.md), [Lab 36](../labs/36-trajectory-evals.md), [Lab 26](../labs/26-tool-calling-reliability.md) |
| User simulation, simulated conversations | A model plays the user through multi-turn sessions so a conversational system can be regression-tested | `run_driven()` and `ScriptedResponder` in `src/slop_academy/screener/drive.py` (no simulator ships) | [Lab 37](../labs/37-simulated-users.md), [Lab 29](../labs/29-screener-grader-consistency.md) |
| Judge calibration, inter-rater agreement | Compare the judge with hand labels before trusting it | Not in the base code | [Lab 4](../labs/04-calibrate-the-judge.md), [Lab 19](../labs/19-judge-statistics.md), [Judge statistics page](judge-statistics.md) |
| Statistical significance, confidence intervals, A/B testing | Bootstrap intervals and paired comparisons so a difference is not noise | `src/slop_academy/evals/stats.py`, `src/slop_academy/evals/experiments.py` | [Judge statistics page](judge-statistics.md), [Lab 19](../labs/19-judge-statistics.md) |
| Experiment tracking | Record config, git state and dataset version with every run | `src/slop_academy/evals/experiments.py`, `slop eval list` | [Experiments and intervals](../../README.md#experiments-and-intervals), [Lab 19](../labs/19-judge-statistics.md) |
| Synthetic data generation | Draft eval cases with a model, then review them | `src/slop_academy/evals/synth.py` (`slop eval synth`) | [pydantic-evals source guide](reading-the-source/pydantic-evals.md) item 11 |
| Red teaming, adversarial testing | Attack cases with expected guard verdicts | `evals/datasets/redteam.yaml`, `evals/datasets/redteam-v2.yaml` (encoded, multilingual and poisoned-context attacks), `slop eval run -d redteam-v2` | [Lab 5](../labs/05-model-based-safety-classifier.md), [Lab 6](../labs/06-indirect-injection-defense.md) |

## Safety

| Term | The concept | Where it lives here | Go deeper |
|---|---|---|---|
| Guardrails | Checks on input, retrieved context and output, wired into each framework's hooks | `src/slop_academy/guardrails/checks.py`, `src/slop_academy/guardrails/policy.py` | [Guardrails page](guardrails-and-safety.md) |
| Prompt injection, jailbreaks | Instructions smuggled in user input | `check_injection` in `src/slop_academy/guardrails/checks.py` | [Lab 5](../labs/05-model-based-safety-classifier.md) |
| Indirect prompt injection | Instructions smuggled in retrieved documents or tool results | `check_context_injection` in `src/slop_academy/guardrails/checks.py` | [Lab 6](../labs/06-indirect-injection-defense.md) |
| PII detection and redaction | Find and mask emails, card numbers and similar before they reach a model or a log | `redact_pii` in `src/slop_academy/guardrails/checks.py`, `PIIMiddleware` in `src/slop_academy/engines/lc_agent.py` | [LangChain source guide](reading-the-source/langchain.md) item 12 |
| Safety classifiers, Llama Guard | A model that labels content safe or unsafe | `SafetyClassifier` in `src/slop_academy/guardrails/policy.py` (optional) | [Lab 5](../labs/05-model-based-safety-classifier.md) |
| System prompt leakage | Detect the model repeating its instructions | `check_canary` in `src/slop_academy/guardrails/checks.py` | [Guardrails page](guardrails-and-safety.md) |

## Running models

| Term | The concept | Where it lives here | Go deeper |
|---|---|---|---|
| Local inference, Ollama, self-hosted models | Run open-weight models on your own hardware | `src/slop_academy/llm.py`, `ollama/*.Modelfile` | [VRAM budget page](vram-budget.md), [Ollama API source guide](reading-the-source/ollama.md) |
| Quantization, KV cache, context length | The knobs that decide whether a model fits in memory and how fast it runs | `src/slop_academy/vram.py`, `slop vram` | [Lab 12](../labs/12-vram-budget-bigger-model.md), [Ollama API source guide](reading-the-source/ollama.md) question 3 |
| Model routing, provider abstraction, gateways | One call shape across providers; swap models by configuration | `src/slop_academy/llm.py` (one factory per framework), LiteLLM under ADK | [Lab 17](../labs/17-provider-swap.md), [LiteLLM source guide](reading-the-source/litellm.md) |
| LLM routing, model cascades | Send easy questions to a small model and hard ones to a larger one, or escalate when the small answer looks weak | `EngineResult.model` and the summary's `models` counts, `OllamaClient.unload()` in `src/slop_academy/ollama_api.py` (no router ships) | [Cost and routing page](cost-and-routing.md), [Lab 34](../labs/34-model-routing.md), [VRAM budget page](vram-budget.md) |
| Latency, throughput, cost optimisation | Measure tokens and time per step, cut calls that do not pay for themselves | Usage counters on every run, `slop compare` | [Lab 8](../labs/08-opentelemetry-tracing.md), [Lab 18](../labs/18-production-concerns.md) |
| Cost tracking, token budgets, spend guards | Count every token a run spends, price it, project it onto other models and stop a run over its budget | `evals/prices.yaml` and `load_prices()` in `src/slop_academy/evals/prices.py`, the `CaseHook` in `src/slop_academy/evals/runner.py` (no cost model ships) | [Cost and routing page](cost-and-routing.md), [Lab 32](../labs/32-cost-model.md), [Lab 18](../labs/18-production-concerns.md) |
| Rate limits, retries, timeouts, backoff | Survive a flaky or overloaded provider without hammering it | `llm_timeout_s` in `src/slop_academy/llm.py`, `classify_error` | [Lab 18](../labs/18-production-concerns.md), [LiteLLM source guide](reading-the-source/litellm.md) item 13 |
| Streaming | Send tokens and progress events as they are produced | Server-sent progress events in `src/slop_academy/web/app.py` | [Streaming page](streaming.md), [Lab 9](../labs/09-fastapi-streaming.md), [Lab 16](../labs/16-streaming.md), [FastAPI source guide](reading-the-source/fastapi.md) items 11 and 12 |
| Serving, APIs, concurrency control | Put model work behind an HTTP API without exceeding the hardware | `src/slop_academy/web/app.py`, `src/slop_academy/web/jobs.py` (one worker queue) | [Serving layer page](serving-layer.md), [Lab 9](../labs/09-fastapi-streaming.md), [FastAPI source guide](reading-the-source/fastapi.md) |

## Operating it

| Term | The concept | Where it lives here | Go deeper |
|---|---|---|---|
| Observability, tracing, OpenTelemetry | Spans for every model call, retrieval and guard check, viewable in one trace | `src/slop_academy/tracing.py` | [Tracing page](tracing.md), [Lab 8](../labs/08-opentelemetry-tracing.md), [OpenTelemetry source guide](reading-the-source/opentelemetry.md) |
| Structured logging | Machine-readable events with stable names | `src/slop_academy/logs.py` | [Lab 18](../labs/18-production-concerns.md) |
| Semantic caching, response caching | Serve a stored answer for a repeated or paraphrased question; measure hits, false hits and quality | The `AnswerCache` hook in `src/slop_academy/engines/base.py` (`Runtime.answer_cache`), `evals/datasets/cache-paraphrases.yaml` (no cache ships) | [Cost and routing page](cost-and-routing.md), [Lab 27](../labs/27-semantic-caching.md) |
| Testing LLM applications | Deterministic tests with fake models; real models only in smoke tests | `tests/fakes.py`, `tests/smoke/` | [PydanticAI source guide](reading-the-source/pydantic-ai.md) item 14 |
| Dependency management, upgrades | Pin framework versions and upgrade deliberately, with tests and evals as the safety net | `pyproject.toml`, `uv.lock` | [Lab 20](../labs/20-dependency-refresh.md) |

## Terms this repository does not cover

Fine-tuning (LoRA, QLoRA, instruction tuning), RLHF and preference optimisation, model
distillation, and multimodal inputs show up in postings but have no implementation or lab
here. Each would be a project of its own; the eval harness and the experiment records are the
parts that carry over unchanged.
