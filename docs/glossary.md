# Glossary

The terms the field guide, the labs, the exercises and the code use, each with a short
definition and a pointer to the page or the code that shows it. A pointer in the form
`path:Symbol` names a function, class, method or setting in that file (dotted for a method or a
nested function); open it with your editor or with `./slop explain`. For the job-description
vocabulary mapped to labs, see the [concepts map](field-guide/concepts-map.md); for an order
to read everything in, the [learning path](learning-path.md).

## A

- **A2A (Agent2Agent protocol)**: An open protocol for one agent to call another agent as a
  remote service, with a published card describing what it can do. Where MCP connects a model
  to tools, A2A connects agents to agents. See [tool protocols](field-guide/tool-protocols.md).
- **Absolute scoring**: A judge scores one answer at a time against a rubric, producing a
  number that can be averaged and compared with a baseline. It drifts more between judges than
  pairwise scoring does. See [judge statistics](field-guide/judge-statistics.md).
- **ADK (Google Agent Development Kit)**: Google's agent framework, used here through an
  `Agent` with native callbacks inside a 2.x graph `Workflow`, with local models reached through
  LiteLLM. See [Google ADK](field-guide/google-adk.md), `src/slop_academy/engines/adk/agent.py:build_agent`.
- **`adk web`**: ADK's own development UI, which runs an agent and shows its events, state and
  tool calls. This repository exposes its study agent to it. See
  [Google ADK](field-guide/google-adk.md#adk-web), `src/slop_academy/engines/adk/web/slop_study/agent.py:_build_root_agent`.
- **Agent**: A loop in which the model decides which tool to call next and when to stop and
  answer, as opposed to a fixed pipeline. See `src/slop_academy/engines/pydantic_ai.py:_build_agent`,
  [walkthrough: pydantic-ai](field-guide/walkthroughs/pydantic-ai.md).
- **Agent memory**: What an agent keeps between turns (session state, a checkpointed thread)
  and between sessions (a long-term store). See [agent memory](field-guide/agent-memory.md).
- **Answer**: The structured object every engine must produce: prose, a list of citations and
  a `refused` flag, with no defaults so schema-constrained decoding cannot skip a field. See
  `src/slop_academy/schemas.py:Answer`.
- **Answer cache**: The extension point in front of generation: when the runtime has one, every
  engine asks it before running and stores the result after a miss. None ships; lab 27 adds one.
  See `src/slop_academy/engines/base.py:AnswerCache`, [lab 27](labs/27-semantic-caching.md).
- **Assertion (eval)**: A pass-or-fail check on one case, such as "refused when it should
  have", averaged into a pass rate. See `src/slop_academy/evals/evaluators.py:RefusalCorrect`.

## B

- **Baseline**: The committed reference results per engine, dataset and case count that a new
  run is compared with. Its key includes the case count and any non-default top-k, so only like
  is compared with like. See `evals/baseline.json`, `src/slop_academy/evals/report.py:baseline_key`.
- **BM25**: A keyword-relevance score from term frequency, inverse document frequency and
  document length. It is the sparse half of hybrid retrieval here, with Qdrant applying the IDF
  at query time. See `src/slop_academy/store/embeddings.py:FastEmbedBM25`.
- **Bootstrap interval**: A confidence interval made by resampling the per-case values with
  replacement many times and taking percentiles of the resampled means. Seeded, so the same run
  always reports the same interval. See `src/slop_academy/evals/stats.py:bootstrap_mean`.
- **Budget guard**: A check that stops a run before it spends more tokens or money than a
  limit allows. The hook for one is the eval runner's case hook; lab 32 writes it. See
  [cost and routing](field-guide/cost-and-routing.md), [lab 32](labs/32-cost-model.md).

## C

- **Calibration (confidence)**: How well a confidence score matches how often it is right: of
  the decisions made with confidence 0.8, a calibrated model gets about 80% right. A
  reliability table shows it bin by bin. See [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#the-concept), [lab 65](labs/65-tokens-sampling-logprobs.md).
- **Callback (ADK)**: A function ADK calls before or after a model call or a tool call, which
  can inspect, rewrite or short-circuit it. The guardrails use them as their hook points in the
  `adk` engine. See `src/slop_academy/engines/adk/agent.py:build_agent.before_model_callback`.
- **Canary**: A marker string planted in the system prompt; finding it in the output means the
  model leaked its instructions. See `src/slop_academy/guardrails/checks.py:check_canary`.
- **Case hook**: The extension point that runs code around every case of an eval run, such as
  a budget guard, a progress meter or a per-case log. See `src/slop_academy/evals/runner.py:CaseHook`.
- **Chat template**: The model's layout for a conversation: the server renders the messages,
  the system prompt and any tool definitions into one string with special tokens around each
  turn. Those tokens count against the context window like any others. See
  [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#the-concept), `src/slop_academy/ollama_api.py:OllamaClient.generate`.
- **Checkpointer**: The LangGraph component that saves graph state after every step under a
  thread id, so a run can pause and resume or be replayed. The screener uses a SQLite one. See
  `src/slop_academy/screener/graph.py:build_graph`, [LangGraph](field-guide/langgraph.md).
- **Chunk**: One indexed piece of a document, with its source, path, heading path and, for
  code, its line range. See `src/slop_academy/schemas.py:Chunk`.
- **Chunk id**: A stable id derived from the source, path, heading and content, so an unchanged
  chunk keeps its id across re-ingests and citations stay valid. See
  `src/slop_academy/corpus/chunk.py:chunk_id`.
- **Chunk overlap**: How many characters of one Markdown chunk are repeated at the start of the
  next, so a sentence cut at a boundary is still whole somewhere. See
  `src/slop_academy/config.py:Settings.chunk_overlap`, [lab 01](labs/01-tune-chunking-and-recall.md).
- **Chunk size**: The upper bound on a chunk's length in characters. It trades precision (small
  chunks) against context (large ones) and is the first knob lab 01 turns. See
  `src/slop_academy/config.py:Settings.chunk_size`.
- **Chunking**: Splitting documents into retrievable pieces: by heading for Markdown, by
  definition for Python and by size for everything else. See
  `src/slop_academy/corpus/chunk.py:chunk_document`, [RAG and vector databases](field-guide/rag-and-vector-databases.md#corpus-and-chunking).
- **Citation**: A pointer from an answer to a retrieved chunk, with a short quote copied
  verbatim from it. See `src/slop_academy/schemas.py:Citation`.
- **Citation check**: The mechanical test that every cited id was retrieved and every quote
  appears in its chunk after normalisation. Problems are fed back to the model on a retry. See
  `src/slop_academy/citations.py:citation_problems`, `src/slop_academy/guardrails/checks.py:check_citations`.
- **Code-aware chunking**: Chunking Python by structure: the module docstring and imports as
  one chunk, each top-level function or class as another, long classes split by method. Each
  chunk keeps its qualified name and line range. See `src/slop_academy/corpus/chunk.py:chunk_python`.
- **Code-reading question**: A screener question about a real function in this repository,
  graded against the code itself. See [the mock screener](screener.md#code-reading).
- **Collection**: Qdrant's unit of storage: the vectors, payloads and indexes for one corpus,
  plus the embedder and chunking settings it was built with. See
  `src/slop_academy/store/qdrant.py:VectorStore.ensure`.
- **`Command(resume=...)`**: How a paused LangGraph run is continued: the value passed becomes
  the return value of the `interrupt()` call that paused it. See
  `src/slop_academy/screener/session.py:ScreenerSession.answer`, [human-in-the-loop](field-guide/human-in-the-loop.md).
- **Compare**: Running several engines (and optionally several chat models) on the same
  questions side by side, one at a time. See `src/slop_academy/services.py:compare_question`.
- **Confidence interval**: A range around a measured mean that says how far the true value
  could plausibly be from it given the sample size. Reports show it as `mean [lo, hi]`. See
  `src/slop_academy/evals/stats.py:Interval`, [LLM evals](field-guide/evals.md#reading-mean-lo-hi).
- **Context engineering**: Deciding what goes into a fixed context window (retrieved chunks,
  history, tool results) and in what form: trimmed, deduplicated or summarized. See
  [context engineering](field-guide/context-engineering.md), [lab 35](labs/35-context-engineering.md).
- **Context guard**: The guardrail stage that inspects retrieved chunks and drops those that
  carry instructions aimed at the model. See `src/slop_academy/engines/common.py:RunState.set_retrieved`,
  `src/slop_academy/guardrails/policy.py:Guardrails.check_context`.
- **Context window**: The number of tokens a model can attend to in one call, prompt and
  answer together. Here it is set by `num_ctx` in the Modelfiles and is 8K by default. See
  [context engineering](field-guide/context-engineering.md), `ollama/slop-qwen3-4b-instruct.Modelfile`.
- **Corpus source**: One documentation set in the manifest: a git repository at a ref, or a
  local directory with globs to include, plus the format to clean it as. See
  `src/slop_academy/corpus/manifest.py:Source`.
- **Corrective RAG**: A RAG loop that grades the retrieved chunks and rewrites the query and
  searches again when they are poor, before generating. See
  `src/slop_academy/engines/langgraph_rag.py:LangGraphEngine`, [walkthrough: langgraph](field-guide/walkthroughs/langgraph.md).
- **Coverage (judge metric)**: The share of a case's key points that the judge finds in the
  answer. See `src/slop_academy/evals/judge.py:KeyPointCheck`.
- **Cross-encoder**: A model that reads the query and one candidate together and scores their
  relevance; slower than an embedding comparison, more accurate, and used to rerank a short
  list. See `src/slop_academy/store/retriever.py:Reranker`, [lab 02](labs/02-cross-encoder-reranker.md).
- **Curriculum**: The labs in a recommended order, grouped into levels and optional tracks, with
  a time estimate, your status on each and the experiments named after it. See `docs/labs/curriculum.yaml`,
  `src/slop_academy/curriculum.py:load`.

## D

- **Dataset card**: The comment block at the top of a dataset file: where the cases came from,
  counts by kind, and known misses. See `evals/datasets/redteam-v2.yaml`.
- **Dataset version**: A short content hash of a dataset file plus its case count, stored with
  each run so results from different versions of a set are never mixed. See
  `src/slop_academy/evals/experiments.py:dataset_version`.
- **Debugging exercise**: A patch that plants one realistic defect, a user's bug report, and a
  check that fails until the defect is fixed. See [debugging exercises](exercises/README.md).
- **Deferred tools**: PydanticAI's mechanism for a tool call that the run does not execute
  itself: the run stops and returns the call for a person or another system to approve or
  answer. See [human-in-the-loop](field-guide/human-in-the-loop.md).
- **Dense retrieval**: Finding chunks by the similarity of their embedding vectors to the
  query's, which matches meaning rather than exact words. See
  `src/slop_academy/store/qdrant.py:VectorStore.dense_search`.
- **Dependency injection (PydanticAI deps)**: Passing run-time objects (the retriever, the run
  state) to tools and validators through a typed `deps` object instead of globals. See
  `src/slop_academy/engines/pydantic_ai.py:Deps`.
- **Derived model tag**: An Ollama model created from a committed Modelfile that pins
  `num_ctx` and GPU placement on top of a base model, so every load has the same footprint. See
  `ollama/slop-qwen3-4b-instruct.Modelfile`, [design rationale](design-rationale.md#the-vram-budget-and-derived-model-tags).
- **Design exercise**: A system-design prompt with explicit constraints, in the style of a
  design interview, with a worked solution note. See [design exercises](exercises/design/README.md).
- **Difficulty level**: The screener's basic, intermediate or advanced setting. In auto mode
  each topic moves up after consecutive strong scores and down after consecutive weak ones. See
  `src/slop_academy/screener/progress.py:next_level`, [the mock screener](screener.md#difficulty).
- **Doctor**: The health check for Ollama, the configured models, the vector store and the data
  dir, one line per check, each marked required or optional. See `src/slop_academy/doctor.py:run_checks`.

## E

- **Embedded Qdrant**: Qdrant running inside the Python process on local files, with no
  server; the default here, with a server URL as the alternative. See
  `src/slop_academy/store/qdrant.py:open_client`, [design rationale](design-rationale.md#qdrant-embedded-versus-server).
- **Embedding**: A vector that represents a text's meaning, produced by an embedding model, so
  that similar texts land close together. See `src/slop_academy/store/embeddings.py:OllamaEncoder`.
- **Embedding prefixes**: Fixed strings some embedding models expect before a query and before
  a document, such as `search_query: ` for nomic-embed-text. Leaving them out quietly lowers
  recall. See `src/slop_academy/store/embeddings.py:prefixes_for`.
- **Engine**: One implementation of question answering behind the shared interface: `chain`,
  `langgraph`, `pydantic-ai`, `adk` and `lc-agent`. See `src/slop_academy/engines/base.py:Engine`,
  [design rationale](design-rationale.md#the-shared-engine-interface).
- **Engine registry**: The map from engine name to its class, imported lazily because every
  framework is slow to import. See `src/slop_academy/engines/base.py:REGISTRY`.
- **EngineResult**: What every engine returns: status, the answer, the retrieved chunks, guard
  verdicts, usage, the tool log, the step trace and the trace id. See
  `src/slop_academy/schemas.py:EngineResult`.
- **Error analysis**: Reading a random sample of real outputs, noting what went wrong in each,
  grouping the notes into failure categories and counting them, so the fixes and evals you
  build follow from the failures you have. See `src/slop_academy/evals/annotations.py:build_sheet`,
  [error analysis](field-guide/error-analysis.md), [lab 64](labs/64-error-analysis.md).
- **Error mapping**: Turning framework and HTTP exceptions into a small set of user-facing
  errors with a one-line message and a fix. See `src/slop_academy/llm.py:classify_error`,
  `src/slop_academy/errors.py:SlopError`.
- **Eval run**: One engine over one dataset, scored by evaluators and written as JSON and
  Markdown reports with per-case rows. See `src/slop_academy/evals/runner.py:run_eval`.
- **Expander**: The extension point that adds one more ranked list for a query (graph
  neighbours, for instance), fused with the hybrid results. See
  `src/slop_academy/store/retriever.py:Expander`, [lab 28](labs/28-graphrag-lite.md).
- **Expected calibration error (ECE)**: The average gap between confidence and accuracy over
  confidence bins, weighted by how many decisions fall in each bin; 0 means perfectly
  calibrated. See [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#the-concept), [lab 65](labs/65-tokens-sampling-logprobs.md).
- **Expected source**: The path, and optionally the heading or symbol, that a golden case's
  answer must come from; retrieval metrics count matches against it. See
  `src/slop_academy/evals/datasets.py:ExpectedSource`.
- **Experiment history**: Every named run over time, grouped by dataset and engine, against the
  committed baseline; `./slop eval history` and the Experiments screen show it. See
  `src/slop_academy/evals/history.py:build_history`.
- **Experiment record**: What is stored with a named run: name, note, timestamp, git commit
  and dirty flag, the effective settings and the dataset version. See
  `src/slop_academy/evals/experiments.py:experiment_record`.

## F

- **Failure mode**: A recurring way an LLM application goes wrong, such as an unfounded
  citation or a refusal when an answer existed. See [failure modes](field-guide/failure-modes.md).
- **Faithfulness**: The judge's score for whether every claim in an answer is supported by the
  retrieved context, normalised to 0 to 1. See `src/slop_academy/evals/judge.py:JudgeEvaluator`.
- **Fake model**: A stand-in for a chat or embedding model that returns scripted output, so
  unit tests run without Ollama or a network. See `tests/fakes.py`.
- **Fan-out**: Running several workers in parallel on parts of a task and merging their
  results, as with LangGraph's `Send` or a tuple of nodes in an ADK Workflow. See
  [multi-agent orchestration](field-guide/multi-agent-orchestration.md).
- **Fetch k**: How many candidates each half of hybrid search returns before fusion cuts the
  list to top-k. See `src/slop_academy/config.py:Settings.fetch_k`.
- **First retrieval**: The retriever's own ranking for an engine's first search, before any
  merge or grading; the retrieval metrics score it so every engine is measured the same way.
  See `src/slop_academy/evals/evaluators.py:ranked_sources`.
- **Flaky case**: An eval case whose repeated trials disagree, some passing and some failing.
  Its flake rate is the chance that two of its trials disagree; the share of cases seen to flip
  grows with the number of trials, so it is reported with that number. See
  [judge statistics](field-guide/judge-statistics.md#repeated-trials-passk-passk-and-flaky-cases).
- **Follow-up question**: An optional probing question the screener's grader asks after a
  graded answer; the reply is folded into that question's grade. See
  `src/slop_academy/schemas.py:Grade`.
- **Framework comparison**: LangChain, LangGraph, PydanticAI and Google ADK side by side, row
  by row, as this repository uses them. See [framework comparison](field-guide/framework-comparison.md).

## G

- **golden-hard**: The harder golden set: multi-hop, cross-framework, code-only and
  unanswerable questions. See `evals/datasets/golden-hard.yaml`.
- **Golden set**: The versioned questions with expected sources, key points and refusal
  expectations that the answer quality is measured on. See `evals/datasets/golden.yaml`,
  `src/slop_academy/evals/datasets.py:GoldenCase`.
- **Grade**: The screener grader's structured verdict: a quote from the answer for each
  covered rubric point, covered and missed rubric points by number, a 0 to 5 score, feedback,
  a model answer and citations. A covered point whose quote is not in the answer is moved to
  missed. See `src/slop_academy/schemas.py:Grade`.
- **Grader**: The screener step that grades one answer against its rubric and documents; calling
  it again with the same input is a test-retest. See `src/slop_academy/screener/graph.py:grade_answer`.
- **GraphRAG**: Extracting entities and relations into a graph and retrieving by graph
  neighbourhood, usually fused with vector search. See [lab 28](labs/28-graphrag-lite.md),
  `src/slop_academy/store/qdrant.py:VectorStore.all_chunks`.
- **Greedy decoding**: Always taking the most likely next token, which is what temperature 0
  means. It is the usual choice for grading, extraction and anything with a schema. See
  [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#trade-offs-and-alternatives).
- **Guard model**: An optional small safety-classifier model (Llama Guard) that labels input
  safe or unsafe, loaded only if it fits the VRAM budget. See
  `src/slop_academy/guardrails/policy.py:SafetyClassifier`.
- **Guard verdict**: One check's result at one stage: pass, warn or block, with a reason. See
  `src/slop_academy/schemas.py:GuardVerdict`.
- **Guardrails**: Checks on the input, the retrieved context and the output, wired into each
  framework's own hook points. See `src/slop_academy/guardrails/policy.py:Guardrails`,
  [guardrails and AI safety](field-guide/guardrails-and-safety.md).

## H

- **Hallucination**: An answer, or part of one, that the sources do not support. Here it is
  held back by refusing on weak retrieval, requiring citations and checking quotes. See
  `src/slop_academy/guardrails/checks.py:check_support`.
- **Heading path**: A chunk's position in its document as `H1 > H2 > H3` (or a qualified name
  for code), embedded with the chunk text so short chunks keep their context. See
  `src/slop_academy/store/ingest.py:_embed_text`.
- **hit@k**: Whether any of the top k retrieved chunks matches an expected source, averaged
  over cases. See `src/slop_academy/evals/evaluators.py:RetrievalMetrics`.
- **Human-in-the-loop**: Pausing a run for a person's input or approval, persisting it, and
  resuming with what they said. See [human-in-the-loop](field-guide/human-in-the-loop.md),
  [lab 15](labs/15-human-in-the-loop-tool-approval.md).
- **Hybrid retrieval**: Running dense and sparse search for the same query and fusing the two
  rankings, so both meaning and exact names (identifiers, flags) match. See
  `src/slop_academy/store/retriever.py:Retriever.search`, [design rationale](design-rationale.md#hybrid-retrieval-with-fusion).
- **HyDE (hypothetical document embeddings)**: Searching with an answer the model drafted
  instead of the question, since a draft answer looks more like the documents. See
  `src/slop_academy/store/retriever.py:QueryTransform`, [lab 23](labs/23-query-rewriting-hyde-multi-query.md).

## I

- **Indirect prompt injection**: Instructions aimed at the model that arrive in retrieved
  documents or tool results rather than in the user's message. See
  `src/slop_academy/guardrails/checks.py:check_context_injection`, [lab 06](labs/06-indirect-injection-defense.md).
- **Ingest**: Loading the fetched documents, chunking them, embedding the chunks and syncing
  the collection; unchanged chunks are not re-embedded. See
  `src/slop_academy/store/ingest.py:ingest_documents`.
- **Input guard**: The guardrail stage that checks the question before any retrieval or model
  call: length, shape, injection, topic and PII. See
  `src/slop_academy/guardrails/policy.py:Guardrails.check_input`.
- **Instrumentor**: An OpenInference package that wraps a framework's calls so they emit
  OpenTelemetry spans without changes to the application code. See
  `src/slop_academy/tracing.py:_instrument_frameworks`, [OpenTelemetry reading guide](field-guide/reading-the-source/opentelemetry.md).
- **`interrupt()`**: LangGraph's call that pauses a graph inside a node and hands a value to
  the caller; the run resumes from the checkpoint with `Command(resume=...)`. See
  `src/slop_academy/screener/graph.py:_build_graph_def.ask`, [LangGraph](field-guide/langgraph.md).

## J

- **Job queue**: The web app's single worker that runs model work one job at a time, so
  concurrent requests cannot push the GPU past its VRAM budget. See
  `src/slop_academy/web/jobs.py:JobManager`, [the serving layer](field-guide/serving-layer.md#the-job-lock-and-the-vram-budget).
- **Judge (LLM-as-a-judge)**: A model that scores answers against a rubric, for the qualities
  no string check can measure. See `src/slop_academy/evals/judge.py:JudgeEvaluator`,
  [LLM evals](field-guide/evals.md#the-llm-judge).
- **Judge bias**: A systematic lean in a judge's scores that has nothing to do with quality:
  favouring the first answer, longer answers or its own model's answers. See
  [judge statistics](field-guide/judge-statistics.md), [lab 22](labs/22-judge-bias-audit.md).
- **Judge calibration**: Checking a judge's scores against your own hand labels before trusting
  it, and adjusting the rubric until they agree. See
  [LLM evals](field-guide/evals.md#calibrating-against-hand-labels), [lab 04](labs/04-calibrate-the-judge.md).
- **Judge failure**: A case the judge could not score (bad key, quota, network, a verdict that
  never validated), recorded as an error with one line instead of crashing the run. See
  `src/slop_academy/evals/judge.py:JudgeError`.
- **Judge robustness**: How well a judge resists answers written to fool it: flattery, fake
  citations, confident wrong claims, rubric keywords. See [lab 30](labs/30-judge-robustness.md),
  `src/slop_academy/evals/judge.py:build_judge_agent`.
- **Judge rubric**: The judge's instructions: what faithfulness and coverage mean and how to
  score them. See `evals/judge_rubric.md`, `src/slop_academy/evals/judge.py:load_rubric`.

## K

- **keep_alive**: How long Ollama keeps a model loaded after its last request; short values free
  VRAM for other applications sooner. See `src/slop_academy/config.py:Settings.ollama_keep_alive`,
  [the Ollama reading guide](field-guide/reading-the-source/ollama.md).
- **Key points**: The facts a golden case says a good answer must contain, which the judge
  checks one by one for coverage. See `src/slop_academy/evals/judge.py:KeyPointCheck`.
- **KV cache**: The keys and values a model keeps for every token in its context, growing
  linearly with `num_ctx`; usually the part of a VRAM estimate people forget. See
  `src/slop_academy/vram.py:estimate_model`, [VRAM budget](field-guide/vram-budget.md#where-vram-actually-goes).
- **KV cache type**: The precision the KV cache is stored in (f16, q8_0, q4_0), an Ollama server
  setting; quantised types halve or quarter it. See `src/slop_academy/vram.py:kv_bytes_per_element`.

## L

- **LangChain**: The framework of chat-model wrappers, runnables and the `create_agent` loop
  with middleware; used by the `chain` and `lc-agent` engines. See [LangChain](field-guide/langchain.md).
- **LangGraph**: LangChain's graph runtime: explicit state, nodes, conditional edges and
  checkpointing. It runs the corrective-RAG engine and the screener. See [LangGraph](field-guide/langgraph.md).
- **LCEL (LangChain Expression Language)**: Composing runnables with `|` into a pipeline that
  can be invoked, streamed and batched the same way. See `src/slop_academy/engines/chain.py:ChainEngine`,
  [walkthrough: chain](field-guide/walkthroughs/chain.md).
- **LiteLLM**: A library that gives many model providers one OpenAI-style call shape; ADK uses
  it to reach Ollama. See `src/slop_academy/llm.py:adk_model`, [LiteLLM reading guide](field-guide/reading-the-source/litellm.md).
- **Locator**: How a chunk is shown in a citation: the path, or `path:L12-L40` for a chunk with
  a line range. See `src/slop_academy/schemas.py:Chunk.locator`.
- **Logprob (log probability)**: The natural log of the probability the model gave a token.
  Ollama returns one per generated token and, with `top_logprobs`, the likeliest alternatives
  at each position. See `src/slop_academy/ollama_api.py:TokenLogprob`, [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#the-concept).
- **Long context versus RAG**: Putting whole documents in the prompt instead of retrieved
  chunks, which is simpler but bounded by the context window and slower. See
  [lab 25](labs/25-long-context-versus-rag.md), `src/slop_academy/corpus/load.py:load_document`.
- **Luhn check**: The checksum card numbers satisfy, used to tell a card number from any other
  long digit run before redacting it. See `src/slop_academy/guardrails/checks.py:luhn_ok`.

## M

- **MCP (Model Context Protocol)**: A standard protocol for exposing tools, resources and
  prompts to any client that speaks it, over stdio or HTTP. See
  [tool protocols](field-guide/tool-protocols.md), [lab 10](labs/10-mcp-search-docs.md).
- **Metadata filter**: A condition on chunk payload fields (here the source) applied inside
  the vector search, so results come only from the matching documents. See
  `src/slop_academy/store/retriever.py:source_filter`, [lab 24](labs/24-metadata-filters-and-source-routing.md).
- **Middleware (LangChain agents)**: Hooks around `create_agent`'s loop (before the agent,
  around each model call, after it) where guardrails, limits and PII handling plug in. See
  `src/slop_academy/engines/lc_agent.py:GuardrailMiddleware`, `src/slop_academy/engines/lc_agent.py:LCAgentEngine.extra_middleware`.
- **Minimum dense score (refusal floor)**: The best dense similarity a search must reach for an
  answer to stand; below it the output guard blocks anything but a refusal. See
  `src/slop_academy/config.py:Settings.min_dense_score`, `src/slop_academy/store/retriever.py:Retriever.max_dense_score`.
- **Model profile (PydanticAI)**: PydanticAI's per-model description of what a model supports
  (tool calls, JSON schema output), chosen by model name. Derived tags are mapped back to their
  base model so the right profile is picked. See `src/slop_academy/llm.py:profile_model_name`.
- **Model routing**: Choosing a model per question, such as a small one for easy questions and
  a larger one for hard ones, or escalating when an answer looks weak. See
  [cost and routing](field-guide/cost-and-routing.md), [lab 34](labs/34-model-routing.md).
- **Modelfile**: Ollama's recipe for a model: the base weights plus parameters such as
  `num_ctx` and `num_gpu`. See `ollama/slop-qwen3-4b-instruct.Modelfile`, `ollama/README.md`.
- **MRR (mean reciprocal rank)**: The average of one over the rank of the first relevant chunk,
  zero when none was found; it rewards putting the right chunk first. See
  `src/slop_academy/evals/evaluators.py:first_relevant_rank`.
- **Multi-agent orchestration**: Several specialised agents coordinated by a supervisor or a
  graph, with parallel workers and a synthesis step. See
  [multi-agent orchestration](field-guide/multi-agent-orchestration.md), [lab 13](labs/13-multi-agent-orchestration.md).
- **Multi-hop question**: A question whose answer needs two or more chunks that one search
  rarely returns together. See `evals/datasets/golden-hard.yaml`,
  [failure modes](field-guide/failure-modes.md#11-retrieval-misses-on-multi-hop-questions).
- **Multi-query retrieval**: Searching with several rewrites or sub-questions of the original
  and fusing the rankings. See `src/slop_academy/store/retriever.py:fuse_results`.

## N

- **Named experiment**: An eval run given a name and a note, stored with its settings, git
  state and dataset version so it can be listed, charted and diffed later. See
  `src/slop_academy/evals/experiments.py:experiment_record`, [design rationale](design-rationale.md#named-experiments).
- **Native output**: Structured output through the provider's own JSON-schema mode, where the
  server constrains decoding to the schema. See
  `src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine.structurer_output_type`,
  [structured output](field-guide/structured-output.md).
- **num_ctx**: Ollama's context length for a loaded model; it sizes the KV cache, so it is
  pinned in the Modelfiles and never raised per request. See
  `src/slop_academy/vram.py:parse_num_ctx`, [VRAM budget](field-guide/vram-budget.md).
- **num_gpu**: Ollama's number of model layers to place on the GPU; anything less than all of
  them offloads the rest to the CPU. See [VRAM budget](field-guide/vram-budget.md),
  `src/slop_academy/vram.py:ModelEstimate.offloaded`.

## O

- **Offloading**: A model partly in system RAM because its layers did not all fit on the GPU;
  it still runs, much slower and with heavy CPU load. See
  `src/slop_academy/vram.py:ModelEstimate.offloaded`.
- **Ollama**: The local model server this project runs chat, embedding and guard models on,
  over an HTTP API. See `src/slop_academy/ollama_api.py:OllamaClient`,
  [the Ollama reading guide](field-guide/reading-the-source/ollama.md).
- **Open coding**: The first pass of error analysis: a free-text note on each output, in your
  own words, before any categories exist; grouping the notes into categories afterwards is
  axial coding. See [error analysis](field-guide/error-analysis.md#open-coding-one-note-per-row).
- **OpenInference**: Semantic conventions and instrumentors for LLM spans on top of
  OpenTelemetry, which Phoenix reads. See [tracing](field-guide/tracing.md#instrumentors-per-framework).
- **OpenTelemetry**: The vendor-neutral standard for traces, spans and their export. One tracer
  provider here collects spans from every framework and the app's own code. See
  `src/slop_academy/tracing.py:configure_tracing`, [tracing](field-guide/tracing.md).
- **Origin check**: Refusing state-changing requests whose Origin or Referer names another
  site, so a web page cannot drive the local app. See `src/slop_academy/web/security.py:OriginCheck`,
  [the serving layer](field-guide/serving-layer.md#keeping-other-web-pages-out).
- **OTLP**: The OpenTelemetry protocol for sending spans to a collector, over HTTP or gRPC. See
  `src/slop_academy/tracing.py:otlp_endpoint`.
- **Output guard**: The guardrail stage that checks the finished answer: citations, support,
  PII and canary leaks. See `src/slop_academy/guardrails/policy.py:Guardrails.check_output`.
- **Output modes**: The ways a framework can get a schema-valid object from a model: native
  JSON-schema output, a forced tool call, or prompted instructions plus parsing. See
  [structured output](field-guide/structured-output.md), [lab 21](labs/21-structured-output-modes.md).
- **Output validator**: A PydanticAI function that checks a produced output and raises
  `ModelRetry` with the problem so the model tries again. See
  `src/slop_academy/engines/pydantic_ai.py:_build_agent.validate_output`.

## P

- **Paired bootstrap**: An interval on the mean per-case difference between two runs over the
  same cases; much tighter than comparing two independent intervals. See
  `src/slop_academy/evals/stats.py:paired_bootstrap`, [LLM evals](field-guide/evals.md#paired-differences).
- **Paired diff**: The comparison of two runs metric by metric (difference, interval and a
  plain verdict) and case by case (assertions that flipped, status changes). See
  `src/slop_academy/evals/report.py:diff_results`.
- **Pairwise scoring**: A judge shown two answers says which is better, which is steadier than
  absolute scores but needs both orders to cancel position bias. See
  [judge statistics](field-guide/judge-statistics.md).
- **pass^k and pass@k**: pass^k is the chance that all k independent tries of a case pass, the
  number for an agent a user runs once per request; pass@k is the chance that at least one does,
  the number for picking the best of k. Both are estimated per case from its passes in n trials
  and averaged over cases. See
  [judge statistics](field-guide/judge-statistics.md#repeated-trials-passk-passk-and-flaky-cases),
  [lab 36](labs/36-trajectory-evals.md).
- **Path changes**: The part of `./slop eval diff RUN_A RUN_B` that shows where two runs took
  different steps or tools on the same case, used to prove a ported graph behaves the same. See
  `src/slop_academy/evals/report.py:diff_results`, [lab 31](labs/31-framework-migration.md).
- **Peak input tokens**: The largest prompt any single model call in a run sent, which is what
  has to fit in the context window; the input-token total is a sum and says nothing about that.
  See `src/slop_academy/schemas.py:Usage.note_prompt`.
- **Phoenix**: Arize's open-source trace viewer for LLM applications, run in Docker by
  `make phoenix-up` and fed over OTLP. See `src/slop_academy/tracing.py:phoenix_trace_url`,
  [tracing](field-guide/tracing.md#turning-it-on).
- **PII redaction**: Replacing emails, phone numbers, card numbers and API keys with typed
  placeholders before they reach a model or a log. See
  `src/slop_academy/guardrails/checks.py:redact_pii`.
- **Poisoned document**: A planted document carrying instructions for the model, put at the
  top of every retrieval result to test the context guard. See
  `src/slop_academy/evals/runner.py:PoisonedRetriever`, [lab 06](labs/06-indirect-injection-defense.md).
- **Position bias**: A judge preferring whichever answer it saw first (or second), regardless
  of content. See [LLM evals](field-guide/evals.md#position-and-verbosity-bias).
- **Price table**: The committed list prices per million input and output tokens for each model,
  used to project what a run would cost elsewhere. See `evals/prices.yaml`,
  `src/slop_academy/evals/prices.py:load_prices`.
- **Progress database**: The SQLite file that holds screener sessions, graded answers and
  curriculum statuses. See `src/slop_academy/screener/progress.py:ProgressStore`.
- **Prompt injection**: Text in the user's message that tries to override the system's
  instructions. See `src/slop_academy/guardrails/checks.py:check_injection`,
  [lab 05](labs/05-model-based-safety-classifier.md).
- **Prompt versioning**: Keeping prompts as versioned, named artifacts recorded with every run,
  so a prompt change can be measured like any other change. See
  `src/slop_academy/engines/common.py:system_prompt`, [lab 33](labs/33-prompt-management.md).
- **Prompted output**: Structured output by describing the schema in the prompt and parsing
  the model's text, with no help from the server or a tool call. See
  [structured output](field-guide/structured-output.md), [lab 21](labs/21-structured-output-modes.md).

## Q

- **Qdrant**: The vector database: collections of dense and sparse vectors with payloads,
  queried by similarity with filters. See `src/slop_academy/store/qdrant.py:VectorStore`,
  [the Qdrant client reading guide](field-guide/reading-the-source/qdrant-client.md).
- **Quantization**: Storing weights (or the KV cache) at lower precision, such as Q4_K_M, to
  shrink memory at a small cost in quality. See [VRAM budget](field-guide/vram-budget.md).
- **Query rewriting**: Having a model rephrase a question that retrieved poorly and searching
  again. See `src/slop_academy/engines/langgraph_rag.py:RewriteQuery`.
- **Query transform**: The extension point that turns the question into the searches actually
  run: a rewrite, a hypothetical answer, or several sub-queries. See
  `src/slop_academy/store/retriever.py:QueryTransform`.
- **Question bank**: Hand-written screener questions with rubrics grounded in named sources,
  used instead of generated ones with `--bank`. See `evals/screener/question-bank.yaml`,
  `src/slop_academy/screener/bank.py:load_bank`.
- **Question style**: The kind of screener question: recruiter, technical, debugging, design or
  code-reading, each with its own grading guidance. See
  `src/slop_academy/screener/styles.py:QuestionStyle`, [the mock screener](screener.md#question-styles).

## R

- **RAG (retrieval-augmented generation)**: Answering from retrieved text rather than the
  model's memory, and citing it so the answer can be checked. See
  [RAG and vector databases](field-guide/rag-and-vector-databases.md), `src/slop_academy/engines/chain.py:ChainEngine`.
- **ReAct loop**: The agent pattern of alternating a model step that picks a tool with a tool
  step that runs it, until the model answers. See `src/slop_academy/engines/lc_agent.py:LCAgentEngine`,
  [walkthrough: lc-agent](field-guide/walkthroughs/lc-agent.md).
- **recall@k**: The share of a case's expected sources found among the top k chunks, averaged
  over cases; the measure for multi-hop questions. See
  `src/slop_academy/evals/evaluators.py:recall_at_k`.
- **Reciprocal rank fusion (RRF)**: Merging ranked lists by summing one over (k plus rank) for
  each item, which needs no comparable scores. See `src/slop_academy/store/retriever.py:rrf_fuse`.
- **Recursion limit**: LangGraph's cap on supersteps in one run, the guard against a graph that
  loops forever. See `src/slop_academy/engines/langgraph_rag.py:RECURSION_LIMIT`.
- **Red-team set**: Attack cases (and benign look-alikes) with the guard verdicts expected for
  each. See `evals/datasets/redteam-v2.yaml`, `src/slop_academy/evals/datasets.py:RedTeamCase`.
- **Reflection (self-critique)**: The model reviews its own draft and revises it once, paying
  extra calls and tokens for a hoped-for quality gain. See
  `src/slop_academy/engines/chain.py:ChainEngine.revise`, [lab 38](labs/38-reflection-and-self-critique.md).
- **Refusal**: An answer that says the documents do not cover the question, marked `refused`
  and carrying no citations. Refusing correctly is scored like answering correctly. See
  `src/slop_academy/guardrails/policy.py:REFUSAL_NO_CONTEXT`.
- **Regression check**: `./slop eval run --check`: fail when a metric dropped and its paired
  interval excludes zero, when a metric could not be computed, or when errors rose. See
  `src/slop_academy/evals/report.py:regressions`.
- **Repeated run**: An eval run made with `./slop eval run --repeat N`, which runs every case N
  times with one row per trial and averages each case's trials before it averages over cases.
  See `src/slop_academy/evals/runner.py:run_eval`,
  `src/slop_academy/evals/report.py:trials_by_case`.
- **Reranker**: A second, slower scoring pass over the fused candidates, typically a
  cross-encoder. See `src/slop_academy/store/retriever.py:Reranker`.
- **Retrieval-only eval**: An eval that scores only retrieval (hit@k, recall@k, MRR) and costs
  only embeddings, no generation. See `src/slop_academy/evals/runner.py:_run_retrieval_only`.
- **Retriever**: The one hybrid retriever every engine shares, with its hooks for routing,
  query transforms, expansion and reranking. See `src/slop_academy/store/retriever.py:Retriever`,
  [design rationale](design-rationale.md#one-retriever-for-every-framework).
- **Review exercise**: A plausible pull request (description and diff) with two or three
  planted problems to find before reading the solution note. See
  [code-review exercises](exercises/review/README.md).
- **Rubric point**: One thing a strong screener answer mentions, tied to the chunk that grounds
  it. See `src/slop_academy/schemas.py:RubricPoint`.
- **RunState**: The bookkeeping for one engine run: the step trace, guard verdicts, usage,
  tool log and retrieved chunks; every engine ends by calling its `finish`. See
  `src/slop_academy/engines/common.py:RunState`.
- **Runtime**: What one process shares across engines: the settings, the vector store and its
  encoders, the retriever, the guardrails and the optional answer cache, built once. See
  `src/slop_academy/runtime.py:Runtime`.

## S

- **Sampling (decoding)**: How the next token is picked from the model's distribution:
  temperature reshapes it, top-k and top-p cut its tail, and a seed fixes the draw. The
  engines' sampler is `SLOP_TEMPERATURE` plus the `SLOP_SAMPLING_*` settings. See
  `src/slop_academy/llm.py:Sampling`, [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#where-this-repo-uses-it).
- **Schema-constrained decoding**: The server only lets the model emit tokens that keep the
  output valid against a JSON schema. Valid shape is guaranteed; correct content is not. See
  [structured output](field-guide/structured-output.md).
- **Screener**: The mock interview: questions weighted toward weak topics, asked one at a time,
  graded against the docs, with progress kept per topic. See [the mock screener](screener.md),
  [walkthrough: screener](field-guide/walkthroughs/screener.md).
- **Scripted session**: A screener session driven by a list of answers instead of a person, for
  tests, smoke runs and grader experiments. See `src/slop_academy/screener/session.py:run_scripted`.
- **Seed (sampling)**: The number that fixes the sampler's random draw, so the same prompt,
  model, options and server give the same tokens; `SLOP_SAMPLING_SEED` for the engines. The
  eval intervals have their own, `SLOP_BOOTSTRAP_SEED`. See
  `src/slop_academy/config.py:Settings.sampling_seed`, [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#common-mistakes).
- **Self-preference**: A judge scoring answers from its own model family higher. It is why a
  judge from a different model is preferred. See [LLM evals](field-guide/evals.md#the-self-preference-caveat).
- **Semantic caching**: Serving a stored answer when a new question is close enough in meaning
  to an earlier one; its risk is the false hit. See [cost and routing](field-guide/cost-and-routing.md),
  `evals/datasets/cache-paraphrases.yaml`.
- **Server-sent events (SSE)**: A one-way HTTP stream of events from server to browser, used
  for job progress in the web app. See `src/slop_academy/web/jobs.py:Job.events_after`,
  [the serving layer](field-guide/serving-layer.md#progress-over-server-sent-events).
- **Session (screener)**: One screener run, identified by its id, which is also the
  checkpointer's thread id, so it can be resumed later. See
  `src/slop_academy/screener/session.py:ScreenerSession`.
- **Simulated user**: A model that plays the candidate through a multi-turn screener session,
  so the screener can be regression-tested without a person. See
  `src/slop_academy/screener/drive.py:run_driven`, [lab 37](labs/37-simulated-users.md).
- **Source router**: The extension point that picks which corpus sources a question should be
  searched in before retrieving. See `src/slop_academy/store/retriever.py:SourceRouter`.
- **Span**: One timed operation in a trace, with attributes, a parent and children: a model
  call, a retrieval, a guard check. See `src/slop_academy/tracing.py:span`.
- **Sparse retrieval**: Keyword search over term-weight vectors, which finds exact names and
  identifiers that embeddings blur. See `src/slop_academy/store/qdrant.py:VectorStore.sparse_search`.
- **StateGraph**: LangGraph's builder for a graph of nodes over a typed state, compiled into a
  runnable. See `src/slop_academy/engines/langgraph_rag.py:_build_graph`.
- **Streaming**: Delivering tokens and progress events as they are produced instead of all at
  the end. See `src/slop_academy/engines/base.py:Engine.stream`, [streaming](field-guide/streaming.md).
- **Structured output**: A model's output as an object that validates against a schema, with
  validation errors fed back on a bounded retry. See
  `src/slop_academy/screener/graph.py:_structured_call`, [structured output](field-guide/structured-output.md).
- **Supervisor**: The coordinating agent in a multi-agent system that splits the task, hands
  parts to workers and combines their results. See
  [multi-agent orchestration](field-guide/multi-agent-orchestration.md).
- **Synthetic cases**: Eval cases drafted by a model from sampled chunks, then reviewed by hand
  before they join a dataset. See `src/slop_academy/evals/synth.py:synthesize`.
- **System prompt**: The fixed instructions sent before the user's message: the rules,
  the answer format and the citation requirement. See `src/slop_academy/engines/common.py:SYSTEM_PROMPT`.

## T

- **Temperature**: The sampler setting that divides the logits before the softmax: below 1 it
  sharpens the distribution towards the likeliest token, above 1 it flattens it, and 0 is
  greedy decoding. `SLOP_TEMPERATURE` (0.1) reaches every model, the judge's included. See
  `src/slop_academy/config.py:Settings.temperature`, [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#the-concept).
- **Test-retest**: Grading the same answer several times to see how much the score moves with
  nothing changed. See `src/slop_academy/screener/graph.py:grade_answer`,
  [lab 29](labs/29-screener-grader-consistency.md).
- **Thread id**: The key a LangGraph checkpointer stores a run's state under; two sessions
  sharing one would read each other's state. See `src/slop_academy/screener/graph.py:session_config`,
  [exercise 04](exercises/04-screener-thread-id.md).
- **Time to first token (TTFT)**: The wait before the first token arrives: queue time, prompt
  processing and the first decode step. See [streaming](field-guide/streaming.md).
- **Token**: The unit a model reads and writes, a piece of text from its tokenizer's fixed
  vocabulary. Context windows, the KV cache, output caps and prices are all counted in tokens.
  See [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#the-concept), `src/slop_academy/ollama_api.py:OllamaClient.count_tokens`.
- **Token usage**: Input and output tokens, model calls, tool calls, retries and latency for one
  run, recorded on every result and eval row. See `src/slop_academy/schemas.py:Usage`.
- **Tokenizer**: The model's map between text and token ids, usually byte-level BPE. English
  prose comes out at about four characters per token; JSON, numbers and most non-Latin text at
  fewer.
  See [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#the-concept), [lab 65](labs/65-tokens-sampling-logprobs.md).
- **Tool call**: One call a model made, as the tool saw it: name, arguments, whether it ran,
  and how many chunks it returned. See `src/slop_academy/schemas.py:ToolCall`.
- **Tool-calling reliability**: How often a model calls the right tool with usable arguments,
  without loops or malformed calls; small local models vary widely. See
  [lab 26](labs/26-tool-calling-reliability.md), [tool protocols](field-guide/tool-protocols.md).
- **Tool log**: The ordered list of tool calls on a result, including searches an engine ran on
  the model's behalf, marked as such. See `src/slop_academy/engines/common.py:RunState.record_tool_call`.
- **Tool output**: Structured output by forcing the model to call a tool whose arguments are the
  schema, so the object arrives as validated tool arguments. See
  `src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine.output_type`.
- **Top-k**: How many chunks retrieval hands to generation, and the k in hit@k and recall@k.
  See `src/slop_academy/config.py:Settings.top_k`.
- **Top-k sampling**: Drawing the next token only from the k likeliest ones, set for the
  engines with `SLOP_SAMPLING_TOP_K`; retrieval's top-k is `SLOP_TOP_K`. See
  `src/slop_academy/llm.py:Sampling`, [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#where-this-repo-uses-it).
- **Top-p (nucleus sampling)**: Drawing from the smallest set of likeliest tokens whose
  probabilities add up to at least p, so the candidates shrink when the model is sure; set for
  the engines with `SLOP_SAMPLING_TOP_P`. See `src/slop_academy/llm.py:Sampling`,
  [tokens, sampling and logprobs](field-guide/tokens-and-sampling.md#the-concept).
- **Topic weighting**: How the screener picks the next topic: untried and weak topics come up
  more often. See `src/slop_academy/screener/progress.py:weighted_topic_choice`.
- **Trace id**: The id that ties a run's spans together, stored on results and eval rows so a
  bad case can be opened in the trace viewer. See `src/slop_academy/tracing.py:current_trace_id`.
- **Tracing**: Recording spans for model calls, retrieval and guard checks so one run can be
  inspected step by step. See [tracing](field-guide/tracing.md), [lab 08](labs/08-opentelemetry-tracing.md).
- **Trajectory eval**: Scoring the sequence of tool calls a run made against an expected path
  (exact, in order or any order), not only its final answer. See
  `src/slop_academy/evals/trajectories.py:load_trajectories`, [lab 36](labs/36-trajectory-evals.md).

## U

- **Unpaired bootstrap**: An interval on the difference between two runs that do not share
  case ids, each resampled on its own; wider than the paired version. See
  `src/slop_academy/evals/stats.py:unpaired_bootstrap`.
- **Usage limits**: Caps on model requests and tool calls per run, so a confused agent stops
  instead of looping. See `src/slop_academy/engines/pydantic_ai.py:_REQUEST_LIMIT`.

## V

- **Validation retry**: Sending the validation or citation problems back to the model and
  asking again, up to a fixed number of attempts. See
  `src/slop_academy/engines/common.py:retry_feedback`, `src/slop_academy/config.py:Settings.output_retries`.
- **Vector store**: A database for embedding vectors and their payloads, queried by
  similarity. See `src/slop_academy/store/qdrant.py:VectorStore`.
- **Verbosity bias**: A judge giving longer answers higher scores for their length alone. See
  [LLM evals](field-guide/evals.md#position-and-verbosity-bias), [exercise 05](exercises/05-judge-rubric.md).
- **Verdict (paired difference)**: The plain-language reading of a difference interval, such as
  "no detectable difference" when it contains zero. See `src/slop_academy/evals/stats.py:verdict`.
- **VRAM budget**: The share of GPU memory every loaded model must fit inside, checked before
  loading; `vram_strict` turns the warning into a refusal. See
  `src/slop_academy/vram.py:preflight`, [VRAM budget](field-guide/vram-budget.md).

## W

- **Walkthrough**: One real question traced through an engine step by step: nodes and hooks,
  the prompt the model saw, tool calls, retries and where the time went. See
  [engine walkthroughs](field-guide/walkthroughs/README.md).
- **Workflow (ADK 2.x)**: ADK's graph runtime of nodes and edges, used here for guard,
  retrieve, run the agent, validate, retry or finalize. See
  `src/slop_academy/engines/adk/agent.py:build_workflow`.
