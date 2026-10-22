# Design 01: A RAG service for a 50-person team

The classic question. It looks like "build a chatbot over our wiki" and is actually a
capacity, freshness, access-control and quality-measurement problem with a language model
somewhere in the middle. This repository is a one-user version of the same system, which
makes it a good place to see which parts carry over and which have to be rebuilt the moment
there is more than one person asking.

## The prompt

> Your company has 50 people in engineering, support and sales. They want an internal
> assistant that answers questions over the engineering wiki (an export of about 40,000
> pages), the product documentation (markdown in a git repository) and the support runbooks,
> with citations they can click. Design the service: ingestion, retrieval, answering,
> serving, access control, and how you will know whether it is any good.

**Constraints.**

- Traffic: about 1,500 questions on a normal day, 2 per minute most of the time, with a peak
  of 30 per minute for half an hour after the Monday stand-ups.
- Latency: a complete cited answer in under 5 s at the median and under 15 s at the 95th
  percentile. If you stream, the first token must arrive within 2 s.
- Hardware and money: one GPU server the company already owns, with 24 GB of VRAM, or a
  cloud model budget of 300 USD a month. You may use both only if the compliance rule allows
  it.
- Compliance: wiki pages hold customer names and contract terms. No document content and no
  question text may be sent to a third-party API. Pages carry access-control lists
  (engineering, support, sales, HR, finance) and the assistant must honour them: a sales
  person must never see a sentence from an HR page, not even in a citation.
- Freshness: a wiki edit must be visible to the assistant within an hour; a documentation
  merge within ten minutes.
- Quality: the team wants to know, with numbers, when a change to the system made answers
  worse.

## What a good answer must cover

- Ingestion as a pipeline with stable identities: a connector per source, normalisation to
  one document shape, chunking by heading with the heading kept on each chunk, a content hash
  per document so an hourly run re-embeds only what changed and deletes what disappeared,
  and a schedule that meets the freshness rule (hourly for the wiki, a merge hook for git).
- An index that several processes can use at once: a vector database server rather than an
  embedded one, one collection with both dense and sparse vectors, payload fields for source,
  path, heading, document hash, access groups and updated-at, and a record of the embedding
  model the collection was built with so an upgrade rebuilds rather than mixes.
- Retrieval that handles both identifiers and paraphrase: a dense leg and a BM25-style leg
  fused by rank, a top-k small enough to fit the prompt, an optional reranker with its latency
  cost stated, and a refusal path when nothing relevant came back.
- Answers with checkable citations: a structured answer (text, citations with verbatim
  quotes, a refusal flag), a mechanical check that each cited chunk was retrieved and each
  quote appears in it, bounded retries when the check fails, and what happens when retries run
  out.
- The capacity arithmetic: calls per question (retries included) times seconds per call
  against the number of generations the GPU can run at once, at the peak rate, and what that
  means for queueing, batching or a second GPU.
- Serving: a stateless API in front of a model server, a queue with visible position and a
  timeout, streaming of the text with citations sent once checked, and a per-call timeout
  with transport retries for transient model-server errors.
- Access control enforced where the data is: the user's groups resolved from single sign-on,
  turned into a mandatory filter on both retrieval legs server-side, with no code path that
  can search without one, and a test that proves a user never receives a chunk outside their
  groups.
- Quality as a loop: a golden set drawn from real questions, retrieval metrics that need no
  model, a judge for faithfulness and coverage, a baseline, a paired comparison before any
  change ships, a feedback button that feeds new cases, and refusal correctness scored in both
  directions.
- Observability: a trace per question (retrieval, guard checks, each model call), a record
  per answer (chunk ids, verdicts, retries, tokens, latency), and what is redacted before it
  is logged.
- Failure behaviour: model server down, index unavailable, embedding model changed under a
  live index, a runaway generation, a question that is itself an attack.

## Trade-offs a strong candidate names

- A local model versus a hosted one. The compliance rule decides it here, which is worth
  saying out loud: the cloud option would be cheaper (do the token arithmetic) and better,
  and it is still wrong.
- Embedded vector store versus a server. Embedded is one process at a time; a service has an
  ingest job and several API workers, so it is a server from day one, and that costs an
  operational component.
- Dense-only versus hybrid retrieval. Wiki pages are full of identifiers (error codes, service
  names, ticket numbers) that embeddings miss; hybrid costs a second encoder and an IDF model
  to keep in step with the index.
- Verbatim citation checking versus trusting the model. Checking catches invented sources and
  paraphrased quotes, at the price of retries and a lower "citations valid" number on a small
  model.
- A reranker's recall gain against its latency: a cross-encoder pass over 20 candidates is
  another model call per question, which the 2-second first-token budget feels.
- Access control at index time (a collection per group) versus at query time (a filter): the
  filter is simpler and handles users in several groups, but it must be impossible to omit;
  per-group collections duplicate pages that several groups may read.
- One bigger model with fewer retries versus a smaller one with more: retries are whole
  model calls and dominate the latency tail.
- Synchronous queueing (honest, slow at the peak) versus concurrent generation (faster
  only if the model server batches, and every slot costs a KV cache).
- Streaming text early versus returning a checked structure: the citation check needs the
  whole answer, so streaming means a two-phase response.
- Freshness against embedding cost: re-embedding everything hourly is simple and wasteful;
  content hashes make it cheap and add a bookkeeping table you now own.
- The judge is a model: its optimism, its cost per case and its agreement with people are
  part of the quality design, not an afterthought.

## How this repository's design relates

This project is the single-user instance of the same system, and most of its components are
the ones the service needs, held to the same constraints: one GPU, a fixed VRAM budget, and
numbers rather than impressions. The [design rationale](../../design-rationale.md) ends with
the sentence that matters for this exercise: with several users the index becomes a server
and the experiment records a shared tracker, and with a hosted model the queue would fan out.

- **Ingestion.** `src/slop_academy/store/ingest.py:ingest_documents` is the hourly job in
  miniature: documents keyed by source and path, a content hash per document, unchanged ones
  skipped, changed ones replaced, missing ones deleted, and a refusal to rebuild partially
  when the embedder or chunking changed. `src/slop_academy/corpus/chunk.py:chunk_document`
  chunks markdown by heading and code by definition; `src/slop_academy/corpus/sources.yaml`
  is the connector list; `src/slop_academy/corpus/load.py:git_listed_files` is the rule that
  keeps local configuration out of the index.
- **Index.** `src/slop_academy/store/qdrant.py:open_client` is the embedded-versus-server
  switch (set `SLOP_QDRANT_URL` and the same `VectorStore` talks to a server;
  `make qdrant-up` starts one). `src/slop_academy/store/qdrant.py:VectorStore.ensure` records
  the embedder and chunking in the collection's metadata,
  `src/slop_academy/store/qdrant.py:VectorStore.check_embedder` refuses to mix vectors, and
  `src/slop_academy/store/qdrant.py:VectorStore._index_payload` creates the payload indexes
  only on a server, where they matter. `src/slop_academy/errors.py:StoreLocked` is the error
  that says why embedded mode cannot serve a team.
- **Retrieval.** `src/slop_academy/store/retriever.py:Retriever.search` runs both legs and
  fuses them with `src/slop_academy/store/retriever.py:rrf_fuse`;
  `src/slop_academy/store/retriever.py:source_filter` is the shape of a mandatory payload
  filter, applied to both legs, that an access-control filter would extend. The reranker,
  query transform, router and expander hooks on the retriever are the places the service
  grows (labs [02](../../labs/02-cross-encoder-reranker.md),
  [23](../../labs/23-query-rewriting-hyde-multi-query.md) and
  [24](../../labs/24-metadata-filters-and-source-routing.md)).
- **Checked answers.** `src/slop_academy/schemas.py:Answer` is the structured contract,
  `src/slop_academy/citations.py:citation_issues` the mechanical check,
  `src/slop_academy/guardrails/checks.py:check_citations` the output-stage decision (unknown
  id blocks, bad quote is removed with a warning), and
  `src/slop_academy/engines/common.py:retry_feedback` the message that drives a bounded retry
  (`SLOP_OUTPUT_RETRIES`, 2 by default). `src/slop_academy/guardrails/checks.py:check_support`
  is the refusal floor on weak retrieval, and the
  [failure-modes catalogue](../../field-guide/failure-modes.md) records that it never fired in
  any recorded run, which is a design input for the exercise.
- **Serving.** `src/slop_academy/web/jobs.py:JobManager` is the one-worker queue with visible
  position, a job timeout and cancellation, and
  `src/slop_academy/services.py:compare_question` shows why engines run one after another on
  one GPU ([serving layer](../../field-guide/serving-layer.md)).
  `src/slop_academy/engines/base.py:Engine.stream` is the streaming hook (lab
  [16](../../labs/16-streaming.md)), and `src/slop_academy/engines/base.py:AnswerCache` the
  cache slot (lab [27](../../labs/27-semantic-caching.md)).
  `src/slop_academy/web/security.py:OriginCheck` and
  `src/slop_academy/web/security.py:allowed_hosts` are the app's only defences, because it has
  no login; the service needs real authentication in front of them
  ([deploying](../../deploying.md) lists what the stack does not do).
- **Errors and timeouts.** `src/slop_academy/llm.py:classify_error` turns provider failures
  into one clear error per request; `src/slop_academy/config.py:Settings` holds
  `llm_timeout_s`, `output_retries`, `top_k`, `chunk_size` and the VRAM budget. Lab
  [18](../../labs/18-production-concerns.md) adds transport retries and measures them
  (without them, a server failing a quarter of calls crashed 9 of 20 cases).
- **Quality loop.** `src/slop_academy/evals/runner.py:run_eval`,
  `src/slop_academy/evals/report.py:regressions` and
  `src/slop_academy/evals/experiments.py:experiment_record` are the eval, the gate and the
  audit record; `evals/datasets/golden-hard.yaml` is what a golden set drawn from hard real
  questions looks like. `src/slop_academy/evals/evaluators.py:RefusalCorrect` scores refusals
  in both directions, which the service's dashboard should too.
- **Tracing.** `src/slop_academy/tracing.py:configure_tracing` and the `retrieval` and guard
  spans around every engine are the per-question trace; traces hold prompts and answers,
  which is the service's redaction problem.

The numbers to carry into the capacity arithmetic come from the recorded runs: a median of
about 3 s per answer on a 4B model with a 90th percentile of 7 s, retries behind nearly every
slow case (no retry 2.6 s median, two retries 6.8 s), 22% of answers ending with a paraphrased
quote removed after using both retries, and the slowest tenth of cases taking a fifth to a
third of a run's time.

The [solution note](solutions/01-rag-service-for-a-team.md) has one worked design with the
arithmetic. Write yours first.
