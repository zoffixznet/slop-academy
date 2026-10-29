# An eight-week study plan

Eight weeks through everything the repository has for practice: the field guide, the engine
walkthroughs, the source reading guides, all forty-five labs, the debugging, code-review and
system-design exercises, and the mock screener. Each week is one stage of the Curriculum screen
(`slop curriculum`), in the same order, so the plan and the screen never disagree about what
comes next.

Short on time? [The four-week track](#the-four-week-track) at the end takes a lighter path
through the same stages: three labs and two exercises a week, and the reading that those need.

Each week assumes roughly a working week of focused time; weeks 2 and 4 carry the most labs
and week 5 the fewest, and week 4, the heaviest in labs, carries the fewest exercises. Do the
reading before the labs of the same week: every lab assumes the field guide page it names. Labs
marked optional need something outside the repository (a Postgres server, a cloud API key, a
second judge) and nothing later depends on them. When a term is unfamiliar, the [glossary](glossary.md) defines it
in a sentence or two and points at the page or code that shows it.

## How to work through it

Labs:

- Run a baseline before changing anything, and name every eval run after the lab
  (`slop eval run -x lab01-baseline`, then `-x lab01-chunk800`). The Curriculum screen lists
  runs named `labNN-...` under their lab, `slop eval diff RUN_A RUN_B` compares two of them
  with paired intervals, and `slop eval history -p lab01-` charts them over time.
- Set the lab's status as you go: `slop curriculum 1 --set attempted`, then `--set done`
  once the eval shows the result the lab asks for (or you can explain why it does not).
- Answer the lab's checkpoint questions before opening its notes. Where
  `docs/labs/solutions/` has notes for a lab, read them only after your own attempt.

Exercises:

- Debugging exercises put one realistic defect into the code with a patch. Follow "How to run
  one" in the [debugging exercises index](exercises/README.md): a throwaway branch, a
  reference measurement taken before the patch, and the patch itself left unread.
- Code-review exercises are pull requests: read the description, apply the diff on a
  throwaway branch as the [review index](exercises/review/README.md) shows, and write your
  review before opening the solution note.
- Design exercises are interview-style prompts with constraints. Write your design (or say it
  out loud against a timer, as in an interview) before reading the
  [design index](exercises/design/README.md)'s notes on what the interviewer listens for and
  the worked solution.

## Before week 1

- [ ] Work through [the first hour](first-hour.md): setup, the first `slop ask`, `slop search`,
      `slop compare`, one screener round, the web app and lab 01's measure-change-diff loop.
- [ ] Read the [VRAM budget page](field-guide/vram-budget.md) and run `slop vram`, so you
      know what fits before running evals for an hour.
- [ ] Read [the mock screener](screener.md) for its topics, question styles and difficulty
      levels, then run one short session (`slop screener -q 3`) to get a first, honest score
      per topic. `slop progress` shows it; compare it with the end of week 8.
- [ ] Skim the [design rationale](design-rationale.md) contents and
      [the shared Engine interface](design-rationale.md#the-shared-engine-interface): most
      labs undo or extend one of those choices.
- [ ] Keep the [glossary](glossary.md) and the [concepts map](field-guide/concepts-map.md)
      open in a tab; the plan uses their vocabulary from the first day.

## Week 1: measure retrieval and the judge

Curriculum stage: "Measure retrieval before changing it". The week's point is the habit every
later lab depends on: a number, an interval and a paired diff before any claim that something
got better, and a judge you have checked against your own labels before you believe it.

Read first:

- [ ] [RAG and vector databases](field-guide/rag-and-vector-databases.md) and
      [LLM evals](field-guide/evals.md), including the questions at the end of each.
- [ ] [Judge statistics](field-guide/judge-statistics.md), the sections on intervals, paired
      diffs and sample sizes; the bias and trajectory sections wait for week 6.
- [ ] Walkthrough: [chain](field-guide/walkthroughs/chain.md), the baseline every other
      engine is compared with, with the engine's source open beside it.
- [ ] Reading guides: start from the [reading guides index](field-guide/reading-the-source/README.md),
      then the [Qdrant client](field-guide/reading-the-source/qdrant-client.md) and
      [pydantic-evals](field-guide/reading-the-source/pydantic-evals.md).
- [ ] Design rationale: [one retriever for every framework](design-rationale.md#one-retriever-for-every-framework),
      [hybrid retrieval with fusion](design-rationale.md#hybrid-retrieval-with-fusion) and
      [pydantic-evals with intervals and paired diffs](design-rationale.md#pydantic-evals-with-intervals-and-paired-diffs).

Labs, in order:

- [ ] [Lab 01: tune chunking and measure retrieval recall](labs/01-tune-chunking-and-recall.md)
- [ ] [Lab 02: add a cross-encoder reranker and measure it](labs/02-cross-encoder-reranker.md)
- [ ] [Lab 04: calibrate the LLM judge against your own hand labels](labs/04-calibrate-the-judge.md)
- [ ] [Lab 19: judge statistics: sample sizes, pairwise scoring and agreement with hand labels](labs/19-judge-statistics.md)

Exercises:

- [ ] [Exercise 01: exact-name searches stopped finding the page](exercises/01-hybrid-search-sparse-half.md):
      debugging, hybrid retrieval. Take the retrieval-only reference run first.
- [ ] [Exercise 05: scores went up and nothing changed](exercises/05-judge-rubric.md):
      debugging, the judge. Do it after lab 04, with your hand labels at hand.
- [ ] [Exercise 11: marking a lab done does nothing](exercises/11-curriculum-status.md):
      debugging, the curriculum's status store; works offline.
- [ ] [Exercise 12: two models, one zig-zag line](exercises/12-experiment-history-groups.md):
      debugging, experiment history. Do it once you have named runs of your own.
- [ ] [Review 08: Keep a note with each lab's status](exercises/review/08-lab-notes.md):
      code review, the curriculum's progress database and its upgrade.

Screener and check:

- [ ] `slop screener -t rag -t evals -t judge-statistics -q 5`, and one session with
      `slop screener -t rag -q 3 --style debugging`.
- [ ] You can say, for each retrieval change you made, how much recall@5 moved and whether
      the paired interval excluded zero, and how far your judge agreed with your own labels.

## Week 2: better retrieval

Curriculum stage: "Better retrieval". With measurements you trust, try the retrieval
techniques that come up in every RAG design discussion and keep only the ones that move the
numbers on this corpus. The multi-hop cases in `evals/datasets/golden-hard.yaml` are where most
of them earn their keep or fail to.

Read first:

- [ ] [Failure modes seen in the evals](field-guide/failure-modes.md): the table at the top,
      then "Retrieval misses on multi-hop questions" and "Refusal when an answer existed".
- [ ] Walkthrough: [langgraph](field-guide/walkthroughs/langgraph.md), the corrective-RAG
      graph that grades chunks and rewrites the query: the in-engine answer to the same
      problem labs 23 and 28 attack in the retriever.
- [ ] Reading guide: [LangGraph](field-guide/reading-the-source/langgraph.md), the parts on
      `StateGraph`, conditional edges and the recursion limit.
- [ ] [Context engineering](field-guide/context-engineering.md), the sections on what fits in
      the 8K window (lab 25), and [cost and routing](field-guide/cost-and-routing.md), the
      section on answer caching (lab 27).
- [ ] Design rationale: [Qdrant embedded versus server](design-rationale.md#qdrant-embedded-versus-server)
      and [the repository as its own corpus](design-rationale.md#the-repository-as-its-own-corpus).
- [ ] [Document processing](field-guide/document-processing.md): what extraction and
      chunking lose before retrieval ever runs, measured on this corpus.

Labs, in order:

- [ ] [Lab 23: query rewriting, HyDE and multi-query retrieval on multi-hop questions](labs/23-query-rewriting-hyde-multi-query.md)
- [ ] [Lab 24: metadata-filtered retrieval and source routing](labs/24-metadata-filters-and-source-routing.md)
- [ ] [Lab 25: long context versus RAG inside an 8K window](labs/25-long-context-versus-rag.md)
- [ ] [Lab 03: swap the vector store to pgvector](labs/03-pgvector-store.md) (optional: needs
      a Postgres server with pgvector)
- [ ] [Lab 27: semantic caching in front of generation](labs/27-semantic-caching.md)
- [ ] [Lab 28: GraphRAG-lite: entities, relations and graph-neighbourhood retrieval](labs/28-graphrag-lite.md)
- [ ] [Lab 39: embedding models compared, one index per model](labs/39-embedding-model-comparison.md)
- [ ] [Lab 43: fine-tune the embedding model on this corpus](labs/43-fine-tune-the-embedder.md)
- [ ] [Lab 49: documents beyond markdown: PDFs, HTML tables, scans and duplicates](labs/49-documents-beyond-markdown.md)
- [ ] [Lab 54: vector index tuning, recall against latency against memory](labs/54-vector-index-tuning.md)
      (needs Docker for a Qdrant server)
- [ ] [Lab 56: retrieve screenshots and diagrams with a small vision model](labs/56-multimodal-retrieval.md)

Exercises:

- [ ] [Exercise 07: after a re-ingest, every result lost its section](exercises/07-chunker-heading-metadata.md):
      debugging, chunking. Run it against a copy of the data dir.
- [ ] [Review 02: Cache embeddings across requests](exercises/review/02-query-embedding-cache.md):
      code review, after lab 27, when caching is fresh in your head.
- [ ] [Design 01: A RAG service for a 50-person team](exercises/design/01-rag-service-for-a-team.md):
      the whole retrieval stack you have measured for two weeks, now under real constraints.
- [ ] [Exercise 16: search results from cli.py are filed under module](exercises/16-code-chunk-line-ranges.md):
      debugging, code chunking; works offline.

Screener and check:

- [ ] `slop screener -t rag -t production -q 5 --style design`.
- [ ] You can name, from your own runs, which retrieval change helped multi-hop questions,
      which one only cost latency, and the semantic cache's false-hit rate.

## Week 3: structured output and tools

Curriculum stage: "Structured output and tools". Now the four frameworks matter: an agent is
only as reliable as the objects and tool calls a small model produces, and each framework asks
for them differently.

Read first:

- [ ] [Structured output](field-guide/structured-output.md) and
      [tool protocols](field-guide/tool-protocols.md).
- [ ] [PydanticAI](field-guide/pydantic-ai.md) and [LangChain](field-guide/langchain.md).
- [ ] [Framework comparison](field-guide/framework-comparison.md): the matrix, then the rows on
      structured output modes, tool definition and validation, and retries.
- [ ] [Framework verdicts](field-guide/framework-verdicts.md): what each framework got right and
      wrong here, what it cost in calls and latency, and when to pick it.
- [ ] Walkthroughs: [pydantic-ai](field-guide/walkthroughs/pydantic-ai.md) and
      [lc-agent](field-guide/walkthroughs/lc-agent.md): watch where each one validates, retries
      and falls back.
- [ ] Reading guides: [PydanticAI](field-guide/reading-the-source/pydantic-ai.md) and
      [LangChain](field-guide/reading-the-source/langchain.md). Pick one to read end to end;
      skim the other for the hook points the labs use.
- [ ] [Explaining the code](explain.md), then use `slop explain src/slop_academy/engines/pydantic_ai.py:PydanticAIEngine.answer`
      on the engine you read least about.
- [ ] Design rationale: [validated outputs with bounded retries](design-rationale.md#validated-outputs-with-bounded-retries)
      and [mechanically checked citations](design-rationale.md#mechanically-checked-citations).

Labs, in order:

- [ ] [Lab 21: structured-output modes compared: native, tool and prompted](labs/21-structured-output-modes.md)
- [ ] [Lab 42: span-level citations a reader can check](labs/42-span-level-citations.md)
- [ ] [Lab 26: tool-calling reliability across models](labs/26-tool-calling-reliability.md)
- [ ] [Lab 44: text-to-SQL over your own experiments and progress](labs/44-text-to-sql-analytics.md)
- [ ] [Lab 10: expose search_docs as an MCP server and consume it from another framework](labs/10-mcp-search-docs.md)
- [ ] [Lab 55: serve the adk engine as an A2A agent and call it from LangGraph](labs/55-a2a-agent.md)

Exercises:

- [ ] [Exercise 03: a cited quote says the opposite of the docs](exercises/03-citation-normaliser.md):
      debugging, citation checks; works offline.
- [ ] [Exercise 08: pydantic-ai stopped searching on its own](exercises/08-tool-schema.md):
      debugging, tool schemas. Do it after lab 26.
- [ ] [Review 01: Show the effective settings in `slop doctor`](exercises/review/01-doctor-settings.md):
      code review, configuration and output.
- [ ] [Design 04: Multi-tenant vector storage](exercises/design/04-multi-tenant-vector-storage.md):
      the metadata filters from lab 24, now as an isolation guarantee.
- [ ] [Exercise 13: slop explain says a file changed when it did not](exercises/13-explain-staleness.md):
      debugging, `slop explain` and the index's file hashes.

Screener and check:

- [ ] `slop screener -t structured-output -t pydantic-ai -t langchain -t mcp -q 5`.
- [ ] One `slop screener -q 3 --style code-reading` session: the questions come from this
      repository's own functions, so the walkthroughs are fair game.
- [ ] You can say which output mode each engine uses, why, and what your lab 21 and 26
      numbers say about the local model's tool calls.

## Week 4: agent architectures

Curriculum stage: "Agent architectures". Orchestration, memory, context management, human
approval and self-critique: the parts of an agent system that live outside a single model call,
built in more than one framework so the differences show. The heaviest week; split it over two
if you need to.

Read first:

- [ ] [LangGraph](field-guide/langgraph.md) and [Google ADK](field-guide/google-adk.md).
- [ ] [Multi-agent orchestration](field-guide/multi-agent-orchestration.md),
      [agent memory](field-guide/agent-memory.md) and
      [human-in-the-loop](field-guide/human-in-the-loop.md).
- [ ] [Context engineering](field-guide/context-engineering.md) again, the trimming and
      summarizing sections, before lab 35.
- [ ] Walkthroughs: [adk](field-guide/walkthroughs/adk.md) and
      [screener](field-guide/walkthroughs/screener.md), the interrupt and resume path in
      particular.
- [ ] Reading guide: [Google ADK](field-guide/reading-the-source/google-adk.md), and the
      checkpointer and `interrupt()` items of the [LangGraph guide](field-guide/reading-the-source/langgraph.md).
- [ ] The framework comparison rows on state and sessions, memory and human-in-the-loop.

Labs, in order:

- [ ] [Lab 13: multi-agent orchestration: a supervisor, fan-out workers and synthesis](labs/13-multi-agent-orchestration.md)
- [ ] [Lab 14: agent memory: session state versus long-term stores](labs/14-agent-memory.md)
- [ ] [Lab 35: context engineering inside an 8K window](labs/35-context-engineering.md)
- [ ] [Lab 41: conversational study with history, condensation and retrieval reuse](labs/41-conversational-study.md)
- [ ] [Lab 15: human-in-the-loop tool approval in every framework](labs/15-human-in-the-loop-tool-approval.md)
- [ ] [Lab 07: rebuild the screener as an ADK 2.x Workflow with human-in-the-loop](labs/07-adk-workflow-screener.md)
- [ ] [Lab 31: framework migration: port the corrective-RAG graph and prove it behaves the same](labs/31-framework-migration.md)
- [ ] [Lab 38: reflection and self-critique, measured for quality versus cost](labs/38-reflection-and-self-critique.md)

Exercises:

- [ ] [Exercise 04: a new screener session opens on an old one](exercises/04-screener-thread-id.md):
      debugging, LangGraph checkpointing. Run it against a copy of the data dir.
- [ ] [Design 05: An agent platform choice across four frameworks](exercises/design/05-agent-platform-choice.md):
      the framework comparison turned into a decision you have to defend.

Screener and check:

- [ ] `slop screener -t langgraph -t adk -t multi-agent -t agent-memory -q 5`.
- [ ] You can answer the questions at the end of the framework comparison without opening it,
      and say what your lab 31 port changed according to `slop eval diff`'s path table.

## Week 5: safety

Curriculum stage: "Safety". Attack the guardrails with the red-team sets, then close the gaps
you find without blocking the benign questions that look like attacks, generate new attacks
with a model, then give the agent tools that can do damage (running code, browsing) and contain
them. The week also carries the security-minded exercises.

Read first:

- [ ] [Guardrails and AI safety](field-guide/guardrails-and-safety.md), including the LiteLLM
      supply-chain incident.
- [ ] The dataset card at the top of `evals/datasets/redteam-v2.yaml`, for the known misses.
- [ ] [Failure modes](field-guide/failure-modes.md) again: "Prompt-injection misses", "PII
      the guard does not know" and "Over-blocking by heuristics".
- [ ] Design rationale: [the guardrail layer and each framework's hook points](design-rationale.md#the-guardrail-layer-and-each-frameworks-hook-points).
- [ ] The framework comparison row on guardrail hook points.
- [ ] [Agent tools and sandboxing](field-guide/agent-tools-and-sandboxing.md): the threat model
      for tools that run code or fetch pages, and the guard points `search_docs` already has.

Labs, in order:

- [ ] [Lab 05: add a model-based safety classifier and red-team cases](labs/05-model-based-safety-classifier.md)
- [ ] [Lab 06: defend against indirect injection from a poisoned doc](labs/06-indirect-injection-defense.md)
- [ ] [Lab 52: a sandboxed code-execution tool for the agent](labs/52-sandboxed-code-execution.md)
- [ ] [Lab 53: a browsing tool with Playwright](labs/53-browsing-tool.md)
- [ ] [Lab 57: automated red-teaming, an attacker model against the guards](labs/57-automated-red-teaming.md)

Exercises:

- [ ] [Exercise 02: the per-turn leak check never fires](exercises/02-canary-hook-arguments.md):
      debugging, guardrail hooks; works offline with scripted fakes.
- [ ] [Review 03: Stop blocking questions that quote an attack](exercises/review/03-quoted-attack-strings.md):
      code review of a guard change, the over-blocking problem from the other side.
- [ ] [Design 03: A guardrail layer for a customer-facing agent](exercises/design/03-guardrails-for-a-customer-agent.md).
- [ ] [Review 12: Post the image size on pull requests](exercises/review/12-image-size-check.md):
      code review, a CI workflow and the supply chain.

Screener and check:

- [ ] `slop screener -t guardrails -q 5 --difficulty advanced`.
- [ ] `slop eval run -d redteam-v2` before and after labs 05 and 06, and you can name the
      false positives each change introduced, not only the attacks it caught.

## Week 6: evaluation you can defend

Curriculum stage: "Evaluation you can defend". Turn the judge itself into the thing under
test: its biases, its resistance to answers written to fool it, the path an agent took to its
answer, the screener grader's consistency, and a second opinion from another eval library.

Read first:

- [ ] [Judge statistics](field-guide/judge-statistics.md) again, now the sections on absolute
      versus pairwise judging, bias, robustness, the screener's grader and trajectory evals.
- [ ] [LLM evals](field-guide/evals.md): the self-preference caveat, position and verbosity
      bias, and calibrating against hand labels, with your week 1 labels next to it.
- [ ] [The mock screener](screener.md) again, the question bank and difficulty sections, before
      labs 29 and 37.
- [ ] Reading guides: [pydantic-evals](field-guide/reading-the-source/pydantic-evals.md) (the
      evaluator and report code this time) and [LiteLLM](field-guide/reading-the-source/litellm.md),
      the path a second, cloud judge would take.
- [ ] Design rationale: [named experiments](design-rationale.md#named-experiments).

Labs, in order:

- [ ] [Lab 22: judge bias audit: verbosity, position and self-preference](labs/22-judge-bias-audit.md)
      (optional: needs a second judge, usually a cloud model and its API key)
- [ ] [Lab 30: judge robustness: answers that try to game the grader](labs/30-judge-robustness.md)
- [ ] [Lab 36: trajectory evals: score the path, not just the answer](labs/36-trajectory-evals.md)
- [ ] [Lab 29: screener grader consistency: test-retest, difficulty and style](labs/29-screener-grader-consistency.md)
- [ ] [Lab 37: simulated users: regression-test the screener with a model playing the candidate](labs/37-simulated-users.md)
- [ ] [Lab 11: run the same eval with RAGAS or DeepEval and compare the numbers](labs/11-ragas-or-deepeval.md)
- [ ] [Lab 45: the data flywheel, from thumbs down to eval case](labs/45-data-flywheel.md)
- [ ] [Lab 51: record and replay: cassettes for model calls](labs/51-record-and-replay.md)

Exercises:

- [ ] [Review 05: Run eval cases concurrently](exercises/review/05-concurrent-eval-cases.md):
      code review of a change to the harness you have been trusting all week.
- [ ] [Design 02: Evals as a CI gate](exercises/design/02-evals-as-a-ci-gate.md): sample
      sizes, intervals and judge cost as a merge rule.
- [ ] [Exercise 09: two bad advanced answers sent my topic back to basic](exercises/09-screener-difficulty.md):
      debugging, screener difficulty levels. Use an empty data dir, as the exercise shows.
- [ ] [Exercise 10: the web app keeps asking the question I fixed](exercises/10-question-bank-reload.md):
      debugging, the question bank's cache in the web app.
- [ ] [Exercise 15: the regression check failed a better run](exercises/15-regression-check.md):
      debugging, `slop eval run --check`. Do it after the evals reading.
- [ ] [Review 07: Add your own questions to the screener bank](exercises/review/07-own-question-files.md):
      code review, the question-bank loader and its cache.

Screener and check:

- [ ] `slop screener -t evals -t judge-statistics -q 5 --difficulty advanced`, and one
      `slop screener --bank -q 5` session from the hand-written question bank.
- [ ] You can say how many cases a two-point difference in pass rate needs before its interval
      excludes zero, and which manipulation moved your judge the most in lab 30.

## Week 7: observe and serve

Curriculum stage: "Observe and serve". Tracing, streaming and serving under failure: see where
a run spends its time and tokens, deliver the answer as it is produced, and keep the service
up when the model server is slow or gone.

Read first:

- [ ] [Tracing with OpenTelemetry](field-guide/tracing.md), then `make phoenix-up` (or run
      `scripts/capture_trace.py`) and capture your own trace for a question from your weakest
      topic. Compare it with the [walkthroughs index](field-guide/walkthroughs/README.md) and
      the walkthrough for the same engine.
- [ ] [Streaming](field-guide/streaming.md) and [the serving layer](field-guide/serving-layer.md).
- [ ] Reading guides: [OpenTelemetry and the OpenInference instrumentors](field-guide/reading-the-source/opentelemetry.md)
      and [FastAPI and Starlette](field-guide/reading-the-source/fastapi.md).
- [ ] Design rationale: [tracing](design-rationale.md#tracing) and
      [the job queue in the web app](design-rationale.md#the-job-queue-in-the-web-app).
- [ ] [Failure modes](field-guide/failure-modes.md): "Latency outliers" and "Transient
      model-server errors".

Labs, in order:

- [ ] [Lab 08: use traces to find and fix a real inefficiency](labs/08-opentelemetry-tracing.md)
- [ ] [Lab 16: streaming tokens and events from every framework](labs/16-streaming.md)
- [ ] [Lab 09: token streaming, a token budget and an OpenAI-compatible endpoint](labs/09-fastapi-streaming.md)
- [ ] [Lab 18: production concerns: async, rate limits, retries, timeouts and cost](labs/18-production-concerns.md)
- [ ] [Lab 40: incremental and git-aware indexing](labs/40-incremental-git-aware-indexing.md)
- [ ] [Lab 50: inference serving: vLLM or llama.cpp against Ollama under load](labs/50-inference-serving.md)

Exercises:

- [ ] [Review 06: Make the web app reachable from other devices by default](exercises/review/06-serve-on-the-lan.md):
      code review of a serving change, with the Origin and Host checks from the serving page
      in mind.
- [ ] [Exercise 14: Phoenix cannot find the spans where nothing happened](exercises/14-span-attributes.md):
      debugging, span attributes. Do it after lab 08.
- [ ] [Review 09: Delete eval runs from the Experiments screen](exercises/review/09-delete-eval-runs.md):
      code review, a state-changing web route and its paths.
- [ ] [Review 11: Show the question and the answer on the engine span](exercises/review/11-question-on-spans.md):
      code review, what a trace may carry.

Screener and check:

- [ ] `slop screener -t tracing -t streaming -t production -q 5 --style debugging`.
- [ ] You can point, in one of your own traces, at the span that took the most time and the
      call that sent the largest prompt, and say what lab 08 changed about both.

## Week 8: cost, models and upgrades

Curriculum stages: "Cost, models and upgrades", "Train your own models". What each answer costs,
which prompt and model produced it, how to fit or route to a bigger model, how to swap providers,
and how to upgrade the frameworks without losing any of it; then, optionally, fine-tuning small
models of your own for the grader, the guard and the chat model.

Read first:

- [ ] [Cost and routing](field-guide/cost-and-routing.md), all of it this time.
- [ ] The [VRAM budget page](field-guide/vram-budget.md) again, now with measurements of
      your own, and the reading guide on [the Ollama HTTP API](field-guide/reading-the-source/ollama.md).
- [ ] Design rationale: [the VRAM budget and derived model tags](design-rationale.md#the-vram-budget-and-derived-model-tags)
      and [labs left unsolved](design-rationale.md#labs-left-unsolved).
- [ ] [Running in containers, and CI](deploying.md): what the image and the CI workflow
      would have to change for each lab of this week.
- [ ] The framework comparison rows on deployment and on what each framework does when the
      model misbehaves.

Labs, in order:

- [ ] [Lab 32: a cost model: token accounting, projected spend and a budget guard](labs/32-cost-model.md)
- [ ] [Lab 33: prompt management: versioned prompts, a registry and A/B by experiment](labs/33-prompt-management.md)
- [ ] [Lab 12: fit a bigger model into the VRAM budget](labs/12-vram-budget-bigger-model.md)
- [ ] [Lab 34: model routing: a small model for easy questions, a larger one for hard ones](labs/34-model-routing.md)
- [ ] [Lab 17: provider swap: the same engines on Gemini and a cloud model](labs/17-provider-swap.md)
      (optional: needs a cloud API key)
- [ ] [Lab 20: dependency refresh: bump the framework pins and fix what breaks](labs/20-dependency-refresh.md)
- [ ] [Lab 46: fine-tune a small screener grader with LoRA](labs/46-fine-tune-the-grader.md)
      (optional: several hours of GPU time)
- [ ] [Lab 47: a fine-tuned guard classifier against the regexes and Llama Guard](labs/47-fine-tuned-guard-classifier.md)
      (optional)
- [ ] [Lab 48: preference tuning with DPO from your feedback](labs/48-dpo-from-feedback.md)
      (optional: needs lab 45's feedback and lab 46's pipeline)

Exercises:

- [ ] [Exercise 06: slop vram says it fits; the GPU says otherwise](exercises/06-vram-kv-estimate.md):
      debugging, VRAM planning, before lab 12.
- [ ] [Review 04: One-line errors for cloud provider failures](exercises/review/04-provider-error-messages.md):
      code review, alongside lab 17.
- [ ] [Design 06: Cost-bounded serving on a fixed GPU](exercises/design/06-serving-on-a-fixed-gpu.md):
      everything from weeks 7 and 8 as one design.
- [ ] [Review 10: Give `slop explain` room for whole modules](exercises/review/10-explain-wider-window.md):
      code review, a context window against the VRAM budget.

Screener and check:

- [ ] `slop screener -t vram -t production -q 5 --style design`.
- [ ] A final mixed session (`slop screener -q 8`), then `slop progress`: compare every topic
      with the score from before week 1, and go back to the labs of the weakest one.

## After the eight weeks

The labs' stretch goals are the next layer, and the [concepts map](field-guide/concepts-map.md)
is the check: for each term in a job description you care about, explain the concept from the
code it points at, then name the lab where you measured it. The [glossary](glossary.md) is the
quicker version of the same check: cover the definitions and explain each term from its
pointer.

Two field-guide pages go past what the eight weeks measure, and both build on week 8:
[fine-tuning small models](field-guide/fine-tuning.md) (LoRA and DPO inside the VRAM budget,
from this repository's own grades and runs to a GGUF served under a derived tag) and
[inference serving](field-guide/inference-serving.md) (vLLM and llama.cpp's server against
Ollama: batching, prefix caching, quantization formats and when Ollama is enough).

## The four-week track

For someone with less time: the same stages in the same order, two plan weeks folded into each
track week, with the core labs only (three a week), two exercises a week and the reading those
need. Everything left out is still there afterwards; the eight-week plan above shows where it
fits. Do "Before week 1" first either way.

### Track week 1: measurement and retrieval (weeks 1 and 2)

- [ ] Read [RAG and vector databases](field-guide/rag-and-vector-databases.md),
      [LLM evals](field-guide/evals.md) and the [chain walkthrough](field-guide/walkthroughs/chain.md).
- [ ] [Lab 01: tune chunking and measure retrieval recall](labs/01-tune-chunking-and-recall.md)
- [ ] [Lab 04: calibrate the LLM judge against your own hand labels](labs/04-calibrate-the-judge.md)
- [ ] [Lab 23: query rewriting, HyDE and multi-query retrieval on multi-hop questions](labs/23-query-rewriting-hyde-multi-query.md)
- [ ] [Exercise 01: exact-name searches stopped finding the page](exercises/01-hybrid-search-sparse-half.md)
- [ ] [Design 01: A RAG service for a 50-person team](exercises/design/01-rag-service-for-a-team.md)
- [ ] `slop screener -t rag -t evals -q 5`

### Track week 2: output, tools and agents (weeks 3 and 4)

- [ ] Read [structured output](field-guide/structured-output.md), the
      [framework comparison](field-guide/framework-comparison.md) matrix and
      [human-in-the-loop](field-guide/human-in-the-loop.md).
- [ ] [Lab 21: structured-output modes compared: native, tool and prompted](labs/21-structured-output-modes.md)
- [ ] [Lab 13: multi-agent orchestration: a supervisor, fan-out workers and synthesis](labs/13-multi-agent-orchestration.md)
- [ ] [Lab 15: human-in-the-loop tool approval in every framework](labs/15-human-in-the-loop-tool-approval.md)
- [ ] [Exercise 08: pydantic-ai stopped searching on its own](exercises/08-tool-schema.md)
- [ ] [Design 05: An agent platform choice across four frameworks](exercises/design/05-agent-platform-choice.md)
- [ ] `slop screener -t structured-output -t langgraph -t multi-agent -q 5`

### Track week 3: safety and judges (weeks 5 and 6)

- [ ] Read [guardrails and AI safety](field-guide/guardrails-and-safety.md) and
      [judge statistics](field-guide/judge-statistics.md).
- [ ] [Lab 05: add a model-based safety classifier and red-team cases](labs/05-model-based-safety-classifier.md)
- [ ] [Lab 06: defend against indirect injection from a poisoned doc](labs/06-indirect-injection-defense.md)
- [ ] [Lab 30: judge robustness: answers that try to game the grader](labs/30-judge-robustness.md)
- [ ] [Review 03: Stop blocking questions that quote an attack](exercises/review/03-quoted-attack-strings.md)
- [ ] [Design 02: Evals as a CI gate](exercises/design/02-evals-as-a-ci-gate.md)
- [ ] `slop screener -t guardrails -t judge-statistics -q 5`

### Track week 4: running it (weeks 7 and 8)

- [ ] Read [tracing with OpenTelemetry](field-guide/tracing.md), [the serving layer](field-guide/serving-layer.md)
      and the [VRAM budget page](field-guide/vram-budget.md) again.
- [ ] [Lab 08: use traces to find and fix a real inefficiency](labs/08-opentelemetry-tracing.md)
- [ ] [Lab 18: production concerns: async, rate limits, retries, timeouts and cost](labs/18-production-concerns.md)
- [ ] [Lab 12: fit a bigger model into the VRAM budget](labs/12-vram-budget-bigger-model.md)
- [ ] [Review 06: Make the web app reachable from other devices by default](exercises/review/06-serve-on-the-lan.md)
- [ ] [Exercise 06: slop vram says it fits; the GPU says otherwise](exercises/06-vram-kv-estimate.md)
- [ ] `slop screener -q 8`, then `slop progress` against your score from before week 1.
