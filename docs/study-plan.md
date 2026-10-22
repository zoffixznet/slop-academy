# A four-week study plan

Four weeks through the field guide, the source reading guides, the engine walkthroughs, all
thirty-eight labs and the mock screener. The labs come in the same order as the Curriculum screen
(`slop curriculum`), in the same stages, so the plan and the screen never disagree about
what comes next; each week covers whole stages.

Each week assumes roughly a working week of focused time. Labs marked optional need
something outside the repository (a Postgres server, a cloud API key) and nothing later
depends on them. Do the reading before the labs of the same week: every lab assumes the
field guide page it names.

How to work through a lab:

- Run a baseline before changing anything, and name every eval run after the lab
  (`slop eval run -x lab01-baseline`, then `-x lab01-chunk800`). The Curriculum screen lists
  runs named `labNN-...` under their lab, and `slop eval diff` compares two of them with
  paired intervals.
- Set the lab's status as you go: `slop curriculum 1 --set attempted`, then `--set done`
  once the eval shows the result the lab asks for (or you can explain why it does not).
- Where `docs/labs/solutions/` has notes for a lab, read them only after your own attempt.

## Before week 1

- [ ] Follow the README's quick start until `slop ask` returns a cited answer and
      `slop doctor` is clean.
- [ ] Read the [VRAM budget page](field-guide/vram-budget.md) and run `slop vram`, so you
      know what fits before running evals for an hour.
- [ ] Run one short screener session (`slop screener -q 3`) to get a first, honest score
      per topic. `slop progress` shows it; compare it with the end of week 4.

## Week 1: measure retrieval, then improve it

Curriculum stages: "Measure retrieval before changing it" and "Better retrieval". The week's
point is the habit every later lab depends on: a number, an interval and a paired diff
before any claim that something got better.

Read first:

- [ ] [RAG and vector databases](field-guide/rag-and-vector-databases.md) and
      [LLM evals](field-guide/evals.md), including the questions at the end of each.
- [ ] Walkthrough: [chain](field-guide/walkthroughs/chain.md), the baseline every other
      engine is compared with, with the engine's source open beside it.
- [ ] Reading guides: [Qdrant client](field-guide/reading-the-source/qdrant-client.md) and
      [pydantic-evals](field-guide/reading-the-source/pydantic-evals.md).

Labs, in order:

- [ ] [Lab 01: tune chunking and measure retrieval recall](labs/01-tune-chunking-and-recall.md)
- [ ] [Lab 02: add a cross-encoder reranker and measure it](labs/02-cross-encoder-reranker.md)
- [ ] [Lab 04: calibrate the LLM judge against your own hand labels](labs/04-calibrate-the-judge.md)
- [ ] [Lab 19: judge statistics: sample sizes, pairwise scoring and agreement with hand labels](labs/19-judge-statistics.md)
- [ ] [Lab 23: query rewriting, HyDE and multi-query retrieval on multi-hop questions](labs/23-query-rewriting-hyde-multi-query.md)
- [ ] [Lab 24: metadata-filtered retrieval and source routing](labs/24-metadata-filters-and-source-routing.md)
- [ ] [Lab 25: long context versus RAG inside an 8K window](labs/25-long-context-versus-rag.md)
- [ ] [Lab 03: swap the vector store to pgvector](labs/03-pgvector-store.md) (optional: needs
      a Postgres server with pgvector)
- [ ] [Lab 27: semantic caching in front of generation](labs/27-semantic-caching.md)
- [ ] [Lab 28: GraphRAG-lite: entities, relations and graph-neighbourhood retrieval](labs/28-graphrag-lite.md)

Screener and check:

- [ ] `slop screener -t rag -t evals -t judge-statistics -q 5`, at least one session with
      `--style debugging`.
- [ ] You can say, for each retrieval change you made, how much recall@5 moved and whether
      the paired interval excluded zero.

## Week 2: structured output, tools and agent architectures

Curriculum stages: "Structured output and tools" and "Agent architectures". Now the four
frameworks matter: the same behaviour built four ways, and the reasons the shapes differ.

Read first:

- [ ] [Framework comparison](field-guide/framework-comparison.md): the matrix, then the
      rows on state, structured output, tools, retries, memory and human-in-the-loop.
- [ ] [Structured output](field-guide/structured-output.md), [LangChain](field-guide/langchain.md),
      [LangGraph](field-guide/langgraph.md), [PydanticAI](field-guide/pydantic-ai.md) and
      [Google ADK](field-guide/google-adk.md).
- [ ] Walkthroughs: [langgraph](field-guide/walkthroughs/langgraph.md),
      [pydantic-ai](field-guide/walkthroughs/pydantic-ai.md),
      [adk](field-guide/walkthroughs/adk.md), [lc-agent](field-guide/walkthroughs/lc-agent.md)
      and [screener](field-guide/walkthroughs/screener.md).
- [ ] Reading guides: [PydanticAI](field-guide/reading-the-source/pydantic-ai.md),
      [LangChain](field-guide/reading-the-source/langchain.md),
      [LangGraph](field-guide/reading-the-source/langgraph.md) and
      [Google ADK](field-guide/reading-the-source/google-adk.md). Pick one to read
      end to end this week; skim the others for the hook points the labs use.

Labs, in order:

- [ ] [Lab 21: structured-output modes compared: native, tool and prompted](labs/21-structured-output-modes.md)
- [ ] [Lab 26: tool-calling reliability across models](labs/26-tool-calling-reliability.md)
- [ ] [Lab 10: expose search_docs as an MCP server and consume it from another framework](labs/10-mcp-search-docs.md)
- [ ] [Lab 13: multi-agent orchestration: a supervisor, fan-out workers and synthesis](labs/13-multi-agent-orchestration.md)
- [ ] [Lab 14: agent memory: session state versus long-term stores](labs/14-agent-memory.md)
- [ ] [Lab 35: context engineering inside an 8K window](labs/35-context-engineering.md)
- [ ] [Lab 15: human-in-the-loop tool approval in every framework](labs/15-human-in-the-loop-tool-approval.md)
- [ ] [Lab 07: rebuild the screener as an ADK 2.x Workflow with human-in-the-loop](labs/07-adk-workflow-screener.md)
- [ ] [Lab 31: framework migration: port the corrective-RAG graph and prove it behaves the same](labs/31-framework-migration.md)
- [ ] [Lab 38: reflection and self-critique, measured for quality versus cost](labs/38-reflection-and-self-critique.md)

Screener and check:

- [ ] `slop screener -t langchain -t langgraph -t pydantic-ai -t adk -t structured-output -q 5`,
      and one session on `-t mcp -t multi-agent -t agent-memory`.
- [ ] One `--style code-reading` session: the questions come from this repository's own
      functions, so the walkthroughs are fair game.
- [ ] You can answer the questions at the end of the framework comparison without opening it.

## Week 3: safety, and a judge you can defend

Curriculum stages: "Safety" and "Evaluation you can defend". Attack the guardrails, then
turn the judge, the agents' tool-call paths and the screener's grader into the system under
test.

Read first:

- [ ] [Guardrails and AI safety](field-guide/guardrails-and-safety.md), and the dataset
      card at the top of `evals/datasets/redteam-v2.yaml` for the known misses.
- [ ] [LLM evals](field-guide/evals.md) again, the judge and calibration sections, with
      your week 1 hand labels next to it.
- [ ] Reading guides: [pydantic-evals](field-guide/reading-the-source/pydantic-evals.md)
      (the evaluator and report code this time) and [LiteLLM](field-guide/reading-the-source/litellm.md).

Labs, in order:

- [ ] [Lab 05: add a model-based safety classifier and red-team cases](labs/05-model-based-safety-classifier.md)
- [ ] [Lab 06: defend against indirect injection from a poisoned doc](labs/06-indirect-injection-defense.md)
- [ ] [Lab 22: judge bias audit: verbosity, position and self-preference](labs/22-judge-bias-audit.md)
      (optional: needs a second judge, usually a cloud model and its API key)
- [ ] [Lab 30: judge robustness: answers that try to game the grader](labs/30-judge-robustness.md)
- [ ] [Lab 36: trajectory evals: score the path, not just the answer](labs/36-trajectory-evals.md)
- [ ] [Lab 29: screener grader consistency: test-retest, difficulty and style](labs/29-screener-grader-consistency.md)
- [ ] [Lab 37: simulated users: regression-test the screener with a model playing the candidate](labs/37-simulated-users.md)
- [ ] [Lab 11: run the same eval with RAGAS or DeepEval and compare the numbers](labs/11-ragas-or-deepeval.md)

Screener and check:

- [ ] `slop screener -t guardrails -t evals -t judge-statistics -q 5 --difficulty advanced`.
- [ ] `slop eval run -d redteam-v2` before and after labs 5 and 6, and you can name the
      false positives each change introduced, not only the attacks it caught.

## Week 4: running it for real

Curriculum stage: "Running it for real". Tracing, streaming, serving, failure handling,
cost, prompt versions, model placement and routing, and upgrades: the work that keeps the
same engines useful outside a notebook.

Read first:

- [ ] [Tracing with OpenTelemetry](field-guide/tracing.md), then capture your own trace for
      a question from your weakest topic with `scripts/capture_trace.py` and compare it
      with the [walkthroughs](field-guide/walkthroughs/README.md).
- [ ] [The serving layer](field-guide/serving-layer.md) and the
      [VRAM budget page](field-guide/vram-budget.md) again, now with measurements of your own.
- [ ] The framework comparison rows on streaming, tracing hooks, deployment and failure
      handling.

Labs, in order:

- [ ] [Lab 08: use traces to find and fix a real inefficiency](labs/08-opentelemetry-tracing.md)
- [ ] [Lab 16: streaming tokens and events from every framework](labs/16-streaming.md)
- [ ] [Lab 09: token streaming, a token budget and an OpenAI-compatible endpoint](labs/09-fastapi-streaming.md)
- [ ] [Lab 18: production concerns: async, rate limits, retries, timeouts and cost](labs/18-production-concerns.md)
- [ ] [Lab 32: a cost model: token accounting, projected spend and a budget guard](labs/32-cost-model.md)
- [ ] [Lab 33: prompt management: versioned prompts, a registry and A/B by experiment](labs/33-prompt-management.md)
- [ ] [Lab 12: fit a bigger model into the VRAM budget](labs/12-vram-budget-bigger-model.md)
- [ ] [Lab 34: model routing: a small model for easy questions, a larger one for hard ones](labs/34-model-routing.md)
- [ ] [Lab 17: provider swap: the same engines on Gemini and a cloud model](labs/17-provider-swap.md)
      (optional: needs a cloud API key)
- [ ] [Lab 20: dependency refresh: bump the framework pins and fix what breaks](labs/20-dependency-refresh.md)

Screener and check:

- [ ] `slop screener -t tracing -t streaming -t production -t vram -q 5 --style design`.
- [ ] A final mixed session (`slop screener -q 8`), then `slop progress`: compare every
      topic with the score from before week 1, and go back to the labs of the weakest one.

## After the four weeks

The labs' stretch goals are the next layer, and the [concepts map](field-guide/concepts-map.md)
is the check: for each term in a job description you care about, explain the concept from
the code it points at, then name the lab where you measured it.
