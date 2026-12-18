# The learning path

Everything the repository has for practice, in levels rather than weeks: the field guide,
the engine walkthroughs, the source reading guides, all seventy labs, the debugging,
code-review and system-design exercises, and the mock screener. Each level says what it is
for, what to read, what to do and what "done" looks like. After Level 1 the path splits into
optional tracks by interest, so you can go deep in one area without doing everything.

The levels, tracks and estimates here are the same ones the Curriculum screen shows
(`./slop curriculum`, read from [labs/curriculum.yaml](labs/curriculum.yaml)), so the page and
the screen never disagree about what comes next. New to the project? Start with
[START-HERE.md](../START-HERE.md) at the repository root, then Level 0 below. When a term is
unfamiliar, the [glossary](glossary.md) defines it in a sentence or two, and the
[concepts map](field-guide/concepts-map.md) maps job-description vocabulary to the code and
the lab that deepens it; keep both open in a tab.

## How to read the estimates

Every unit carries a time estimate, so you can plan around the time you have rather than
around a calendar:

- **Reading** is given in minutes, from the page's length at about 160 words a minute, which
  is a slow, careful pace for technical prose with code in it. Skimming is faster; answering
  the questions at the end of a page is slower.
- **Labs** are given as hours *hands-on* (at the keyboard: reading the lab, changing the
  code, reading results) and hours of *unattended GPU time* (evals and ingests that run while
  you read the next page or do something else). The GPU hours assume a card that fits the
  default budget; on a smaller card or on CPU, multiply them.
- **Exercises** are given in hours. A debugging exercise is usually an hour, a code review an
  hour, a design exercise an hour and a half if you write the design down.
- **Screener sessions** are given in minutes for the number of questions asked.
- **Prerequisites** ("after lab 01") name the labs a lab builds on; the order within each
  section already respects them.

Each section ends with a **Time** line that adds its units up, and the last two sections
turn those sums into two example paces. The estimates are planning figures, not targets:
a lab that takes twice as long because the first idea did not move the numbers is a lab
that is working.

## How to work through it

Labs:

- Run a baseline before changing anything, and name every eval run after the lab
  (`./slop eval run -x lab01-baseline`, then `-x lab01-chunk800`). The Curriculum screen lists
  runs named `labNN-...` under their lab, `./slop eval diff RUN_A RUN_B` compares two of them
  with paired intervals, and `./slop eval history -p lab01-` charts them over time.
- Set the lab's status as you go: `./slop curriculum 1 --set attempted`, then `--set done`
  once the eval shows the result the lab asks for (or you can explain why it does not).
- Answer the lab's checkpoint questions before opening its notes. Where
  `docs/labs/solutions/` has notes for a lab, read them only after your own attempt; the
  Curriculum screen and `./slop curriculum NN` show the link once the lab is marked attempted.
- Labs marked optional need something outside the repository (a Postgres server, a cloud
  API key, a second judge); nothing later depends on them.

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

The screener:

- Take one short session before Level 1 (`./slop screener -q 3`) and answer honestly without
  looking anything up: it is a baseline, and `./slop progress` keeps it. A first session asks
  basic questions on the Level 1 topics, and "I don't know" is a fine answer: it scores 0
  and shows what to read. Each section below
  ends with a session on its topics; the screener weights later questions toward the topics
  and styles you scored lowest on, so the sessions get harder where they should.
- [screener.md](screener.md) explains the topics, the five question styles and how the
  difficulty level of a topic moves with your scores. The topic names in the commands below
  are the ones `./slop screener --topic` accepts.

## Level 0: get it running

From a fresh checkout to a first measured result. Start `make setup` (section 1 of the first
hour) and read the guides below while it downloads: what a language model does with your
text, what tokens and the context window are, and what RAG is. Then ask your first question,
see where the answer came from, and measure one change for lab 01 the way every later lab
measures its own.

A preview of where the course goes: the first hour answers via the `chain` engine, which
always searches the documents first and then answers, while the course's agent engines give
the model tools, such as that search, and let it decide which one to call and when. That loop
is what the `tool call(s)` count on the first hour's trace line counts, and Level 2's guide
[Tools and agents](learn/13-tool-calling-and-the-agent-loop.md) explains it when you get there.

Learn first (while `make setup` runs):

- [ ] 30 min: [What a language model actually does with your
      text](learn/01-how-language-models-work.md)
- [ ] 25 min: [Tokens, the context window and what a chat really
      is](learn/02-tokens-context-and-chat.md)
- [ ] 30 min: [RAG from first principles: answering from documents instead of
      memory](learn/03-what-rag-is.md)

Then:

- [ ] [Your first hour](first-hour.md): 1 h hands-on, 0.5 h GPU. The downloads and the
      first index build are most of the GPU time; `./slop doctor` says when they are done.
- [ ] 30 min: [The GPU, the CPU and the model that half
      fits](learn/12-running-models-locally.md#the-gpu-the-cpu-and-the-model-that-half-fits)
      and [Loading, keeping and juggling
      models](learn/12-running-models-locally.md#loading-keeping-and-juggling-models) in the
      guide on running models locally (Level 1 reads all of it), then `./slop vram` once, so you
      know what fits next to whatever else uses the GPU before running evals for an hour; and
      [Explaining the code](explain.md), so `./slop explain` is at hand when a lab points at a
      function.
- [ ] 10 min: [the mock screener](screener.md), then the baseline session:
      `./slop screener -q 3`, and `./slop progress` to see it recorded.

**Done when:** `./slop doctor` passes, you have one eval run named after lab 01 and one
screener score in `./slop progress`.

**Time:** 1 h of labs plus 0.5 h of unattended GPU time, 1.9 h of reading, 0 h of exercises and 0.2 h of screener sessions: about 3.1 h at the keyboard.

## Level 1: foundations

What every later lab assumes: how retrieval works and how to measure it, how a structured
answer is forced out of a model and checked, how an eval judge is calibrated before it is
believed, what a guardrail catches, and one engine (`chain`) read end to end. The habit the
level teaches is the one every later lab depends on: a number, an interval and a paired diff
before any claim that something got better.

Learn first:

- [ ] 25 min: [Embeddings: turning meaning into numbers you can
      search](learn/04-embeddings-and-similarity.md)
- [ ] 20 min: [Keyword search, hybrid search and how two rankings become
      one](learn/05-keyword-and-hybrid-search.md)
- [ ] 25 min: [Prompts are code: instructions, examples and system
      prompts](learn/06-prompting-basics.md)
- [ ] 25 min: [Getting data, not prose: schemas, validation and
      retries](learn/07-structured-output.md)
- [ ] 30 min: [How do you know it works? Evals from scratch](learn/08-evals-from-scratch.md)
- [ ] 30 min: [Is the difference real? Just enough statistics for
      evals](learn/09-statistics-for-evals.md)
- [ ] 25 min: [Why the same prompt gives different answers: sampling, temperature and
      confidence](learn/10-sampling-and-logprobs.md)
- [ ] 30 min: [Prompt injection and guardrails: when text is both data and
      instructions](learn/11-prompt-injection-and-guardrails.md)
- [ ] 30 min: [Running a model on your own GPU: weights, quantization and
      memory](learn/12-running-models-locally.md)

Read first:

- [ ] 40 min: [RAG and vector databases](field-guide/rag-and-vector-databases.md), including
      the questions at the end; the sections on vector index tuning, multimodal retrieval,
      multi-vector and learned sparse retrieval, and chunk context belong to Level 3.
- [ ] 35 min: [LLM evals](field-guide/evals.md): datasets, retrieval metrics, the judge, how
      to read a report and how to calibrate it; record-and-replay tests belong to Level 3.
- [ ] 15 min: [Judge statistics](field-guide/judge-statistics.md), the sections on intervals,
      paired diffs and sample sizes only; the bias and trajectory sections belong to the evals
      track.
- [ ] 25 min: [Structured output validation](field-guide/structured-output.md): why a
      schema-valid object is never enough and which output modes failed on a local model.
- [ ] 20 min: [Tokens, sampling and logprobs](field-guide/tokens-and-sampling.md): what a
      token is, what the chat template adds to every call, what the sampler does and which
      engine path sends which option, before lab 65. Every later comparison of engines or
      models leans on the table of sampling paths.
- [ ] 25 min: [Guardrails and AI safety](field-guide/guardrails-and-safety.md): the input,
      context and output checks, and the supply-chain lesson; automated red-teaming belongs
      to Level 3.
- [ ] 30 min: [Running local models on a VRAM budget](field-guide/vram-budget.md): where the
      memory goes, the knobs that move it, a worked measurement and how to debug a model that
      does not fit, before lab 05 puts a third model on the GPU. Every later lab that loads
      another model leans on this page.
- [ ] 15 min: one engine end to end: the [walkthroughs index](field-guide/walkthroughs/README.md),
      then [walkthrough: chain](field-guide/walkthroughs/chain.md) with
      `src/slop_academy/engines/chain.py` open beside it. Every other engine is compared with
      this one.
- [ ] 15 min: [the reading guides index](field-guide/reading-the-source/README.md), then the
      [Qdrant client](field-guide/reading-the-source/qdrant-client.md) and
      [pydantic-evals](field-guide/reading-the-source/pydantic-evals.md) guides: the store the
      retriever talks to and the harness the evals run on.
- [ ] 5 min: the text-splitter entries of the [LangChain reading guide](field-guide/reading-the-source/langchain.md),
      how the chunker that lab 01 tunes actually cuts.
- [ ] 10 min: [the Ollama HTTP API](field-guide/reading-the-source/ollama.md) reading guide:
      `/api/chat` with `keep_alive` and `/api/ps`, which is what `./slop vram` measures, before
      lab 05.
- [ ] 35 min: [Failure modes seen in the evals](field-guide/failure-modes.md): the table at
      the top first, then the entries on unfounded citations, paraphrased quotes and judge
      optimism; the rest is reference for the tracks.
- [ ] 15 min: design rationale, three sections: [the shared Engine interface](design-rationale.md#the-shared-engine-interface),
      [one retriever for every framework](design-rationale.md#one-retriever-for-every-framework)
      and [pydantic-evals with intervals and paired diffs](design-rationale.md#pydantic-evals-with-intervals-and-paired-diffs).
      Most labs undo or extend one of these choices.
- [ ] 20 min: the README's [Evals](../README.md#evals), [Experiments and intervals](../README.md#experiments-and-intervals)
      and [Choosing a judge](../README.md#choosing-a-judge) sections, before the first full
      `./slop eval run` with the judge on.

Labs, in order:

- [ ] [Lab 01: tune chunking and measure retrieval recall](labs/01-tune-chunking-and-recall.md): 2 h hands-on, 0.5 h GPU.
      The measure-change-diff loop on the cheapest metric there is; the first hour ran its
      first step for you.
- [ ] [Lab 04: calibrate the LLM judge against your own hand labels](labs/04-calibrate-the-judge.md): 3 h hands-on, 1 h GPU; after lab 01.
      Your hand labels from this lab are reused by labs 19 and 22.
- [ ] [Lab 05: add a model-based safety classifier and red-team cases](labs/05-model-based-safety-classifier.md): 3 h hands-on, 1 h GPU; after lab 04.
      Measure the guard on both red-team sets before and after; `evals/datasets/redteam-v2.yaml`'s
      dataset card lists the cases the heuristics miss.
- [ ] [Lab 65: tokens, sampling and logprobs, the model below the API](labs/65-tokens-sampling-logprobs.md): 5 h hands-on, 0.75 h GPU; after lab 01.
      The model below the framework: token counts by kind of text, the template's tokens,
      what temperature, top-p and a seed do to the answers, and a logprob confidence checked
      for calibration. Needs Ollama 0.12.11 or later for logprobs.

Exercises:

- [ ] [Exercise 01: exact-name searches stopped finding the page](exercises/01-hybrid-search-sparse-half.md): 1 h.
      Debugging, hybrid retrieval. Take the retrieval-only reference run first.
- [ ] [Exercise 03: a cited quote says the opposite of the docs](exercises/03-citation-normaliser.md): 1 h.
      Debugging, citation checks; works offline.
- [ ] [Exercise 05: scores went up and nothing changed](exercises/05-judge-rubric.md): 1 h.
      Debugging, the judge. Do it after lab 04, with your hand labels at hand.
- [ ] [Exercise 02: the per-turn leak check never fires](exercises/02-canary-hook-arguments.md): 1 h.
      Debugging, guardrail hooks; works offline with scripted fakes.
- [ ] [Exercise 11: marking a lab done does nothing](exercises/11-curriculum-status.md): 1 h.
      Debugging, the curriculum's status store; works offline.
- [ ] [Review 01: Show the effective settings in `slop doctor`](exercises/review/01-doctor-settings.md): 1 h.
      Code review, configuration and output: the gentlest of the thirteen.
- [ ] [Review 08: Keep a note with each lab's status](exercises/review/08-lab-notes.md): 1 h.
      Code review, the curriculum's progress database and its upgrade.

Screener:

- [ ] 30 min: `./slop screener -t rag -t evals -t structured-output -t guardrails -q 5`.
- [ ] 20 min: `./slop screener -t rag -q 3 --style debugging`.

**Done when:** From your own runs you can say what moved recall@5 and whether the paired
interval excluded zero, how far the judge agreed with your hand labels, and what the guard
misses on the red-team sets.

**Time:** 13 h of labs plus 3.2 h of unattended GPU time, 9.1 h of reading, 7 h of exercises and 0.8 h of screener sessions: about 29.9 h at the keyboard.

## Level 2: practitioner

The four frameworks as working tools: agents that call tools reliably and pause for a person,
traces that show where time and tokens go, a cost model, and error analysis: reading failing
answers until you can name what goes wrong, and deciding from the counts which evals to
write. The "Everyone" section is for
everyone; then pick one track and do its Level 2 part. The other tracks keep; come back to
them after Level 3 of the first, or whenever a job needs one.

### Everyone

Learn first:

- [ ] 30 min: [Tools and agents: letting the model decide what to do
      next](learn/13-tool-calling-and-the-agent-loop.md)
- [ ] 35 min: [LangChain, LangGraph, PydanticAI and Google ADK: what each is and why there are
      four](learn/15-why-frameworks.md)
- [ ] 30 min: [Graphs, state and checkpoints: workflows that branch, pause and
      resume](learn/16-graphs-state-and-checkpoints.md)
- [ ] 30 min: [MCP and friends: tools that live in another
      process](learn/14-mcp-and-tool-protocols.md)
- [ ] 25 min: [Seeing inside a run: traces and spans](learn/17-tracing-and-observability.md)

Read first:

- [ ] 15 min: [Framework comparison](field-guide/framework-comparison.md): the matrix, then
      the rows on structured output modes, tool definition, retries and human-in-the-loop.
- [ ] 35 min: [Framework verdicts](field-guide/framework-verdicts.md): what each framework
      got right and wrong here, what it cost in calls and latency, and when to pick it.
- [ ] 90 min: the four framework pages, [LangChain](field-guide/langchain.md),
      [LangGraph](field-guide/langgraph.md), [PydanticAI](field-guide/pydantic-ai.md) and
      [Google ADK](field-guide/google-adk.md). Read the one you know least first.
- [ ] 35 min: [Tool protocols](field-guide/tool-protocols.md): how a function becomes a tool
      schema in each framework, what happens to a bad call, and how reliably small models
      call tools; the A2A, benchmarking, many-tools and tool-poisoning sections belong to
      Level 3, and the remote MCP section to lab 10's second part.
- [ ] 20 min: [Human-in-the-loop](field-guide/human-in-the-loop.md): interrupts, approvals
      and resumption in every framework, and what re-runs on resume; the durable-execution
      section belongs to lab 15's second part.
- [ ] 35 min: [Tracing with OpenTelemetry](field-guide/tracing.md), then `make phoenix-up`
      (or `scripts/capture_trace.py`) and capture your own trace for a question from your
      weakest screener topic.
- [ ] 25 min: [Cost and routing](field-guide/cost-and-routing.md): token accounting per run
      and per row, the price table and the guards.
- [ ] 25 min: [Error analysis](field-guide/error-analysis.md): open and axial coding, counting
      failure categories with intervals, turning a category into a fix or an evaluator, and
      agreement with yourself and with a model labeller, before lab 64.
- [ ] 10 min: [Coding agents as your own tool](field-guide/agent-tools-and-sandboxing.md#coding-agents-as-your-own-tool)
      in the agent tools page: instruction files such as AGENTS.md, skills, and checking an
      agent's change with tests that fail without it and evals run before and after, before
      review 13.
- [ ] 20 min: the other engine walkthroughs, [pydantic-ai](field-guide/walkthroughs/pydantic-ai.md),
      [lc-agent](field-guide/walkthroughs/lc-agent.md), [adk](field-guide/walkthroughs/adk.md)
      and [langgraph](field-guide/walkthroughs/langgraph.md): watch where each one validates,
      retries and falls back.
- [ ] 40 min: the reading guides into [PydanticAI](field-guide/reading-the-source/pydantic-ai.md),
      [LangChain](field-guide/reading-the-source/langchain.md), [LangGraph](field-guide/reading-the-source/langgraph.md)
      and [Google ADK](field-guide/reading-the-source/google-adk.md). Pick one to read end
      to end; skim the others for the hook points the labs use.
- [ ] 10 min: [OpenTelemetry and the OpenInference instrumentors](field-guide/reading-the-source/opentelemetry.md),
      the path a span takes from an engine to Phoenix.
- [ ] 5 min: item 12 of the [LiteLLM reading guide](field-guide/reading-the-source/litellm.md),
      `cost_calculator.py`: a price table in library form, the shape lab 32's cost model takes.
- [ ] 10 min: four sections of [the serving layer](field-guide/serving-layer.md):
      [shape of the app](field-guide/serving-layer.md#shape-of-the-app),
      [the job lock and the VRAM budget](field-guide/serving-layer.md#the-job-lock-and-the-vram-budget),
      [failures](field-guide/serving-layer.md#failures) and
      [keeping other web pages out](field-guide/serving-layer.md#keeping-other-web-pages-out):
      how the web app wraps the engines and keeps model work inside the budget, which the
      labs on conversations, citations, incremental indexing and feedback build on.
- [ ] 10 min: the [FastAPI and Starlette reading guide](field-guide/reading-the-source/fastapi.md),
      the routes, templates and form handling those labs change.
- [ ] 10 min: design rationale: [validated outputs with bounded retries](design-rationale.md#validated-outputs-with-bounded-retries),
      [mechanically checked citations](design-rationale.md#mechanically-checked-citations)
      and [tracing](design-rationale.md#tracing).

Labs, in order:

- [ ] [Lab 21: structured-output modes compared: native, tool and prompted](labs/21-structured-output-modes.md): 4 h hands-on, 2 h GPU; after lab 04.
      How each framework gets an object out of a small model, measured.
- [ ] [Lab 26: tool-calling reliability across models](labs/26-tool-calling-reliability.md): 3 h hands-on, 2 h GPU; after lab 21.
      How often each model calls `search_docs` correctly: the number every agent lab rests on.
- [ ] [Lab 15: human-in-the-loop tool approval in every framework](labs/15-human-in-the-loop-tool-approval.md): 8 h hands-on, 2 h GPU; after lab 26.
      Pause, persist and resume in four frameworks, with a scripted approver for the evals;
      then kill a checkpointed agent at every step and keep its side effects exactly-once.
- [ ] [Lab 08: use traces to find and fix a real inefficiency](labs/08-opentelemetry-tracing.md): 3 h hands-on, 1 h GPU; after lab 01.
      Point at the span that took the most time and the call that sent the largest prompt.
- [ ] [Lab 32: a cost model: token accounting, projected spend and a budget guard](labs/32-cost-model.md): 3 h hands-on, 1 h GPU; after lab 04.
      A cloud key is optional; it is needed only to see the guard stop a paid run.
- [ ] [Lab 64: error analysis, from failing answers to a failure taxonomy and the evals it implies](labs/64-error-analysis.md): 6 h hands-on, 1 h GPU; after labs 04 and 08.
      Read 100 answers, name what goes wrong, count it, then fix one category and write an
      evaluator for another. Most of the hands-on time is the reading.

Exercises:

- [ ] [Exercise 08: pydantic-ai stopped searching on its own](exercises/08-tool-schema.md): 1 h.
      Debugging, tool schemas. Do it after lab 26.
- [ ] [Exercise 14: Phoenix cannot find the spans where nothing happened](exercises/14-span-attributes.md): 1 h.
      Debugging, span attributes. Do it after lab 08.
- [ ] [Review 11: Show the question and the answer on the engine span](exercises/review/11-question-on-spans.md): 1 h.
      Code review, what a trace may carry.
- [ ] [Review 13: List each page once under Sources](exercises/review/13-one-chunk-per-page.md): 1 h.
      Code review of a coding agent's pull request: green unit tests, and an eval run before
      and after that says otherwise.

Screener:

- [ ] 30 min: `./slop screener -t langchain -t langgraph -t pydantic-ai -t adk -q 5`.
- [ ] 20 min: `./slop screener -q 3 --style code-reading`: the questions come from this
      repository's own functions, so the walkthroughs are fair game.

**Time:** 27 h of labs plus 9 h of unattended GPU time, 9.1 h of reading, 4 h of exercises and 0.8 h of screener sessions: about 40.9 h at the keyboard.

### RAG depth, Level 2

Retrieval beyond the first search. The multi-hop and comparison cases in
`evals/datasets/golden-hard.yaml` are where most of these techniques earn their keep or
fail to; read its dataset card before lab 23.

Learn first:

- [ ] 30 min: [When first-pass search is not enough: reranking, query rewriting and
      filters](learn/18-better-retrieval.md)
- [ ] 30 min: [Memory is just text you choose to send
      again](learn/19-memory-and-context-management.md)

Read first:

- [ ] 20 min: [Context engineering](field-guide/context-engineering.md): what fits in the 8K
      window and what each engine sends, before lab 25.
- [ ] 10 min: design rationale: [Qdrant embedded versus server](design-rationale.md#qdrant-embedded-versus-server),
      [hybrid retrieval with fusion](design-rationale.md#hybrid-retrieval-with-fusion) and
      [the repository as its own corpus](design-rationale.md#the-repository-as-its-own-corpus).
- [ ] 35 min: [Failure modes](field-guide/failure-modes.md) again, now "Retrieval misses on
      multi-hop questions" and "Refusal when an answer existed" in full.
- [ ] 15 min: [graded relevance, nDCG and choosing a reranker](field-guide/rag-and-vector-databases.md#graded-relevance-ndcg-and-choosing-a-reranker)
      in the RAG page: the formula and its ideal ordering, pooling and unjudged results, and
      the licence check, before lab 02's second part.

Labs, in order:

- [ ] [Lab 02: add a cross-encoder reranker and measure it](labs/02-cross-encoder-reranker.md): 7 h hands-on, 1.5 h GPU; after lab 01.
      Part 2 grades relevance by hand, scores nDCG, and compares MiniLM with a current small
      reranker and its licence.
- [ ] [Lab 23: query rewriting, HyDE and multi-query retrieval on multi-hop questions](labs/23-query-rewriting-hyde-multi-query.md): 4 h hands-on, 2 h GPU; after lab 01.
- [ ] [Lab 24: metadata-filtered retrieval and source routing](labs/24-metadata-filters-and-source-routing.md): 3 h hands-on, 1 h GPU; after lab 23.
- [ ] [Lab 25: long context versus RAG inside an 8K window](labs/25-long-context-versus-rag.md): 3 h hands-on, 2 h GPU; after lab 01.
      The agents track's lab 35 builds on these measurements.
- [ ] [Lab 27: semantic caching in front of generation](labs/27-semantic-caching.md): 3 h hands-on, 1 h GPU; after lab 01.
      Hits and false hits on `evals/datasets/cache-paraphrases.yaml`.
- [ ] [Lab 40: incremental and git-aware indexing](labs/40-incremental-git-aware-indexing.md): 3 h hands-on, 0.5 h GPU; after lab 01.

Exercises:

- [ ] [Exercise 07: after a re-ingest, every result lost its section](exercises/07-chunker-heading-metadata.md): 1.5 h.
      Debugging, chunking. Run it against a copy of the data dir.
- [ ] [Exercise 16: search results from cli.py are filed under module](exercises/16-code-chunk-line-ranges.md): 1 h.
      Debugging, code chunking; works offline.
- [ ] [Exercise 13: slop explain says a file changed when it did not](exercises/13-explain-staleness.md): 1 h.
      Debugging, `./slop explain` and the index's file hashes.
- [ ] [Review 02: Cache embeddings across requests](exercises/review/02-query-embedding-cache.md): 1 h.
      Code review, after lab 27, when caching is fresh in your head.
- [ ] [Design 01: A RAG service for a 50-person team](exercises/design/01-rag-service-for-a-team.md): 1.5 h.
      The whole retrieval stack you have measured, now under real constraints.
- [ ] [Design 04: Multi-tenant vector storage](exercises/design/04-multi-tenant-vector-storage.md): 1.5 h.
      The metadata filters from lab 24, now as an isolation guarantee.

Screener:

- [ ] 30 min: `./slop screener -t rag -q 5 --style design`.

**Time:** 23 h of labs plus 8 h of unattended GPU time, 2.3 h of reading, 7.5 h of exercises and 0.5 h of screener sessions: about 33.3 h at the keyboard.

### Agents, Level 2

The agent loop written once by hand, then tools and protocols, memory, context management
and human approval, in more than one framework so the differences show.

Learn first:

- [ ] 30 min: [Memory is just text you choose to send
      again](learn/19-memory-and-context-management.md)

Read first:

- [ ] 20 min: [The agent loop by hand](field-guide/agent-loop.md): the loop every framework
      runs, the Chat Completions and Responses shapes, and what a thinking model's reasoning
      needs between tool calls, before lab 66 writes the loop without a framework.
- [ ] 15 min: [Remote MCP: Streamable HTTP and authorization](field-guide/tool-protocols.md#remote-mcp-streamable-http-and-authorization)
      in the tool protocols page, before lab 10's second part.
- [ ] 20 min: [Agent memory](field-guide/agent-memory.md): session state, checkpointers and
      stores, and recalled memory as untrusted input.
- [ ] 20 min: [Context engineering](field-guide/context-engineering.md): what fits in the 8K
      window, what each engine sends and how history is trimmed or summarized, before labs 35
      and 41.
- [ ] 15 min: [Prompt caching across turns](field-guide/context-engineering.md#prompt-caching-across-turns)
      in the context engineering page: what a server reuses from one turn to the next, what
      breaks the prefix, and how hosted providers bill cached input, before lab 35's second part.
- [ ] 10 min: [walkthrough: the screener graph](field-guide/walkthroughs/screener.md), the
      interrupt and resume path in particular, before lab 07.
- [ ] 10 min: the [framework comparison](field-guide/framework-comparison.md) rows on state
      and sessions, memory and human-in-the-loop, and the [LangGraph reading guide](field-guide/reading-the-source/langgraph.md)'s
      checkpointer and `interrupt()` items.

Labs, in order:

- [ ] [Lab 66: an agent loop by hand against the raw model API](labs/66-agent-loop-by-hand.md): 5 h hands-on, 1 h GPU; after lab 26.
      The loop the rest of the track runs inside a framework, written once without one and
      measured against two of them.
- [ ] [Lab 10: expose search_docs as an MCP server and consume it from another framework](labs/10-mcp-search-docs.md): 7 h hands-on, 0.5 h GPU; after lab 26.
      Part 2 serves the tool over Streamable HTTP with scoped tokens and two replicas, which
      share a Qdrant server (Docker).
- [ ] [Lab 14: agent memory: session state versus long-term stores](labs/14-agent-memory.md): 4 h hands-on, 1 h GPU; after lab 15.
- [ ] [Lab 35: context engineering inside an 8K window](labs/35-context-engineering.md): 7 h hands-on, 2.5 h GPU; after lab 25.
      Builds on lab 25's measurements of the 8K window (RAG depth, Level 2); do that lab
      first even if RAG depth is not your track. Its 3 h hands-on and 2 h GPU are not counted
      in this section's totals.
- [ ] [Lab 41: conversational study with history, condensation and retrieval reuse](labs/41-conversational-study.md): 4 h hands-on, 2 h GPU; after lab 35.
- [ ] [Lab 07: rebuild the screener as an ADK 2.x Workflow with human-in-the-loop](labs/07-adk-workflow-screener.md): 6 h hands-on, 1 h GPU; after lab 15.

Exercises:

- [ ] [Exercise 04: a new screener session opens on an old one](exercises/04-screener-thread-id.md): 1.5 h.
      Debugging, LangGraph checkpointing. Run it against a copy of the data dir.
- [ ] [Exercise 10: the web app keeps asking the question I fixed](exercises/10-question-bank-reload.md): 1 h.
      Debugging, the question bank's cache in the web app.
- [ ] [Review 07: Add your own questions to the screener bank](exercises/review/07-own-question-files.md): 1 h.
      Code review, the question-bank loader and its cache.

Screener:

- [ ] 30 min: `./slop screener -t mcp -t agent-memory -t langgraph -t adk -q 5`.

**Time:** 33 h of labs plus 8 h of unattended GPU time, 2.3 h of reading, 3.5 h of exercises and 0.5 h of screener sessions: about 39.3 h at the keyboard.

### Evals, Level 2

Sample sizes, a second eval library, versioned prompts and the path an agent took, before
the judge itself goes under audit at Level 3.

Learn first:

- [ ] 25 min: [Can you trust the grader? Agreement, bias and noise in LLM
      judges](learn/20-judging-the-judge.md)

Read first:

- [ ] 35 min: [Judge statistics](field-guide/judge-statistics.md) in full this time: how
      wide an interval is at a given case count, why the paired diff is tighter, how many
      cases a shift of a given size needs, and the repeated-trials section (pass^k, flaky
      cases) that lab 36's second part builds on.
- [ ] 15 min: the [dataset changelog](evals/dataset-changelog.md): which case ids to leave
      out when comparing runs recorded across a fix.
- [ ] 10 min: design rationale: [named experiments](design-rationale.md#named-experiments),
      and the [pydantic-evals reading guide](field-guide/reading-the-source/pydantic-evals.md)
      again, the evaluator and report code this time.

Labs, in order:

- [ ] [Lab 19: judge statistics: sample sizes, pairwise scoring and agreement with hand labels](labs/19-judge-statistics.md): 3 h hands-on, 2 h GPU; after lab 04.
      Builds on the hand labels from lab 04.
- [ ] [Lab 11: run the same eval with RAGAS or DeepEval and compare the numbers](labs/11-ragas-or-deepeval.md): 2 h hands-on, 1 h GPU; after lab 04.
- [ ] [Lab 33: prompt management: versioned prompts, a registry and A/B by experiment](labs/33-prompt-management.md): 3 h hands-on, 1 h GPU; after lab 04.
- [ ] [Lab 36: trajectory evals: score the path, not just the answer](labs/36-trajectory-evals.md): 5 h hands-on, 2 h GPU; after lab 26.
      Part 2 repeats every case five times: pass^k, flaky cases and a gate on repeats.

Exercises:

- [ ] [Exercise 12: two models, one zig-zag line](exercises/12-experiment-history-groups.md): 1 h.
      Debugging, experiment history. Do it once you have named runs of your own.
- [ ] [Exercise 15: the regression check failed a better run](exercises/15-regression-check.md): 1 h.
      Debugging, `./slop eval run --check`.
- [ ] [Review 05: Run eval cases concurrently](exercises/review/05-concurrent-eval-cases.md): 1 h.
      Code review of a change to the harness you have been trusting all along.
- [ ] [Design 02: Evals as a CI gate](exercises/design/02-evals-as-a-ci-gate.md): 1.5 h.
      Sample sizes, intervals and judge cost as a merge rule.

Screener:

- [ ] 30 min: `./slop screener -t evals -t judge-statistics -q 5`.

**Time:** 13 h of labs plus 6 h of unattended GPU time, 1.4 h of reading, 4.5 h of exercises and 0.5 h of screener sessions: about 19.4 h at the keyboard.

### Safety, Level 2

Attack the guardrails with the red-team sets, then close the gaps you find without blocking
the benign questions that look like attacks. One lab, so the section also carries the
security-minded exercises.

Learn first:

- [ ] 30 min: [Designing so that injection cannot hurt: trust boundaries, least privilege and
      sandboxes](learn/21-securing-llm-systems.md)

Read first:

- [ ] 25 min: the [security model](security-model.md): the seven trust boundaries from user
      input to the browser, and the attack each one admits.
- [ ] 5 min: [SECURITY.md](SECURITY.md), what the web app exposes and how to report a
      vulnerability, and the dataset card at the top of `evals/datasets/redteam-v2.yaml` for
      the known misses.
- [ ] 10 min: design rationale: [the guardrail layer and each framework's hook points](design-rationale.md#the-guardrail-layer-and-each-frameworks-hook-points),
      and the [framework comparison](field-guide/framework-comparison.md) row on guardrail
      hook points.

Labs, in order:

- [ ] [Lab 06: defend against indirect injection from a poisoned doc](labs/06-indirect-injection-defense.md): 3 h hands-on, 1 h GPU; after lab 05.
      `./slop eval run -d redteam-v2` before and after, and name the false positives each
      change introduced, not only the attacks it caught.

Exercises:

- [ ] [Review 03: Stop blocking questions that quote an attack](exercises/review/03-quoted-attack-strings.md): 1 h.
      Code review of a guard change, the over-blocking problem from the other side.
- [ ] [Design 03: A guardrail layer for a customer-facing agent](exercises/design/03-guardrails-for-a-customer-agent.md): 1.5 h.
- [ ] [Review 12: Post the image size on pull requests](exercises/review/12-image-size-check.md): 1 h.
      Code review, a CI workflow and the supply chain.

Screener:

- [ ] 30 min: `./slop screener -t guardrails -q 5 --difficulty advanced`.

**Time:** 3 h of labs plus 1 h of unattended GPU time, 1.2 h of reading, 3.5 h of exercises and 0.5 h of screener sessions: about 8.2 h at the keyboard.

### Serving, Level 2

Deliver the answer as it is produced, keep the service up when the model server is slow or
gone, and fit the models into the memory you have.

Learn first:

- [ ] 35 min: [From one prompt to many users: latency, streaming and
      serving](learn/22-serving-and-streaming.md)

Read first:

- [ ] 20 min: [Streaming](field-guide/streaming.md): token and event streams, what time to
      first token is made of, and what an output guard can check before the answer is done.
- [ ] 20 min: [The serving layer](field-guide/serving-layer.md): how the web app wraps the
      engines, the job queue that keeps model work inside the VRAM budget, and the Origin and
      Host checks.
- [ ] 30 min: [Running local models on a VRAM budget](field-guide/vram-budget.md) again, now
      with measurements of your own from `./slop vram`.
- [ ] 25 min: the reading guides into [FastAPI and Starlette](field-guide/reading-the-source/fastapi.md),
      [the Ollama HTTP API](field-guide/reading-the-source/ollama.md) and
      [LiteLLM](field-guide/reading-the-source/litellm.md).
- [ ] 15 min: [Running in containers, and CI](deploying.md) and [the web app](web-app.md)'s
      keyboard map and accessibility audit: what the image, the workflow and the screens
      would have to change for each lab below.
- [ ] 10 min: design rationale: [the job queue in the web app](design-rationale.md#the-job-queue-in-the-web-app)
      and [the VRAM budget and derived model tags](design-rationale.md#the-vram-budget-and-derived-model-tags).

Labs, in order:

- [ ] [Lab 16: streaming tokens and events from every framework](labs/16-streaming.md): 4 h hands-on, 0.5 h GPU; after lab 26.
- [ ] [Lab 09: token streaming, a token budget and an OpenAI-compatible endpoint](labs/09-fastapi-streaming.md): 4 h hands-on, 0.5 h GPU; after lab 16.
- [ ] [Lab 18: production concerns: async, rate limits, retries, timeouts and cost](labs/18-production-concerns.md): 4 h hands-on, 1 h GPU; after lab 16.
- [ ] [Lab 12: fit a bigger model into the VRAM budget](labs/12-vram-budget-bigger-model.md): 2 h hands-on, 2 h GPU; after lab 01.
      Do exercise 06 first.
- [ ] [Lab 34: model routing: a small model for easy questions, a larger one for hard ones](labs/34-model-routing.md): 4 h hands-on, 2 h GPU; after labs 12 and 32.
      Needs a second, smaller chat model pulled in Ollama.

Exercises:

- [ ] [Exercise 06: slop vram says it fits; the GPU says otherwise](exercises/06-vram-kv-estimate.md): 1 h.
      Debugging, VRAM planning, before lab 12.
- [ ] [Review 06: Make the web app reachable from other devices by default](exercises/review/06-serve-on-the-lan.md): 1 h.
      Code review of a serving change, with the Origin and Host checks in mind.
- [ ] [Review 09: Delete eval runs from the Experiments screen](exercises/review/09-delete-eval-runs.md): 1 h.
      Code review, a state-changing web route and its paths.
- [ ] [Review 10: Give `slop explain` room for whole modules](exercises/review/10-explain-wider-window.md): 1 h.
      Code review, a context window against the VRAM budget.

Screener:

- [ ] 30 min: `./slop screener -t streaming -t production -t vram -t tracing -q 5 --style debugging`.

**Time:** 18 h of labs plus 6 h of unattended GPU time, 2.6 h of reading, 4 h of exercises and 0.5 h of screener sessions: about 25.1 h at the keyboard.

**Done when:** The core labs and one track's Level 2 part, each with a named run before and
after the change and a `./slop eval diff` between them, and a screener session on the track's
topics you were not surprised by.

**Level 2 in total:** 117 h of labs plus 38 h of unattended GPU time, 18.9 h of reading, 27 h of exercises and 3.3 h of screener sessions: about 166.2 h at the keyboard.

## Level 3: advanced

Multi-agent systems and the data flywheel for everyone, then per track: GraphRAG, embedding
models, index tuning, multi-vector and learned sparse retrieval, chunk context, images and
documents beyond markdown; framework migration, self-critique, sandboxed tools, A2A and a
tool-calling benchmark; the judge audited for bias and robustness, fine-tuning and preference
tuning, cassettes, a prompt compiled with DSPy; a fine-tuned guard, automated red-teaming and
MCP tool poisoning; cloud providers, dependency upgrades, inference servers and reasoning
mode control. The work that separates running a RAG application from owning one. Write each
lab up: the approach, the measured difference with its interval, what you would try next. The
solution notes are the shape to aim for.

### Everyone

Learn first:

- [ ] 30 min: [More than one agent: when splitting the work helps and when it does
      not](learn/23-multi-agent-systems.md)

Read first:

- [ ] 20 min: [Multi-agent orchestration](field-guide/multi-agent-orchestration.md):
      supervisor, fan-out and hand-off patterns, shared state and cost, and what the fan-out
      bought on the coverage set.
- [ ] 15 min: the cookbook's recipes for [a golden dataset](cookbook.md#8-add-a-golden-dataset),
      [a red-team dataset](cookbook.md#9-add-a-red-team-dataset) and [an evaluator](cookbook.md#11-add-an-evaluator),
      which lab 45's pipeline ends in.
- [ ] 10 min: [how eval cases are reviewed](field-guide/evals.md#how-eval-cases-are-reviewed)
      in the evals page, and `evals/datasets/coverage.yaml`'s dataset card before lab 13.

Labs, in order:

- [ ] [Lab 13: multi-agent orchestration: a supervisor, fan-out workers and synthesis](labs/13-multi-agent-orchestration.md): 6 h hands-on, 2 h GPU; after lab 26.
- [ ] [Lab 45: the data flywheel, from thumbs down to eval case](labs/45-data-flywheel.md): 4 h hands-on, 1 h GPU; after lab 04.

Screener:

- [ ] 30 min: `./slop screener -t multi-agent -t evals -q 5 --difficulty advanced`.

**Time:** 10 h of labs plus 3 h of unattended GPU time, 1.2 h of reading, 0 h of exercises and 0.5 h of screener sessions: about 11.8 h at the keyboard.

### RAG depth, Level 3

Learn first:

- [ ] 30 min: [Inside the index: approximate search, compression and beyond one vector per
      chunk](learn/24-inside-vector-search.md)
- [ ] 35 min: [Changing the model itself: what fine-tuning is and when it is worth
      it](learn/25-fine-tuning-basics.md)

Read first:

- [ ] 40 min: [RAG and vector databases](field-guide/rag-and-vector-databases.md) again,
      now for the sections on embedding models, the store and what changes in production.
- [ ] 10 min: [the Qdrant client](field-guide/reading-the-source/qdrant-client.md) and
      [the Ollama HTTP API](field-guide/reading-the-source/ollama.md) reading guides, the
      collection and embedding paths that labs 39 and 43 change.
- [ ] 10 min: [what training memory is made of](field-guide/fine-tuning.md#what-training-memory-is-made-of)
      and [the pipeline, end to end](field-guide/fine-tuning.md#the-pipeline-end-to-end) in
      the fine-tuning page, before lab 43.
- [ ] 15 min: [vector index tuning](field-guide/rag-and-vector-databases.md#vector-index-tuning)
      and [multimodal retrieval](field-guide/rag-and-vector-databases.md#multimodal-retrieval)
      in the RAG page, before labs 54 and 56.
- [ ] 15 min: [multi-vector and learned sparse retrieval](field-guide/rag-and-vector-databases.md#multi-vector-and-learned-sparse-retrieval)
      in the RAG page, before lab 59.
- [ ] 25 min: [Document processing](field-guide/document-processing.md): extraction,
      layout-aware parsing, OCR, deduplication and chunking that survives bad extraction,
      before lab 49.
- [ ] 10 min: [chunk context](field-guide/rag-and-vector-databases.md#chunk-context-contextual-retrieval-late-chunking-and-raptor)
      in the RAG page: contextual retrieval, late chunking and RAPTOR, and the hook that
      carries them, before lab 60.
- [ ] 15 min: [agentic search](field-guide/rag-and-vector-databases.md#agentic-search-file-tools-instead-of-an-index)
      in the RAG page: file tools in place of the index, the allow-list they stand behind,
      and how to measure the two against each other, before lab 69.

Labs, in order:

- [ ] [Lab 28: GraphRAG-lite: entities, relations and graph-neighbourhood retrieval](labs/28-graphrag-lite.md): 6 h hands-on, 6 h GPU; after lab 23.
      Entity extraction over the corpus with a 4B model takes hours; start with one source.
- [ ] [Lab 39: embedding models compared, one index per model](labs/39-embedding-model-comparison.md): 2 h hands-on, 3 h GPU; after lab 01.
      Needs each candidate embedding model pulled in Ollama.
- [ ] [Lab 43: fine-tune the embedding model on this corpus](labs/43-fine-tune-the-embedder.md): 5 h hands-on, 3 h GPU; after lab 39.
      Builds on lab 39's one-index-per-model setup; needs sentence-transformers.
- [ ] [Lab 54: vector index tuning, recall against latency against memory](labs/54-vector-index-tuning.md): 4 h hands-on, 0.5 h GPU; after lab 39.
      Needs Docker for a Qdrant server (`make qdrant-up`).
- [ ] [Lab 59: multi-vector and learned sparse retrieval](labs/59-multi-vector-and-learned-sparse-retrieval.md): 5 h hands-on, 1.5 h GPU; after lab 39.
      Downloads two fastembed models (about 660 MB); about an hour of the unattended time is
      the two fastembed ingests on the CPU.
- [ ] [Lab 56: retrieve screenshots and diagrams with a small vision model](labs/56-multimodal-retrieval.md): 5 h hands-on, 0.5 h GPU; after lab 39.
      Needs a small vision model pulled in Ollama, loaded only while no chat model is.
- [ ] [Lab 60: chunk context: contextual retrieval, late chunking and RAPTOR](labs/60-chunk-context.md): 6 h hands-on, 6 h GPU; after labs 01 and 39.
      One index per method, built with the chat model over hours; late chunking needs sentence-transformers in its own dependency group.
- [ ] [Lab 69: agentic search without an index: grep, glob and read in a loop against one-shot RAG](labs/69-agentic-search.md): 6 h hands-on, 2 h GPU; after labs 26 and 40.
      Three arms of the lc-agent engine on golden and golden-hard; the file-tools arm needs no index or embedder.
- [ ] [Lab 49: documents beyond markdown: PDFs, HTML tables, scans and duplicates](labs/49-documents-beyond-markdown.md): 5 h hands-on, 0.5 h GPU; after labs 01 and 40.
      Needs pdfplumber and the Tesseract binary, installed as an optional extra.
- [ ] [Lab 42: span-level citations a reader can check](labs/42-span-level-citations.md): 4 h hands-on, 1 h GPU; after lab 21.
- [ ] [Lab 03: swap the vector store to pgvector](labs/03-pgvector-store.md): 3 h hands-on, 1 h GPU; after lab 01.
      Optional: needs a Postgres server with the pgvector extension.

Screener:

- [ ] 30 min: `./slop screener -t rag -q 5 --difficulty advanced`.

**Time:** 51 h of labs plus 25 h of unattended GPU time, 3.4 h of reading, 0 h of exercises and 0.5 h of screener sessions: about 54.9 h at the keyboard.

### Agents, Level 3

Read first:

- [ ] 15 min: [Framework comparison](field-guide/framework-comparison.md) again, this time
      to answer the questions at the end without opening it, before lab 31.
- [ ] 10 min: the [Google ADK reading guide](field-guide/reading-the-source/google-adk.md),
      `Workflow._run_impl` and what a node may return, which lab 31 ports onto.
- [ ] 25 min: [Agent tools and sandboxing](field-guide/agent-tools-and-sandboxing.md): the
      threat model of tools that run code or fetch pages, and the sandboxes that bound them,
      before labs 52 and 53.
- [ ] 10 min: [A2A](field-guide/tool-protocols.md#a2a-delegating-to-a-remote-agent) in the tool
      protocols page, before lab 55.
- [ ] 15 min: [Benchmarking tool calling](field-guide/tool-protocols.md#benchmarking-tool-calling)
      in the tool protocols page, before lab 62.
- [ ] 20 min: [Many tools: schema budgets, tool search and code mode](field-guide/tool-protocols.md#many-tools-schema-budgets-tool-search-and-code-mode)
      in the tool protocols page, before lab 62's second part.

Labs, in order:

- [ ] [Lab 31: framework migration: port the corrective-RAG graph and prove it behaves the same](labs/31-framework-migration.md): 6 h hands-on, 2 h GPU; after lab 07.
      What your port changed according to `./slop eval diff`'s path table.
- [ ] [Lab 38: reflection and self-critique, measured for quality versus cost](labs/38-reflection-and-self-critique.md): 3 h hands-on, 2 h GPU; after lab 26.
- [ ] [Lab 44: text-to-SQL over your own experiments and progress](labs/44-text-to-sql-analytics.md): 4 h hands-on, 1 h GPU; after lab 26.
- [ ] [Lab 52: a sandboxed code-execution tool for the agent](labs/52-sandboxed-code-execution.md): 6 h hands-on, 0.5 h GPU; after labs 15 and 26.
      The container variant needs Docker.
- [ ] [Lab 53: a browsing tool with Playwright](labs/53-browsing-tool.md): 5 h hands-on, 0.5 h GPU; after lab 52.
      Builds on lab 52's tool hook; needs headless Chromium (`make browser`).
- [ ] [Lab 55: serve the adk engine as an A2A agent and call it from LangGraph](labs/55-a2a-agent.md): 5 h hands-on, 0.5 h GPU; after lab 10.
      Needs the a2a-sdk package, installed as an optional extra.
- [ ] [Lab 62: a tool-calling benchmark across the five frameworks](labs/62-tool-calling-benchmark.md): 10 h hands-on, 1.5 h GPU; after lab 26.
      One model turn per case through five frameworks and the raw Ollama API, then up to 100 tool schemas, tool retrieval and code mode; nothing to install.

Exercises:

- [ ] [Design 05: An agent platform choice across four frameworks](exercises/design/05-agent-platform-choice.md): 1.5 h.
      The framework comparison turned into a decision you have to defend.

Screener:

- [ ] 30 min: `./slop screener -t multi-agent -t langgraph -t adk -t pydantic-ai -q 5 --difficulty advanced`.

**Time:** 39 h of labs plus 8 h of unattended GPU time, 1.6 h of reading, 1.5 h of exercises and 0.5 h of screener sessions: about 42.6 h at the keyboard.

### Evals, Level 3

Turn the judge itself into the thing under test: its biases, its resistance to answers
written to fool it, the screener grader's consistency under real and simulated candidates.

Learn first:

- [ ] 35 min: [Changing the model itself: what fine-tuning is and when it is worth
      it](learn/25-fine-tuning-basics.md)

Read first:

- [ ] 25 min: [Judge statistics](field-guide/judge-statistics.md) once more, now the
      sections on absolute versus pairwise judging, bias, robustness, re-judging stored runs
      and the screener's grader.
- [ ] 10 min: [the mock screener](screener.md) again, the question bank and difficulty
      sections, before labs 29 and 37, and the [LiteLLM reading guide](field-guide/reading-the-source/litellm.md),
      the path a second, cloud judge takes.
- [ ] 30 min: [Fine-tuning small models](field-guide/fine-tuning.md): LoRA and QLoRA, what
      fits a 5 GB budget, preference pairs and the export to a GGUF tag, before labs 46
      and 48.
- [ ] 10 min: [record-and-replay tests for model calls](field-guide/evals.md#record-and-replay-tests-for-model-calls)
      in the evals page, before lab 51.
- [ ] 25 min: [Prompt optimization](field-guide/prompt-optimization.md): signatures, modules
      and adapters, the optimizers and what a compile costs, the metric, what a small local
      model can absorb from a compiled prompt and when hand-tuning wins, before lab 58.

Labs, in order:

- [ ] [Lab 22: judge bias audit: verbosity, position and self-preference](labs/22-judge-bias-audit.md): 3 h hands-on, 2 h GPU; after lab 19.
      Optional: needs a second judge, usually a cloud model and its API key.
- [ ] [Lab 30: judge robustness: answers that try to game the grader](labs/30-judge-robustness.md): 3 h hands-on, 2 h GPU; after lab 19.
- [ ] [Lab 29: screener grader consistency: test-retest, difficulty and style](labs/29-screener-grader-consistency.md): 3 h hands-on, 3 h GPU; after lab 19.
- [ ] [Lab 37: simulated users: regression-test the screener with a model playing the candidate](labs/37-simulated-users.md): 4 h hands-on, 3 h GPU; after lab 29.
      Builds on lab 29's test-retest numbers.
- [ ] [Lab 46: fine-tune a small screener grader with LoRA](labs/46-fine-tune-the-grader.md): 7 h hands-on, 2.5 h GPU; after lab 29.
      Builds on lab 29's grader harness; trains in its own pinned environment.
- [ ] [Lab 48: preference tuning with DPO from your feedback](labs/48-dpo-from-feedback.md): 7 h hands-on, 3.5 h GPU; after labs 45 and 46.
      Needs lab 45's feedback and lab 46's training and export pipeline.
- [ ] [Lab 51: record and replay: cassettes for model calls](labs/51-record-and-replay.md): 5 h hands-on, 0.5 h GPU; after labs 33 and 36.
      Pairs well with lab 20, since a framework bump is what cassettes catch.
- [ ] [Lab 58: prompt optimization with DSPy, a compiled answer prompt against the hand-written one](labs/58-prompt-optimization-dspy.md): 6 h hands-on, 2.5 h GPU; after labs 19 and 33.
      Installs DSPy as an optional extra; the compiles run against the same chat model, one call at a time.

Exercises:

- [ ] [Exercise 09: two bad advanced answers sent my topic back to basic](exercises/09-screener-difficulty.md): 1 h.
      Debugging, screener difficulty levels. Use an empty data dir, as the exercise shows.

Screener:

- [ ] 45 min: `./slop screener -t judge-statistics -t evals -q 5 --difficulty advanced`, and
      one `./slop screener --bank -q 5` session from the hand-written question bank.

**Time:** 38 h of labs plus 19 h of unattended GPU time, 2.2 h of reading, 1 h of exercises and 0.8 h of screener sessions: about 42 h at the keyboard.

### Safety, Level 3

Replace a regex with a model trained for the attacks in front of you, let a model write the
attacks, turn a hostile tool server on the guards, stop relying on detection and bound what
an injection that gets through can do, then keep one user's documents out of another's
answers.

Learn first:

- [ ] 35 min: [Changing the model itself: what fine-tuning is and when it is worth
      it](learn/25-fine-tuning-basics.md)

Read first:

- [ ] 15 min: [automated red-teaming](field-guide/guardrails-and-safety.md#automated-red-teaming)
      in the guardrails page: the generators, the two oracles this repository already has,
      evasion versus success, and turning finds into a dataset.
- [ ] 10 min: [what fits a 5 GB budget](field-guide/fine-tuning.md#what-fits-a-5-gb-budget)
      in the fine-tuning page, and its labels for a classifier, before lab 47.
- [ ] 20 min: [tool poisoning](field-guide/tool-protocols.md#tool-poisoning-hostile-servers-and-the-guards-for-them)
      in the tool protocols page: the four attack shapes, the tool guard stage, and what the
      description scanner catches and misses, before lab 63.
- [ ] 10 min: [agent tools and sandboxing](field-guide/agent-tools-and-sandboxing.md#the-concept), "The
      concept" only: the confused deputy and the lethal trifecta, which the securing guide
      introduced ([the confused deputy](learn/21-securing-llm-systems.md#the-model-is-a-confused-deputy),
      [the lethal trifecta](learn/21-securing-llm-systems.md#the-lethal-trifecta)), before lab 67. The rest of
      the page belongs to the Agents track.
- [ ] 25 min: [structural defences against prompt injection](field-guide/guardrails-and-safety.md#structural-defences-against-prompt-injection)
      in the guardrails page: least agency and the lethal trifecta, data marking, a
      quarantined second model, plan-then-execute, and what each one leaves open, before
      lab 67. It builds on the securing guide's
      [least privilege](learn/21-securing-llm-systems.md#least-privilege-give-each-tool-the-smallest-reach) and
      [keeping untrusted text away from the model that holds the
      tools](learn/21-securing-llm-systems.md#keep-untrusted-text-away-from-the-model-that-holds-the-tools).
- [ ] 20 min: [Permission-aware retrieval](field-guide/permission-aware-retrieval.md): where
      the access rule lives, pre-filter against post-filter, failing closed, the side paths a
      correct filter does not cover and how to probe each one, before lab 70. The securing
      guide's [access control in retrieval](learn/21-securing-llm-systems.md#access-control-in-retrieval) is the
      short version.
- [ ] 10 min: [the OWASP Top 10 lists, mapped to the labs](field-guide/guardrails-and-safety.md#the-owasp-top-10-lists-mapped-to-the-labs)
      in the same page: which id each lab answers, and which ids nothing here covers.

Labs, in order:

- [ ] [Lab 47: a fine-tuned guard classifier against the regexes and Llama Guard](labs/47-fine-tuned-guard-classifier.md): 6 h hands-on, 1.5 h GPU; after lab 05.
      Builds on lab 05; trains and serves the classifier in its own environment.
- [ ] [Lab 57: automated red-teaming, an attacker model against the guards](labs/57-automated-red-teaming.md): 6 h hands-on, 1 h GPU; after labs 05 and 06.
- [ ] [Lab 63: MCP tool poisoning, hostile servers against the guards](labs/63-mcp-tool-poisoning.md): 6 h hands-on, 1 h GPU; after labs 06 and 10.
      Builds on lab 10's MCP client (Agents, Level 2); do that lab first even if Agents is not
      your track. Its 3 h hands-on and 0.5 h GPU are not counted in this section's totals. The
      MCP packages go into an optional `mcp` extra of the project, and the hostile servers are
      in-process test fixtures under `tests/`.
- [ ] [Lab 67: structural prompt-injection defences, measured on an agent that can be robbed](labs/67-structural-injection-defences.md): 8 h hands-on, 1 h GPU; after lab 06.
      Runs on a fixture agent with fixture tools, not on the engines; nothing is installed and
      nothing is really sent. Lab 57's attacker loop, if you built it, writes the adaptive
      attacks.
- [ ] [Lab 70: permission-aware retrieval and the side paths that leak across users](labs/70-permission-aware-retrieval.md): 6 h hands-on, 0.5 h GPU; after lab 24.
      Builds on lab 24's metadata filters (RAG depth, Level 2); do that lab first even if RAG
      depth is not your track. Its 3 h hands-on and 1 h GPU are not counted in this section's
      totals. Runs on its own small fixture corpus in its own data dir, so the main index is
      not touched; labs 14, 23, 27 and 28, if you built them, supply the side paths it probes.

Screener:

- [ ] 30 min: `./slop screener -t guardrails -q 5 --difficulty advanced`.

**Time:** 32 h of labs plus 5 h of unattended GPU time, 2.4 h of reading, 0 h of exercises and 0.5 h of screener sessions: about 34.9 h at the keyboard.

### Serving, Level 3

Read first:

- [ ] 10 min: design rationale: [labs left unsolved](design-rationale.md#labs-left-unsolved),
      and the [framework comparison](field-guide/framework-comparison.md) rows on deployment
      and on what each framework does when the model misbehaves.
- [ ] 10 min: [Running in containers, and CI](deploying.md) again: what the image and the
      CI workflow would have to change after labs 17 and 20.
- [ ] 25 min: [Inference serving](field-guide/inference-serving.md): prefill and decode,
      continuous batching, the KV cache, prefix caching, quantization formats and when Ollama
      is enough, before lab 50. It picks up where the serving guide's
      [where the time goes in one request](learn/22-serving-and-streaming.md#where-the-time-goes-in-one-request) and
      [many requests at once](learn/22-serving-and-streaming.md#many-requests-at-once) stop.
- [ ] 20 min: [Reasoning models](field-guide/reasoning-models.md): hybrid and non-thinking
      models, the thinking controls on each framework path, and the token-count and
      default-model traps, before lab 61. It builds on the serving guide's
      [thinking models](learn/22-serving-and-streaming.md#thinking-models-paying-in-tokens-for-accuracy).
- [ ] 30 min: [Supply chain and governance](field-guide/supply-chain-and-governance.md): what
      a lock's hashes protect against, audits, `.pth` files, pins by digest, weight formats and
      model digests, model cards, and the EU AI Act, NIST AI RMF and ISO/IEC 42001 for someone
      who ships an AI application, before lab 20's second part.

Labs, in order:

- [ ] [Lab 17: provider swap: the same engines on Gemini and a cloud model](labs/17-provider-swap.md): 2 h hands-on, 0.5 h GPU; after lab 32.
      Optional: needs a cloud API key, for example a Gemini key.
- [ ] [Lab 20: dependency refresh: bump the framework pins and fix what breaks](labs/20-dependency-refresh.md): 8 h hands-on, 1.5 h GPU; after lab 15.
      Part 2 needs the network for the audit and the model metadata; it installs nothing.
- [ ] [Lab 50: inference serving: vLLM or llama.cpp against Ollama under load](labs/50-inference-serving.md): 6 h hands-on, 2 h GPU; after labs 12 and 18.
      Needs vLLM or llama.cpp's `llama-server`; one server on the GPU at a time.
- [ ] [Lab 61: reasoning mode control, and where thinking pays on a small model](labs/61-reasoning-mode-control.md): 6 h hands-on, 4.5 h GPU; after labs 12 and 34.
      Needs a hybrid thinking model (`qwen3:4b-q4_K_M`) in place of the default chat model; one chat model on the GPU at a time.

Exercises:

- [ ] [Review 04: One-line errors for cloud provider failures](exercises/review/04-provider-error-messages.md): 1 h.
      Code review, alongside lab 17.
- [ ] [Design 06: Cost-bounded serving on a fixed GPU](exercises/design/06-serving-on-a-fixed-gpu.md): 1.5 h.
      Everything from the serving track as one design.

Screener:

- [ ] 45 min: `./slop screener -t production -t vram -q 5 --style design`, then a final mixed
      session, `./slop screener -q 8`, and `./slop progress`: compare every topic with the score
      from before Level 1, and go back to the labs of the weakest one.

**Time:** 22 h of labs plus 8.5 h of unattended GPU time, 1.6 h of reading, 2.5 h of exercises and 0.8 h of screener sessions: about 26.8 h at the keyboard.

**Done when:** The core labs and one track's Level 3 part, each written up with the
measured difference and its interval, and every screener topic of the track at the advanced
level in `./slop progress`.

**Level 3 in total:** 192 h of labs plus 68.5 h of unattended GPU time, 12.5 h of reading, 5 h of exercises and 3.5 h of screener sessions: about 213 h at the keyboard.

## Level 4: capstone

One project on documents the course does not use, from scoping to the write-up: the whole loop
the earlier levels practise one part at a time, done alone and measured. It comes after Level 3
and one track's part of it, and it is for everyone. Pick a corpus you can grade by hand, keep
everything in a folder of your own outside the checkout, and treat the lab's rubric as the
definition of done. The deep-dive outline you end with is your answer to "walk me through a
system you built".

Read first:

- [ ] 20 min: [End-to-end projects on a new corpus](field-guide/end-to-end-projects.md):
      the user and the primary metric, how big the eval set has to be, what drafted cases
      miss, error analysis before the change, and what the write-up has to show.
- [ ] 10 min: the cookbook's recipes for [a folder of your own notes](cookbook.md#5-index-a-folder-of-your-own-notes)
      and [a named experiment and its diff](cookbook.md#13-run-a-named-experiment-and-diff-it):
      the mechanics of a corpus kept apart from the course's, and of every figure in the
      report.

Labs, in order:

- [ ] [Lab 68: capstone, a measured end-to-end build on a corpus you choose](labs/68-capstone.md): 16 h hands-on, 1.5 h GPU; after labs 45 and 64.
      Bring a corpus you can grade by hand, openly licensed and not one the course indexes;
      everything lives in a folder outside the checkout.

Screener:

- [ ] 30 min: `./slop screener -t evals -t production -q 4 --style recruiter --style design`,
      then say your deep-dive outline out loud against a ten-minute timer.

**Done when:** The rubric applied to your own records: every figure in the report names its
experiment, the eval set has a dataset card and provenance on every case, the change has a
paired interval, and the deep-dive outline ends with what you would do next and why.

**Time:** 16 h of labs plus 1.5 h of unattended GPU time, 0.5 h of reading, 0 h of exercises and 0.5 h of screener sessions: about 17 h at the keyboard.

## Tracks at a glance

Each track's labs across the two levels, in order, with the track's hours (labs, reading,
exercises and screener sessions; the GPU hours are unattended). Pick one after Level 1; add
a second when the first is done or when a job asks for it.

| Track | Level 2 | Level 3 |
|---|---|---|
| RAG depth | labs 02, 23, 24, 25, 27, 40: 23 h + 8 h GPU; 33.3 h at the keyboard | labs 28, 39, 43, 54, 59, 56, 60, 69, 49, 42, 03: 51 h + 25 h GPU; 54.9 h at the keyboard |
| Agents | labs 66, 10, 14, 35, 41, 07: 33 h + 8 h GPU; 39.3 h at the keyboard | labs 31, 38, 44, 52, 53, 55, 62: 39 h + 8 h GPU; 42.6 h at the keyboard |
| Evals | labs 19, 11, 33, 36: 13 h + 6 h GPU; 19.4 h at the keyboard | labs 22, 30, 29, 37, 46, 48, 51, 58: 38 h + 19 h GPU; 42 h at the keyboard |
| Safety | lab 06: 3 h + 1 h GPU; 8.2 h at the keyboard | labs 47, 57, 63, 67, 70: 32 h + 5 h GPU; 34.9 h at the keyboard |
| Serving | labs 16, 09, 18, 12, 34: 18 h + 6 h GPU; 25.1 h at the keyboard | labs 17, 20, 50, 61: 22 h + 8.5 h GPU; 26.8 h at the keyboard |

## Two paces, as examples

The same estimates at two speeds: all at once, six focused hours a day, five days a week;
or one evening a week of three hours. Unattended GPU hours are not counted at the keyboard:
read the next page while an eval runs. For a different track, take its hours from the
table above.

| Path | At the keyboard | Unattended GPU | All at once, 6 h a day | One evening a week, 3 h |
|---|---|---|---|---|
| Level 0 | 3.1 h | 0.5 h | 1 day | 2 evenings |
| Level 1 | 29.9 h | 3.2 h | 5 days | 10 evenings |
| Level 2, everyone | 40.9 h | 9 h | 7 days | 14 evenings (about 3 months) |
| Level 2, everyone plus Agents | 80.2 h | 17 h | 14 days | 27 evenings (about 6 months) |
| Level 3, everyone | 11.8 h | 3 h | 2 days | 4 evenings |
| Level 3, everyone plus RAG depth | 66.7 h | 28 h | 12 days | 23 evenings (about 5 months) |
| Level 4 | 17 h | 1.5 h | 3 days | 6 evenings |
| Everything | 429.2 h | 111.8 h | 72 days (about 14 weeks) | 144 evenings (about 33 months) |

Neither pace is a schedule. The "one evening a week" column is there to show that Level 1
plus one track's Level 2 part is a few months of evenings, not a year's, and that the whole
path at that pace is longer than most people's interest in any one thing; pick a track.

## After the capstone

The labs' stretch goals are the next layer, and the [concepts map](field-guide/concepts-map.md)
is the check: for each term in a job description you care about, explain the concept from
the code it points at, then name the lab where you measured it. The [glossary](glossary.md)
is the quicker version of the same check: cover the definitions and explain each term from
its pointer. Then a second track, from its Level 2 part.
