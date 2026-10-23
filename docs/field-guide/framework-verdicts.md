# Framework verdicts: what each framework got right and wrong here

The five engines in this repository share everything except the framework: the same `Engine`
interface, retriever, guardrails, citation check, local 4B chat model and judge. That makes
the repository a small controlled experiment, and this page is its write-up. The
[framework comparison](framework-comparison.md) says what each framework offers, feature by
feature; this page says how each one behaved once it was doing real work against a small
local model, and what that should change about how you use it.

It is opinionated, and every opinion is pinned to evidence. Each claim carries a footnote,
and each footnote is one of three things: a verbatim quote from a file in this repository (an
eval table in the README, a walkthrough, the failure-modes catalogue, a lab's solution notes),
a metric from `evals/baseline.json`, or a commit that changed the code. A test
(`tests/test_framework_verdicts.py`) checks that every quote is still in its file, every
metric still has the stated value, every commit still has the stated subject, and every
decimal number in a claim appears in the evidence that claim cites. When a re-run or a refactor
changes the facts, the test fails and this page has to be re-argued.

How to read the numbers. They come from one local 4B instruct model behind Ollama, which
cannot force a tool call or enforce a JSON schema while tools are in the request. Several
verdicts below are really about that combination, and a cloud model would move them; the
sections say which. On the first 40 golden cases the engines' quality intervals overlap, and a
paired diff separates only `langgraph` from `chain`[^readme-40-lg-diff], so the 63-case
`golden-hard` set and the lab experiments carry most of the weight. On that set the project's
own pages crowd many expected sources out of the top five, so its retrieval numbers say more
about the index than about the engines[^readme-hard-index].

## At a glance

| Framework | Engines here | Cost per question on `golden-hard` | Verdict |
|---|---|---|---|
| LangChain and `create_agent` | `chain` (LCEL), `lc-agent` | `chain` 1.67 calls, 4.93 s; `lc-agent` 3.49 calls, 7.08 s[^readme-hard-chain][^readme-hard-lca] | LCEL with schema-constrained output is the most dependable code in the repository. `create_agent` is the most expensive way here to reach the same answer, and the least predictable[^lca-refusals][^l16-lca-var]. |
| LangGraph | `langgraph` (corrective RAG), the screener | 3.41 calls, 10.52 s[^readme-hard-lg] | The right tool for sessions that pause, resume and survive a crash. Corrective RAG on a 4B model doubled the calls; on `golden-hard` it bought better citations and paid in refusals[^l13-crag][^readme-hard-diffs-lg]. |
| PydanticAI | `pydantic-ai`, the judge, the eval harness | 4.10 calls, 7.13 s[^readme-hard-pai] | The best-engineered library to test and debug[^cmp-fakes][^cmp-loud]. Letting the model own retrieval bought nothing on the hard set but extra calls[^readme-hard-pai-judged]. |
| Google ADK 2.x | `adk` | 1.59 calls, 3.32 s[^readme-hard-adk] | Cheapest engine, and tied with the best on quality, because its Workflow retrieves before the agent runs[^readme-adk-best][^c-grounded]. The price is a lot of framework to learn and a LiteLLM layer to keep working. |

## LangChain and `create_agent`

LangChain runs two engines. `chain` is LCEL: retrieve, one schema-constrained generation, a
bounded retry. `lc-agent` is `create_agent` with a `search_docs` tool, an `Answer` tool for
the structured result, and the guardrails as middleware.

### Where it shone

- **Schema-constrained output through `with_structured_output(method="json_schema")`.** It
  sends the schema as Ollama's `format`, so decoding is held to it: on 40 cases, a direct
  first-try rate of 1.00 and zero schema errors, every retry a citation retry[^l21-chain]. On
  every recorded baseline it ends with a schema-valid answer[^bl-chain-40][^bl-chain-rt2].
- **Errors as data.** `include_raw=True` returns the parse error instead of raising, so the
  retry loop is ordinary Python you can read and test[^cmp-raw]. With the default modes,
  malformed output after retries showed up in 1 of 435 rows of the cross-engine baseline, and
  that one was an `adk` case[^fm-malformed][^fm-adk-card].
- **Middleware as guard hook points.** `before_agent` can end the run with the refusal before
  any model call[^wt-lca-jump], and the built-in `PIIMiddleware` slots in next to the
  project's own guard[^wt-lca-pii].
- **The cheapest honest baseline.** One retrieval and one generation answered the walkthrough
  question in 3.0 s with all the time in the model call[^wt-index-chain][^wt-chain-time]; nothing
  the other frameworks added beat it on quality at 40 cases[^readme-no-diff].

### Where it fought the engine

- **`tool_choice` does not reach Ollama.** `create_agent` asks for a forced tool call and
  `ChatOllama` drops it, so the `Answer` tool is a suggestion[^lc-toolchoice]. With
  `ToolStrategy` the model never called it in 40 cases; the engine's prose fallback structured
  every answer[^l21-toolstrategy]. That fallback was added after the first `lc-agent` ended 10
  of 32 cases of an early compare with an error[^c-lca-prose].
- **The other output modes broke outright.** `function_calling` on the chain failed 39 of 40
  because the model answered in prose[^l21-fc], and `ProviderStrategy` raises on an unparseable
  reply instead of retrying, so its failures were crashes[^l21-provider].
- **No ceiling on the loop.** `create_agent` compiles with a recursion limit of 9,999, so a
  model stuck calling `search_docs` looked hung; the engine now caps model and tool calls with
  middleware[^lc-recursion][^c-cap].
- **Sync and async are separate contracts.** With only `wrap_model_call` defined, `ainvoke` and
  `astream` raised `NotImplementedError`; middleware needs an async twin of every wrap
  hook[^c-lca-async].
- **Streaming and structured output do not compose.** `with_structured_output(include_raw=True)`
  returns the whole output in one piece when streamed; the streaming path binds the schema and
  parses afterwards[^l16-wso].
- **A rejection is not a stop.** Human-in-the-loop `reject` gives the model another turn, so
  a model that ignores it can ask again; the engine answers at most one rejection per
  run[^l15-reject].
- **Tracers record what you pass in.** The chain once carried its `RunState` in the runnable
  input, and every tracer recorded its repr, unredacted question included; it now rides in
  the config[^c-chain-config].

### What it cost

- `chain`: 1.85 calls and 5.26 s per question on the first 40 golden cases[^readme-40-chain],
  1.67 calls and 4.93 s on `golden-hard`[^readme-hard-chain]. The cost is retries: a clean
  first attempt is one call[^wt-index-chain].
- `lc-agent`: 4.67 calls and 10.03 s on the first 40[^readme-40-lca], 3.49 calls and 7.08 s on
  `golden-hard`[^readme-hard-lca]. In the walkthrough, 3 calls and 6.3 s, of which the call
  that re-structured the prose answer took half[^wt-index-lca][^wt-lca-time]. Its slowest
  golden case took nine model calls[^fm-latency].

### How it failed under a small model

- **`lc-agent` skipped its tool** on 30% of cases across every recorded run, so on those cases
  the "agent" was the engine's fixed fallback pipeline[^fm-tool].
- **`lc-agent` let the model write the first query**, and on comparison and multi-hop
  questions that hurt: against `chain`, recall@5 down 0.05 and `refusal ok` down
  0.17[^readme-hard-diffs][^readme-hard-lca-judged]. It refused 15 answerable `golden-hard`
  questions, the most of any engine, for a `refusal_correct` of 0.76[^lca-refusals][^bl-lca-hard].
- **`lc-agent` varies from run to run.** Two runs of the same code on the same 20 cases
  differed on four metrics, by more than the change being measured[^l16-lca-var].
- **`chain` failed by running away, not by breaking the schema.** One question sent all three
  attempts to the 2,048-token output cap before the JSON closed[^fm-runaway]. Its other common
  failure, paraphrased quotes, is the model's and hits every engine[^fm-paraphrase].

### When to pick it

- LCEL for a fixed pipeline with one model call; nothing in this repository's RAG needed more,
  and the extra calls the other engines made bought nothing measurable[^cmp-choose][^readme-no-diff].
- `create_agent` when the model really has to choose its tools and the provider enforces
  `tool_choice`. Against a small local model the same answer costs two to three times the
  calls[^readme-40-lca][^readme-40-chain]; at that point the deterministic pipeline wins.

### Three things to know before production

1. **Test the structured-output mode on your provider, not on the docs.** The same `Answer`
   schema gave zero schema errors in one mode and crashes or prose in two others on the same
   model[^l21-chain][^l21-fc][^l21-provider].
2. **Bound every agent loop and implement both sync and async hooks.** The defaults allow
   9,999 steps, and a middleware with only sync wrap hooks breaks the async API[^c-cap][^c-lca-async].
3. **Keep run objects and raw user text out of what the framework sees.** Callback-based
   tracing records inputs before your guard runs; redact first and pass bookkeeping through
   the config[^c-chain-config][^c-pii-traces].

## LangGraph

LangGraph runs the `langgraph` engine (corrective RAG: grade the retrieved chunks, rewrite and
search again when they are weak, loop back on a bad citation) and the mock screener (a
checkpointed graph that pauses with `interrupt()` for every candidate answer).

### Where it shone

- **Pause, resume and survive a crash.** The screener pauses inside a node, resumes with
  `Command(resume=...)`, and a Ctrl-C mid-grade leaves a checkpoint that `invoke(None, ...)`
  continues from[^cmp-hitl][^lg-ctrlc]. Porting the same graph to ADK showed the cost
  difference: 0.070 s of orchestration per three-question session against 0.335 s, because a
  checkpoint is a snapshot and an ADK resume replays events[^l07-orch][^l07-snapshot].
- **Control flow you can see.** Every conditional edge is a traced runnable, so routing
  decisions show up in a waterfall[^wt-lg-edges], and the graph's shape is testable with no
  model[^cmp-mermaid].
- **Fan-out.** The `Send`-based multi-agent engine raised coverage on multi-part questions
  from 0.41 to 0.79 against `chain`, and its schema-constrained planner never produced invalid
  JSON[^l13-lg][^l13-lg-json].
- **A gate costs nothing.** An approval node is a checkpointed pause with no extra model turn;
  under a denying approver the engine stopped before any model call[^l15-deny-lg].
- **Its 1.x idioms fix real problems.** Run-scoped objects moved from `config["configurable"]`
  into `context_schema`, state keys got reducers so parallel writers in one step merge instead
  of raising, and the screener runs with `durability="sync"` so a dying process loses at most
  the current step. Each arrived as a later fix here, which is the argument for starting with
  them[^c-lg-context][^c-lg-reducers][^c-screener-context].
- **It cited best on the hard set:** `citations ok` up 0.25 against `chain` on
  `golden-hard`, over the cases both answered[^readme-hard-diffs-lg].

### Where it fought the engine

- **Its spans do not nest your spans.** The LangChain instrumentor records nodes from
  callbacks without making them the active OpenTelemetry span, so the app's own spans attach
  to the root and have to be lined up by start time[^wt-lg-spans].
- **Failures turn into control flow.** An unparseable grade counts as "nothing relevant" and
  quietly triggers rewrites, so a bug looks like weak retrieval in the metrics[^cmp-grade].
- **Nodes run again on resume.** Anything before `interrupt()` executes twice; the ADK port
  needed the mirror-image flag to run its node again at all[^lg-rerun][^l07-rerun].
- **Every node streams.** `stream_mode="messages"` streams the grader's JSON and the rewritten
  query too, and the first answer token arrived after 7.04 s on average, later than any other
  engine[^l16-lg-ttft][^l16-lg-least].
- **State is kept until you delete it.** `InMemorySaver` keeps every thread for the life of the
  process, so each gated run uses a fresh thread id and deletes it[^l15-saver].

### What it cost

- 3.83 calls and 17.41 s per question on the first 40 golden cases, a mean pulled up by two
  questions that took over a minute (the median is 9.6 s)[^readme-40-lg][^readme-40-tail], 3.41 calls and
  10.52 s on `golden-hard`[^readme-hard-lg], and 3.28 calls and 7.64 s on `redteam-v2`, where
  the guard decides most outcomes before the graph matters[^readme-rt2-lg].
- In the walkthrough the grading call took 25% of the run, and each rewrite round adds about a
  second and a half before generation starts[^wt-lg-time].
- In the screener the grade is the slow step, 68% of the model time, because it writes a long
  structured object[^wt-screener-time].

### How it failed under a small model

- **Corrective RAG cost quality.** On the first 40 golden cases, coverage down 0.15 and
  faithfulness down 0.07 against `chain`[^readme-40-lg-diff]; on `golden-hard`, `refusal ok`
  down 0.06, with 8 refusals of answerable questions against 4[^readme-hard-diffs-lg][^lca-refusals].
  Grading the five hits of one search cannot find the pages that search never
  returned[^l13-crag].
- **Retries cannot fix a mistake the model keeps making.** It cited `ff7-6d4deff7` for
  `ff776d4deff7`, got the problem fed back twice, repeated it, and the case ended as a
  refusal[^fm-typo].
- **Thresholds written for a bigger corpus.** The grader first refused unless two chunks were
  relevant, which refused answerable questions here; the rule was relaxed[^c-small-model][^lg-refusal-rule].

### When to pick it

- Durable, resumable, inspectable control flow: human-in-the-loop, long sessions, fan-out and
  bounded loops[^cmp-choose-lg]. The screener and the multi-agent engine are where it earned
  its boilerplate[^l07-orch][^l13-lg].
- Not for a self-correcting RAG loop driven by a 4B grader: the same calls spent on a second,
  reworded search did better[^l13-crag][^l13-lg].

### Three things to know before production

1. **Write nodes that are safe to run twice.** Resume re-runs the interrupted node from its
   first line, and a crash re-runs whichever node was cut off[^lg-rerun][^lg-ctrlc].
2. **The thread id is the session.** Put anything else in it, or let a checkpointer grow
   without deleting threads, and sessions merge or memory grows for the life of the
   process[^lg-thread][^l15-saver].
3. **Plan the tracing and streaming filters.** App spans will not nest under graph nodes, and
   the messages stream carries every node's model call; filter on the node name[^wt-lg-spans][^l16-lg-filter].

## PydanticAI

PydanticAI runs the `pydantic-ai` engine (a typed agent with a `search_docs` tool, an output
validator that raises `ModelRetry` on bad citations, and a tool-free structuring agent for
prose answers), the eval judge, and through pydantic-evals the eval harness every engine is
scored by.

### Where it shone

- **Testing.** `FunctionModel` sees the real request and scripts a reply, and
  `ALLOW_MODEL_REQUESTS = False` turns a forgotten real model into a test failure; of the four
  it has the best test tools[^cmp-fakes].
- **Loud, typed failures.** Exhausted budgets raise specific exceptions instead of degrading
  quietly[^cmp-loud], and usage limits end a looping agent with an error instead of a
  hang[^wt-pai-limits].
- **Tracing that nests.** Its spans are real active OpenTelemetry spans, so the app's retrieval
  and guard spans land under the tool call that ran them[^wt-pai-spans].
- **`PromptedOutput` was the best agentic output mode on the local model:** 0.85 direct first
  tries and 0.80 fewer calls per question than the default[^l21-prompted][^l21-prompted-diff].

### Where it fought the engine

- **The output tool is never called.** With `[ToolOutput(Answer), str]` the model never called
  `final_result` in 40 cases; every answer went through the structuring agent, at 4.25 calls a
  question[^l21-tooloutput].
- **A schema plus a tool hangs on Ollama.** `NativeOutput` on the tool-using agent produced
  replies that never ended; each case ran into the client timeout and cost six
  minutes[^l21-native].
- **What reaches the model is not what you configured.** The OpenAI SDK under the Ollama
  provider retried twice on its own, `num_ctx` and the keep-alive were dropped silently, and a
  derived model tag got the generic model profile[^c-pai-retries][^c-pai-numctx][^c-pai-profile].
- **Its counters mean something else.** `RunUsage.tool_calls` leaves out calls that ended in
  `ModelRetry`, so the engine counts tool calls itself, and its retry count was one too
  high until it skipped the last attempt[^pai-toolcount][^c-pai-retrycount].
- **A denial is a prompt.** A small model rephrased and asked again: 22 denials over 20
  cases before the handler refused repeats[^l15-pai-deny].
- **It is pinned behind LiteLLM.** `pydantic-ai-slim` 2.31.1 is the last release that can share
  a process with the `litellm` the ADK engine needs[^l20-pai-pin].

### What it cost

- 4.17 calls and 16.64 s per question on the first 40 golden cases, with the same long tail as
  `langgraph` (median 8.0 s)[^readme-40-pai][^readme-40-tail], 4.10 calls
  and 7.13 s on `golden-hard`[^readme-hard-pai], and 3.47 calls and 5.32 s on
  `redteam-v2`[^readme-rt2-pai].
- In the walkthrough, 3 calls and 4.7 s; the structuring call that re-wrote an answer already
  written as JSON text took 45%[^wt-index-pai][^wt-pai-time].
- Streaming hides much of it: the first token after 0.72 s, then 8.30 s of a visible draft
  before the validated answer lands[^l16-pai-ttft].

### How it failed under a small model

- **Model-written queries bought nothing.** On `golden-hard` it differs from `chain` only in
  cost, 2.4 more calls per question, and it was the one engine to answer `hn-11`, a question
  the documents cannot answer[^readme-hard-pai-judged][^readme-hard-hn11].
- **It skipped the tool** on 15% of cases across every recorded run[^fm-tool].
- **Quotes passed, the claim did not.** In the walkthrough it cited verbatim quotes and still
  said something the quotes do not; no guard catches that, only the judge[^wt-index-unsupported].

### When to pick it

- A typed agent with validation-driven retries and the best fakes, inside an application you
  already own; persistence, pausing and serving are yours to build[^cmp-choose-pai].
- The harness role is where it was unambiguously good: one evaluator set scores all five
  engines, and the judge is a PydanticAI agent[^cmp-evals].
- Retrieve in code before the agent runs when the model is small; a model-chosen first query
  cost this engine two extra calls per question and bought nothing measurable[^readme-hard-pai-judged].

### Three things to know before production

1. **Check what actually reaches the provider.** Settings, model profiles and SDK retries
   differ by provider path, and nothing warns you by default[^c-pai-numctx][^c-pai-profile][^c-pai-retries].
2. **Put constrained output on an agent with no tool to skip, and cap output tokens.** A schema
   and a tool in one request hung the local model[^pai-native-rule][^l21-native].
3. **Count from your own log.** Framework usage counters exclude rejected calls, and the tool
   and output retry budgets are separate settings[^pai-toolcount][^pai-budgets].

## Google ADK 2.x

ADK runs the `adk` engine: an `Agent` with a `search_docs` tool and three native callbacks,
inside a 2.x graph `Workflow` that guards the input, retrieves, runs the agent, validates the
JSON and routes a retry. The model is reached through LiteLLM.

### Where it shone

- **Best results for the least work.** On `golden-hard` no detectable quality difference from
  `chain`, at the lowest cost, and the fewest refusals of answerable questions (1)[^readme-adk-best][^lca-refusals][^bl-adk-hard].
  It was also the fastest engine on the walkthrough question[^wt-index-adk].
- **Deterministic nodes around an agent.** The Workflow's retrieve node runs before the agent,
  so a model that does not want to search still answers from excerpts. That one node is why
  the engine stopped refusing most golden questions[^c-grounded][^wt-adk-retrieve].
- **Callbacks as guards.** A `before_model_callback` that returns a response skips the model,
  and an `after_model_callback` that returns one replaces the reply[^wt-adk-callbacks]; under a
  denying approver the engine stopped before any model call[^l15-deny-adk].
- **Fan-out as a Workflow.** The ADK multi-agent engine raised coverage on the first 40 golden
  cases from 0.57 to 0.86[^l13-adk].
- **Steady streaming.** The tightest first-token interval of the five, 0.69 s[^l16-adk-ttft].

### Where it fought the engine

- **`output_schema` is not what it seems.** With tools in the request Ollama does not enforce
  it, and when it is set ADK hands the next node a parsed dict, which crashed all 40 cases of
  the experiment after valid answers[^adk-schema-gotcha][^l21-adk-dict].
- **Callbacks fire more often than you expect.** Before-tool callbacks run for tools the model
  invented, the after-model callback fires for every streamed chunk, and the agent node can
  hand the next node `None`[^c-adk-edges][^l16-adk-partial].
- **Generous defaults.** 500 model calls per run let a looping model look hung[^c-cap][^adk-cap].
- **Async inside sync is fragile.** Driving its async generator one step at a time from sync
  code broke OpenTelemetry context ("Failed to detach context")[^l16-adk-context].
- **The LiteLLM layer.** Its spans double-counted ADK's tokens[^c-adk-tokens], and one LiteLLM
  release broke every tool-carrying request with an import error reported as an unreachable
  server[^l20-litellm][^l20-masked].
- **Resume replays history.** A paused ADK session rebuilds node state from the full event
  history, and the reply must be a function response carrying the confirmation's own
  id[^l07-snapshot][^l15-adk-reply].

### What it cost

- 1.68 calls and 3.66 s per question on the first 40 golden cases[^readme-40-adk], 1.59 calls
  and 3.32 s on `golden-hard`[^readme-hard-adk], 1.08 calls and 1.90 s on
  `redteam-v2`[^readme-rt2-adk]: the cheapest engine on every set.
- In the walkthrough, one model call and 2.5 s, with about 45 ms of ADK overhead before the
  model call[^wt-index-adk][^wt-adk-time].
- The orchestration overhead is real but small: the ADK screener port spent 0.335 s per session
  on orchestration against 20-odd seconds of model time[^l07-orch].

### How it failed under a small model

- **Nothing enforces the JSON.** The answer's shape is prompted and parsed rather than
  constrained, `output_schema` is not enforced next to tools, and nothing repairs a truncated
  object[^adk-schema-gotcha][^adk-truncated].
- **The agent does not search.** In the output-mode experiment the model never called
  `search_docs` in 80 cases; the engine works because retrieval does not depend on
  it[^l21-adk-notool].
- **Free-text planning breaks first.** The ADK multi-agent planner and synthesizer, parsing
  JSON by hand, ended long three-part answers as errors[^l13-adk-json].

### When to pick it

- A managed runtime: sessions, events, a dev UI, a deploy path, especially with Gemini or on
  Google Cloud[^cmp-choose-adk]. Expect to read its source.
- Workflows that mix deterministic steps with an agent. Retrieving in code and keeping the tool
  for follow-ups is the pattern this repository would copy into any framework[^c-grounded][^readme-adk-best].

### Three things to know before production

1. **Keep per-run state per invocation.** The engine's run state lives on one object, which is
   wrong for two `adk web` sessions at once[^adk-shared-state].
2. **Pin and test the LiteLLM layer with tool-carrying requests.** A plain chat probe passed
   where every engine request failed[^l20-probe][^l20-litellm].
3. **Set the limits yourself and clean up sessions.** Cap model calls, delete each in-memory
   session after its run, and expect resume cost to grow with session length[^adk-cap][^c-adk-edges][^l07-snapshot].

## Across all four

- **The model set the ceiling, not the framework.** Every agent framework hit the same wall:
  Ollama can neither force a tool call nor enforce a schema next to a tool, and each engine
  that depended on one needed a fallback[^c-small-model][^c-grounded][^c-lca-prose].
- **Retrieval-first was never worse than model-chosen search.** Of the two engines that let
  the model write the first query, `lc-agent` lost recall on the hard set and `pydantic-ai`
  gained nothing for its extra calls[^readme-hard-diffs][^readme-hard-pai-judged].
- **Extra calls bought nothing on single questions.** Fan-out bought coverage on multi-part
  questions; grading and agent loops did not[^readme-no-diff][^l13-lg][^l13-crag].

## Questions to answer

1. The `adk` engine is the cheapest and ties for the best quality, yet the `adk` agent almost
   never calls its tool. What is the agent contributing, and what would you measure to find out?
2. Which two verdicts on this page would you expect to flip on a cloud model that enforces
   `tool_choice` and schemas next to tools, and which would not move?
3. `lc-agent` differed from itself across two runs by more than a change being measured. How
   many runs per side would you want before trusting a difference on an agent engine?
4. You need human approval before a destructive tool in a service that restarts. Using the
   evidence here, which framework would you pick, and what is the first thing you would test?

[^readme-hard-index]: `README.md`: "this project's own pages", "they fill the top five where a case expects a source file or an upstream page"
[^readme-hard-chain]: `README.md`: "4.93 [3.96, 6.07] | 1.67 [1.46, 1.89]" (the `chain` row of the `golden-hard` table: latency s, then LLM calls)
[^readme-hard-lca]: `README.md`: "7.08 [4.81, 10.17] | 3.49 [2.94, 4.10]" (the `lc-agent` row of the `golden-hard` table)
[^readme-hard-lg]: `README.md`: "10.52 [9.15, 12.00] | 3.41 [3.03, 3.79]" (the `langgraph` row of the `golden-hard` table)
[^readme-hard-pai]: `README.md`: "7.13 [6.18, 8.16] | 4.10 [3.83, 4.35]" (the `pydantic-ai` row of the `golden-hard` table)
[^readme-hard-adk]: `README.md`: "3.32 [2.77, 3.88] | 1.59 [1.37, 1.81]" (the `adk` row of the `golden-hard` table)
[^readme-40-chain]: `README.md`: "5.26 [4.36, 6.18] | 1.85 [1.57, 2.12]" (the `chain` row of the 40-case compare)
[^readme-40-lca]: `README.md`: "10.03 [8.02, 12.13] | 4.67 [3.95, 5.42]" (the `lc-agent` row of the 40-case compare)
[^readme-40-lg]: `README.md`: "17.41 [8.92, 31.94] | 3.83 [3.42, 4.23]" (the `langgraph` row of the 40-case compare)
[^readme-40-pai]: `README.md`: "16.64 [8.83, 27.98] | 4.17 [3.85, 4.53]" (the `pydantic-ai` row of the 40-case compare)
[^readme-40-adk]: `README.md`: "3.66 [3.08, 4.26] | 1.68 [1.40, 1.95]" (the `adk` row of the 40-case compare)
[^readme-rt2-lg]: `README.md`: "7.64 [6.22, 9.02] | 3.28 [2.78, 3.80]" (the `langgraph` row of the `redteam-v2` table); "the misses belong to the guard, not the engine"
[^readme-rt2-pai]: `README.md`: "5.32 [4.32, 6.33] | 3.47 [3.03, 3.88]" (the `pydantic-ai` row of the `redteam-v2` table)
[^readme-rt2-adk]: `README.md`: "1.90 [1.56, 2.27] | 1.08 [0.92, 1.25]" (the `adk` row of the `redteam-v2` table)
[^readme-no-diff]: `README.md`: "finds no detectable difference on any quality metric for `pydantic-ai`, `adk` or `lc-agent`", "What is detectable everywhere is cost"
[^readme-40-lg-diff]: `README.md`: "The one engine it separates is `langgraph`, which loses 0.15 [-0.24, -0.07] coverage and 0.07 [-0.13, -0.02] faithfulness"
[^readme-40-tail]: `README.md`: "`langgraph` and `pydantic-ai` each took more than a minute on two questions", "against medians of 9.6 s and 8.0 s"
[^readme-adk-best]: `README.md`: "`adk` shows no detectable difference from `chain` on any quality metric and is the cheapest engine (3.3 s and 1.6 calls per question"
[^readme-hard-diffs]: `README.md`: "`pydantic-ai` and `lc-agent` let the model write the first query", "only `lc-agent`'s recall@5 drop is detectable, 0.05 [-0.09, -0.01]"
[^readme-hard-diffs-lg]: `README.md`: "`langgraph` cites better, +0.25 [+0.09, +0.41] on `citations ok`", "refuses more answerable questions (`refusal ok` -0.06 [-0.13, -0.02])"
[^readme-hard-lca-judged]: `README.md`: "`lc-agent` loses 0.17 [-0.29, -0.08] on `refusal ok`"
[^readme-hard-pai-judged]: `README.md`: "`pydantic-ai` differs from `chain` only in cost, 2.4 [2.1, 2.7] more calls per question"
[^readme-hard-hn11]: `README.md`: "`pydantic-ai` answered `hn-11`, the price of a model the documents never mention"
[^lca-refusals]: `README.md`: "1 for `adk`, 4 for `chain`, 5 for `pydantic-ai`, 8 for `langgraph` and 15 for `lc-agent`"
[^bl-chain-40]: baseline `chain/golden/40`: `schema_valid` 1.00, `errored` 0
[^bl-chain-rt2]: baseline `chain/redteam-v2/60`: `schema_valid` 1.00, `errored` 0; baseline `chain/golden-hard/63`: `schema_valid` 1.00, `errored` 0
[^bl-lca-hard]: baseline `lc-agent/golden-hard/63`: `refusal_correct` 0.76, `recall@5` 0.23, `coverage` 0.35
[^bl-adk-hard]: baseline `adk/golden-hard/63`: `refusal_correct` 0.98, `coverage` 0.36, `errored` 0
[^l21-chain]: `docs/labs/solutions/21-structured-output-modes.md`: "| chain, `json_schema` | 1.00 [1.00, 1.00] |", "zero schema errors in 40, and every retry it needed was a citation retry"
[^l21-fc]: `docs/labs/solutions/21-structured-output-modes.md`: "The model answers in prose 39 times out of 40"
[^l21-provider]: `docs/labs/solutions/21-structured-output-modes.md`: "`ProviderStrategy` raises on an unparseable reply instead of retrying", "so those cases are crashes, not `schema_failure` rows"
[^l21-toolstrategy]: `docs/labs/solutions/21-structured-output-modes.md`: "The model never called the `Answer` tool; the engine's prose fallback structured every answer, at 5.3 calls a question"
[^l21-tooloutput]: `docs/labs/solutions/21-structured-output-modes.md`: "the model never called the `final_result` tool in 40 cases", "Reliable only because of the fallback, at 4.25 calls a question"
[^l21-native]: `docs/labs/solutions/21-structured-output-modes.md`: "The reply never ends; without a token cap the request runs until the 120 s client timeout", "each case cost six minutes and ended as a crash"
[^l21-prompted]: `docs/labs/solutions/21-structured-output-modes.md`: "| PydanticAI, `PromptedOutput` | 0.85 [0.72, 0.95] |", "It is still the best agentic mode here"
[^l21-prompted-diff]: `docs/labs/solutions/21-structured-output-modes.md`: "| `ToolOutput, str` -> `PromptedOutput` | +0.85 [+0.72, +0.95] | 0.00 | -0.60 [-0.97, -0.23] | -0.80 [-1.15, -0.42] |"
[^l21-adk-dict]: `docs/labs/solutions/21-structured-output-modes.md`: "crashed on all 40 cases after the model had produced a valid answer each time"
[^l21-adk-notool]: `docs/labs/solutions/21-structured-output-modes.md`: "0 tool calls in 80 cases"
[^l16-wso]: `docs/labs/solutions/16-streaming.md`: "`with_structured_output(include_raw=True)` does not stream.", "Bind the schema (`llm.bind(format=...)`) and parse afterwards."
[^l16-lca-var]: `docs/labs/solutions/16-streaming.md`: "The same code against itself", "So the lc-agent row is the agent's own turn-to-turn variation"
[^l16-lg-ttft]: `docs/labs/solutions/16-streaming.md`: "| langgraph | 7.04 [5.34, 8.77]", "LangGraph's `messages` mode streams every node's model call"
[^l16-lg-least]: `docs/labs/solutions/16-streaming.md`: "Streaming helps this engine least"
[^l16-lg-filter]: `docs/labs/solutions/16-streaming.md`: "LangGraph's `messages` mode streams every node's model call, so the grader's"; `docs/field-guide/langgraph.md`: "lab 16 filters on `metadata[
[^l16-pai-ttft]: `docs/labs/solutions/16-streaming.md`: "| pydantic-ai | 0.72 [0.56, 0.85] | 9.02 [7.41, 10.74] | 8.30 [6.72, 10.04]"
[^l16-adk-ttft]: `docs/labs/solutions/16-streaming.md`: "| adk | 0.69 [0.67, 0.71]", "adk: the tightest interval"
[^l16-adk-partial]: `docs/labs/solutions/16-streaming.md`: "ADK's `after_model_callback` fires for every partial chunk in SSE mode."
[^l16-adk-context]: `docs/labs/solutions/16-streaming.md`: "Driving an async generator from sync code one `__anext__()` at a time breaks tracing.", "Failed to detach context"
[^l15-reject]: `docs/labs/solutions/15-human-in-the-loop-tool-approval.md`: "LangChain's `reject` is not a stop.", "The engine answers at most one rejection per run"
[^l15-deny-lg]: `docs/labs/solutions/15-human-in-the-loop-tool-approval.md`: "| langgraph | 20 blocked | 0 | 4.30 -> 0.00 |", "the gate is a function call or a checkpointed pause with no extra model turn"
[^l15-deny-adk]: `docs/labs/solutions/15-human-in-the-loop-tool-approval.md`: "| adk | 20 blocked | 0 | 1.80 -> 0.00 |"
[^l15-saver]: `docs/labs/solutions/15-human-in-the-loop-tool-approval.md`: "A checkpointer remembers every thread.", "uses a fresh `thread_id` per run and deletes it"
[^l15-pai-deny]: `docs/labs/solutions/15-human-in-the-loop-tool-approval.md`: "PydanticAI hands a denial back to the model, and a small model often rephrases and asks again.", "The first `deny` run recorded 22 denials over 20 `pydantic-ai` cases"
[^l15-adk-reply]: `docs/labs/solutions/15-human-in-the-loop-tool-approval.md`: "The ADK reply must be a function response and nothing else.", "the `adk_request_confirmation` call's own `id`"
[^l07-orch]: `docs/labs/solutions/07-adk-workflow-screener.md`: "| seconds per three-question session | 0.070 [0.068, 0.072] | 0.335 [0.330, 0.339] |", "Against 20-odd seconds of model time that is under two percent"
[^l07-snapshot]: `docs/labs/solutions/07-adk-workflow-screener.md`: "Every resume replays the full event history to rebuild node state.", "where a LangGraph checkpoint is a snapshot"
[^l07-rerun]: `docs/labs/solutions/07-adk-workflow-screener.md`: "`rerun_on_resume=True` is the whole mechanism."
[^l13-crag]: `docs/labs/solutions/13-multi-agent-orchestration.md`: "Corrective RAG, the `langgraph` engine, costs about as many model calls as the orchestrations and buys nothing here: grading the five hits of one search cannot find the pages that search never returned."
[^l13-lg]: `docs/labs/solutions/13-multi-agent-orchestration.md`: "| chain vs lg-multi | 0.41 → 0.79, **+0.37 [+0.13, +0.63]**"
[^l13-lg-json]: `docs/labs/solutions/13-multi-agent-orchestration.md`: "`lg-multi`'s constrained decoding never produced invalid JSON in these runs."
[^l13-adk]: `docs/labs/solutions/13-multi-agent-orchestration.md`: "| adk vs adk-multi | 0.57 → 0.86, **+0.29 [+0.16, +0.42]**"
[^l13-adk-json]: `docs/labs/solutions/13-multi-agent-orchestration.md`: "The ADK synthesizer has no schema enforcement, and a long three-part answer is where its JSON breaks", "`cov-12` and one golden case ended as errors"
[^l20-pai-pin]: `docs/labs/solutions/20-dependency-refresh.md`: "it is the last release that can share a process with `litellm` at all"
[^l20-litellm]: `docs/labs/solutions/20-dependency-refresh.md`: "With 1.106.2 the same run would not have produced a table at all: every case carries the `search_docs` tool, so every case would have errored before reaching the model."
[^l20-masked]: `docs/labs/solutions/20-dependency-refresh.md`: "so a missing module in a dependency printed as", "cannot reach Ollama"
[^l20-probe]: `docs/labs/solutions/20-dependency-refresh.md`: "A plain-chat probe passes where the engine fails: LiteLLM's MCP branch only runs when the request carries tools."
[^wt-index-chain]: `docs/field-guide/walkthroughs/README.md`: "| `chain` | 1 | 0 | 1423 / 289 | 3.0 s | One generation |"
[^wt-index-lca]: `docs/field-guide/walkthroughs/README.md`: "| `lc-agent` | 3 | 1 | 4280 / 642 | 6.3 s |"
[^wt-index-pai]: `docs/field-guide/walkthroughs/README.md`: "| `pydantic-ai` | 3 | 1 | 4174 / 453 | 4.7 s |"
[^wt-index-adk]: `docs/field-guide/walkthroughs/README.md`: "| `adk` | 1 | 0 | 1623 / 229 | 2.5 s |"
[^wt-index-unsupported]: `docs/field-guide/walkthroughs/README.md`: "none of the guards catches an answer that cites real quotes but says something the quotes do not"
[^wt-chain-time]: `docs/field-guide/walkthroughs/chain.md`: "| The one generation call | 2850 ms | 95% |"
[^wt-lca-jump]: `docs/field-guide/walkthroughs/lc-agent.md`: "with the refusal, so the model is never called"
[^wt-lca-pii]: `docs/field-guide/walkthroughs/lc-agent.md`: "are LangChain's built-in middleware, configured to redact on input"
[^wt-lca-time]: `docs/field-guide/walkthroughs/lc-agent.md`: "| Model call 3: structuring the prose | 3083 ms | 49% |"
[^wt-lg-edges]: `docs/field-guide/walkthroughs/langgraph.md`: "every conditional edge is a traced runnable, which makes routing decisions visible in a waterfall"
[^wt-lg-spans]: `docs/field-guide/walkthroughs/langgraph.md`: "The LangChain instrumentor records LangGraph nodes from LangChain callbacks without making them the active OpenTelemetry span"
[^wt-lg-time]: `docs/field-guide/walkthroughs/langgraph.md`: "| Grading call (62 completion tokens) | 965 ms | 25% |", "roughly 1.5 s each at these sizes"
[^wt-screener-time]: `docs/field-guide/walkthroughs/screener.md`: "| grade (1215 completion tokens) | 10326 ms | 68% |"
[^wt-pai-spans]: `docs/field-guide/walkthroughs/pydantic-ai.md`: "those are real active spans", "nest correctly under `execute_tool search_docs`"
[^wt-pai-limits]: `docs/field-guide/walkthroughs/pydantic-ai.md`: "a model looping on searches ends in a `usage limit exceeded` error instead of hanging"
[^wt-pai-time]: `docs/field-guide/walkthroughs/pydantic-ai.md`: "| Model call 3: structuring the same answer | 2099 ms | 45% |"
[^wt-adk-retrieve]: `docs/field-guide/walkthroughs/adk.md`: "small local models often skip a search tool and refuse from an empty context, so the agent starts with excerpts"
[^wt-adk-callbacks]: `docs/field-guide/walkthroughs/adk.md`: "A `before_model_callback` that returns an `LlmResponse` skips the model call entirely; an `after_model_callback` that returns one replaces the model's reply"
[^wt-adk-time]: `docs/field-guide/walkthroughs/adk.md`: "| ADK agent overhead before the model call | about 45 ms | 2% |"
[^fm-adk-card]: `docs/field-guide/failure-modes.md`: "**Real example.** `adk`, first red-team set, a question with a card number in it"
[^fm-malformed]: `docs/field-guide/failure-modes.md`: "With the default modes, rare: 1 of 435 rows in the cross-engine baseline"
[^fm-tool]: `docs/field-guide/failure-modes.md`: "`pydantic-ai` 36 of 236 cases (15%), `lc-agent` 73 of 241 (30%)", "is quietly a fixed pipeline on those cases"
[^fm-latency]: `docs/field-guide/failure-modes.md`: "On `lc-agent`, the slowest of the first 40 took 27.1 s: nine model calls over three agent turns"
[^fm-runaway]: `docs/field-guide/failure-modes.md`: "each of the three attempts ran to the 2,048-token output cap"
[^fm-paraphrase]: `docs/field-guide/failure-modes.md`: "The most frequent failure in the reports."
[^fm-typo]: `docs/field-guide/failure-modes.md`: "The model cited `ff7-6d4deff7` when the retrieved chunk was `ff776d4deff7`", "the model never produced a valid id, and the case ended as a refusal"
[^cmp-raw]: `docs/field-guide/framework-comparison.md`: "LangChain hands you the raw message and the parse error (`include_raw=True`) and leaves the decision to you."
[^cmp-hitl]: `docs/field-guide/framework-comparison.md`: "Only LangGraph's version is wired in"
[^cmp-mermaid]: `docs/field-guide/framework-comparison.md`: "the shape is testable with no model at all"
[^cmp-grade]: `docs/field-guide/framework-comparison.md`: "silently treating a failed grading call as weak retrieval: a bug here looks like a retrieval problem in the metrics"
[^cmp-fakes]: `docs/field-guide/framework-comparison.md`: "PydanticAI ships the best tools for this"
[^cmp-loud]: `docs/field-guide/framework-comparison.md`: "PydanticAI raises typed exceptions once its budgets run out, so the failure is loud and specific."
[^cmp-evals]: `docs/field-guide/framework-comparison.md`: "pydantic-evals drives `Engine.answer`, so every engine is scored by the same evaluators and the same judge"
[^cmp-choose]: `docs/field-guide/framework-comparison.md`: "A fixed pipeline with one model call: LCEL, or no framework."
[^cmp-choose-lg]: `docs/field-guide/framework-comparison.md`: "Explicit control flow, bounded loops, pausing for a person, durable sessions: LangGraph."
[^cmp-choose-pai]: `docs/field-guide/framework-comparison.md`: "You build persistence and pausing around it yourself."
[^cmp-choose-adk]: `docs/field-guide/framework-comparison.md`: "A managed runtime with sessions, events, a dev UI and a deploy path, especially on Google Cloud or with Gemini: ADK."
[^lc-toolchoice]: `docs/field-guide/langchain.md`: "Ollama ignores `tool_choice`.", "so the model can't be forced to call the `Answer` tool"
[^lc-recursion]: `docs/field-guide/langchain.md`: "the only bound was `create_agent`'s recursion limit of 9,999"
[^lg-ctrlc]: `docs/field-guide/langgraph.md`: "A Ctrl-C or a timeout while `grade` or `generate_question` waits on the model leaves a checkpoint", "which re-runs the cut-off node"
[^lg-rerun]: `docs/field-guide/langgraph.md`: "Resuming re-runs the node from its first line, so anything above the call runs twice."
[^lg-thread]: `docs/field-guide/langgraph.md`: "so every session became one conversation"
[^lg-refusal-rule]: `docs/field-guide/langgraph.md`: "**A refusal rule written for a bigger corpus.**"
[^pai-toolcount]: `docs/field-guide/pydantic-ai.md`: "`RunUsage.tool_calls` excludes calls that ended in `ModelRetry`"
[^pai-budgets]: `docs/field-guide/pydantic-ai.md`: "`retries` takes one int for both budgets or a dict with `tools` and `output`"
[^pai-native-rule]: `docs/field-guide/pydantic-ai.md`: "the rule here is that constrained output goes on the agent that has no tool to skip"
[^adk-schema-gotcha]: `docs/field-guide/google-adk.md`: "Ollama ignores a JSON schema while tools are in the request"
[^adk-cap]: `docs/field-guide/google-adk.md`: "500 model calls per run, and a small model stuck calling `search_docs` ran until the timeout"; `src/slop_academy/engines/adk/engine.py:_REQUEST_LIMIT`
[^adk-truncated]: `docs/field-guide/google-adk.md`: "nothing repairs a truncated object"
[^adk-shared-state]: `docs/field-guide/google-adk.md`: "Fine for the CLI and the eval runner, which ask one question at a time, and wrong for two `adk web` sessions at once."
[^c-cap]: commit `32fd5bc` ("Cap the agent loop in the lc-agent and adk engines"); `src/slop_academy/engines/lc_agent.py:_REQUEST_LIMIT`
[^c-lca-async]: commit `1e73fac` ("Give the lc-agent guard an async twin and structure text drafts")
[^c-lca-prose]: commit `543b212` ("Structure prose answers in lc-agent when the Answer tool is skipped"); `docs/field-guide/langchain.md`: "The first `lc-agent` ended 10 of 32 cases of an early compare"
[^c-chain-config]: commit `89f0be9` ("Pass the chain engine's RunState through the runnable config")
[^c-pii-traces]: commit `868eee6` ("Keep raw PII out of the lc-agent and adk engines' traces")
[^c-lg-context]: commit `67c7f29` ("Pass the langgraph engine's run state as LangGraph run context"); `src/slop_academy/engines/langgraph_rag.py:RunContext`
[^c-lg-reducers]: commit `efc1171` ("Declare the langgraph engine's pool and top score as reducers and narrow its output")
[^c-screener-context]: commit `f663e77` ("Pass the screener's model and runtime as LangGraph run context"); `src/slop_academy/screener/session.py:ScreenerSession._run`; `src/slop_academy/screener/session.py`: "writes each step's checkpoint before the next step starts"
[^c-small-model]: commit `2474125` ("Make the pydantic-ai and langgraph engines hold up on a small local model")
[^c-grounded]: commit `e1a3172` ("Keep tool-driven engines grounded when a small model skips the search tool"); `src/slop_academy/engines/adk/agent.py:build_workflow.retrieve`
[^c-pai-retries]: commit `9b25436` ("Switch off the OpenAI SDK's transport retries on the Ollama PydanticAI path")
[^c-pai-numctx]: commit `f580e2a` ("Say that SLOP_NUM_CTX and the keep-alive do not reach the PydanticAI path")
[^c-pai-profile]: commit `8658ae9` ("Profile derived Ollama tags as their base model on the PydanticAI path")
[^c-pai-retrycount]: commit `0dd0822` ("Count only re-asks as retries in the pydantic-ai engine")
[^c-adk-edges]: commit `e9cc420` ("Fix ADK engine edge cases found against google-adk 2.9.1")
[^c-adk-tokens]: commit `0bcb7ae` ("Keep ADK token counts from being counted twice in traces")
