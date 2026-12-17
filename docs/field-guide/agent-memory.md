# Agent memory

## The concept

"Memory" covers three different things, and most confusion comes from not saying which.
**Session state** is what one run or one conversation knows right now: the typed state a
graph's nodes read and write, or the message list an agent carries between turns. It lives
for one thread. **Persistence** is that state written to disk after every step so a crash,
a restart or a pause for a human does not lose it; it is still one thread wide. **Long-term
memory** is what survives across sessions: a store keyed by user or topic that any thread can
read, written by whichever step learned something worth keeping.

The design questions follow from the split. What is a memory item (a fact, a summary, a
transcript)? Who writes it and when (a node, a callback, a tool the model calls)? How does it
reach the model (a few lines in the system prompt, a tool the model searches with, a
retrieved document)? And what should be forgotten: raw transcripts grow without bound, hold
personal data, and age badly, so a bounded list of items with a retention rule beats an
append-only log almost every time.

## Where this repo uses it

**Session state and its persistence.** The mock screener is the one conversational
component. Its state is `src/slop_academy/screener/graph.py:ScreenerState`, a `TypedDict`
holding the topic, the retrieved chunks, the question, the grade and `history`; the graph is
compiled with a `SqliteSaver` (`langgraph/checkpoint/sqlite/__init__.py:SqliteSaver`) in
`src/slop_academy/screener/graph.py:build_graph`, keyed by `thread_id = session_id`
(`src/slop_academy/screener/graph.py:session_config`), in `Settings.checkpoints_db`. That is
what lets `./slop screener --resume <id>` continue after a Ctrl-C.
`src/slop_academy/screener/session.py:ScreenerSession.pending` reads the thread with
`graph.get_state(config)` without a model call, and
`src/slop_academy/screener/session.py:graded_turns` walks `get_state_history` to recover
every turn's question, chunks, answer and grade as they were at grading time (lab 29 regrades
them). Every answering engine is deliberately memoryless: `answer()` builds a fresh
`src/slop_academy/engines/common.py:RunState`, the `lc-agent` engine compiles a new graph
per question with no checkpointer, the `pydantic-ai` engine passes no `message_history`, and
the `adk` engine creates a throwaway session per question
(`src/slop_academy/engines/adk/engine.py:ADKEngine._drive`), so evals measure the engine and
not its history.

**The one cross-session record.** `src/slop_academy/screener/progress.py` keeps one row per
graded answer in `Settings.progress_db` (session, topic, style, difficulty, the question
prompt, score). `src/slop_academy/screener/progress.py:topic_stats` aggregates it, and
`pick_topic` feeds that to `src/slop_academy/screener/progress.py:weighted_topic_choice`, so
weak and unseen topics come up more often
(`src/slop_academy/screener/progress.py:topic_weight`: an untried topic weighs 3.0, a tried
one 1 plus 0.6 per point under 5). It is an aggregate, not a memory. With generated
questions (the default) the prompt text is written and never read back, so nothing stops
session three from asking session one's question again; with the question bank
(`SLOP_SCREENER_QUESTIONS=bank`) `src/slop_academy/screener/bank.py:asked_counts` counts the
prompts so the least-answered bank question comes next, which is a counter, not a memory. In
neither mode does the question writer hear what the candidate missed last time.

**The hook for long-term memory.** `build_graph(settings, store=None)` compiles with
`store=store`, a LangGraph `BaseStore` (`langgraph/store/base/__init__.py:BaseStore`) shared
by every thread; a node reaches it as `runtime.store` (or by declaring a `store: BaseStore`
parameter) and gets `None` when the graph was compiled without one.
`ScreenerSession(rt, model, store)` passes it through, and
`tests/test_extension_points.py:test_screener_graph_accepts_a_long_term_store` shows an
`InMemoryStore` (`langgraph/store/memory/__init__.py:InMemoryStore`) with a
`("memory", user)` namespace going in and outliving the session. No shipped node reads it.

**What lab 14 builds.** [Lab 14](../labs/14-agent-memory.md) fills the hook. The solution
notes keep one item per topic under `("memory", user)` holding the graded turns on that topic
(prompt, score, the rubric points missed, the session id), capped at twenty turns, in a
`SqliteStore` (`langgraph/store/sqlite/base.py:SqliteStore`) that ships with the pinned
`langgraph-checkpoint-sqlite`, in a file next to the checkpoints. Three nodes read or write
it: `record` writes the turn (the grade and the rubric are both in state there, and a session
abandoned after one question still leaves a trace), `pick_topic` adds a boost per rubric point
missed the last time a topic came up (0.5 per point, capped at 2.0) on top of the progress
weights, and `generate_question` puts two blocks in the system prompt (the prompts already
asked on the topic, the points missed last time) and rejects a draft that near-duplicates any
remembered prompt (Jaccard over word sets at 0.6 or above) through the same validate-and-retry
loop that already rejects an ungrounded rubric point
(`src/slop_academy/screener/graph.py:_structured_call`). Measured over three scripted
sessions per arm: missed-point follow-ups went from 1 in 6 to 3 in 6 later questions, the
picker's weight on the three reported weak spots from 0.43 to 0.50, the one repeated question
in the memory-off arm was gone, and the chat model's own evals were unchanged (every row of a
`chain` diff "no detectable difference"), because the engines share the model factories but
not the screener's store.

**The frameworks' own memory, as installed.** LangGraph separates a checkpointer (one thread)
from a store (all threads; `put`, `get`, `search`, `delete`, namespaces; an optional
embedding `index` for semantic search). LangChain's `create_agent`
(`langchain/agents/factory.py:create_agent`) takes both, and
`langchain/agents/middleware/summarization.py:SummarizationMiddleware` compresses a long
message history (the `lc-agent` engine passes none of them). ADK keeps session state and
events in a `SessionService` (in-memory, `SqliteSessionService`, `DatabaseSessionService`,
Vertex) and long-term knowledge in a separate `BaseMemoryService`
(`google/adk/memory/base_memory_service.py:BaseMemoryService`: `add_session_to_memory`,
`add_events_to_memory`, `add_memory`, `search_memory`), with
`google/adk/memory/in_memory_memory_service.py:InMemoryMemoryService` and a Vertex memory bank
(`google/adk/memory/vertex_ai_memory_bank_service.py:VertexAiMemoryBankService`) behind it,
reached from the model through `LoadMemoryTool`
(`google/adk/tools/load_memory_tool.py:LoadMemoryTool`, a tool the model calls) or
`PreloadMemoryTool` (`google/adk/tools/preload_memory_tool.py:PreloadMemoryTool`, which
searches memory with the user's message before the model runs and inserts the result into the
request as transient content). PydanticAI has no store: `message_history` goes in, `result.all_messages()`
comes out, and `pydantic_ai/messages.py:ModelMessagesTypeAdapter` serialises them for
whatever database you keep.

## Design trade-offs and alternatives

**Checkpointer vs. store.** The checkpointer is a snapshot of one thread after every step
and the right place for everything a resume needs; the store is shared across threads and
the right place for what the next session needs. Putting cross-session facts in the thread
means a thread that grows forever and a new session that starts empty; putting per-step
state in the store means a replay that reads something another thread changed.

**A store vs. the progress database.** The progress database is an aggregate (attempts and
mean score per topic) and `./slop progress` reads it; a per-question memory next to it would be
a second source of truth for the same rows. The solution kept the aggregate as it was and put
items in the store; the alternative, growing the progress table into the memory, trades one
file for two readers of the same schema.

**Prompt blocks vs. a memory tool.** Putting remembered items in the system prompt costs
tokens on every call (about 150 to 250 for eight prompts and six points) and the model cannot
miss them; a tool the model calls (ADK's `load_memory`) costs nothing until used and is used
only when the model decides to, which with a small local model is the same failure as the
skipped search tool ([failure mode 5](failure-modes.md#5-tool-not-called)). ADK's
`preload_memory` is the middle: a search with the user's message, injected before the model
runs.

**Word overlap vs. semantic search.** Jaccard over lowercased word sets catches rewordings
that share vocabulary and misses a question asked in different words; a store with an
embedding `index` catches those at the price of an embedding call per check. The lab's
stretch goal measures the swap.

**Items vs. transcripts.** An item (prompt, score, missed points) is small, bounded, and
means something to the reader that uses it; a transcript needs summarising before it is
useful and holds every piece of personal data the candidate typed. The solution keeps the
last twenty turns per topic and nothing else.

**Memory vs. context engineering vs. caching.** Memory decides what from the past enters a
prompt; [lab 35](../labs/35-context-engineering.md) decides how much of the present fits in
the window; [lab 27](../labs/27-semantic-caching.md) skips the model for a repeated question.
All three change `peak_input_tokens`, and only the first is about other sessions.

## Common mistakes

Each of these was made in the lab solutions or the exercises; the pointers show the fix.

- **Copying the checkpointer's connection line for the store.** `SqliteStore` wraps every
  operation in an explicit `BEGIN` and `COMMIT`, so a connection opened with Python's default
  `isolation_level` fails on the second write with "cannot start a transaction within a
  transaction"; it wants `isolation_level=None`, which `SqliteStore.from_conn_string` passes.
  `SqliteSaver` does not care, which is why the copy was the wrong move
  (`docs/labs/solutions/14-agent-memory.md`).
- **Assuming a node without a store is skipped.** A node declaring `store: BaseStore` is
  called with `store=None` when the graph was compiled without one, not skipped; every reader
  guards on `None`. `src/slop_academy/screener/session.py:session_view` compiles exactly such
  a graph to read a checkpoint without a model.
- **A thread id that is not the session id.** Exercise 04 moved the session id from
  `configurable.thread_id` into run `metadata`; metadata is stored next to every checkpoint
  but is not part of the key, so every session became one conversation and the second
  `./slop screener` printed the first session's summary
  (`docs/exercises/04-screener-thread-id.md`).
- **Writing memory in the wrong node.** In `summarize`, a session abandoned after two
  questions leaves nothing; in `ask`, anything before `interrupt()` runs twice on resume
  ([human-in-the-loop.md](human-in-the-loop.md)). `record` has the grade and the rubric in
  state and runs once per question.
- **A picker that is not a pure function.** `pick_topic` is seeded by
  `src/slop_academy/screener/graph.py:topic_seed` so a resumed session replays the same
  choice; its inputs (`topic_stats()`, the memory) only change in `record`. A time-based
  weight (decay by age) or a memory write before the checkpoint commits would make the replay
  pick a different topic.
- **A fake that repeats itself.** The test fake used to answer every question call with the
  same prompt, which the duplicate check rejects on the second question of any session and
  shifts every call-count assertion by one. The fake now renders its prompt from the topic
  and the grounding chunk id, and picks the first template not already quoted in the prompt
  it was given (`tests/test_screener.py:DocGroundedChat`).
- **Routing the weights around a test's patch.** A web test pins the topic by patching
  `progress.weighted_topic_choice`; a new chooser for the memory weights silently bypassed it
  and the test failed with an ungrounded-rubric error far from the cause. The boost went into
  `weighted_topic_choice` as an optional argument instead.
- **A read-only command that creates the database.** `./slop progress` must not create the
  store file; the solution's reader checks the file exists first, and only the session opens
  (and migrates) it.
- **Prompt growth nobody counted.** Eight remembered prompts and six missed points add 150 to
  250 tokens to a prompt that already carries five chunks, and the questions got longer with
  memory (20 to 26 words). On a small model with an 8K window, count it.
- **Scripted answers that score zero.** Six generic paragraphs earned 0 of 5 on every rubric
  point, which flattens the weights (every tried topic at the same value) and turns "same
  mean scores from the same answers" into 0 = 0. Answers that earn partial credit give the
  memory something selective to remember.
- **Old checkpoints without the new field.** Adding a field to `ScreenerState` or `Grade`
  means deciding what an old checkpoint renders as;
  `src/slop_academy/screener/session.py:_grade_feedback` converts entries written before
  grades were structured rather than migrating them in place.

## How to debug it

- **What a session remembers.** `./slop screener --list` shows every session and its progress;
  `./slop progress --json` shows the per-topic scores and the weak spots, which with the lab's
  memory follow the same weights the picker draws from
  (`src/slop_academy/services.py:progress_overview`). `session_view()` and `graded_turns()`
  read a session's history from its checkpoint with no model loaded, which is how a metric
  script lists every asked prompt and every missed point per session.
- **The files.** Three SQLite files under the data directory: the checkpoints (one thread per
  session: `select thread_id, count(*) from checkpoints group by thread_id`), the progress
  database (`answers` table, one row per graded answer) and, with the lab, the store. A
  session that "forgot" is usually a new data directory or a different user namespace.
- **The prompt the writer saw.** The memory blocks sit between the rubric rules and the
  documents in `_question_system_prompt`; a `FunctionModel`-style fake that prints the prompt
  it receives, or the `screener.step` spans under `SLOP_TRACING=phoenix`, shows whether the
  remembered prompts and points reached the model and how many tokens they cost.
- **Why a draft was sent back.** Once lab 14's duplicate check is in, the
  `screener.generate_question` log event carries a `repeated` flag for the final draft; the
  problem list on each retry inside
  `_structured_call` is the two-line addition the solution recommends, because two drafts
  sent back could be the rubric-grounding check or the duplicate check and the log alone
  cannot say.
- **Whether memory changed the chat model.** It should not: `./slop eval diff` between a
  memory-off and a memory-on `chain` run reads "no detectable difference" on every row, and
  the diff lists the setting under the settings that differ once it joins
  `src/slop_academy/evals/experiments.py:SETTING_KEYS`.
- **Tests with fakes.** `tests/test_screener.py` has the determinism tests the memory must
  keep green (`test_weighted_choice_is_deterministic_for_a_seeded_rng`,
  `test_interrupt_then_resume_in_a_fresh_graph_object_continues_the_session`) and
  `tests/test_extension_points.py` the store hook; the solution adds the Jaccard check, the
  boost and its cap, the turn written by `record`, the rejected repeat and memory-off writing
  no file.

## In production

- **Shared backends.** `SqliteSaver` and `SqliteStore` serve one process; several web workers
  need the Postgres checkpointer and store (or Redis) with the same `thread_id` and namespace
  conventions. ADK's `DatabaseSessionService` and a Vertex memory bank are the same move on
  that side. Nothing in the nodes changes.
- **Whose memory.** Namespace by user from day one (`("memory", user_id)`), even with one user
  today, and make the progress database agree on who the candidate is; a memory read under the
  wrong namespace is a privacy incident, not a bug.
- **Retention and deletion.** Memory holds the candidate's own words (the typed answer is
  PII-redacted before grading, `src/slop_academy/guardrails/checks.py:check_pii`, but the
  question and the missed points are kept). Bound it (twenty turns per topic), give it a
  retention rule, and make "forget me" a namespace delete that also clears the thread's
  checkpoints and the progress rows.
- **Memory is untrusted input.** A string that got into memory (an injected phrase in an
  answer, a poisoned remembered prompt) comes back in a later system prompt. Run the same
  injection check on what is recalled as on what is retrieved
  (`src/slop_academy/guardrails/checks.py:check_context_injection`), and keep memory items
  short enough that the check means something.
- **Semantic recall costs an embedding call.** A store `index` on the project's embedding
  model turns every duplicate check into a model call on the same server the screener uses
  for questions; the queue in [serving-layer.md](serving-layer.md) decides whether that is
  free or a second's latency per draft.
- **Measure it like the lab did.** There is no eval dataset for memory; a scripted
  multi-session run with fixed session ids, a snapshot of the weights before each session and
  a metric script over `graded_turns()` is the regression test. [Lab 37](../labs/37-simulated-users.md)'s
  simulated candidate makes the runs long enough to put an interval on the pickup rate.
- **Schema changes.** A persisted item outlives the code that wrote it; read old items through
  a converter (the way `_grade_feedback` reads old grades) and version the item shape in the
  namespace or the value.

## Questions you should be able to answer

- **What is the difference between a checkpointer and a store, and when do you use each?** A
  checkpointer saves one thread's state after every step, keyed by `thread_id`, and is what
  pause, resume and crash recovery read; a store is shared across threads, injected into nodes
  that declare a `store` parameter, and holds what the next session needs. Session memory is
  the checkpointer; memory of past sessions is the store.
- **What does the screener persist today, where, and keyed by what?** The graph state after
  every node in a SQLite checkpointer keyed by `thread_id = session_id`, and one row per
  graded answer (topic, style, difficulty, prompt, score) in the progress database. The
  checkpointer is one session wide; the progress rows cross sessions but only as aggregates
  (and, with the question bank, a count of how often each prompt was answered).
- **Why are the answering engines memoryless?** So an eval measures the engine and not its
  history: every `answer()` builds a fresh `RunState`, `lc-agent` compiles a new graph per
  question, `pydantic-ai` passes no message history and `adk` creates a throwaway session,
  which keeps the five engines comparable case by case.
- **What is a memory item in the lab solution, and who writes it?** One entry per topic
  holding the graded turns on that topic (prompt, score, missed rubric points, session id),
  capped at twenty; `record` writes it, because the grade and the rubric are both in state
  there and an abandoned session should still leave a trace.
- **How does memory change which topic comes next?** `pick_topic` adds a boost per rubric
  point missed the last time a topic came up (0.5 per point, capped at 2.0) to the progress
  weights, through the same seeded `weighted_topic_choice`, so a resumed session still replays
  the same draw and the three weak spots gained weight (0.43 to 0.50 in the measurement).
- **How does memory change the next question?** The system prompt gains the prompts already
  asked on the topic ("do not ask these again") and the points missed last time ("probe
  these"), and a draft that near-duplicates a remembered prompt is sent back through the
  existing retry loop; follow-ups on missed points went from 1 in 6 to 3 in 6.
- **Why did copying the checkpointer's `sqlite3.connect` line break the store?** The store
  issues its own `BEGIN`/`COMMIT` per operation, so Python's default implicit transaction makes
  the second `BEGIN` fail; the store wants an autocommit connection (`isolation_level=None`)
  and the checkpointer is indifferent, so the two lines must differ.
- **What keeps a resumed session asking the same question it was about to ask?** The picker is
  a pure function of the progress statistics, the memory and a seed derived from the session
  id and the question index, and all three change only in `record`; anything time-based in the
  weights, or a write before the checkpoint commits, would break the replay.
- **How does ADK split short-term from long-term memory?** A `SessionService` holds a
  session's events and state (in memory, SQLite, a database or Vertex), and a separate
  `MemoryService` holds searchable long-term knowledge (`add_session_to_memory`,
  `search_memory`) that the model reaches through the `load_memory` tool or that
  `preload_memory` injects before the model runs.
- **What does PydanticAI give you for memory?** Nothing persistent: `message_history` in,
  `result.all_messages()` out, and a type adapter to serialise the messages; both the thread
  and any long-term store are yours to build, which is also why lab 15's deferred-tool resume
  on that side means persisting the messages yourself.
- **What would you measure to show memory helps without hurting anything?** A scripted
  multi-session run per arm with fixed session ids: repeat-question rate, weak-topic pickup
  (or the picker's weight mass on the weak spots), missed-point follow-ups, mean score from
  the same answers, and prompt tokens; plus an eval diff of the chat engines reading "no
  detectable difference".
- **What goes wrong when memory is treated as trusted text?** An injected phrase that reached
  memory through an answer or a remembered prompt comes back inside a later system prompt,
  which is indirect prompt injection with a delay; recalled items need the same injection
  check as retrieved chunks and a size bound that keeps the check meaningful.
