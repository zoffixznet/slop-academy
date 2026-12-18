# Lab 14: agent memory: session state versus long-term stores

## Goal

Give the screener a memory that outlives one session: which topics the candidate is weak
on, which questions it already asked, and which rubric points they keep missing. Use it
when picking the next topic and when writing the next question, and measure it with a
scripted multi-session run and two deterministic numbers: the repeat-question rate and the
weak-topic pickup.

## Before you start

- [Agent memory](../field-guide/agent-memory.md): checkpointer versus store, what the
  screener persists today and where the store hook is, what a memory item should be and
  which node writes it, the `SqliteStore` connection mistake, and how to measure memory
  without changing the chat engines.
- [LangGraph](../field-guide/langgraph.md): "The mock screener: `interrupt()`,
  `Command(resume=...)`, and a SQLite checkpointer" under "Where this repo uses it" (what a
  thread persists and for how long), and in "Common mistakes" the entries "Side effects
  before `interrupt()`" and "A node that is not safe to replay": a memory write is a side
  effect, and resume replays nodes.
- [Framework comparison](../field-guide/framework-comparison.md), "Memory" and "State and
  sessions": session state versus a long-term store in each framework, and
  [Google ADK](../field-guide/google-adk.md), "In production" (session services that outlive a
  process), if you take the ADK side for a lab 07 port.
- [The screener walkthrough](../field-guide/walkthroughs/screener.md): one session across
  three traces, with the resume re-running the interrupted node. What survives that resume
  is what a memory write has to survive too.
- [Reading the LangGraph source](../field-guide/reading-the-source/langgraph.md): the
  checkpointer (what a checkpoint holds, pending writes) and where the store handed to
  `compile()` ends up.
- [Mock screener](../screener.md): topics, question styles, difficulty levels and the question
  bank; `./slop progress` reads the same database your memory must not disturb.
- [Exercise 04](../exercises/04-screener-thread-id.md): a new session opens on an old one's
  checkpoint. A cross-session memory must not bring that back by another route.
- Failure modes: the screener is not scored by the evals, so it has no row in the
  [failure-modes catalogue](../field-guide/failure-modes.md); the recorded mistakes that apply
  are the LangGraph page's.
- [Design rationale](../design-rationale.md#labs-left-unsolved): the `store` argument on the
  screener graph is one of the inert extension points, and why it is inert.
- Related: [lab 07](07-adk-workflow-screener.md) (the ADK port this memory should also fit),
  [lab 29](29-screener-grader-consistency.md) (whether the grader is stable enough for your
  scores to mean anything) and [lab 37](37-simulated-users.md) (a model playing the
  candidate, which turns the scripted multi-session run into a regression test).

## Background

The screener (`src/slop_academy/screener/graph.py`) has two kinds of state today.
Short-term state is `ScreenerState`, the graph's TypedDict: topic, retrieved chunks, the
question, the grade, `history`. It is checkpointed by a `SqliteSaver` keyed by
`thread_id = session_id` (`session_config()`), which is what lets `./slop screener --resume`
continue after a Ctrl-C. It is also exactly one session wide: a new session is a new thread
with an empty state, and the `missed` rubric points in each `history` entry die with it.

The only thing that crosses sessions is `src/slop_academy/screener/progress.py`: one row per
graded answer in `progress.sqlite` (the `answers` table: session, topic, style, difficulty, the
question prompt, score) and `topic_stats()`, which `pick_topic` feeds to `weighted_topic_choice()` so
weak and unseen topics come up more often (`topic_weight()`: untried 3.0, tried 1 + 0.6 per
point under 5). In the default mode, where the model writes each question, the prompt text is
written but never read back, so nothing stops session three from asking session one's
question again, and `generate_question` never hears what the candidate got wrong last time.
Only the question-bank mode (`./slop screener --bank`) reads it, through `asked_counts()` in
`src/slop_academy/screener/bank.py`, to prefer the bank questions answered least often.

The hook for long-term memory is already there: `build_graph(settings, store=None)` compiles
with `store=store`, a LangGraph `BaseStore` shared by every thread, and a node reaches it as
`runtime.store` (or by declaring a `store: BaseStore` parameter).
`ScreenerSession(rt, model, store)` passes it through, and `tests/test_extension_points.py`
shows an `InMemoryStore` with a `("memory", user)` namespace going in. The store API (`put`,
`get`, `search`, namespaces) is in `data/corpus/langchain/src/oss/langgraph/stores.mdx`
("Using in LangGraph" for the node signature) and `add-memory.mdx`;
`langgraph.store.sqlite.SqliteStore` ships with the pinned `langgraph-checkpoint-sqlite`, so
the memory can live next to `checkpoints.sqlite`. The ADK equivalent, for a lab 07 port, is
a memory service on the `Runner` (`data/corpus/adk/docs/sessions/memory.md`:
`InMemoryMemoryService`, the `preload_memory` and `load_memory` tools,
`add_session_to_memory` from an `after_agent_callback`). Read the screener section of the
[LangGraph page](../field-guide/langgraph.md) first.

## Where to work

- `src/slop_academy/screener/graph.py`: `pick_topic` (the weighting), `generate_question`
  and `_question_system_prompt` (what the question writer is told), `record` and
  `summarize` (where a session's lessons are known and could be written to the store).
- `src/slop_academy/screener/session.py`: `ScreenerSession.__init__` takes `store`; the CLI
  path in `src/slop_academy/cli.py` (`screener`) and the web path in
  `src/slop_academy/web/app.py` (`screener_job`) construct it without one.
- `src/slop_academy/screener/progress.py`: `record_answer()`, `topic_stats()`,
  `session_trend()`, if the memory is better kept in the progress database than in a store.
- `src/slop_academy/config.py`: a path for the store file under `data_dir`, next to
  `progress_db` and `checkpoints_db`.
- `tests/test_screener.py`: `DocGroundedChat` scripts a question and a grade; the scripted
  driver is `run_scripted()` in `session.py`.

## Hints

- Decide what a memory item is before deciding where it lives: a weak-topic list, the set
  of asked prompts, missed rubric points keyed by topic. Namespace by candidate
  (`("memory", user_id)`) even though there is one user today.
- `pick_topic` is seeded by `topic_seed(session_id, asked)` so a resumed session replays
  the same choice; a memory-driven weight must stay a pure function of (stats, memory,
  seed) or resume breaks. `tests/test_screener.py` has the determinism tests to keep green.
- The cheapest use of memory in `generate_question` is a few lines in the system prompt:
  the prompts already asked on this topic ("do not ask these again") and the points missed
  last time ("probe these"). Count the prompt growth; the model is small.
- Write memory in `record`, where the grade and the rubric are both in state, not in
  `summarize`, so a session abandoned after two questions still leaves a trace.
- `session_view()` in `src/slop_academy/screener/session.py` reads a session's `history`
  from its checkpoint without a model; it is how a metric script can list every asked prompt
  and every missed point per session.
- Near-duplicate prompts are the normal case, not exact repeats: compare normalised token
  sets (Jaccard over lowercased words, a threshold around 0.6) rather than strings.

## Eval command

There is no eval dataset for the screener, so the before/after measurement is a scripted
run plus a small script of your own over `progress.sqlite` and the checkpoints:

```sh
export SLOP_DATA_DIR=~/slop-memory-before   # a fresh data dir per arm; ingest once each
./slop screener -q 3 --answers-file answers.txt --json  # repeat three times
./slop progress --json
# your metric script: repeat-question rate, weak-topic pickup, missed-point follow-ups
```

Run three sessions with the same scripted answers before the change and three after, from
identical data directories, and compute: repeat-question rate (prompts in session N
near-duplicating any prompt from the sessions before it, over all prompts in N), weak-topic
pickup (questions in session N on the three `weak_spots` reported by `./slop progress` just
before N started), and missed-point follow-up (questions whose rubric covers a point missed
earlier). Success is a repeat rate that drops toward zero and a pickup rate that rises,
with the same mean scores from the same answers. The engines share the model factories,
retriever and guardrails with the screener, so prove you did not disturb them:

```sh
./slop eval run -e chain -n 10 -x lab14-memory-before --note "before the screener store"
./slop eval run -e chain -n 10 -x lab14-memory-after --note "screener store wired in"
./slop eval diff <lab14-memory-before run> <lab14-memory-after run>
./slop eval history -p lab14-
```

Every row should read "no detectable difference", with empty "Checks that flipped" and
"Status changes" tables. For the screener numbers themselves there is no interval tooling;
with three sessions per arm, report counts (repeated prompts out of prompts asked) rather
than rates, and run both arms twice before believing a difference.

## Stretch goal

Replace the Jaccard check with the store's semantic search (`stores.mdx`, "Semantic
search": an `InMemoryStore` with an `index` built on the project's embedding model; check
whether the SQLite store supports the same) so `generate_question` can ask "what have I
already asked that is close to this draft" before it commits, and retry the draft when the
answer is "this one".

## Checkpoint questions

1. What does the checkpointer persist, what does the store persist, what is each keyed by,
   and which of the two does a new session start without?
2. Why must a memory-driven topic weight stay a pure function of the stats, the memory and
   `topic_seed()`, and which test fails when it does not?
3. Why write memory in `record` rather than `summarize`, and what happens to a memory write
   made before `interrupt()` when the session is resumed?

---

Solution notes: [solutions/14-agent-memory.md](solutions/14-agent-memory.md). Open them only after attempting the lab.
