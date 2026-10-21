# Lab 07: rebuild the screener as an ADK 2.x Workflow with human-in-the-loop

## Goal

Reimplement the mock screener's turn-taking loop (pick a topic, ask a question, wait for the
candidate's typed answer, grade it, decide whether to continue) as a Google ADK 2.x graph
Workflow with human-in-the-loop, and get it running under `adk web`.

## Background

The existing screener (`src/slop_academy/screener/graph.py`) is a LangGraph `StateGraph`
that pauses for a human answer with `interrupt()` and resumes with `Command(resume=text)`,
checkpointed to SQLite so a session survives a restart; see the LangGraph field guide page
for the full walkthrough. The `adk` study-hall engine already shows the ADK-native version of
several of the same building blocks: `src/slop_academy/engines/adk/agent.py`'s
`build_workflow()` wires a small graph with `Workflow(name=..., edges=[...])` and structured
routing through `Event(route=...)`, and `src/slop_academy/engines/adk/web/slop_study/agent.py`
shows the pattern for exposing a `root_agent` that `adk web` can load. Neither of those,
though, currently pauses for a *human's* input mid-graph; the study-hall Workflow's only loop
is a machine-driven validate/retry cycle. This lab is where ADK's human-in-the-loop support
gets genuinely exercised.

## Where to work

- `src/slop_academy/screener/graph.py`: the LangGraph reference implementation to port. Its
  node functions (`pick_topic`, `retrieve`, `generate_question`, `ask`, `grade`,
  `follow_up_ask`, `fold_follow_up`, `record`, `summarize`) are a reasonable map of what an
  ADK Workflow's nodes would need to do; only the orchestration primitive changes.
- `src/slop_academy/screener/topics.py`, `styles.py` and `progress.py`: the topic bank, the
  question styles with their prompt text, the difficulty levels, and the SQLite-backed
  weighted topic and style choice and score persistence are orchestration-agnostic and can be
  reused as-is; nothing about `weighted_topic_choice()`,
  `topic_stats()`, or `record_answer()` is LangGraph-specific.
- `src/slop_academy/schemas.py`: `Question` and `Grade`, the structured shapes a
  question-generation node and a grading node need to produce, unchanged.
- `src/slop_academy/engines/adk/agent.py` and `.../web/slop_study/agent.py`: the closest
  existing examples of an ADK `Workflow` and an `adk web` entry point in this codebase.

## Hints

- Find ADK 2.x's actual human-in-the-loop mechanism before assuming it maps one-to-one onto
  LangGraph's `interrupt()`/`Command(resume=...)`; the two frameworks may expose pausing and
  resuming a run differently, and the ADK docs in this project's corpus (the
  2.0 and workflow pages of the `adk` source, fetched by `slop corpus fetch`) are searchable
  with `slop search --source adk` once ingested.
- A session needs some form of persistence to survive a restart, the same requirement the
  LangGraph version solves with a SQLite checkpointer; check what ADK's session service
  offers here (`InMemorySessionService` is what the study-hall engine uses today, and is
  explicitly not durable across restarts).
- Reuse `screener/progress.py` unchanged if you can: `slop progress` should keep working
  regardless of which orchestration produced the session's scores, since it only reads from
  the shared SQLite progress database.
- Expose the new graph the same way the study-hall Workflow is exposed for `adk web`: a
  `root_agent` built from `Settings` in its own small `web/` package, importable without
  hitting the network.

## Eval command

There's no dedicated automated eval for the screener today. Measure success the way
`tests/test_screener.py` measures the LangGraph version: drive a full session end to end with
a scripted list of answers (mirroring `run_scripted()` in `screener/session.py`) and assert it
completes, records progress, and resumes correctly after a simulated interruption. Then run it
for real with `uv run adk web <path to your web package>` and complete a session by hand.

## Stretch goal

Make the topic-weighting and scoring behavior verifiably identical between the LangGraph and
ADK versions: seed both with the same session id and scripted answers and diff the resulting
`slop progress` output.

---

Solution notes: [solutions/07-adk-workflow-screener.md](solutions/07-adk-workflow-screener.md). Open them only after attempting the lab.
