# Lab 07: rebuild the screener as an ADK 2.x Workflow with human-in-the-loop

## Goal

Reimplement the mock screener's turn-taking loop (pick a topic, ask a question, wait for the
candidate's typed answer, grade it, decide whether to continue) as a Google ADK 2.x graph
Workflow with human-in-the-loop, and get it running under `adk web`.

## Before you start

- [Human-in-the-loop](../field-guide/human-in-the-loop.md): what pauses, what persists and
  what re-runs on resume in LangGraph and in an ADK `Workflow` (`RequestInput`,
  `rerun_on_resume`, `resume_inputs`, `ResumabilityConfig`), the pause mistakes made in
  this port (a pause id per node, indexing the resume value as a dict, a session lost with
  the server), and what each version of the screener persists.
- [Google ADK](../field-guide/google-adk.md): "Where this repo uses it" for the study-hall
  `Workflow` and its routing, "In production" for the session services that outlive a process,
  and in "Common mistakes" the entries on shared per-run state and on running the input guard
  on every model call.
- [LangGraph](../field-guide/langgraph.md): the screener graph section under "Where this repo
  uses it" (`interrupt()`, `Command(resume=...)`, the SQLite checkpointer keyed by thread id),
  and in "Common mistakes" the entries "Side effects before `interrupt()`", "Assuming a paused
  thread is paused at an interrupt" and "A node that is not safe to replay". Every one of them
  has an ADK counterpart you will meet.
- [Framework comparison](../field-guide/framework-comparison.md), "Human-in-the-loop": the four
  frameworks' pause-and-resume mechanisms side by side.
- [The screener walkthrough](../field-guide/walkthroughs/screener.md): one session across three
  traces, with the resume re-running the interrupted node. This is the behaviour to reproduce.
- [Reading the ADK source](../field-guide/reading-the-source/google-adk.md), items 13 and 14:
  `Workflow._run_impl`, the function node, and what a node may return to pause the graph. Then
  the [LangGraph reading guide](../field-guide/reading-the-source/langgraph.md) on `interrupt()`
  and checkpoints, so you can say precisely what each side persists.
- [Mock screener](../screener.md): topics, question styles, difficulty levels and the question
  bank. The port has to keep all of them, since `./slop progress` reads the same database.
- Failure modes: the screener is not scored by the evals, so it has no row in the
  [failure-modes catalogue](../field-guide/failure-modes.md). The recorded mistakes that apply
  are on the LangGraph page above and in [exercise 04](../exercises/04-screener-thread-id.md),
  where a new session opens on an old one's checkpoint.
- [Design rationale](../design-rationale.md#labs-left-unsolved): why the main branch holds the
  extension points and never the solution.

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
  nodes (`pick_topic`, `retrieve`, `generate_question`, `ask`, `grade`, `follow_up_ask`,
  `fold_follow_up`, `record`, `summarize`, wired in `_build_graph_def()`) are a reasonable map
  of what an ADK Workflow's nodes would need to do; only the orchestration primitive changes.
- `src/slop_academy/screener/topics.py`, `styles.py` and `progress.py`: the topic bank, the
  question styles with their prompt text, the difficulty levels, and the SQLite-backed
  weighted topic and style choice and score persistence are orchestration-agnostic and can be
  reused as-is; nothing about `weighted_topic_choice()`, `weighted_style_choice()`,
  `topic_stats()`, or `record_answer()` is LangGraph-specific.
- `src/slop_academy/schemas.py`: `Question` and `Grade`, the structured shapes a
  question-generation node and a grading node need to produce, unchanged.
- `src/slop_academy/engines/adk/agent.py` and `.../web/slop_study/agent.py`: the closest
  existing examples of an ADK `Workflow` and an `adk web` entry point in this codebase.

## Extension points that exist

Named here so you know what to reuse; none of them is wired to ADK yet.

- `build_graph(settings, store=None)` in `src/slop_academy/screener/graph.py` is the
  LangGraph builder, and `screener_context(rt, model)` the run context every call passes.
  The node bodies are closures inside `_build_graph_def()` that read that context as
  `runtime.context`, but everything they call is module-level and orchestration-free: the
  prompts, `_structured_call()` with its retry loop, `_tidy_grade()`, `_feedback_entry()`,
  `_format_context()`, `topic_seed()` (the seed that makes topic draws reproducible per
  session and question index) and `session_config()`. A port can import all of it.
- `src/slop_academy/screener/session.py`: `ScreenerSession` (`start`, `resume`, `pending`,
  `answer`, and `list_sessions` for `--list`) is what the CLI and the web screener drive a
  session through, and its `PendingPrompt` and `SessionSummary` dataclasses are built from
  the interrupt payload by `_prompt_from_payload()`. `render_prompt()` and `render_summary()`
  read only those dataclasses, so they work unchanged for a port that returns them.
  `run_scripted()`, `run_interactive()` and `run_driven()` (`screener/drive.py`) loop over the
  four methods but construct `ScreenerSession` themselves, so a second session class needs
  them to take the class or the session as a parameter. The web app's read-only session
  pages go through `session_view()`, which reads the LangGraph checkpoint directly.
- `src/slop_academy/screener/progress.py`: `ProgressStore` (`start_session`, `get_session`,
  `list_sessions`), `record_answer()`, `next_level()`, `topic_levels()` and the two weighted
  choices. `Settings.progress_db` and `Settings.checkpoints_db` (`src/slop_academy/config.py`)
  are the two files the LangGraph version writes; an ADK session service needs a third.
- `src/slop_academy/llm.py`: `langchain_chat_model()` builds the structured-call model the
  nodes use today, `adk_model()` builds the LiteLLM model the `adk` engine uses (thinking off
  on both). The two structured calls can stay on the LangChain model: whether to move them to
  an ADK `Agent` with `output_schema` is a separate decision, and the ADK page's "Common
  mistakes" says what happened when a tool-using agent got one.
- ADK, as installed: `google.adk.workflow` (`Workflow`, `START`, and the function node in
  `_function_node.py`), `google.adk.events.request_input.RequestInput`, and under
  `google.adk.sessions` the `InMemorySessionService` the study-hall engine uses and the
  `SqliteSessionService` and `DatabaseSessionService` it does not. Read what a node may return
  and what the session service persists before designing the pause.
- The `adk web` entry point and `make adk-web` (the Makefile passes `--session_service_uri
  memory://`): copy the shape for your own package and change the service URI.
- Tests to mirror: `tests/test_screener.py` (`DocGroundedChat`, a deterministic fake whose
  questions and grades are grounded in the prompt's first chunk;
  `test_scripted_session_completes_and_records_progress`,
  `test_interrupt_then_resume_in_a_fresh_graph_object_continues_the_session`,
  `test_ctrl_c_during_grading_pauses_and_a_fresh_session_resumes`) and
  `tests/test_screener_resume.py` for the CLI's resume path.

## Hints

- Find ADK 2.x's actual human-in-the-loop mechanism before assuming it maps one-to-one onto
  LangGraph's `interrupt()`/`Command(resume=...)`; the two frameworks may expose pausing and
  resuming a run differently, and the ADK docs in this project's corpus (the
  2.0 and workflow pages of the `adk` source, fetched by `./slop corpus fetch`) are searchable
  with `./slop search --source adk` once ingested.
- A session needs some form of persistence to survive a restart, the same requirement the
  LangGraph version solves with a SQLite checkpointer; check what ADK's session service
  offers here (`InMemorySessionService` is what the study-hall engine uses today, and is
  explicitly not durable across restarts).
- Reuse `screener/progress.py` unchanged if you can: `./slop progress` should keep working
  regardless of which orchestration produced the session's scores, since it only reads from
  the shared SQLite progress database.
- Expose the new graph the same way the study-hall Workflow is exposed for `adk web`: a
  `root_agent` built from `Settings` in its own small `web/` package, importable without
  hitting the network.
- Whatever ADK re-runs on resume, keep it cheap and idempotent, for the same reason the
  LangGraph `ask` node does nothing before `interrupt()`. A pause id that is unique per
  question (not per node) is what stops a resumed loop from reading question one's answer
  twice.
- The web screener and `./slop screener --resume` open the LangGraph graph. Decide early
  whether the ADK session is reachable from them (a flag on the session class) or only from
  `adk web`, and say so in your notes; `./slop screener --list` and `./slop progress` will show
  sessions from either orchestration because they read the shared progress database.

## How to measure it

There is no eval dataset for the screener, so the measurement is the lab's own, built the way
`tests/test_screener.py` measures the LangGraph version: drive a full session end to end with
a scripted list of answers (mirroring `run_scripted()` in `screener/session.py`), assert it
completes, records progress, and resumes after a simulated interruption, then run it for real
with `uv run adk web <path to your web package>` and complete a session by hand.

For a comparison that says something, pair the two orchestrations session by session:

- Same session ids, same scripted answers, fresh progress and session stores before every
  run, alternating which orchestration goes first so neither pays the model load. One
  warm-up session before the clock starts.
- Scripted answers must match the topic the weighting draws: pick the reply by
  `pending.topic` (one canned answer per entry in the topic bank), or the grader scores
  everything 0 and identical rows mean nothing. `run_scripted()` replays its answers in order
  and cannot do that; a responder for `run_driven()` sees the pending prompt and can, once
  `run_driven()` accepts your session class (or the measurement drives
  `pending()`/`answer()` itself).
- Record per session: wall seconds, structured model calls (wrap the chat model and count),
  follow-ups asked, and the `(topic, style, score)` rows the session wrote. Put the paired
  differences through `paired_bootstrap()` in `src/slop_academy/evals/stats.py` and print them
  with `fmt_interval()`, the same interval `./slop eval diff` reports.
- Two passes: one with the real model (four to ten sessions; expect "no detectable
  difference" on calls and seconds, and identical topic and style draws), and one with
  `DocGroundedChat`, which isolates the orchestration's own cost (session-service writes, the
  pause round trip, replay on resume). Report that cost per session and say how it scales
  with session length.
- `SLOP_TRACING=phoenix` wraps every LangGraph step in a `screener.step` span; check what the
  ADK runner emits under its OpenInference instrumentor so the two sessions can be read side
  by side in Phoenix.

Success is: a scripted session completes and resumes through the ADK driver in the unit
tests with no model call to peek at a pending question; `./slop progress` shows the ADK session
next to the LangGraph ones; and the paired comparison reads "no detectable difference" on
model calls, with the orchestration overhead quantified.

## Stretch goal

Make the topic-weighting and scoring behavior verifiably identical between the LangGraph and
ADK versions: seed both with the same session id and scripted answers and diff the resulting
`./slop progress` output.

## Checkpoint questions

1. On resume, what does LangGraph re-run, what does the ADK mechanism you used re-run, and
   why does that make "nothing expensive before the pause" a rule on both sides?
2. Which parts of a screener session survive a process restart in each version, in which file,
   and keyed by what? What does `./slop screener --resume` find, and what does it not?
3. Why do `./slop progress` numbers not depend on the orchestration, and which inputs decide
   the topic, style and difficulty draws so that two orchestrations given the same session id
   ask the same questions?

---

Solution notes: [solutions/07-adk-workflow-screener.md](solutions/07-adk-workflow-screener.md). Open them only after attempting the lab.
