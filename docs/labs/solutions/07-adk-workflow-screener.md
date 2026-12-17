# Lab 07 solution notes: the screener as an ADK Workflow with human-in-the-loop

Open this only after attempting [the lab](../07-adk-workflow-screener.md).

## Approach

The LangGraph screener pauses with `interrupt(payload)`, resumes with `Command(resume=text)`,
and keeps one session per `thread_id` in a SQLite checkpointer. ADK 2.x has the same three
pieces under different names, and the whole port is finding them:

| | LangGraph | ADK 2.x |
|---|---|---|
| pause | `interrupt(payload)` inside a node | a node returns `RequestInput(interrupt_id, payload, message)` |
| resume | `graph.invoke(Command(resume=text), config)` | `runner.run_async(new_message=<FunctionResponse id=interrupt_id>)` |
| what re-runs | the interrupted node, from the top | the interrupted node, if it was built with `rerun_on_resume=True` |
| where the value lands | the return value of `interrupt()` | `ctx.resume_inputs[interrupt_id]` |
| durable state | `SqliteSaver` keyed by `thread_id` | `SqliteSessionService` keyed by session id |
| session state | the `TypedDict` the nodes return deltas of | `ctx.state`; each write is a `state_delta` on the node's event |

ADK's unit of pause is a function call. When a node returns `RequestInput`, the framework
records an `adk_request_input` function-call event in the session (the payload travels in its
`args`), the runner's event stream ends, and the invocation is left open. The candidate's
answer is a `FunctionResponse` with the same id; the runner finds the matching call in the
session history, infers the invocation to continue, fast-forwards every node run the events
already show as complete (no re-execution, no model calls), and re-runs the one that was
waiting. So one ADK session is one screener session, and the whole session is a single
invocation paused once per question, exactly the shape the LangGraph thread has.

Everything that is not orchestration is reused as is from `screener/graph.py`: the prompts,
the rubric and citation validators, `_structured_call` with its retry loop, `_tidy_grade`,
`_feedback_entry`, the interrupt payload shapes (so `render_prompt` and the session dataclasses
work unchanged) and `screener/progress.py`. The structured question and grade calls still go
through the LangChain chat model rather than an ADK `Agent` with `output_schema`: Ollama
through LiteLlm does not enforce a JSON schema reliably (the same reason the study-hall
Workflow validates by hand), and keeping the calls identical is what makes the two versions
comparable at the end.

The screener gained the question bank after this port was written. With
`options.questions == "bank"`, `pick_topic` hands over to `pick_from_bank`, which draws a
hand-written question into the `bank_question` state key; `generate_question` then grounds
the bank's fixed rubric with no model call, and `grade` reads the bank's model answer. Those
are branches inside the same three nodes, keyed on state, so the port carries them the way
it carries `options`; the measurement below ran generated questions.

## The code

`src/slop_academy/screener/adk_workflow.py`. The nodes are plain functions taking
`(ctx: Context, node_input)`; they read and write `ctx.state` under the same keys as
`ScreenerState`. The pausing node is the only one that differs in kind:

```python
def ask(ctx: Context, node_input: Any) -> RequestInput | str:
    state = ctx.state
    index = state.get("questions_asked", 0) + 1
    interrupt_id = f"ask:{index}"            # unique per question, so a resumed loop
    answer = ctx.resume_inputs.get(interrupt_id)   # never reads question one's answer twice
    if answer is None:
        q = state["question"]
        return RequestInput(
            interrupt_id=interrupt_id,
            message=q["prompt"],
            payload={"kind": "question", "topic": state["topic"], "style": state["style"],
                     "difficulty": state.get("difficulty"),
                     "prompt": q["prompt"], "question_index": index,
                     "questions_target": state["questions_target"],
                     "previous": state.get("last_feedback")},
        )
    state["raw_answer"] = _resume_text(answer)
    return "answered"

ask_node = FunctionNode(func=ask, name="ask", rerun_on_resume=True)
```

`_resume_text` unwraps what ADK hands back: a `{"result": text}` response arrives as the bare
text, anything else as the dict. `follow_up_ask` is the same shape with `follow_up:{index}`.
Routing is `Event(route=...)` from `grade` (`"follow_up"` or `"record"`) and `record`
(`"next"` or `"done"`), and the edges are the LangGraph edges with a `begin` node in front
that seeds defaults when the session was started by `adk web` instead of the CLI driver:

```python
Workflow(
    name="slop_screener_workflow",
    edges=[
        (START, begin),
        (begin, pick_topic),
        (pick_topic, retrieve),
        (retrieve, generate_question),
        (generate_question, ask_node),
        (ask_node, grade),
        (grade, {"follow_up": follow_up_node, "record": record}),
        (follow_up_node, fold_follow_up),
        (fold_follow_up, record),
        (record, {"next": pick_topic, "done": summarize}),
    ],
)
```

The driver mirrors `ScreenerSession`. The runner is built once per process over the SQLite
session store (a new setting, `Settings.adk_sessions_db`, next to `checkpoints_db`):

```python
self.session_service = SqliteSessionService(str(settings.adk_sessions_db))
app = App(name=APP_NAME, root_agent=self.workflow,
          resumability_config=ResumabilityConfig(is_resumable=True))
self.runner = Runner(app=app, session_service=self.session_service)
```

Reading a paused session back is a scan of its events: the pending question is the last
`adk_request_input` call with no response of the same id.

```python
def unanswered_request(session: Session) -> types.FunctionCall | None:
    waiting: dict[str, types.FunctionCall] = {}
    for event in session.events:
        for fc in event.get_function_calls():
            if fc.name == REQUEST_INPUT_FUNCTION_CALL_NAME and fc.id:
                waiting[fc.id] = fc
        for fr in event.get_function_responses():
            waiting.pop(fr.id, None)
    return next(reversed(waiting.values()), None) if waiting else None
```

`pending()` creates the ADK session with the seed state (`session_id`, `questions_target`,
`questions_asked=0`, `history=[]`, and `options`, the session's topic, style and difficulty
restrictions as `info.options.to_dict()`, which `pick_topic` reads) and sends one text message to
start the invocation; on a later call it returns the pending prompt from the events without running
anything, the summary from `session.state` when there is one, and otherwise continues the invocation
(`run_async(invocation_id=last_event.invocation_id, new_message=None)`, which re-runs a node that
was cut off mid-way). `answer()` sends the function response:

```python
part = create_request_input_response(waiting.id, {"result": text})
reply = types.Content(role="user", parts=[part])
async for event in self.runner.run_async(user_id=USER_ID, session_id=session_id,
                                         new_message=reply):
    for fc in event.get_function_calls():
        if fc.name == REQUEST_INPUT_FUNCTION_CALL_NAME:
            pending = fc                      # the next question's payload is in fc.args
```

The `adk web` entry point is `src/slop_academy/screener/adk_web/slop_screener/agent.py`,
the same four lines as the study-hall one with `build_screener_workflow(rt,
langchain_chat_model(settings.chat, settings))` as `root_agent`, and `make adk-web-screener`
launches it with `--session_service_uri sqlite:///data/adk_sessions.sqlite` so sessions
outlive the server.

Tests (`tests/test_screener_adk.py`) reuse `DocGroundedChat` from the LangGraph tests: a
scripted session completes with four model calls and records progress; a follow-up round
pauses a second time and folds the reply with no extra grading call; PII is redacted before
grading; pausing after question one and resuming through a fresh `ADKScreenerSession` (a new
runner over the same file) costs no model call to peek and three to finish; answering a
session with nothing pending raises; the `adk web` module imports under real settings without
the network. The stretch goal is a test too: the same session id and answers through both
orchestrations, each on a fresh progress database, produce identical `(topic, style, score)`
rows, because `topic_seed(session_id, questions_asked)`, the progress statistics and the
session's options are the only inputs to the topic, style and difficulty draws.

## Measurement

There is no eval metric for the screener, so the measurement is the lab's own: the same
session ids and the same answers through both orchestrations, fresh progress and session
stores for every run, and a paired comparison of what came out. Two passes, one with the
real model and one without.

The runs below predate question styles other than `recruiter` and `technical`, the
difficulty levels and the question bank; on the current code the same session ids draw
from five styles, so the topics and styles quoted here will not repeat exactly, while the
comparison between the two orchestrations holds.

**With the model.** The budgeted chat model through Ollama at the default temperature (0.1),
four sessions of two questions, each session run once through `ScreenerSession` and once
through `ADKScreenerSession`, alternating which goes first, after one warm-up session so
neither side pays the model load. The reply is chosen by what is pending: a question gets a
short canned answer written for its topic (one per entry in the topic bank), a follow-up gets
one fixed reply, so a follow-up never shifts the next question's input. A wrapper around the
chat model counts the structured calls. The loop is the whole script:

```python
for i, sid in enumerate(sessions):
    for name in (("langgraph", "adk"), ("adk", "langgraph"))[i % 2]:
        for db in (settings.progress_db, settings.checkpoints_db, settings.adk_sessions_db):
            db.unlink(missing_ok=True)
        ProgressStore(settings.progress_db).start_session(sid, 2)
        model = CountingChat(langchain_chat_model(settings.chat, settings))
        t0 = time.perf_counter()
        session_cls = {"langgraph": ScreenerSession, "adk": ADKScreenerSession}[name]
        with session_cls(rt, model=model) as s:
            s.resume(sid)
            pending = s.pending(sid)
            while isinstance(pending, PendingPrompt):
                text = TOPIC_ANSWERS[pending.topic] if pending.kind == "question" else FOLLOW_UP
                pending = s.answer(sid, text)
        seconds[name][sid] = time.perf_counter() - t0
        calls[name][sid] = model.calls
        rows[name][sid] = progress_rows(settings, sid)   # (topic, style, score) per answer
paired_bootstrap(seconds["langgraph"], seconds["adk"])   # slop_academy.evals.stats
```

Paired over the four sessions (ADK minus LangGraph, the same interval the eval diff uses):

| metric, per session | LangGraph | ADK | difference |
|---|---|---|---|
| wall seconds | 22.8 [20.9, 24.6] | 23.4 [22.2, 24.5] | +0.6 [-2.2, +3.4], no detectable difference |
| model calls | 4.0 | 4.0 | +0.0 [+0.0, +0.0], no detectable difference |
| follow-ups asked | 1.8 [1.2, 2.0] | 1.5 [1.0, 2.0] | -0.2 [-0.8, +0.0], no detectable difference |

Topics and styles matched in four sessions of four (with an empty history every topic has the
same weight and the draw is seeded by the session id; these four ids all drew `adk` in
recruiter style first, then `structured-output`, `evals`, `guardrails` and `pydantic-ai` in
technical style). The score rows matched in two of four; in the other two ADK scored one point
lower on both questions (2 to 1, 3 to 2). The answer text and the grading prompt were
identical, but the question is itself a model call at temperature 0.1, so the rubric the
grader sees differs between two runs and the score with it. An earlier pass of the same
script with two generic answers that ignored the topic split two of four the other way (ADK
one point higher each time) and spent one validation retry on the ADK side (calls +0.2
[+0.0, +0.8]); a difference that changes sign between passes is the model, not the
orchestration. Four sessions put the interval on wall time at about plus or minus three
seconds, so anything under a 15 percent difference is invisible here; the pass below is what
resolves it.

**Without the model.** The deterministic fake the unit tests use (`DocGroundedChat`, every
question and grade grounded in the first chunk of the prompt, fixed score), in-memory Qdrant
over the fixture corpus, ten sessions of three questions, same alternating loop through
`run_scripted` on each side. This isolates the orchestration:

| | LangGraph | ADK | difference |
|---|---|---|---|
| seconds per three-question session | 0.070 [0.068, 0.072] | 0.335 [0.330, 0.339] | +0.265 [+0.259, +0.269], ADK slower (4.8x) |
| identical `(topic, style, score)` rows | | | 10 sessions of 10 |

So the port costs about a quarter of a second per session: a session-service write for
every node event, the `adk_request_input` round trip, and a replay of the event history on
every resume. Against 20-odd seconds of model time that is under two percent and, as the first table
shows, undetectable; it is the number to re-check if sessions grow to dozens of questions,
since the replay is linear in session length. The stretch goal holds in both passes: the same
session id and answers draw the same topics and styles through either graph, and with a
deterministic model the scores match too, which is what `./slop progress` would show as
identical output.

## Gotchas

- `rerun_on_resume=True` is the whole mechanism. Without it the node is marked complete on
  resume and the candidate's answer becomes the node's *output*, so `ask` never runs again
  and nothing writes `raw_answer`. The flag is not available through the bare-function edge
  syntax, which is why `ask` and `follow_up_ask` are built as explicit `FunctionNode`s.
- The response is unwrapped. `create_request_input_response(id, {"result": text})` arrives in
  `ctx.resume_inputs` as `text`, not as the dict; a node that indexes `["result"]` fails on
  the second visit with "string indices must be integers".
- `ResumabilityConfig` is marked experimental and warns once on construction. It is needed for
  the no-message continue path (a run cut off inside `grade`); answering a pending question
  works without it because a function response counts as a new message.
- The two session files are separate. `./slop screener --list` and `./slop progress` read the
  shared progress database, so sessions from either orchestration show up, but
  `./slop screener --resume` opens the LangGraph graph and will not find an ADK session; the
  CLI is not wired to the ADK driver (see below).
- `--session_service_uri sqlite:///data/adk_sessions.sqlite` is relative to the directory
  `adk web` runs in, and the default `memory://` loses every session when the server stops.
- Under `adk web` the first message's text is ignored (the graph starts from `begin`, which
  seeds `questions_target` to 3 and registers the session for `./slop progress`), and the
  question arrives in the UI as an `adk_request_input` function call to answer, not as chat
  text.
- Every resume replays the full event history to rebuild node state. It is cheap at a few
  questions per session (a quarter of a second for three, measured above), but it is
  proportional to session length, where a LangGraph checkpoint is a snapshot.
- Scripted answers must match the topic the weighting draws. The first measurement pass fed
  two fixed answers about LangGraph and tool validation while the sessions drew `guardrails`
  and `pydantic-ai`, and the grader scored nearly everything 0, which makes identical score
  rows meaningless. Write one answer per topic and pick it by `pending.topic`; the generic
  `run_scripted` driver cannot do that, so the measurement drives the sessions itself. A
  responder for `run_driven()` in `src/slop_academy/screener/drive.py` sees the pending prompt
  and can pick the answer per topic, once `run_driven()` accepts the port's session class.
- The driver calls `asyncio.run` per step, the way the `adk` engine does; a server that
  already runs an event loop would drive `runner.run_async` directly.

## What to try next

- Wire the ADK driver into `./slop screener` (an `--orchestration adk` flag) and the web
  screener screen, which only need `start`/`pending`/`answer` and already consume the shared
  `PendingPrompt` and `SessionSummary` shapes.
- Replace the two LangChain structured calls with ADK `Agent`s carrying `output_schema`
  (Gemini enforces it natively; for Ollama, measure how often the schema holds without the
  validate-and-retry loop).
- Swap `SqliteSessionService` for `DatabaseSessionService` over Postgres and run two
  candidates at once: the LangGraph version shares one checkpointer connection, the ADK one
  gets a connection pool for free.
- Lab 14 (memory): ADK's memory service is the counterpart of the LangGraph `store` hook on
  `build_graph`, and the `begin` node is where a screener would read past sessions.

## Changelog

- 2026-10-22: the screener gained question styles, difficulty levels and per-session options
  after these notes were written. The `ask` payload now carries `difficulty` (as the LangGraph
  node's does, so `render_prompt` shows it), the seed state carries `options`, and the
  measurement is marked as taken before those changes.
- 2026-10-22: the screener can now draw from the hand-written question bank
  (`pick_from_bank`, the `bank_question` state key, a model-free `generate_question` for a
  bank question); the port's three nodes need that branch too, and the measurement is marked
  as taken before it.
- 2026-10-23: the gotcha on scripted answers names `run_driven()`, which can pick a reply per
  topic, as lab 07 does.
