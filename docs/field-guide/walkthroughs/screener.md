# Walkthrough: the screener graph

One screener question from start to finish: the LangGraph `StateGraph` in
`src/slop_academy/screener/graph.py`, checkpointed to SQLite, paused by `interrupt()` while it
waits for the candidate. Unlike the engines, a screener question is not one request: it is one
`graph.invoke` per thing the candidate does, so it shows up as several traces.

Captured with a scripted one-question session restricted to the `langgraph` topic and the
`technical` style, with two scripted replies (the answer, then the follow-up):

```sh
uv run python scripts/capture_trace.py screener --topic langgraph --style technical \
  --answer "You call interrupt() inside a node. It raises internally, ..." \
  --answer "The node restarts from the top, so anything before interrupt() runs twice; ..."
```

The scripted session goes through `src/slop_academy/screener/session.py:run_scripted`, the
same path as `./slop screener --answers-file`. It records the answer in the progress database,
so point `SLOP_DATA_DIR` at a scratch copy if you do not want a capture in your own history.

## The graph

```text
START -> pick_topic -> retrieve -> generate_question -> ask (interrupt) -> grade
grade -(follow-up)-> follow_up_ask (interrupt) -> fold_follow_up -> record
grade -(no follow-up)------------------------------------------------> record
record -(more questions)-> pick_topic        record -(done)-> summarize -> END
```

Wired in `src/slop_academy/screener/graph.py:_build_graph_def`, compiled with a
`SqliteSaver` in `src/slop_academy/screener/graph.py:build_graph`. One `thread_id` (from
`src/slop_academy/screener/graph.py:session_config`) is one session.

## The trace

Three traces, one per `screener.step` span, opened by
`src/slop_academy/screener/session.py:ScreenerSession.pending` (`step=start`) and
`src/slop_academy/screener/session.py:ScreenerSession.answer` (`step=answer`):

```text
screener.step step=start                     0ms   5031ms
  LangGraph                                  0ms   5030ms
    pick_topic                               2ms      1ms
    retrieve                                 4ms    112ms
    generate_question                      117ms   4908ms
      RunnableSequence > ChatOllama        124ms   4893ms  prompt=1542 completion=554 tokens
    ask                                   5025ms      1ms  -> interrupt, graph pauses
  retrieval                                  4ms    110ms  k=5 hits=5
  guard.context                            114ms      1ms  indirect_injection: pass

screener.step step=answer chars=398       5031ms  10345ms
  LangGraph                               5031ms  10344ms
    ask                                   5032ms      0ms  (re-run on resume)
    grade                                 5033ms  10334ms
      RunnableSequence > ChatOllama       5035ms  10326ms  prompt=1743 completion=1215 tokens
      route_after_grade                  15367ms      0ms  -> follow_up_ask
    follow_up_ask                        15368ms      1ms  -> interrupt, graph pauses

screener.step step=answer chars=141      15377ms     15ms
  LangGraph                              15377ms     15ms
    follow_up_ask                        15377ms      0ms  (re-run on resume)
    fold_follow_up                       15378ms      0ms
    record                               15379ms      3ms
      route_after_record                 15382ms      0ms  -> summarize
    summarize                            15382ms      0ms
```

(The times are on one clock for reading; in a real session the gaps between the three traces
are however long the candidate takes to type.)

### Trace 1: writing the question

1. **`pick_topic`** draws a topic and a question style, weighted toward weak spots in the
   progress database (`src/slop_academy/screener/progress.py:weighted_topic_choice`,
   `src/slop_academy/screener/progress.py:weighted_style_choice`), with a random generator
   seeded by session id and question index
   (`src/slop_academy/screener/graph.py:topic_seed`) so a replay picks the same thing. The
   difficulty comes from the topic's level in the progress database; a new topic starts at
   `intermediate`. Here the session options pinned topic and style.
2. **`retrieve`** searches with the topic's `hint`, a retrieval query from
   `src/slop_academy/screener/topics.py:TOPICS`, not the question (there is no question yet),
   and keeps only concept material (`src/slop_academy/screener/topics.py:is_concept`): framework
   documentation, the learning guides and the field guide's concept sections, never the
   repository's code or its "Where this repo uses it" sections, so the question is about the
   technology rather than this codebase. For a topic with no corpus source of its own, the
   framework documentation, the field guide and the learning guides are searched separately,
   the rankings are fused, and chunks far less similar to the hint than the best one are
   dropped (`src/slop_academy/screener/graph.py:_concept_hits`).
   The `retrieval` and `guard.context` spans sit beside the graph spans, not inside `retrieve`,
   for the reason given in the [LangGraph walkthrough](langgraph.md#the-trace). Five chunks:
   the field guide's LangGraph concept section and four LangChain docs pages (interrupts,
   nodes, subgraph state, a tutorial step). The chunks are stored in the graph state as plain
   dicts, because state is checkpointed and must serialise.
3. **`generate_question`** (4.9 s): one structured call to `Question` through
   `src/slop_academy/screener/graph.py:_structured_call`, which retries with the problems fed
   back when a rubric point cites a chunk id that was not retrieved
   (`src/slop_academy/screener/graph.py:_invalid_rubric_points`). All five rubric points cited
   real ids, so one call. The model asked: "if a node calls `interrupt()` and later resumes, how
   does the node behave upon re-execution, and what must be true about its side effects?"
4. **`ask`** calls `interrupt(payload)`. The graph saves a checkpoint and `invoke` returns;
   `ScreenerSession` invokes with `version="v2"`, reads the payload from
   `GraphOutput.interrupts`, and `_from_result` turns it into the prompt the candidate sees.
   Nothing is running now: the process could exit and `./slop screener --resume` would pick up
   from the checkpoint.

### Trace 2: grading the answer

5. **`ask` again, 0 ms.** `ScreenerSession.answer` invokes the graph with
   `Command(resume=text)`. LangGraph re-runs the interrupted node from its first line, and this
   time `interrupt()` returns the candidate's text. That is why `ask` only rebuilds its payload
   from state before calling `interrupt()`: anything with a side effect there would happen twice.
6. **`grade`** (10.3 s): the candidate's answer goes through PII redaction
   (`src/slop_academy/guardrails/checks.py:check_pii`) first. A reply that does not attempt
   the question (empty, an "I don't know" in any form, the question said back, or too short to
   cover a point: `src/slop_academy/screener/answers.py:non_answer`) stops there with a score
   of 0 and no model call. This one is an attempt, so one structured call to `Grade` follows,
   with the rubric, the style's grading rule, the difficulty rule and the same five chunks;
   the answer goes in a message of its own between `<candidate_answer>` tags. The retry checks
   are grade citations (id exists, quote is verbatim:
   `src/slop_academy/screener/graph.py:_invalid_grade_citations`), rubric numbers
   (`src/slop_academy/screener/graph.py:_invalid_rubric_numbers`), and a quote from the answer
   for every covered point (`src/slop_academy/screener/graph.py:_unsupported_points`). The
   reply passed first time. `src/slop_academy/screener/graph.py:_keep_supported` moves any
   covered point still without a quote from the answer to missed and holds the score to what
   the covered points allow (`src/slop_academy/screener/graph.py:_supported_score`), and
   `src/slop_academy/screener/graph.py:_tidy_grade` normalises the rest: each rubric point in
   exactly one of covered or missed, chunk ids scrubbed from the prose. The grader gave 3 of 5
   with points 1 and 4 covered and 2, 3 and 5 missed; two points of five allow at most a 2
   (5 x 2/5), so the recorded score is 2.
7. **`route_after_grade`** found a `follow_up` in the grade ("What happens if a node performs
   a database write before calling interrupt(), and that write is not idempotent?") and routed
   to **`follow_up_ask`**, which interrupts again.

### Trace 3: the follow-up and the record

8. **`follow_up_ask`** re-runs on resume and returns the reply. **`fold_follow_up`** redacts it
   and stores it next to the follow-up question. There is no second grading call: a follow-up
   is cheap by design, and does not change the score.
9. **`record`** writes the score, topic, style and difficulty to the progress database
   (`src/slop_academy/screener/progress.py:record_answer`), which is what moves the topic's
   level and its weight next time. It is the one node with a side effect outside the graph, so
   it first checks how many answers the session already holds
   (`src/slop_academy/screener/progress.py:answers_recorded`): a crash after the write but
   before the checkpoint re-runs the node on resume, and the check keeps the answer from being
   counted twice. Its state update is a single new `history` entry, which the `history` key's
   append reducer adds to the list. **`route_after_record`** saw the target of one question
   reached and went to **`summarize`**.

## The grade, read critically

The grader is a 4B model grading against five chunks, and this capture shows its limits. Its
feedback calls two correct statements errors: that `interrupt()` "raises internally" (it does;
LangGraph implements the pause with an exception) and that the result carries
`__interrupt__` (it does). Neither fact is in the five chunks it was given, and it then
asserted something wrong of its own ("`interrupt()` returns a Command object"). The rubric
itself has a duplicate (points 2 and 5 both say "idempotent"). The candidate's follow-up reply
covered the idempotency point, but follow-ups are not graded, so the score stays 2.

None of this is a bug in the graph. It is what grounding a grader in a handful of retrieved
chunks buys and costs: it cannot invent rubric points from nowhere, and it also cannot credit
true facts the chunks do not mention. The method of [lab 04](../../labs/04-calibrate-the-judge.md),
checking a judge against your own labels, applies to the grader as well.

## The prompts the model saw

```text
generate_question
  [system] You are running a mock screening interview ...
           The topic is langgraph and the question style is technical.
           <the style's "ask" instruction>  Difficulty: intermediate. ...
           <the style's rubric instruction>  Ground every rubric point in one of the numbered
           documents below ... Write 3 to 5 rubric points ...
           <documents> five <doc> blocks </documents>                       (6672 chars)
  [human]  Write the question and rubric now.
grade
  [system] You are grading a candidate's answer ...
           Topic: langgraph. Style: technical. Question asked: ...
           Rubric, what a strong answer covers (numbered): 1. ... 5. ...
           <the style's grading rule>  This is an intermediate question: a 5 needs ...
           Grade only the candidate's answer: the text between <candidate_answer> ...
           Fill evidence first: for every rubric point the answer covers, ... a quote ...
           Score from 0 to 5 ... If one more question would meaningfully probe a gap, put that
           question in follow_up ...
           <documents> the same five <doc> blocks </documents>
  [human]  <candidate_answer>
           <the redacted answer>
           </candidate_answer>
```

Built by `src/slop_academy/screener/graph.py:_question_system_prompt` and
`src/slop_academy/screener/graph.py:_grade_system_prompt`; the style texts come from
`src/slop_academy/screener/styles.py:get_style`, the difficulty lines from
`src/slop_academy/screener/styles.py:level_ask_rule` and
`src/slop_academy/screener/styles.py:level_grade_rule`. Unlike the study engines, the
documents block here adds a `path` attribute for code chunks, so a code-reading question can
name the file (`src/slop_academy/screener/graph.py:_format_context`).

## Where the time went

| Part | Time | Share of model time |
|---|---|---|
| pick_topic, retrieve | about 115 ms | |
| generate_question (554 completion tokens) | 4893 ms | 32% |
| grade (1215 completion tokens) | 10326 ms | 68% |
| ask, follow-up, fold, record, summarize | under 10 ms | |

The grade is the slow part, and it is slow because it is long: summary, feedback, a full model
answer, citations and a follow-up, 1215 tokens in one structured object. The prompt is about
the same size as the question call's. The candidate waits for the grade after every answer, so
this is the number that sets how the screener feels.

## Changing the behaviour

- **Shorter, faster grades:** the `Grade` schema in `src/slop_academy/schemas.py:Grade` and the
  instructions in `_grade_system_prompt`. In this grade, `feedback` and `model_answer` were
  about 1400 of the 1800 characters, so capping or dropping `model_answer` is the biggest
  single cut.
- **Grade follow-ups too:** replace `fold_follow_up` with a second grading call; it costs one
  more grading call per follow-up.
- **What gets asked:** the topic hints in `src/slop_academy/screener/topics.py:TOPICS`, the
  style texts in `src/slop_academy/screener/styles.py`, and the weighting in
  `src/slop_academy/screener/progress.py:topic_weight`.
- **More context for the grader:** `rt.retriever.search(t.hint, ...)` in the `retrieve` node
  uses the default `top_k`; passing a larger `k` gives the grader more to go on (and a longer
  prompt).
- **Retry budget:** `SLOP_OUTPUT_RETRIES`, used by `_structured_call` for both calls.
- **Long-term memory across sessions:** the `store` argument to `build_graph`;
  [lab 14](../../labs/14-agent-memory.md) uses it.
