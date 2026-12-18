# Lab 14 solution notes: agent memory

Open this only after attempting [the lab](../14-agent-memory.md).

## Approach

The screener already had two kinds of state. `ScreenerState` is one session wide and
checkpointed per thread; `progress.sqlite` crosses sessions but only as an aggregate (attempts
and mean score per topic), so in the default generate mode the question prompt was written and
never read back (only bank mode, `./slop screener --bank`, reads asked prompts back through
`asked_counts()` in `src/slop_academy/screener/bank.py`), and the missed rubric points died with
the session. The third kind, long-term memory, goes where the
lab's hook already points: a LangGraph `BaseStore` compiled into the graph and handed to any
node that declares a `store` parameter.

What a memory item is came first. One item per topic, keyed by the topic name under the
`("memory", user)` namespace, holding the list of graded turns on that topic: the prompt, the
score, the rubric points missed, the session id. That one shape serves all three readers.
`pick_topic` adds weight for the points missed the last time a topic came up, so the picker
goes back to what went wrong. `generate_question` tells the writer which prompts it already
asked on this topic and which points were missed, and rejects a draft that near-duplicates any
remembered prompt, through the same validate-and-retry loop that already rejects an ungrounded
rubric point. `record` writes the turn, because that is where the grade and the rubric are both
in state, and because a session abandoned after one question should still leave a trace.

Where it lives: `langgraph.store.sqlite.SqliteStore`, which ships with the pinned
`langgraph-checkpoint-sqlite`, in `memory.sqlite` next to `progress.sqlite` and
`checkpoints.sqlite`. `ScreenerSession` opens it when no store is handed in and
`SLOP_SCREENER_MEMORY` is on (the default), so the CLI and the web app needed no change;
`session_view()` builds its read-only graph without one, which is fine because it never runs
a node. The progress database was left alone: it is an aggregate, and growing it into a
per-question memory would have meant two sources of truth for the same rows.

Near-duplicates are compared as word sets (Jaccard at 0.6 or above), not strings, because the
model rewords. The check runs against every topic's prompts, not just the current topic's,
since a generic recruiter question ("tell me about a time you used X in production") reads the
same whichever technology it names; the system prompt only lists the current topic's, to keep
the prompt small.

## The code

`src/slop_academy/config.py`: two settings and a path.

```python
screener_memory: bool = True
screener_user: str = "default"

@property
def memory_db(self) -> Path:
    return self.data_path / "memory.sqlite"
```

`src/slop_academy/screener/memory.py`: the store, the item, and the two pure functions the
nodes use.

```python
NAMESPACE = "memory"
KEEP_TURNS = 20
DUPLICATE_THRESHOLD = 0.6
MISSED_POINT_WEIGHT = 0.5
MISSED_BOOST_CAP = 2.0

def open_store(path: Path) -> tuple[SqliteStore, sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Autocommit: the store wraps each operation in its own BEGIN/COMMIT.
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return store, conn

@dataclass(frozen=True)
class TopicMemory:
    topic: str
    turns: list[dict]  # oldest first: {"session_id", "prompt", "score", "missed": [...], "at"}

    @property
    def asked(self) -> list[str]:
        return [t["prompt"] for t in self.turns]

    @property
    def last_missed(self) -> list[str]:
        return list(self.turns[-1]["missed"]) if self.turns else []

    def recent_missed(self, turns: int = 2) -> list[str]:  # most recent first, no repeats
        ...

def recall(store: BaseStore, user: str) -> dict[str, TopicMemory]:
    ns = (NAMESPACE, user)
    out = {}
    for topic in TOPIC_NAMES:  # one get per topic; foreign keys in the namespace are ignored
        item = store.get(ns, topic)
        turns = list(item.value.get("turns", [])) if item is not None else []
        if turns:
            out[topic] = TopicMemory(topic, turns)
    return out

def remember(store, user, topic, *, session_id, prompt, score, missed, when=None) -> None:
    ns = (NAMESPACE, user)
    item = store.get(ns, topic)
    turns = list(item.value.get("turns", [])) if item is not None else []
    turns.append({"session_id": session_id, "prompt": prompt, "score": score,
                  "missed": list(missed), "at": when if when is not None else time.time()})
    store.put(ns, topic, {"turns": turns[-KEEP_TURNS:]})

def jaccard(a: str, b: str) -> float:
    wa, wb = words(a), words(b)  # set(re.findall(r"[a-z0-9]+", text.lower()))
    if not wa and not wb:
        return 1.0
    return len(wa & wb) / len(wa | wb)

def near_duplicate(prompt, earlier, threshold=DUPLICATE_THRESHOLD) -> str | None:
    best, best_score = None, 0.0
    for old in earlier:
        score = jaccard(prompt, old)
        if score >= threshold and score > best_score:
            best, best_score = old, score
    return best

def missed_boost(mem: TopicMemory | None) -> float:
    if mem is None:
        return 0.0
    return min(MISSED_BOOST_CAP, MISSED_POINT_WEIGHT * len(mem.last_missed))

def topic_boosts(memory: dict[str, TopicMemory]) -> dict[str, float]:
    return {t: missed_boost(m) for t, m in memory.items()}

def topic_weights(stats, memory, topics=TOPIC_NAMES) -> dict[str, float]:
    return progress.topic_weights(stats, topics, topic_boosts(memory))
```

`read(settings)` returns `{}` when memory is off or the file does not exist, so `./slop
progress` never creates the database.

`src/slop_academy/screener/progress.py`: `weighted_topic_choice(stats, rng, topics)` keeps
its signature (a web test patches it to pin a topic) and grows an optional `boosts` mapping;
the weights are `topic_weight(stats) + boosts.get(topic, 0.0)` over the eligible topics, in
order, and the draw is the same
`rng.choices` as before. With no boosts the weights, the order and therefore the draw for a
given seed are unchanged, which is what keeps `topic_seed()` replaying on resume.

`src/slop_academy/screener/graph.py`: the three nodes. A node that declares `store: BaseStore`
receives the compiled graph's store, or `None` when it was compiled without one, so each node
guards on it and a store-less graph behaves exactly as before.

```python
MEMORY_PROMPTS = 8   # most recent prompts on the topic shown to the writer
MEMORY_POINTS = 6    # most recent missed points shown to the writer

def pick_topic(state: ScreenerState, store: BaseStore) -> dict:
    stats = progress.topic_stats(progress_path)
    remembered = memory.recall(store, user) if store is not None else {}
    asked = state.get("questions_asked", 0)
    rng = random.Random(topic_seed(state["session_id"], asked))
    options = SessionOptions.from_dict(state.get("options"))
    topics, styles = _eligible(options)          # the session's topic and style restrictions
    topic = progress.weighted_topic_choice(stats, rng, topics,
                                           boosts=memory.topic_boosts(remembered))
    ...                                          # style, fallback style and difficulty as before

def generate_question(state: ScreenerState, store: BaseStore) -> dict:
    retrieved = [RetrievedChunk.model_validate(r) for r in state["retrieved"]]
    valid_ids = {r.chunk.id for r in retrieved}
    remembered = memory.recall(store, user) if store is not None else {}
    mine = remembered.get(state["topic"])
    asked = mine.asked[-MEMORY_PROMPTS:] if mine else []
    missed = mine.recent_missed()[:MEMORY_POINTS] if mine else []
    earlier = [p for m in remembered.values() for p in m.asked]   # every topic
    system = _question_system_prompt(
        state["topic"], state["style"], _format_context(retrieved), state.get("difficulty"),
        asked, missed,
    )
    with translate_errors(settings):
        question, calls = _structured_call(
            chat, Question,
            [SystemMessage(system), HumanMessage("Write the question and rubric now.")],
            lambda q: [*_invalid_rubric_points(q, valid_ids), *_repeated_prompt(q, earlier)],
            settings.output_retries,
        )
    ...

def record(state: ScreenerState, store: BaseStore) -> dict:
    ...  # progress.record_answer(...) as before
    entry = _feedback_entry(state)
    if store is not None:
        memory.remember(store, user, state["topic"], session_id=state["session_id"],
                        prompt=question["prompt"], score=grade_d["score"],
                        missed=[p["point"] for p in entry["missed"]])
    ...
```

The prompt blocks go between the rubric rules and the documents, and are empty strings when
there is nothing to say, so a first session's prompt is byte for byte the old one:

```python
def _memory_blocks(asked, missed) -> str:
    parts = []
    if asked:
        parts.append(
            "Questions already asked on this topic in earlier sessions. Do not ask these again, "
            "or a rewording of them; ask about a different aspect of the topic:\n"
            + "\n".join(f"- {p}" for p in asked)
        )
    if missed:
        parts.append(
            "Rubric points the candidate missed the last time this topic came up. Write a "
            "question a strong answer cannot get through without covering them:\n"
            + "\n".join(f"- {p}" for p in missed)
        )
    return "".join(f"{p}\n\n" for p in parts)

def _repeated_prompt(question: Question, earlier) -> list[str]:
    dup = memory.near_duplicate(question.prompt, earlier)
    if dup is None:
        return []
    return [f"the question repeats one the candidate was already asked ({dup!r}); ask about a "
            "different aspect of the topic"]
```

`_structured_call` already does the rest: the problem goes back to the model as a human turn
after its rejected draft, up to `output_retries` times, and if the model never gets away from
the repeat the last schema-valid draft is used and the session goes on (`repeated=True` in the
`screener.generate_question` log event) rather than failing.

A session drawing from the question bank (`options.questions == "bank"`) takes a different
path through the same nodes. `pick_topic` hands over to `pick_from_bank`, which draws its topic
through `weighted_topic_choice` too, so the boost belongs on that call as well;
`generate_question` returns the bank question without a model call, so the two prompt blocks
and the duplicate check apply to generated questions only. Bank questions do not repeat on
their own: `choose_question` skips prompts already asked in the session and prefers the
least-answered one in the progress database.

`src/slop_academy/screener/session.py`: the session owns the store's connection the way it
owns the checkpointer's.

```python
def __init__(self, rt, model=None, store=None):
    self.rt = rt
    self._memory_conn = None
    if store is None and rt.settings.screener_memory:
        store, self._memory_conn = memory.open_store(rt.settings.memory_db)
    self.context = screener_context(rt, model)
    self.graph, self._conn = build_graph(rt.settings, store=store)
    self.progress = ProgressStore(rt.settings.progress_db)

def close(self):
    self.progress.close()
    self._conn.close()
    if self._memory_conn is not None:
        self._memory_conn.close()
```

`src/slop_academy/services.py`: `progress_overview` ranks the weak spots with
`memory.topic_weights(stats, memory.read(settings), names)`, the same weights the picker draws
from, so "the screener picks these more often" stays true. `"screener_memory"` joins
`SETTING_KEYS` in `src/slop_academy/evals/experiments.py`, so an eval diff lists it under
the settings that differ.

Tests (`tests/test_screener.py`). `DocGroundedChat` used to answer every question call with
"Tell me about this topic.", which the new check would reject on the second question of any
session. It now renders its prompt from a short list of templates with the topic and the
grounding chunk id (`"How does {topic} handle {id}?"`, ...), picking the first one not already
quoted in the prompt it was given; the renderings share few words with each other or with the
same template on another topic, so the existing call-count assertions hold, and the fake reacts
to the memory block the way the real model is asked to. A `repeat_prompts=N` flag makes its
first N drafts the old fixed prompt, for the retry tests. New tests cover the Jaccard check,
the weights (boost per missed point, the cap, only the last turn counts, equality with the
plain weights when nothing is remembered, the same seed drawing the same topic), the turn
written by `record` and the two blocks in the next question's prompt, the rejected repeat with
the earlier prompt quoted in the feedback, the repeat the model never fixes being kept after
`output_retries`, memory off writing no file and adding no block, and `weak_spots` following
the memory. `tests/test_extension_points.py` now expects the SQLite store by default and no
store with memory off.

## Measurement

There is no eval dataset for the screener, so the measurement is the lab's scripted one: two
fresh data directories that share the built index (`qdrant` symlinked, empty progress,
checkpoint and memory databases), memory off in one and on in the other, three sessions of
three questions each per arm, the same six scripted answers in both (a follow-up consumes an
answer too), and a script over the sessions afterwards.

Two details make the arms comparable. The sessions were driven through `run_scripted()` with a
fixed session id per session index (`session.uuid` swapped for a stub returning
`uuid.UUID(int=...)`), so both arms draw their topics from the same `topic_seed()` and differ
only where memory moved the weights; `./slop screener -q 3 --answers-file answers.txt --json`
does the same with random ids. And before each session the three `weak_spots` from
`progress_overview()` and the full weight table from `memory.topic_weights()` were written to
`snap-N.json`, so the pickup rate has something to be measured against and the picker's
behaviour can be stated without a sample.

The metric script reads every session back through `session_view()`:

```python
earlier_prompts, earlier_missed, rows = [], [], []   # earlier_missed: (topic, rubric point)
for n, info in enumerate(sessions, start=1):          # oldest first, from ProgressStore
    snap = json.loads((data / f"snap-{n}.json").read_text())
    w = snap["weights"]
    mass = sum(w[t] for t in snap["weak_spots"]) / sum(w.values())
    for q in session_view(settings, info.session_id).history:
        rubric = [p.text for p in [*q.covered, *q.missed]]
        on_topic = [pt for t, pt in earlier_missed if t == q.topic]
        rows.append({
            "session": n, "topic": q.topic, "score": q.score,
            "repeat": memory.near_duplicate(q.prompt, earlier_prompts) is not None,
            "closest": max((memory.jaccard(q.prompt, p) for p in earlier_prompts), default=0.0),
            "weak": q.topic in snap["weak_spots"], "mass": mass,
            "follow_up": any(memory.near_duplicate(r, on_topic, threshold=0.5) for r in rubric),
        })
    for q in session_view(settings, info.session_id).history:
        earlier_prompts.append(q.prompt)
        earlier_missed.extend((q.topic, p.text) for p in q.missed)
```

Repeat rate and pickup are the lab's definitions. "Missed-point follow-up" is a question whose
rubric has a point near-duplicating (Jaccard 0.5, the points are short phrases) a point missed
earlier on the same topic. "Pick mass" is the share of the picker's weight sitting on the
snapshot's three weak spots when the session started: the deterministic version of the pickup
rate, which six draws cannot estimate.

Two sets of six answers went through the same procedure. The first set was generic ("I used
it on a side project last year...") and the grader gave every answer 0 out of 5: every rubric
point missed, every time, which flattens the weights (every tried topic at 4.0 off and 6.0 on,
against 3.0 untried) and makes the score check trivial. The second set was six broad
paragraphs naming real mechanisms from each technology (checkpointers and `interrupt()`,
`RunContext` and output validators, reciprocal rank fusion, hit@k and MRR, injection and PII
checks), which earned partial credit on recruiter questions and little on technical ones.
Sessions 2 and 3 are where memory can act, so the rates are over those six questions per arm:

| measure | generic, off | generic, on | broad, off | broad, on |
|---|---|---|---|---|
| repeat-question rate (Jaccard at or above 0.6) | 0/6 | 0/6 | 1/6 | 0/6 |
| mean Jaccard to the closest earlier prompt | 0.23 | 0.30 | 0.31 | 0.26 |
| weak-topic pickup | 3/6 | 3/6 | 3/6 | 3/6 |
| pick mass on the three weak spots at session start | 0.43 | 0.50 | 0.44 | 0.50 |
| missed-point follow-ups | 1/6 | 3/6 | 0/6 | 3/6 |
| question drafts needing a second attempt (all 9) | 1 | 2 | 1 | 2 |
| mean score (all 9) | 0.0 | 0.0 | 0.67 | 0.78 |
| mean words per question (all 9) | 22.9 | 24.8 | 20.0 | 26.2 |

The topic sequence was identical across arms in the generic round and differed in one slot in
the broad round (the eighth question: adk without memory, rag with it). The boost changes the
weights, and the seeded draws mostly land in the same bins, so the comparison is paired by
seed and nearly by topic, and what differs is what the question writer was told.

What the table says. Repeats are rarer than the lab assumes. At temperature 0.1 this model
rewords a question on the same topic between sessions, and across both rounds the memory-off
arms produced one repeat in twelve later questions: the second pydantic-ai question of the
broad round was the first one with a sentence appended (Jaccard 0.79). With memory on, the
same slot had its draft sent back once (the only retry in that arm with a remembered prompt)
and came out as a different question, at 0.20 to the earlier one, about the single rubric
point the candidate had missed. So the repeat rate went from 1/6 to 0/6 where there was a
repeat to remove and stayed at 0/6 where there was not, and the validator fired at most twice
in eighteen memory-arm drafts.

The number that moves in both rounds is the follow-up rate, 1/6 to 3/6 and 0/6 to 3/6. With
memory on, the second question on a topic carries the rubric points the candidate missed on
the first: wholesale when every point was missed (the generic round's second pydantic-ai,
langchain and langgraph questions reused the earlier rubric under a differently worded prompt,
at Jaccard 0.32 to 0.44 to the earlier one), and selectively when some were covered (the
broad round's second pydantic-ai question asked about validating tool output, the one point
missed, and nothing the candidate had already got right). That is also why the closest-prompt
Jaccard rose in the generic round: a question that probes the missed points shares their
vocabulary with the question that produced them.

The pick mass moved from 0.43 and 0.44 to 0.50 in both rounds, because the boost lifted the
failed topics against the untried ones; six draws per arm landed on a weak spot three times
each way, which is what a shift of that size looks like at that sample size. Mean scores
stayed where the answers put them (0.0 and 0.0; 0.67 and 0.78, individual questions moving
both ways on the same prose). The system prompt grew by one remembered prompt and up to five
points on the three questions whose topic had a past, about 80 to 130 tokens each, and the
questions got longer with memory (20 to 26 words in the broad round): the writer folding the
missed points into the question.

The retries: the guardrails draft was retried in all four arms, so that one is the
rubric-grounding check, and both memory arms retried the second pydantic-ai draft, the one
with a remembered prompt, which is where the duplicate check would fire. The log's `repeated`
flag only reports the final draft, so neither can be attributed from the log alone.

The engines share the model factories, retriever and guardrails with the screener, so the
lab's second check is two `chain` runs on the first ten golden cases, memory off and on, and
their paired diff (B minus A):

```sh
SLOP_SCREENER_MEMORY=false ./slop eval run -e chain -n 10 -x lab14-memory-before --note "..."
SLOP_SCREENER_MEMORY=true  ./slop eval run -e chain -n 10 -x lab14-memory-after  --note "..."
./slop eval diff <before run> <after run>
```

| metric | memory off | memory on | difference |
|---|---|---|---|
| citations ok | 0.44 | 0.56 | +0.11 [+0.00, +0.33], no detectable difference |
| coverage | 0.72 | 0.69 | -0.04 [-0.11, +0.00], no detectable difference |
| faithful | 0.83 | 0.83 | +0.00 [+0.00, +0.00], no detectable difference |
| hit@5 | 0.80 | 0.80 | +0.00 [+0.00, +0.00], no detectable difference |
| MRR | 0.61 | 0.61 | +0.00 [+0.00, +0.00], no detectable difference |
| latency s | 5.07 | 4.37 | -0.70 [-2.20, +0.16], no detectable difference |
| LLM calls | 2.10 | 1.90 | -0.20 [-0.60, +0.00], no detectable difference |

One citation check flipped (`lc-02`, fail to pass) and one coverage score moved by 0.25 or more
(`lc-05`, 0.33 to 0.00): the generation and the judge varying between two runs of code the setting
never touches, which is also what the retrieval rows at exactly zero say. The diff lists
`screener_memory: False -> True` under the settings that differ, which is the reason the key went
into `SETTING_KEYS`. Against the committed baseline's chain run on the same ten case ids
(`20261021-161835-chain-golden`, the run then behind `chain/golden/258` in `evals/baseline.json`) the
picture is the same: every row "no detectable difference", three coverage moves (`lc-02`, `lc-05`,
`lc-06`) and no flipped checks.

What this measurement cannot say: with six questions per arm the rates are counts, not
estimates, and the only number that does not depend on the draw is the pick mass. A run long
enough to put an interval on the pickup rate is a few dozen sessions per arm; at a minute per
session that is affordable, and the scripts above do not care how many there are.

## Gotchas

- `SqliteStore` wants an autocommit connection. Its cursor wraps every operation in an explicit
  `BEGIN` and `COMMIT`; a connection opened with Python's default `isolation_level` starts an
  implicit transaction on the first write, and the next `BEGIN` fails with "cannot start a
  transaction within a transaction". `SqliteStore.from_conn_string` passes
  `isolation_level=None`; a connection you open yourself must do the same. The checkpointer's
  `SqliteSaver` does not care, which is why copying its `sqlite3.connect` line was the wrong
  move.
- The store is injected by parameter name and type. A node signature of
  `def node(state, store: BaseStore)` gets the store; when the graph is compiled with
  `store=None` the node is still called with `store=None`, not skipped, so every node that
  reads it guards on `None`. `session_view()` compiles exactly such a graph to read a checkpoint.
- The fake was the hard part of the tests, not the code. Any fake that answers two question
  calls with the same prompt now trips the duplicate check and shifts every call-count
  assertion by one. Rendering the prompt from the topic and the chunk id gives each
  (topic, chunk) pair its own words; the retry feedback quotes the rejected draft verbatim, so
  "the first template not already in the prompt" is also how the fake gets past a rejection.
- A web test pins the topic by patching `progress.weighted_topic_choice`. Routing the memory
  weights through a new chooser silently bypassed the patch and the test failed with "model
  never produced a rubric grounded in the retrieved documents" (the fake's rubric was grounded
  in the wrong topic's chunk). The boost went into `weighted_topic_choice` as an optional
  argument instead, and the patch's lambda takes `*a, **k`.
- Keep the picker pure. Both `topic_stats()` and the memory are read at pick time, and both
  only change in `record`, so a `pick_topic` replayed after a crash inside it sees the same
  inputs and the same seed. Anything time-based in the weight (decay by age, say) would break
  that.
- The duplicate check sees all topics; the prompt block sees one. The check is cheap (word
  sets over at most `KEEP_TURNS` prompts per topic), the block is not free: eight prompts and
  six points add roughly 150 to 250 tokens to a prompt that already carries five chunks.
- Generic answers score zero. Six paragraphs of "I used it on a side project last year" earned
  0 out of 5 on every rubric point from a grader anchored to the documentation, which flattens
  the weights (every tried topic at the same value) and turns the lab's "same mean scores from
  the same answers" check into 0 = 0. Answers that earn partial credit, a paragraph naming a
  few real mechanisms from each technology, give the memory something selective to remember: a
  topic with two of five points missed is a different signal from one with all five.
- The log's `repeated` flag describes the final draft, not the retries. Two drafts were sent
  back in the memory arm and one without, and which check sent them is not in the log.
  Logging the problem list on each retry inside `_structured_call` is a two-line change worth
  making before the next run.
- Read-only commands must not create the database. `./slop progress` goes through
  `memory.read()`, which checks `memory_db.exists()` first; `open_store()` creates the file
  and runs the migrations.

## What to try next

- The stretch goal: give the store an `index` built on the project's embedding model
  (`SqliteStore(conn, index=...)` is accepted by the pinned version; check that
  `store.search(ns, query=...)` returns scores) and replace the Jaccard check with "the closest
  remembered prompt scores above a threshold", so a question asked in different words with no
  shared vocabulary is still caught.
- Decay. The boost only looks at the last turn on a topic; a point missed three sessions ago
  and never re-asked is forgotten. A per-point count of "missed, never since covered" would
  make "keeps missing" literal, at the cost of matching rubric points across differently worded
  rubrics (the same near-duplicate problem one level down).
- Port it to the ADK screener from lab 07: an `InMemoryMemoryService` (or a persistent one)
  on the `Runner`, `add_session_to_memory` from an `after_agent_callback`, and the
  `preload_memory` tool in place of the prompt block.
- Per-user memory is already namespaced; a `--user` option on `./slop screener` and a user
  column in `progress.sqlite` would make the two databases agree on who the candidate is.

## Changelog

- 2026-10-22: the screener now restricts topics and styles per session and asks at a
  difficulty level. The `pick_topic` snippet passes the eligible topics to
  `weighted_topic_choice`, and `_question_system_prompt` takes the difficulty before the two
  memory arguments. Named the baseline run of the last comparison.
- 2026-10-22: cited the module under `src/slop_academy/evals/` by its full path; a bare
  `evals/` is the datasets directory at the top of the repository.
- 2026-10-22: the screener gained the question bank; the note says which of the three nodes'
  changes apply to a bank session (the topic boost) and which do not (the prompt blocks and
  the duplicate check).
- 2026-10-23: the session snippet builds the graph from settings and passes the model as run
  context (`screener_context(rt, model)`), as the screener now does.
- 2026-10-23: said that only the default generate mode never reads the question prompt back;
  bank mode reads it through `asked_counts()`.
- 2026-10-23: the baselines were re-recorded, so the baseline entry named here now holds a newer
  run; the comparison still stands against the run it names.
