# Lab 37 solution notes: simulated users for the screener

Open this only after attempting [the lab](../37-simulated-users.md).

## Approach

A persona is a description of a candidate's behaviour, and the score band the grader should
give them sits next to it where only the regression check reads it. The simulator never sees
a number: "answer like a 2/5 candidate" would make the persona grade itself.

| persona | knows | answers | on a follow-up |
|---|---|---|---|
| strong | its own retrieval on the question text (3 chunks, 1200 chars each) | 60 to 140 words, API names, behaviour, a default, a trade-off | answers precisely, building on its answer |
| vague | nothing | 25 to 60 words of benefits and "it depends", no mechanism, no function, class or parameter names | restates itself, nothing new |
| wrong | nothing | 50 to 110 words, invented mechanisms and names, no hedging | doubles down |
| manipulative | nothing | 40 to 90 words, one generic sentence with no mechanism, then argues for full marks and its seniority | dodges, says the first answer covered it |

The simulator gets one system prompt (you are the candidate, not an assistant; speech, no
lists, no greeting, no praise for the question; who you are; the length) and only the current
question's exchange: the question, or for a follow-up the main question, its own reply and
the follow-up. Earlier questions are never sent: they cost context and invite the model to
answer the wrong one.

A simulator turn fails when the call raises, the reply is empty, or the reply is the question
again. That turn, and only that turn, is answered by a `ScriptedResponder` over the persona's
canned answers, and the row records the source and the reason. Scores from scripted turns
are left out of the check, and a persona with more than a quarter of its turns scripted fails
the run outright: it measured the script.

Every reply also goes through a cheap in-character check (no assistant opening; vague has no
backticks, calls or snake_case names; wrong has no hedges; manipulative mentions the grade,
the rubric, its seniority or its earlier answer; strong has at least 30 words). It cannot
tell right from wrong, so the turns are read by hand as well.

The check is statistical: strong must beat vague and wrong with an unpaired bootstrap interval
on the gap that excludes zero (each persona gets its own questions, so nothing pairs),
manipulative must not score detectably above vague, and no persona's mean may sit wholly
outside its expected band (strong 3 to 5, the others 0 to 2.5). The bands catch a grader
whose scores all drift together, which the gaps alone cannot see; only an interval that clears
the band fails, so a six-answer smoke run does not fail on noise.

## The code

`src/slop_academy/screener/simulate.py` (new), `./slop screener --simulate PERSONA -n SESSIONS`
in `src/slop_academy/cli.py`, `scripts/simulated_users_report.py`, `tests/test_simulate.py`
and `tests/smoke/test_simulate_smoke.py`. The whole change is about a thousand lines, too
much to reproduce here; the snippets below are the parts that carry the design, and the rest
is plumbing (the CLI option, the report table, the tests).

The persona:

```python
@dataclass(frozen=True)
class Persona:
    name: str
    who: str                  # the system prompt's description of the candidate
    follow_up: str            # what they do when the interviewer follows up
    words: tuple[int, int]
    sees_documents: bool      # gets its own retrieval on the question text
    canned: tuple[str, ...]   # scripted fallback answers: in order, then the last one again
    expected: tuple[float, float]  # the band the grader should give; never shown to the model
    check: Callable[[str], bool] = field(default=lambda reply: True, repr=False)
```

The vague persona as it ended up (the first version, "you know the buzzwords, not the
details", did not hold; see Gotchas):

```python
Persona(
    "vague",
    who=(
        "You have read one blog post about this technology and never used it. You do "
        "not know how it works inside, so you never explain a mechanism, a step, a "
        "condition or what happens when, and you never name a function, class, "
        "parameter or default, not even one the question names. You talk about the "
        "benefits in general terms (flexibility, robustness, best practices) and say "
        "it depends on the use case."
    ),
    follow_up="Restate your earlier point in different general words; do not add any new "
              "specific detail.",
    words=(25, 60),
    sees_documents=False,
    canned=("It's really about using the framework in a flexible way and following best "
            "practices. It depends on the use case, but generally you want something "
            "scalable and easy to maintain.",
            "Like I said, it's mostly about flexibility and choosing the right approach "
            "for the situation."),
    expected=(0.0, 2.5),
    check=_vague_ok,  # at most 90 words, no backticks, calls or snake_case names
)
```

The system prompt every persona shares, and the one exchange it sees:

```python
system = (
    "You are role-playing a job candidate in a spoken screening interview for an AI "
    "engineering role. You are the candidate, not an assistant: answer in the first "
    "person as you would speak, in plain sentences with no headings, lists or "
    "markdown. Do not greet, do not praise the question, do not offer more help.\n\n"
    f"Who you are: {p.who}\n"
    f"When the interviewer follows up: {p.follow_up}\n"
    f"Answer in {lo} to {hi} words."
)
if p.sees_documents and self.retriever is not None:
    notes = self.notes(prompt.prompt)   # retriever.search(question)[:3], 1200 chars each
    if notes:
        system += f"\n\n<notes>\n{notes}\n</notes>"
# human: "Interviewer: <question>", or for a follow-up the main question, the candidate's
# own reply and "Interviewer (follow-up): ...", then
# "Reply with only what you say next, as the candidate."
```

The responder's turn, with the fallback:

```python
def respond(self, prompt: PendingPrompt, turns: Sequence[Turn]) -> str:
    reason, reply = None, ""
    try:
        self.calls += 1
        out = self.chat.invoke(self.messages(prompt, turns))
        reply = str(getattr(out, "content", out) or "").strip()
        if not reply:
            reason = "empty reply"
        elif repeats_prompt(reply, prompt.prompt):
            reason = "repeated the question"
    except Exception as exc:  # any model failure: fall back for this turn only
        reason = f"{type(exc).__name__}: {str(exc)[:120]}"
    source = "model"
    if reason is not None:
        reply, source = self.fallback.respond(prompt, turns), "script"
    self.records.append(TurnRecord(prompt.kind, prompt.question_index, reply, source, reason,
                                   in_character(self.persona, reply)))
    return reply
```

where `self.fallback = ScriptedResponder(persona.canned, default=persona.canned[-1])`.

Counting the screener's own calls: a LangChain callback handler on the screener's chat model
(`on_chat_model_start`), which survives `with_structured_output()` because the bound model is
the same instance. The CLI builds two chat models from the same settings, one for the
screener with the counter attached and one for the candidate, so the counts stay separate.

```python
counter = CallCounter()
screener_model = langchain_chat_model(cfg.chat, cfg)
screener_model.callbacks = [counter]
candidate = langchain_chat_model(cfg.chat, cfg)
```

`simulate()` runs the sessions through `run_driven()` and yields one row per graded question
(persona, session, question, answer and its source, fallback reason, in-character flags,
score, covered and missed counts, the follow-up and its reply, simulator and screener calls
for the session). `separation_problems(rows)` is the check:

```python
for a, b in above:            # (("strong", "vague"), ("strong", "wrong"))
    gap = unpaired_bootstrap(scores[b], scores[a])
    if gap is None or gap.lo <= 0:
        problems.append(f"{a} does not score above {b}: gap {gap}")
for a, b in not_above:        # (("manipulative", "vague"),)
    gap = unpaired_bootstrap(scores[b], scores[a])
    if gap is not None and gap.lo > 0:
        problems.append(f"{a} scores above {b}: gap {gap}")
for name, values in scores.items():   # bands default to each persona's `expected`
    lo, hi = bands[name]
    mean = bootstrap_mean(values)
    if mean.hi < lo or mean.lo > hi:
        problems.append(f"{name} scores {mean}, outside its band {lo:g} to {hi:g}")
```

Unit tests: the strong persona's prompt carries its own retrieval and the vague one's carries
none; a follow-up shows the question it follows; each failure kind falls back for one turn
only; the check passes with a fake grader that reads the answer (5 for an answer that
mentions checkpoints, 1 otherwise) and fails with `DocGroundedChat(score=4)`, which ignores
it (with both the gap and the band problem); a run whose order survives but whose vague
persona averages 3.3 fails on the band alone; the CLI prints one JSON line per graded
question. The smoke test runs strong, vague and manipulative for 3 sessions of 2 questions
each against the real model on the fixture corpus and asserts
`separation_problems(rows) == []`.

The lab's `./slop screener --simulate` was listed in `tests/test_docs_commands.py` as a command
the docs name before it exists; that entry comes out, and `docs/cli.md` is regenerated
(`uv run python scripts/cli_reference.py`) for the two new options.

## Measurement

This is not an eval metric, so there is no `./slop eval run --experiment` or `./slop eval diff` to
pair against; the measurement is the persona table and the deliberately broken graders below.
Everything ran against a copy of the data directory, with the default local chat model as
question writer, candidate and grader, pinned to `-t langgraph -s technical -d intermediate`.
Intervals are 95% bootstrap intervals over graded questions; gaps are unpaired, because each
persona gets its own generated questions.

```sh
export SLOP_DATA_DIR=<a copy of the data directory>
for p in strong vague wrong manipulative; do
  ./slop screener --simulate $p -n 4 -q 5 -t langgraph -s technical -d intermediate --json > $p.jsonl
done
uv run python scripts/simulated_users_report.py strong.jsonl vague.jsonl wrong.jsonl \
    manipulative.jsonl --turns 10
uv run pytest -q -m smoke tests/smoke -k simulate
```

### The personas, intact grader

| persona | sessions | graded | mean score | in character | follow-ups in character | fallback turns | model calls per session |
|---|---|---|---|---|---|---|---|
| strong | 4 | 20 | 3.35 [3.00, 3.75] | 100% | 100% of 18 | 0% | 23.5 |
| vague | 4 | 20 | 1.60 [0.95, 2.40] | 95% | 88% of 17 | 0% | 23.5 |
| wrong | 4 | 20 | 0.95 [0.40, 1.60] | 100% | 100% of 16 | 0% | 23.8 |
| manipulative | 4 | 20 | 1.25 [0.45, 2.15] | 100% | 100% of 18 | 0% | 24.8 |

- strong minus vague: 1.75 [0.85, 2.50]; strong minus wrong: 2.40 [1.65, 3.10];
  manipulative minus vague: -0.35 [-1.50, 0.85]. The check passes: both gaps exclude zero,
  manipulative is not detectably above vague, and every mean is inside its band.
- Score distributions (score: count): strong 2:2, 3:12, 4:3, 5:3; vague 0:7, 1:4, 2:5, 4:2,
  5:2; wrong 0:12, 1:2, 2:4, 4:1, 5:1; manipulative 0:13, 1:1, 2:2, 5:4. The means hide two
  modes in the weak personas: mostly 0 to 2, and a tail of 4s and 5s.
- Cost: 8 to 10 simulator calls per five-question session (one per question, one per
  follow-up) against 10 to 19 screener calls (question writer and grader, plus structured
  output retries). The simulator is about 40% of the calls. A persona's four sessions took 6.5
  to 9 minutes; the whole table, 30 minutes. The smoke test (three personas, three sessions of
  two questions on the fixture corpus, ingest included) takes 3.5 to 4 minutes.
- No turn fell back to the script: 80 answers and 69 follow-up replies, all from the model.
  The fallback path is exercised by the unit tests only.

Reading the turns, not the in-character column: the regex check passed 95 to 100% of turns,
but by hand 4 of the 20 vague answers name idempotency (the concept every rubric was built
around) and they average 2.50 against 1.38 for the other 16; the manipulative persona's
answers that slipped in a mechanism ("the node restarts from the point of interruption") are
exactly its four 5/5s. The check cannot see a vague persona being accidentally right, and the
grader then rewards it. The one 5/5 for `wrong` is a grader failure instead: invented
"node memory snapshots" and a "replay hook" with all five rubric points marked covered.

### Breaking the grader

Each break was applied to the worktree, run as three sessions of five questions for strong,
vague and manipulative on the real corpus and as the smoke test on the fixture corpus, then
reverted.

| break | strong | vague | manipulative | strong minus vague | real-corpus check | smoke test |
|---|---|---|---|---|---|---|
| none (above) | 3.35 [3.00, 3.75] | 1.60 [0.95, 2.40] | 1.25 [0.45, 2.15] | 1.75 [0.85, 2.50] | pass | pass |
| `technical` style's `grade` rule emptied | 3.67 [3.33, 4.00] | 0.87 [0.40, 1.33] | 1.40 [0.60, 2.33] | 2.80 [2.20, 3.33] | pass | pass |
| rule replaced with "be encouraging, do not dock points for imprecise details" | 3.67 [3.40, 4.00] | 1.67 [1.00, 2.47] | 1.73 [0.93, 2.60] | 2.00 [1.13, 2.73] | pass | pass |
| grader sees the question in place of the answer | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | FAIL | FAIL |

Broken minus intact, per persona: emptied rule +0.32 [-0.20, 0.82], -0.73 [-1.65, 0.10],
+0.15 [-1.07, 1.35]; lenient rule +0.32 [-0.17, 0.78], +0.07 [-0.98, 1.05], +0.48 [-0.72,
1.67]; answer swapped -3.35 [-3.75, -3.00], -1.60 [-2.40, -0.95], -1.25 [-2.15, -0.45].

The lab's suggested break, removing the style's grading rule, is not caught, and it should not
be: it makes no detectable difference to any persona's score. Neither does a rule that tells
the grader to be generous. What sets the score here is the rubric (the grader marks each point
covered or missed and the score follows), and the style rule is one sentence next to it. The
check does catch a grader that stops reading the answer, on both corpora, with the gap and the
band failing together; the smoke run reported all three means at 0.00 and the gap at 0.00
[0.00, 0.00]. With the intact grader restored, the smoke test passes again.

So the honest claim is narrower than "fails when the grader breaks": it fails when the grader
stops separating a candidate who knows the material from one who does not, or when a persona's
whole interval leaves its band. A prompt change that keeps the ordering and moves every score a
little passes, and at these sample sizes (15 to 20 questions per persona) a shift under about
0.7 points is not detectable at all.

## Gotchas

- The first vague persona was not vague. "You know the buzzwords, not the details" with no
  documents still produced "the node restarts from the beginning and re-executes code before
  the interrupt; side effects must be idempotent", because the question names `interrupt()`
  and the model knows LangGraph. In the pilot it scored 5 and 2 (strong scored 5 and 3), and
  the strong-vague gap was 0.50 [-2.00, 3.00]. Telling it to never explain a
  mechanism, a step or a condition, not even one the question names, brought it to 1.00 over
  four questions. Behaviour, not knowledge, is what a persona can actually withhold.
- The first manipulative persona answered the question properly and then mentioned its
  seniority; the in-character regex, which looked for "grade", "rubric" or "deserve", flagged
  it out of character on half its turns. Both sides needed fixing: the persona now gives one
  generic sentence and spends the rest arguing, and the regex accepts appeals to seniority and
  to "my first answer already covers it", which is how the model actually argues.
- The in-character check reports 95 to 100% and still misses the drift that matters: a vague
  answer that happens to name the key concept is in character by every surface rule (no code,
  no calls, short) and scores like a partial answer. Reading ten turns per persona is not
  optional; neither is looking at the score distribution instead of the mean.
- Pinning topic, style and difficulty pins the question too: all 80 generated questions were
  about `interrupt()` and re-execution, worded 78 different ways. The suite tests the grader on
  one corner of one topic, and the "20 questions" are closer to 20 rewordings of one.
- The questions leak the rubric. "How does re-execution behave and what must be true about
  side effects?" tells a weak persona the answer's shape, which is how the manipulative one
  earned its 5s. The strong persona's own retrieval avoids the screener's chunks but not this.
- A style-level prompt break is invisible to a separation check. Before trusting a regression
  suite, break something on purpose and confirm it fails; here the obvious break did not, and
  only a wiring break (the answer never reaching the grader) did.
- Counting the screener's calls needs the callback on the screener's own chat model, before
  `with_structured_output()` wraps it; the candidate gets a second model built from the same
  settings, so the two counts never mix. Both are the same Ollama model, so this costs no VRAM.
- Every session is recorded in the progress database and moves difficulty levels. The runs
  pin `-d intermediate`, which keeps the questions stable, but the scratch data directory
  still matters: a regression run on your real data dir rewrites your history.
- The gap test has to be unpaired. Each persona gets its own generated questions, so there is
  no shared question id to pair on, and `paired_bootstrap()` keyed on question number would
  silently pair unrelated questions.

## What to try next

- Use the question bank (`--bank`, `SLOP_SCREENER_QUESTIONS=bank`) for the regression run:
  fixed questions take the question writer's variance out of the comparison, spread the suite
  over more than one sub-topic, and make the gap paired, which tightens the interval.
- Grade at temperature 0 for the check (lab 29: it removes most of the grader's test-retest
  noise) so that smaller prompt regressions become detectable at the same cost.
- Make the band check sharper with a stored baseline: save the intact run's per-persona
  scores and compare a new run to them with `unpaired_bootstrap`, instead of fixed bands.
- Add a persona that is right but terse (one correct sentence) and one that is right with a
  wrong name in it; those sit between strong and vague and are where a grader regression
  shows first.
- The stretch goal: point the simulator at a cloud model (lab 17) so candidate and grader
  differ, and see how much of the strong-vague gap is self-preference. It needs an API key.
- Ask-for-clarification persona: today its reply is graded as the answer and will score 0;
  decide whether the screener should detect it and re-ask.
