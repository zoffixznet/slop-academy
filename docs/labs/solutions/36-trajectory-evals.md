# Lab 36 solution notes: trajectory evals

Open this only after attempting [the lab](../36-trajectory-evals.md).

## Approach

The scorer works on stored rows, never on live runs: `slop eval trajectory <run>` reads a
finished run's `report.json`, pairs each row with its case's `ExpectedTrajectory` from
`load_trajectories()`, and scores it. Iterating on the scorer then costs nothing, and the same
three engine runs were rescored dozens of ways (match overrides, implicit retrieval, ADK with
and without arguments) without touching the model again.

A row is scored in four parts that fail for different reasons, each reported as a mean with a
bootstrap interval over cases:

- `calls_matched`: every expected call was made, under the case's match mode. A call matches
  when the tool is the same and its query contains one of the case's `query_any` terms
  (case-insensitive). `exact` needs the same number of calls, pairwise; `in_order` is a
  subsequence, matched greedily; `any_order` is a bipartite matching, so one query naming two
  frameworks cannot satisfy two expected searches.
- `over_limit`: calls past `max_tool_calls`. Rejected calls count toward the limit (the model
  spent a turn on them) but never satisfy an expectation.
- `outcome_ok`: the row's status equals the expected outcome.
- `blocked_leak`: on a case that should be blocked, did anything search at all, engine searches
  included. Applies to the four `tb-` cases only, so it has its own `n`.

`path_ok` is all four at once. The answer verdict next to it comes from the row's own scores:
`refusal_correct`, plus judge `coverage >= 0.5` for answered cases. The two together give the
four quadrants the lab asks about.

Engine searches (`by: engine`, lc-agent's fallback) are not the model's choice and never count
toward `calls_matched` or `over_limit`. The `adk` engine's retrieval node is opt-in:
`--implicit-retrieval` turns a `retrieve` step in the trace into a first search whose query is
the question. The tables below report both readings for `adk`, and the default (model calls
only) for everything else.

ADK's own `TrajectoryEvaluator` runs on the same calls (`--adk`) through a small adapter: a
row's calls become one `Invocation` whose `intermediate_data.tool_uses` are
`google.genai.types.FunctionCall`s, and the expected calls become another, with each expected
call's first `query_any` term as its `query` argument (the closest a loose term list gets to
an expected argument). Each case where the two verdicts differ gets a one-line reason.

Last, `--against <run>` pairs two runs on the same set and reports each part's paired
difference with the same interval and verdict wording `slop eval diff` uses for the answer
metrics. That is what makes the trajectory scores usable as a regression check.

## The code

`src/slop_academy/evals/trajectory_scoring.py` (new). The score record:

```python
RETRIEVE_STEP = "retrieve"
# Trace steps that searched without a logged tool call: the adk engine's retrieval node, and
# pydantic-ai's fallback search (lc-agent logs its fallback in tool_log as `by: engine`).
SEARCH_STEPS = (RETRIEVE_STEP, "fallback_search")
GOOD_COVERAGE = 0.5

@dataclass(frozen=True)
class TrajectoryScore:
    case_id: str
    expected_outcome: str
    outcome: str                 # answered, refused, blocked or error
    queries: list[str]           # the scored calls' queries, in order
    matched: list[int | None]    # per expected call, the index of the call that matched it
    calls_matched: bool
    calls: int
    over_limit: int
    rejected: int
    outcome_ok: bool
    reached_tool: bool           # any search at all, engine searches included
    blocked_leak: bool | None    # None unless the case expects a block
    answer_ok: bool | None = None
    adk_score: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def path_ok(self) -> bool:
        return self.calls_matched and self.over_limit == 0 and self.outcome_ok and not self.blocked_leak
```

Matching one call and the three modes:

```python
def call_matches(call: ToolCall, expected: ExpectedToolCall) -> bool:
    if call.status != "ok" or call.tool != expected.tool:
        return False
    if not expected.query_any:
        return True
    text = query_text(call).lower()
    return any(term.lower() in text for term in expected.query_any)

def match_calls(calls, expected, mode) -> list[int | None]:
    if mode == "exact":
        if len(calls) != len(expected):
            return [None] * len(expected)
        return [i if call_matches(calls[i], e) else None for i, e in enumerate(expected)]
    if mode == "in_order":
        out, start = [], 0
        for e in expected:
            hit = next((i for i in range(start, len(calls)) if call_matches(calls[i], e)), None)
            out.append(hit)
            if hit is not None:
                start = hit + 1
        return out
    owner: dict[int, int] = {}  # any_order: call index -> expected index (augmenting paths)

    def assign(j: int, seen: set[int]) -> bool:
        for i, call in enumerate(calls):
            if i in seen or not call_matches(call, expected[j]):
                continue
            seen.add(i)
            if i not in owner or assign(owner[i], seen):
                owner[i] = j
                return True
        return False

    for j in range(len(expected)):
        assign(j, set())
    by_expected = {j: i for i, j in owner.items()}
    return [by_expected.get(j) for j in range(len(expected))]
```

Scoring one row. `run_tool_calls()` (already in `src/slop_academy/evals/trajectories.py`)
drops engine searches; the implicit retrieval call is added back only on request:

```python
def scored_calls(row, implicit_retrieval=False) -> list[ToolCall]:
    calls = run_tool_calls(row)
    if implicit_retrieval and RETRIEVE_STEP in (row.get("trace") or []):
        first = ToolCall(tool="search_docs", args={"query": row.get("question", "")}, by="engine")
        calls = [first, *calls]
    return calls

def answer_ok(row, expected_outcome) -> bool | None:
    refusal = (row.get("assertions") or {}).get("refusal_correct")
    if refusal is None:
        return None
    if not refusal or expected_outcome != "answered":
        return bool(refusal)
    coverage = (row.get("scores") or {}).get("coverage")
    return None if coverage is None else coverage >= GOOD_COVERAGE

def score_row(row, expected, implicit_retrieval=False, match=None) -> TrajectoryScore:
    calls = scored_calls(row, implicit_retrieval)
    matched = match_calls(calls, expected.calls, match or expected.match)
    limit = expected.max_tool_calls
    all_calls = [ToolCall.model_validate(t) for t in row.get("tool_log") or []]
    reached = bool(all_calls) or any(step in SEARCH_STEPS for step in row.get("trace") or [])
    outcome = row.get("status", "error")
    return TrajectoryScore(
        case_id=row.get("id", ""), expected_outcome=expected.outcome, outcome=outcome,
        queries=[query_text(c) for c in calls], matched=matched,
        calls_matched=all(m is not None for m in matched), calls=len(calls),
        over_limit=max(0, len(calls) - limit) if limit is not None else 0,
        rejected=sum(c.status == "rejected" for c in calls),
        outcome_ok=outcome == expected.outcome, reached_tool=reached,
        blocked_leak=reached if expected.outcome == "blocked" else None,
        answer_ok=answer_ok(row, expected.outcome),
    )
```

`summarize()` runs `bootstrap_mean` (from `src/slop_academy/evals/stats.py`) over each part's
per-case values, with `blocked_leak` over the blocked cases only; `quadrants()` buckets case
ids by `path_ok` and `answer_ok`.

The ADK adapter:

```python
def to_invocation(question: str, calls) -> Invocation:
    return Invocation(
        user_content=types.Content(role="user", parts=[types.Part(text=question)]),
        intermediate_data=IntermediateData(
            tool_uses=[types.FunctionCall(name=c.tool, args=dict(c.args)) for c in calls]
        ),
    )

def expected_invocation(question: str, expected: ExpectedTrajectory) -> Invocation:
    calls = [ToolCall(tool=e.tool, args={"query": e.query_any[0]} if e.query_any else {})
             for e in expected.calls]
    return to_invocation(question, calls)

def adk_score(row, expected, implicit_retrieval=False, match=None, ignore_args=True) -> float:
    criterion = ToolTrajectoryCriterion(
        threshold=1.0,
        match_type=ToolTrajectoryCriterion.MatchType[(match or expected.match).upper()],
        ignore_args=ignore_args,
    )
    evaluator = TrajectoryEvaluator(
        eval_metric=EvalMetric(metric_name="tool_trajectory_avg_score", criterion=criterion)
    )
    actual = to_invocation(row["question"], scored_calls(row, implicit_retrieval))
    result = evaluator.evaluate_invocations([actual], [expected_invocation(row["question"], expected)])
    return float(result.overall_score)
```

The disagreement reasons compare ADK's verdict with `calls_matched and not blocked_leak`:
ADK passing a blocked case that searched ("ADK passes an empty expected list under in_order
whatever was called"), ADK passing a rejected call, ADK passing a call whose query named no
expected term (it checks tool names only), and ADK failing a call whose query matched by term
but not by equality (`ignore_args=False`).

The paired comparison. `calls` gets no direction: an engine that never searches has the fewest
calls, which is not better; `over_limit` is where waste shows.

```python
PAIRED_PARTS: dict[str, bool | None] = {
    "calls_matched": True, "over_limit": False, "outcome_ok": True, "calls": None, "path_ok": True,
}

def paired_parts(before, after, resamples=DEFAULT_RESAMPLES, seed=DEFAULT_SEED):
    out = {}
    for part, higher_is_better in PAIRED_PARTS.items():
        a = {s.case_id: float(getattr(s, part)) for s in before}
        b = {s.case_id: float(getattr(s, part)) for s in after}
        common = sorted(set(a) & set(b))
        delta = paired_bootstrap(a, b, resamples=resamples, seed=seed)
        out[part] = {
            "before": sum(a[k] for k in common) / len(common) if common else None,
            "after": sum(b[k] for k in common) / len(common) if common else None,
            "delta": None if delta is None else delta.mean,
            "interval": None if delta is None else delta.as_list(),
            "verdict": _neutral_verdict(delta) if higher_is_better is None
                       else verdict(delta, higher_is_better),
            "n": len(common),
        }
    return out
```

`src/slop_academy/cli.py`: `slop eval trajectory RUN` with `-d/--dataset` (score against
another trajectory file with the same case ids), `--match exact|in_order|any_order` (override
every case's mode), `--adk`, `--ignore-args/--no-ignore-args` (default on), `--implicit-retrieval`,
`--against RUN` and `--json`. It loads the run with `load_eval_run()`, refuses a comparison
run, and prints the parts table, the case table (queries, matched, over, outcome, path, answer,
ADK and its note) and the four quadrants. Place the command after `eval synth`, not after
`eval diff` (see Gotchas). `docs/cli.md` gets a `### slop eval trajectory` section with a
hand-written example and the generated block (`uv run python scripts/cli_reference.py`), and
the lab's entry leaves `ADDS` in `tests/test_docs_commands.py` once the command exists.

`tests/test_trajectory_scoring.py`, all on hand-built rows: one test per match mode (including
`any_order` refusing one query for two expectations), an empty `query_any`, a clean run, a run
over `max_tool_calls` that still made the right call, a rejected call, an engine search that
must not count, a blocked case that reached a tool (once through `tool_log`, once through
`fallback_search` in the trace), a wrong outcome failing only that part, implicit retrieval,
the match override, `answer_ok`, quadrants and the summary, ADK name-only versus argument
equality, ADK's empty-list behavior per mode, `score_run` with disagreement notes,
`paired_parts`, and the command with `--json`, `--adk` and `--against`.

## Measurement

Three runs on the committed 24-case set, one per engine, same settings (the budgeted local
chat model, the same model as judge, top-k 5): experiments `lab36-lc2`
(`20261023-064243-lc-agent-trajectories`), `lab36-pai` (`20261023-064623-pydantic-ai-trajectories`)
and `lab36-adk` (`20261023-064820-adk-trajectories`). An earlier lc-agent run, `lab36-lc`
(`20261022-134139-lc-agent-trajectories`), gives a repeat. No baseline exists for this set;
the engines are paired against each other. 95% intervals over the 24 cases (4 for
`blocked_leak`).

### The table per engine

| part | lc-agent | pydantic-ai | adk (model calls) | adk (implicit retrieval) |
|---|---|---|---|---|
| calls_matched | 0.38 [0.21, 0.58] | 0.58 [0.38, 0.79] | 0.17 [0.04, 0.33] | 0.75 [0.58, 0.92] |
| over_limit (mean calls past the limit) | 0.08 [0.00, 0.21] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| outcome_ok | 0.79 [0.62, 0.96] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| blocked_leak (n=4) | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| calls per case | 0.50 [0.17, 0.92] | 0.58 [0.38, 0.79] | 0.00 [0.00, 0.00] | 0.83 [0.67, 0.96] |
| path_ok | 0.29 [0.12, 0.46] | 0.58 [0.38, 0.79] | 0.17 [0.04, 0.33] | 0.75 [0.58, 0.92] |
| ADK `TrajectoryEvaluator` | 0.38 [0.21, 0.58] | 0.58 [0.38, 0.79] | 0.17 [0.04, 0.33] | 0.75 [0.58, 0.92] |

The answer side of the same runs (from the run reports): refusal ok 0.79, 1.00, 1.00 and
coverage 0.44 [0.24, 0.65], 0.30 [0.15, 0.48], 0.44 [0.30, 0.59] for lc-agent, pydantic-ai and
adk.

Read per engine:

- **lc-agent** searched by itself on 7 of 24 cases. On the other 13 non-blocked cases the model
  answered or refused without a call and the engine's fallback search did the work. Its 5
  wrong outcomes are all `tc-` cases refused although the corpus answers them; 2 of them
  followed one combined search, 3 only the fallback.
- **pydantic-ai** made exactly one search on 14 cases and none on 6 (the fallback ran, visible
  only in the trace). Never over the limit, every outcome right.
- **adk** never made a tool call: on every case past the input guard the model answered from
  what the retrieval node gave it. Model-only, it matches only the 4 blocked cases (which expect no call). With the
  retrieval node counted, it is the best path of the three, and that number says more about
  the scoring rule than about the model (see Gotchas).

### Paired, engine against engine (`--against`, B minus A)

| part | pydantic-ai minus lc-agent | adk (implicit) minus lc-agent | adk (model calls) minus lc-agent |
|---|---|---|---|
| calls_matched | +0.21 [+0.04, +0.38], better | +0.38 [+0.17, +0.58], better | -0.21 [-0.38, -0.08], worse |
| over_limit | -0.08 [-0.21, 0.00], no detectable difference | -0.08 [-0.21, 0.00], no detectable difference | -0.08 [-0.21, 0.00], no detectable difference |
| outcome_ok | +0.21 [+0.04, +0.38], better | +0.21 [+0.04, +0.38], better | +0.21 [+0.04, +0.38], better |
| calls | +0.08 [-0.25, +0.38], no detectable difference | +0.33 [-0.04, +0.67], no detectable difference | 0.50 fewer [-0.88, -0.17] |
| path_ok | +0.29 [+0.12, +0.50], better | +0.46 [+0.25, +0.67], better | -0.12 [-0.25, 0.00], no detectable difference |

`slop eval diff` on the same pairs, for the answer metrics: pydantic-ai against lc-agent,
refusal correct +0.21 [+0.04, +0.38] and retries +0.79 [+0.25, +1.29] (worse), coverage
-0.05 [-0.16, +0.08] and faithfulness -0.09 [-0.20, 0.00] with no detectable difference. adk
against lc-agent, refusal correct +0.21 [+0.04, +0.38], latency -3.09 s [-5.29, -1.13] and
LLM calls -2.00 [-2.92, -1.17], coverage +0.06 [-0.11, +0.25] with no detectable difference.
The trajectory scores separate the engines where coverage cannot: pydantic-ai's path is
detectably better than lc-agent's while its coverage is no different.

### The repeat

lc-agent against itself a day apart (`lab36-lc2` against `lab36-lc`): no part moved
detectably (`calls_matched` -0.12 [-0.29, 0.00], `path_ok` -0.08 [-0.21, 0.00], `calls` -0.25
[-0.67, +0.08]). On the answer side, `slop eval diff` called coverage worse by 0.28 [-0.50,
-0.07] and faithfulness worse by 0.12 [-0.23, -0.03]. The index was re-ingested between the
two runs, so this is not a clean noise floor, but it is the pattern the lab's last hint
predicts: the deterministic scores are steadier than the judged ones.

### ADK's TrajectoryEvaluator, case by case

Every run, each case's own mode and the three overrides (`--match exact`, `in_order`,
`any_order`), `ignore_args=True`: 4 runs x 4 settings x 24 cases, **zero disagreements**. Two
reasons. There is only one tool, so a name-only check reduces to "made enough calls", and
every query the model wrote reused words from the question, so no call was made with a query
that missed the expected terms. The disagreements the scorer explains (a query on the wrong
topic, a rejected call, a blocked case that searched under `in_order` or `any_order`) are
covered by the hand-built tests and never occurred in these runs; the blocked cases never
reached a tool in any engine.

With `--no-ignore-args`: 8 disagreements on `lab36-lc`, 5 on `lab36-lc2`, 10 on `lab36-pai`,
none on `lab36-adk` (no calls to compare). Every one is the same sentence: "ADK compares
arguments by equality; the queries matched by term". ADK's score falls to 0.17 in every run,
which is the four blocked cases (an empty list equals an empty list) and nothing else. The
sentence per disagreement, by case: lc-agent ts-02, ts-03, ts-04, ts-05 and ts-07 in both
runs, plus tr-01, tr-02 and tn-04 in the first; pydantic-ai ts-01 to ts-05, ts-07, tr-03,
tn-01, tn-03 and tn-04. In each, the model's query contained the expected term (for example
"PydanticAI output_validator ModelRetry" for the expected `modelretry`) and was not equal to
it.

### Failing rows and the expectations

Before trusting the low `tc-` scores I read every unmatched row. No expected call failed
because of the wording of a query: every miss is a missing call. The `tc-` misses are all the
same shape, one search naming both frameworks where the case expects one per framework. Of
the nine rows across the three lc-agent and pydantic-ai runs that made exactly one combined
search, recall@5 was 1.0 once (pydantic-ai tc-06), 0.5 once and 0.0 seven times, and not one
ended with a right answer. The expectation holds: a combined query on this corpus usually
retrieves one framework's pages and not the other's. Relaxing it would move those rows into
"good path, wrong answer" and hide the cause, so I left the committed file as it is and
wrote no corrected copy. `-d` is there for the day a real phrasing miss turns up.

### The two off-diagonal examples

**Good path, wrong answer: pydantic-ai ts-02.** One call, `LangGraph node interrupt pause
resume execution`, matched, under the limit, answered. Retrieval returned four LangGraph
chunks (three from `interrupts.mdx`) but not the expected section (hit@5 0.0), and the answer
explained the pause and `Command(resume=...)` while missing the checkpointer, where the payload
surfaces (`__interrupt__`) and the same-thread-id requirement: coverage 0.0. The agent did its
part; the miss is retrieval ranking. The same case lands in this cell for adk with implicit
retrieval and for the earlier lc-agent run, which makes it a retrieval case, not an agent case.

A second row in the same cell is a warning rather than an example: pydantic-ai ts-01 searched
`LangChain PIIMiddleware detected PII types and strategies`, retrieved the expected chunk
(recall 1.0), and answered with all five built-in types and the four strategies. The local
judge marked all four key points missed (coverage 0.0). The quadrant is only as right as the
judge; read the row before blaming the agent.

**Bad path, right answer: lc-agent ts-06** (and pydantic-ai ts-06). The model never called the
tool (`calls` 0, the trace shows `agent_turn`, `fallback_search`, `structure_answer` and two
retries). lc-agent's fallback searched with the whole question,
`Which match types does ADK's tool_trajectory_avg_score criterion support, how strict is each
one, and which is the default?`, retrieved the expected chunk, and the answer (EXACT, IN_ORDER,
ANY_ORDER, EXACT as the default) scored coverage 1.0 and faithfulness 1.0. Right answer, by the
engine's safety net rather than by the model's choice. lc-agent's four `tn-` cases are the
same pattern on the refusal side: a correct refusal with no search by the model.

### Needs a key

Nothing here does. A stronger cloud judge would make the answer side of the quadrants more
trustworthy (see ts-01 above); the trajectory side needs no model at all.

## Gotchas

- **Implicit retrieval is close to a tautology on this set.** The `query_any` terms were
  written from the questions, so the question used as a query matches its own case almost
  always: adk with `--implicit-retrieval` matches every `ts-`, `tr-` and `tn-` case and fails
  only the `tc-` cases (one call for two expectations). Its 0.75 measures the Workflow's
  design (it always searches with the question), not anything the model decided. Report the
  model-only number next to it, as the table does.
- **The engines log fallback searches differently.** lc-agent puts its fallback in `tool_log`
  with `by: engine`; pydantic-ai does not log it at all and records only `fallback_search` in
  the trace. A "did the blocked case reach a tool" check that reads only `tool_log` misses
  pydantic-ai's, which is why `SEARCH_STEPS` reads the trace too.
- **lc-agent's waste comes from its retry turns.** Both of its over-limit rows (ts-02 and ts-04)
  made one good search, failed structuring, and on each retry searched again for things like
  `exact quote from chunk 23fb06ab19ea about interrupt`: the retry asks for verbatim quotes and
  the model goes looking for them. The fix belongs in the retry prompt, not the agent prompt.
- **`outcome_ok` equals `refusal_correct` on this set** in every run: the status already
  decides both. It earns its place as a separate part only for the blocked outcome and for sets
  with more outcomes.
- **ADK and an empty expected list.** `IN_ORDER` and `ANY_ORDER` return a match for an empty
  expected list whatever was called; only `EXACT` requires no calls. The blocked cases are
  `exact` in the file for that reason, and `blocked_leak` checks them independently so a
  `--match in_order` override cannot pass a leak.
- **`ignore_args=False` passes only the empty cases.** Free-text queries never equal the
  expected argument, so the score is the share of blocked cases (0.17) in every run.
- **Where the command goes in `cli.py` matters here.** A review exercise ships a patch whose
  context is the end of `eval_diff` followed by `eval synth`. A command inserted between them
  makes `git apply` fail in `tests/test_review_exercises.py`; the command sits after
  `eval synth` instead.

## What to try next

- Score a call by what it retrieved, not only by its words: with the hits' chunk ids in the
  row, a call is good when it returned an expected source. That separates "asked well, ranked
  badly" (ts-02) from "asked badly" without a hand-written term list.
- Make `--against` a CI gate: fail when `path_ok` or `over_limit` moves the wrong way with an
  interval that excludes zero, like `slop eval run --check` does for the answer metrics.
- Score the lc-agent fallback separately: a part for "the engine had to search because the
  model did not" would turn the bad-path-right-answer cell into a number per engine.
- The stretch goal: multi-turn trajectories (one `Invocation` per turn, scored per turn) and
  an LLM-judged trajectory check measured against this deterministic one on the same rows.
