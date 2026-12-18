# Lab 36 solution notes: trajectory evals

Open this only after attempting [the lab](../36-trajectory-evals.md).

## Approach

The scorer works on stored rows, never on live runs: `./slop eval trajectory <run>` reads a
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
difference with the same interval and verdict wording `./slop eval diff` uses for the answer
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

`src/slop_academy/cli.py`: `./slop eval trajectory RUN` with `-d/--dataset` (score against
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

`./slop eval diff` on the same pairs, for the answer metrics: pydantic-ai against lc-agent,
refusal correct +0.21 [+0.04, +0.38] and retries +0.79 [+0.25, +1.29] (worse), coverage
-0.05 [-0.16, +0.08] and faithfulness -0.09 [-0.20, 0.00] with no detectable difference. adk
against lc-agent, refusal correct +0.21 [+0.04, +0.38], latency -3.09 s [-5.29, -1.13] and
LLM calls -2.00 [-2.92, -1.17], coverage +0.06 [-0.11, +0.25] with no detectable difference.
The trajectory scores separate the engines where coverage cannot: pydantic-ai's path is
detectably better than lc-agent's while its coverage is no different.

### The repeat

lc-agent against itself a day apart (`lab36-lc2` against `lab36-lc`): no part moved
detectably (`calls_matched` -0.12 [-0.29, 0.00], `path_ok` -0.08 [-0.21, 0.00], `calls` -0.25
[-0.67, +0.08]). On the answer side, `./slop eval diff` called coverage worse by 0.28 [-0.50,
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
  interval that excludes zero, like `./slop eval run --check` does for the answer metrics. Part 2
  below builds that gate on repeated runs, where it fails on pass rates and pass^k.
- Score the lc-agent fallback separately: a part for "the engine had to search because the
  model did not" would turn the bad-path-right-answer cell into a number per engine.
- The stretch goal: multi-turn trajectories (one `Invocation` per turn, scored per turn) and
  an LLM-judged trajectory check measured against this deterministic one on the same rows.


## Part 2: repeated trials

For the lab's second part: pass^k, the per-case flake rate and a gate on repeated runs.

### Approach

Every trial row is scored with part 1's `score_row`, then grouped by case. A trial passes
under one of three definitions, kept side by side because each varies with something
different:

- `path`: `path_ok`, the four trajectory parts at once. Mechanical: it moves only when the
  engine's calls or outcome do.
- `refusal`: the row's `refusal_correct`. Mechanical too.
- `path-answer`: `path_ok` and part 1's answer verdict (`refusal_correct`, plus judge
  coverage of at least 0.5 on a case that should be answered). The only one the judge's own
  sampling reaches.

A crashed trial fails all three (the user got nothing), and a definition with any trial
lacking a verdict (`path-answer` on a run made with `--no-judge`) is reported as unavailable
instead of being computed on the cases that happen to have one, which would be a biased
subset.

From each case's c passes in n trials come the unbiased estimates: pass^k = C(c, k) / C(n, k),
pass@k = 1 - C(n - c, k) / C(n, k), the flake rate 2c(n - c) / (n(n - 1)) and the within-case
variance c(n - c) / (n(n - 1)). Each is a per-case number, averaged over cases with
`bootstrap_mean` over the per-case values; trials are never resampled. The between-case part
is the spread of the per-case rates c / n less the sampling noise they carry (the mean within
part over n), clamped at zero, and its share of the total is the intraclass correlation.

A repeated run is also its own A/A test: every pair of trials (1 against 2, 1 against 3, ...,
4 against 5, ten pairs for five trials) is paired case by case like two single runs of the
same configuration. Any verdict among them is a false alarm. Against another repeated run
(`--against`), the difference is decided three ways: trial j against trial j for each j (what
five separate pairs of single runs would have said), the per-case pass rates over all trials,
and the per-case pass^k for every k.

The gate runs on a repeated run (`--gate path`, `--gate-k 3`, optionally `--against` a
baseline repeated run and `--min-pass-k`). It fails when the candidate or the baseline has
fewer than k trials of some case (a single-run baseline has no pass^k to compare with), when the per-case pass rate drops against the baseline with a paired interval
that excludes zero, when the per-case pass^k does (new flakiness that leaves the mean where it
was), or when the mean pass^k is under the floor. Cases on the quarantine list (YAML entries
with an `id` and a required `owner`) are left out of every check and printed with their owner
and their pass count. Cases that passed every baseline trial and fail some candidate trials
are listed but not failed on, as newly flaky when some candidate trials still pass and as
newly failing when none does: at p = 0.9 a case passes all of five trials 59% of the time, so
"solid in the baseline" is weak evidence.

### The code

Parts 1 and 2 together are about 1,700 lines with the tests, so the code is on the
`solutions/lab-36` branch: `src/slop_academy/evals/trajectory_scoring.py` (the scorer, the ADK
adapter, the estimators and the gate), the `./slop eval trajectory` command in
`src/slop_academy/cli.py` (after `eval synth`), `tests/test_trajectory_scoring.py` (46 tests),
the command's section in `docs/cli.md`, and the lab's entry removed from `ADDS` in
`tests/test_docs_commands.py`. The snippets below carry the design.

The estimators:

```python
def pass_hat_k(c: int, n: int, k: int) -> float | None:
    """Unbiased pass^k from c passes in n trials: C(c, k) / C(n, k). None for k > n."""
    if k > n:
        return None
    return math.comb(c, k) / math.comb(n, k)

def pass_at_k(c: int, n: int, k: int) -> float | None:
    if k > n:
        return None
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)

def flake_rate(c: int, n: int) -> float | None:
    return None if n < 2 else 2.0 * c * (n - c) / (n * (n - 1))
```

The variance split, from `{case id: (c, n)}`:

```python
def variance_split(counts):
    if not counts or any(n < 2 for _, n in counts.values()):
        return None
    rates = [c / n for c, n in counts.values()]
    within_i = [c * (n - c) / (n * (n - 1)) for c, n in counts.values()]
    m = len(rates)
    mean = sum(rates) / m
    spread = sum((p - mean) ** 2 for p in rates) / m
    # Each observed rate c/n carries its own sampling noise, within_i / n on average.
    noise = sum(w / n for w, (_, n) in zip(within_i, counts.values(), strict=True)) / m
    return VarianceSplit(
        within=sum(within_i) / m, between=max(0.0, spread - noise), pooled=mean * (1 - mean)
    )
```

`reliability(scores, definition)` returns, for k = 1 to n, pass^k and pass@k as mean,
interval and n over cases next to the pooled (pass@1)^k, plus the flake rate, the flaky cases
(0 < c < n), the never-passing ones and the split. `aa_pairs()`, `paired_reliability()`,
`trial_cost()` (the run's `duration_s` over its `repeats`, and the engine's `latency_s` summed
per trial) and `gate()` are built on the same `{case id: (c, n)}` counts. The command options:
`--passk`, `--gate path|refusal|path-answer`, `--gate-k` (default 3), `--min-pass-k`,
`--quarantine FILE`, all working with part 1's `--against`, `--implicit-retrieval` and
`--json`.

The tests add, on hand-built trial rows: the 3-of-5 case worked by hand (pass@1 0.6, pass^2
0.3, pass^3 0.1, pass^5 0, pass@2 0.9), the edges (always, never, k > n, n = 1), the flake
rate, the variance split by hand and with equally flaky cases (between 0), a set with an
always, a never and a flaky case end to end, a crashed trial failing every definition, a
single run read as n = 1, `path-answer` unavailable without the judge, the A/A pairs, the
three-way paired reading, the cost, and the gate passing an equal run, failing a drop,
catching new flakiness with an unchanged mean (pass rate 0.5 both sides, pass^3 from 0.5 to
0), a solid case that stops passing listed as newly failing rather than flaky, refusing too few
trials in the candidate and saying so when the baseline has too few, the floor, the quarantine and its required owner, and the command with `--passk`,
`--gate` (exit 7 and its quarantined pass).

### Measurement

Four repeated runs on the committed 24-case set, same settings as part 1 (the budgeted local
chat model, the same model as judge, top-k 5), the default `SLOP_TEMPERATURE` of 0.1 and no
seed unless noted: `lab36-rep-lc` (`20261119-145017-lc-agent-trajectories`, 5 trials),
`lab36-rep-pai` (`20261119-154921-pydantic-ai-trajectories`, 5 trials), `lab36-rep-adk`
(`20261119-160336-adk-trajectories`, 5 trials) and the control `lab36-rep-lc-t0`
(`20261119-155447-lc-agent-trajectories`, lc-agent at temperature 0, 3 trials, `--no-judge`).
No row was a cache hit. The four runs took about 50 minutes of GPU time together; the temperature
0.7 run from the hints was left out to keep the measurement under an hour. Every interval is a
95% bootstrap over the 24 cases.

```sh
./slop eval run -e lc-agent -d trajectories --repeat 5 -x lab36-rep-lc
./slop eval run -e pydantic-ai -d trajectories --repeat 5 -x lab36-rep-pai
./slop eval run -e adk -d trajectories --repeat 5 -x lab36-rep-adk
SLOP_TEMPERATURE=0 ./slop eval run -e lc-agent -d trajectories --repeat 3 --no-judge -x lab36-rep-lc-t0
./slop eval trajectory <run> --passk
./slop eval trajectory <adk run> --passk --implicit-retrieval
./slop eval trajectory <pydantic-ai run> --passk --against <lc-agent run>
./slop eval diff <lc-agent run> <pydantic-ai run>
```

#### pass^k, per engine and definition

`path` (judge-free):

| engine | pass@1 | pass^2 | pass^3 | pass^4 | pass^5 | (pass@1)^5 | pass@5 |
|---|---|---|---|---|---|---|---|
| lc-agent | 0.41 [0.23, 0.59] | 0.38 [0.20, 0.55] | 0.35 [0.17, 0.54] | 0.34 [0.17, 0.53] | 0.33 [0.17, 0.50] | 0.01 | 0.46 [0.25, 0.67] |
| pydantic-ai | 0.77 [0.59, 0.92] | 0.75 [0.57, 0.91] | 0.73 [0.55, 0.89] | 0.72 [0.54, 0.88] | 0.71 [0.54, 0.88] | 0.26 | 0.79 [0.62, 0.96] |
| adk (model calls) | 0.17 [0.04, 0.33] | 0.17 [0.04, 0.33] | 0.17 [0.04, 0.33] | 0.17 [0.04, 0.33] | 0.17 [0.04, 0.33] | 0.00 | 0.17 [0.04, 0.33] |
| adk (implicit retrieval) | 0.74 [0.56, 0.91] | 0.73 [0.54, 0.90] | 0.72 [0.54, 0.89] | 0.72 [0.53, 0.88] | 0.71 [0.50, 0.88] | 0.22 | 0.75 [0.58, 0.92] |

`refusal` (mechanical; the adk readings are the same, the retrieval node does not change a
status):

| engine | pass@1 | pass^2 | pass^3 | pass^4 | pass^5 | (pass@1)^5 | pass@5 |
|---|---|---|---|---|---|---|---|
| lc-agent | 0.84 [0.68, 0.97] | 0.83 [0.67, 0.96] | 0.83 [0.67, 0.96] | 0.83 [0.67, 0.96] | 0.83 [0.67, 0.96] | 0.42 | 0.88 [0.75, 1.00] |
| pydantic-ai | 0.96 [0.91, 1.00] | 0.93 [0.84, 1.00] | 0.90 [0.79, 1.00] | 0.88 [0.76, 1.00] | 0.88 [0.75, 1.00] | 0.81 | 1.00 [1.00, 1.00] |
| adk | 0.95 [0.88, 1.00] | 0.92 [0.82, 1.00] | 0.91 [0.79, 1.00] | 0.89 [0.76, 1.00] | 0.88 [0.71, 1.00] | 0.77 | 1.00 [1.00, 1.00] |

`path-answer` (path plus the judged answer verdict; adk on model calls only is 0.17 [0.04,
0.33] at every k, as for `path`):

| engine | pass@1 | pass^2 | pass^3 | pass^4 | pass^5 | (pass@1)^5 | pass@5 |
|---|---|---|---|---|---|---|---|
| lc-agent | 0.37 [0.18, 0.55] | 0.33 [0.16, 0.51] | 0.31 [0.13, 0.50] | 0.30 [0.12, 0.47] | 0.29 [0.12, 0.46] | 0.01 | 0.42 [0.21, 0.62] |
| pydantic-ai | 0.57 [0.38, 0.74] | 0.50 [0.29, 0.68] | 0.47 [0.26, 0.67] | 0.46 [0.25, 0.67] | 0.46 [0.25, 0.67] | 0.06 | 0.71 [0.50, 0.88] |
| adk (implicit retrieval) | 0.58 [0.38, 0.77] | 0.57 [0.36, 0.75] | 0.56 [0.35, 0.75] | 0.55 [0.34, 0.75] | 0.54 [0.33, 0.75] | 0.07 | 0.62 [0.42, 0.79] |

pass^k falls slowly here: from pass@1 to pass^5 the largest drop is pydantic-ai's
`path-answer`, 0.11. The pooled (pass@1)^5 next to it is off by a factor of about 30 for
lc-agent's path (0.01 against 0.33), because the failures are not spread over the cases: 13 of lc-agent's
24 cases never pass the path and 8 always do. That is the between-case variance showing, and
the reason pass^k is computed per case.

#### Flake rate and the variance split

Mean flake rate (the chance two trials of a case disagree, with its interval), flaky cases
with their passes, never-passing cases, and the variance of a trial's outcome split:

| run, definition | flake rate | flaky cases, of 24 in 5 trials | never | within | between | between share |
|---|---|---|---|---|---|---|
| lc-agent, path | 0.07 [0.00, 0.15] | 3: ts-02 2/5, ts-04 4/5, ts-05 3/5 | 13 | 0.033 | 0.208 | 0.86 |
| lc-agent, refusal | 0.02 [0.00, 0.05] | 1: tr-01 1/5 | 3 | 0.008 | 0.125 | 0.94 |
| lc-agent, path-answer | 0.07 [0.00, 0.14] | 3: tc-04 4/5, ts-04 2/5, ts-05 3/5 | 14 | 0.033 | 0.199 | 0.86 |
| pydantic-ai, path | 0.04 [0.00, 0.10] | 2: tn-02 3/5, tr-02 4/5 | 5 | 0.021 | 0.158 | 0.88 |
| pydantic-ai, refusal | 0.07 [0.00, 0.14] | 3: tc-01 3/5, tn-02 3/5, tr-02 4/5 | 0 | 0.033 | 0.007 | 0.17 |
| pydantic-ai, path-answer | 0.14 [0.05, 0.24] | 6: tn-02 3/5, ts-01 3/5, tr-01 2/5, tr-02 2/5, ts-04 2/5, tr-03 1/5 | 7 | 0.071 | 0.175 | 0.71 |
| adk (model calls), path | 0.00 [0.00, 0.00] | 0 | 20 | 0.000 | 0.139 | 1.00 |
| adk (implicit), path | 0.02 [0.00, 0.05] | 1: ts-06 4/5 | 6 | 0.008 | 0.183 | 0.96 |
| adk, refusal | 0.05 [0.00, 0.12] | 3: tc-02 1/5, tc-04 4/5, ts-06 4/5 | 0 | 0.025 | 0.022 | 0.47 |
| adk (implicit), path-answer | 0.03 [0.00, 0.08] | 2: ts-06 4/5, tr-03 1/5 | 9 | 0.017 | 0.226 | 0.93 |
| control (T 0, 3 trials), path | 0.03 [0.00, 0.08] | 1 in 3 trials: ts-02 1/3 | 15 | 0.014 | 0.213 | 0.94 |
| control (T 0, 3 trials), refusal | 0.00 [0.00, 0.00] | 0 in 3 trials | 5 | 0.000 | 0.165 | 1.00 |

Read as decisions:

- **Between-case variance decides almost everything.** For every engine's path, and for
  lc-agent's refusals, more than 85% of the variance is which case it is: the engines are
  reliable about what they can and cannot do. More trials per case would not change these
  numbers much; more cases, or a better engine on the cases that never pass (the `tc-` cases
  for every engine), would.
- **pydantic-ai's refusals are the exception**, with a between share of 0.17: it never fails
  a refusal case outright, and its 5 failing trials of 120 sit on three cases it gets right
  most of the time. tn-02 (a question the corpus cannot answer) is refused in 3 of 5 trials and
  answered in 2; tc-01's two failures are crashed trials (below). That is the one place where
  more trials per case is the measurement.
- **The judge adds within-case variance.** pydantic-ai's within part is 0.021 on `path` and
  0.071 on `path-answer`, and its flaky cases go from 2 to 6: the four new ones (ts-01,
  ts-04, tr-01, tr-03) pass the path in every trial and flip on the judged coverage.
  lc-agent's two definitions have the same within part (0.033) by coincidence, not because
  the judge left it alone: the judge made tc-04 flaky (4 of 5, its path passed every trial) and
  took ts-04 from 4 of 5 to 2 of 5, while ts-02's two passing paths both failed on the answer,
  which took that case off the flaky list.
- **lc-agent's path flakiness is its retry loop.** In all three flaky cases a failing trial
  made three searches where the limit is two, one per structuring retry: ts-02 and ts-04
  searched again for things like `exact quote from chunk f6011bb64b95 about interrupt`, ts-05
  repeated its first query with "with exact quotes" and then "with exact character spans from
  documents" appended. The passing trials had one retry or none. (ts-02's other two
  failing trials made no call and left the search to the engine's fallback.)
  Part 1's gotcha now has a rate: fixing the retry prompt is what would take lc-agent's within
  part towards zero.
- **adk's refusal flakes are not decisions.** All six failing trials are `error` rows ("model
  output failed validation after 2 retries"): the structuring step, not the refusal choice.

#### The temperature-0 control

lc-agent at temperature 0, three trials, no judge: the path flipped on one case (ts-02, the
retry loop again, 3, 3 and 2 calls) and the refusal on none, so the control's flake rate is
0.03 [0.00, 0.08] on the path against 0.07 [0.00, 0.15] at the default temperature, and 0.00
against 0.02 on refusals. The mean flake rate does not depend on n, so 3 trials against 5 is a
fair comparison; the flaky shares (1/24 in 3 trials, 3/24 in 5) are not. Temperature 0 was
not deterministic: the answer text differed between trials in 11 of 24 cases and the search
queries in 1 (at 0.1 over five trials: 18 and 5). The verdicts stayed put while the text
moved, which is why the mechanical definitions are the ones to gate on.

The control is also a different operating point, not the same model with the noise taken out:
at temperature 0 lc-agent refused tc-04 and tc-05 in all three trials, two cases it answered,
on the right path, in all five trials at 0.1. Part 1's single lc-agent run also refused five
`tc-` cases; at 0.1 lc-agent now refuses three in every trial, so that run differed by more
than sampling (the index and the engines have changed since) or sat at the unlikely end of it,
and five trials cannot say which.

#### The A/A pairs

Every pair of trials within one run (ten pairs for five trials, three for three), paired case
by case like two single runs of one configuration: on `path` and `refusal`, no pair earned a
verdict in any run (0 of 10, 0 of 3 for the control), and the first pair's difference was
+0.00 or +0.04 with intervals reaching at most +0.12. On `path-answer`, lc-agent and adk had 0
of 10 and pydantic-ai 1 of 10 (a false alarm by construction), with its first pair at +0.12
[+0.00, +0.29]: a judged single-run difference of that size can be the noise alone.

#### Re-deciding part 1's difference: pydantic-ai against lc-agent

Part 1's single runs called pydantic-ai better than lc-agent on `path_ok`, +0.29 [+0.12,
+0.50], and on `outcome_ok` (the same as refusal on this set), +0.21 [+0.04, +0.38]. With five
trials per case (B minus A, pydantic-ai minus lc-agent):

| definition | trial j against trial j, j = 1 to 5 | per-case pass rate | per-case pass^5 |
|---|---|---|---|
| path | better in all 5: +0.33, +0.38, +0.38, +0.29, +0.42 | better by 0.36 [+0.12, +0.58] | better by 0.38 [+0.12, +0.62] |
| refusal | no verdict in any: +0.08 to +0.12, every interval reaching zero | +0.12 [-0.03, +0.28], no detectable difference | +0.04 [-0.17, +0.25], no detectable difference |
| path-answer | better in 1 of 5 (trial 5, +0.38 [+0.12, +0.58]) | +0.20 [-0.00, +0.39], no detectable difference | +0.17 [+0.00, +0.33], no detectable difference |

The path difference survived: every single-trial pairing agrees, and per-case pass^5 differs
as much as the pass rate (+0.38 against +0.36), so pydantic-ai's better path is not bought with
flakiness.
The refusal difference did not survive. Today's lc-agent refuses three `tc-` cases in every
trial rather than five, and pydantic-ai's own refusal flakes shrink its advantage as k grows
(+0.12 at pass^1, +0.04 at pass^5). Between-case variance decided the path verdict (the same
cases pass every time, so a single run already had it right); within-case variance, small as
it is, decided the refusal one. On `path-answer`, one single-trial pairing in five would have
reported a "better" the repeats do not support.

`./slop eval diff` on the same two repeated runs (per-case means over trials) for the judged
metrics: coverage -0.07 [-0.15, -0.00] and faithfulness -0.07 [-0.13, -0.02], both "B worse";
part 1's single runs had both as no detectable difference. Trial j against trial j, coverage
was "worse" in 2 pairings of 5 and faithfulness in 2 (trial 5 had coverage at +0.06): averaging
five trials per case removed enough judge and engine noise to reach a verdict a single run
gets only some of the time (coverage only just: its interval ends at -0.00). `refusal_correct` there reads +0.13 [-0.01, +0.29], the same "no
detectable difference" as the trajectory command's pass rate.

#### The cost of a repeat

| run | GPU time | per extra trial | engine latency per trial |
|---|---|---|---|
| lc-agent, with the judge | 863 s for 5 | 2.9 min | 2.1 to 2.5 min |
| lc-agent, temperature 0, no judge | 324 s for 3 | 1.8 min | 1.7 to 1.9 min |
| pydantic-ai, with the judge | 1,311 s for 5 | 4.4 min | 2.7 to 3.3 min, plus two 120 s timeouts |
| adk, with the judge | 525 s for 5 | 1.8 min | 1.1 to 1.2 min |

The judge costs about 35 to 45 s per pass over the 24 cases (a run's time per trial less its
engine latency; the run without the judge has no gap). A gate at k = 3 on lc-agent's
mechanical definitions, run with `--no-judge`, is about 7 minutes of GPU per check (three
passes of 2.1 to 2.5 minutes of engine time); with the judge, needed for `path-answer` only,
about 9.

#### The gate

`--gate path --gate-k 3` with `--against` (the baseline first):

| candidate against baseline | definition | pass rate | pass^3 | result |
|---|---|---|---|---|
| pydantic-ai against lc-agent | path | +0.36 [+0.12, +0.58] | +0.38 [+0.13, +0.61] | passed (exit 0); newly failing: tc-04, tc-05 |
| lc-agent against pydantic-ai | path | -0.36 [-0.58, -0.12] | -0.38 [-0.61, -0.13] | failed (exit 7) on both checks |
| control (T 0) against lc-agent | path | -0.06 [-0.20, +0.04] | -0.02 [-0.17, +0.12] | passed; newly failing: tc-04, tc-05 |
| control (T 0) against lc-agent | refusal | -0.05 [-0.17, +0.07] | -0.04 [-0.17, +0.08] | passed; newly failing: tc-04, tc-05 |
| lc-agent against pydantic-ai | path-answer | -0.20 [-0.39, +0.00] | -0.15 [-0.33, +0.03] | passed |

And with a floor and no baseline: pydantic-ai under `--min-pass-k 0.8` fails at pass^3 0.73
(exit 7), and still fails at 0.77 with its two flaky path cases quarantined (tn-02 and tr-02,
each with an owner): the quarantine takes flakiness out of the gate, and what keeps pydantic-ai
under the floor is the five `tc-` cases that never pass, which no quarantine should hide.

The rule I would run in CI: `path` and `refusal`, k = 3, `--no-judge`, against the last
accepted repeated run, failing on a pass rate or pass^3 drop whose interval excludes zero, and
a human reading the newly flaky and newly failing lists on every run. The temperature-0 rows
show why the lists matter: two cases went from 5 of 5 to 0 of 3 and the gate passed, because
two cases out of 24 are inside a 24-case interval. `path-answer` belongs in a nightly report
rather than the gate: a drop of 0.20 still left its interval touching zero.

### Gotchas

- **A timeout is a failing trial that has nothing to do with sampling.** pydantic-ai's tc-01
  crashed in trials 1 and 2 with `LLMTimeout` (the 120 s limit), which makes it one of the three
  flaky refusal cases. A pass count cannot tell a serving problem from a model problem; read
  the rows' `error` before blaming the model, and keep other GPU work off the machine during a
  measured run.
- **"Newly flaky" needs a pass in the candidate.** Listing every case that was solid in the
  baseline and failed some candidate trial as newly flaky put tc-04 and tc-05 (0 of 3 at
  temperature 0) on the flaky list. A case that never passes is a regression, not a flake, so
  the gate lists newly failing cases separately.
- **The pooled curve is the wrong curve.** (pass@1)^k assumes every case is equally flaky;
  with a between share of 0.86 it predicted 0.01 for lc-agent's path at k = 5 where the
  per-case estimate is 0.33.
- **pass@k saturates fast on this set** (pydantic-ai's refusal pass@3 is already 1.00): with
  few flaky cases, best-of-k says very little, and pass^k is the number that moves.
- **`./slop eval diff` lists flipped checks for first trials only** on repeated runs; its tables
  of flips and status changes describe trial 1, not the run. The metric rows are per-case means.

### What to try next

- Fail on a collapse the mean hides: a per-case exact test for "solid in the baseline, failing
  now" (5 of 5 against 0 of 3 has a one-sided Fisher p of about 0.02) with a correction for
  testing 24 cases, so two cases breaking do not pass the gate on a 24-case interval.
- Stop repeating a case once its outcome is clear: an always-passing or never-passing case
  after three trials needs no fourth, and adaptive k would cut the gate's cost on a set where
  between-case variance dominates.
- The temperature-0.7 run and the stretch goal: re-judge every stored trial once to take the
  judge's test-retest share out of `path-answer`'s within part, which is where this set's
  within-case variance is largest.
