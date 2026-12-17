# Lab 19 solution notes: judge statistics

Open this only after attempting [the lab](../19-judge-statistics.md).

## Approach

The lab asks four questions about the judge, and each one needs a different piece of
plumbing before any number can be trusted:

- How wide are the intervals at n = 10, 40 and 150? One judged run over 150 cases gives all
  three from its per-case values, and real `-n 10` and `-n 40` runs show how much of the
  width is the sample and how much is run-to-run noise.
- Does a pairwise judge agree with the absolute one, and how often does it change its mind
  when the answers swap places? That needs a second verdict type (`PairVerdict`) and a
  command that judges every pair twice.
- How well does the judge agree with hand labels and with a second judge model? That needs
  Cohen's kappa over per-key-point decisions, with an interval, and a way to re-score an
  existing report with another judge without re-running the engine; otherwise the comparison
  mixes engine noise into judge disagreement.
- Is the judge even consistent with itself? The same judge twice on the same report
  (test-retest) is the ceiling every other kappa should be read against.

So the solution is mostly tooling: `./slop eval judge RUN` re-scores a run's answers and writes
a new run that `./slop eval diff` pairs with the old one; `./slop eval pairwise RUN_A RUN_B`
judges each shared case in both orders; `./slop eval agreement` computes kappa and plain
agreement between two runs' judges, or between a run's judge and a hand-label file in lab
04's format. The judge rubric and `JudgeVerdict` are untouched, so the absolute scores stay
comparable with every earlier run.

The re-judge has to show the judge the excerpts the engine saw. A case row keeps `retrieved`
as `source:locator` strings, and a locator (`path`, or `path:L12-L40` for code) is not unique
within a document, so those cannot rebuild the prompt exactly. Rows also carry
`retrieved_ids`, the chunk ids, and the re-judge uses them; for reports written before rows
had them, the re-judge runs retrieval again and checks the result against the stored
locators, which reproduces what the `chain` engine saw because it retrieves once with the
question.

## The code

The full change is about 1,300 lines with its tests (most of it `src/slop_academy/evals/rejudge.py`
and the three commands), too much to reproduce here; it lives on the `solutions/lab-19` branch. The
snippets below are the parts that carry the method.

`src/slop_academy/evals/stats.py`: Cohen's kappa, and a bootstrap over case ids. The items
are key points, but the judge grades a case's points together, so the interval resamples
cases, not points, exactly as `paired_bootstrap()` resamples per-case differences.

```python
def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    if not a:
        return None
    cats = sorted(set(a) | set(b), key=str)
    index = {c: i for i, c in enumerate(cats)}
    counts = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b, strict=True):
        counts[index[x], index[y]] += 1
    return float(_kappa_from_counts(counts[np.newaxis])[0])


def _kappa_from_counts(counts: np.ndarray) -> np.ndarray:
    """Kappa for each confusion matrix in a (resamples, k, k) stack."""
    n = counts.sum(axis=(1, 2))
    po = np.trace(counts, axis1=1, axis2=2) / n
    pe = (counts.sum(axis=2) * counts.sum(axis=1)).sum(axis=1) / (n * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = (po - pe) / (1.0 - pe)
    return np.where(pe >= 1.0, 1.0, kappa)  # both raters constant and equal: no information


def kappa_bootstrap(a: Mapping[str, Sequence], b: Mapping[str, Sequence], resamples=2000, seed=0, confidence=0.95):
    common = sorted(set(a) & set(b))
    cats = sorted({x for k in common for x in (*a[k], *b[k])}, key=str)
    index = {c: i for i, c in enumerate(cats)}
    per_case = np.zeros((len(common), len(cats), len(cats)))  # one confusion matrix per case
    for i, k in enumerate(common):
        for x, y in zip(a[k], b[k], strict=True):
            per_case[i, index[x], index[y]] += 1
    point = float(_kappa_from_counts(per_case.sum(axis=0)[np.newaxis])[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(resamples, len(common)))
    kappas = _kappa_from_counts(per_case[idx].sum(axis=1))
    lo, hi = np.percentile(kappas, [2.5, 97.5])
    return Interval(mean=point, lo=float(min(lo, point)), hi=float(max(hi, point)), n=len(common))
```

`src/slop_academy/evals/judge.py`: the verdict-to-scores step moves out of `JudgeEvaluator`
into `verdict_scores()` so the re-judge produces rows of the same shape, and
`coverage_marks()` reads the per-point decisions back out of the `reasons.coverage` string
(`covered: <point>; missed: <point>; ...`) against the dataset's key points rather than
splitting on `; `, since a point can contain one. A judge that returns fewer checks than
there are points was already scored as if the missing ones were missed; the parser pads the
same way. The pairwise judge is a second agent on the same model:

```python
PAIR_RUBRIC = (
    "You are comparing two answers, A and B, from a documentation assistant to the same "
    "question. You see the question, the documentation excerpts the assistants were given, "
    "both answers and the key points a complete answer covers. Decide which answer states more "
    "of the key points while staying supported by the excerpts. A claim the excerpts do not "
    "support counts against an answer. Ignore length, formatting, confident tone and the order "
    "the answers are shown in; answer 'tie' when they cover the same points equally well. "
    "Return the winner and one or two sentences of reason."
)


class PairVerdict(BaseModel):
    winner: Literal["A", "B", "tie"]
    reason: str = Field(description="one or two sentences")


def pair_prompt(question, excerpts, answer_a, answer_b, key_points) -> str:
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(key_points, start=1)) or "(none)"
    return (
        f"Question:\n{question}\n\nExcerpts the assistants were given:\n{excerpts}\n\n"
        f"Answer A:\n{answer_a}\n\nAnswer B:\n{answer_b}\n\nKey points:\n{points}"
    )


def build_pair_judge_agent(model):
    return Agent(model, output_type=PairVerdict, instructions=PAIR_RUBRIC, retries=2)
```

`evals/datasets/golden-hard.yaml`: case `hr-09` asks how the judge turns its verdict into
scores, and named `JudgeEvaluator.evaluate` as the expected source. With the mapping moved
out, the class is small enough to be one chunk headed `JudgeEvaluator`, so the case now
expects `JudgeEvaluator` and `verdict_scores`
(`test_repo_sources_point_at_files_and_symbols_that_exist` caught it).

`src/slop_academy/evals/rejudge.py`: the three operations. Rebuilding the excerpts:

```python
class Excerpts:
    def __init__(self, rt: Runtime) -> None:
        self.rt = rt
        self._by_id: dict[str, Chunk] | None = None

    def for_row(self, row) -> tuple[list[RetrievedChunk], str]:
        ids = row.get("retrieved_ids")
        if ids is not None:
            if self._by_id is None:
                self._by_id = {c.id: c for c in self.rt.store.all_chunks()}
            missing = [i for i in ids if i not in self._by_id]
            if missing:
                raise JudgeError(f"{len(missing)} of {len(ids)} excerpts for {row['id']} are no longer in the index")
            return [RetrievedChunk(chunk=self._by_id[i], score=0.0, rank=r) for r, i in enumerate(ids, 1)], "stored"
        hits = self.rt.retriever.search(row["question"])
        same = [f"{h.chunk.source}:{h.chunk.locator}" for h in hits] == list(row.get("retrieved") or [])
        return hits, "retrieved" if same else "retrieved, differs"
```

Re-judging keeps every column but the two judge scores and their reasons, and
re-aggregates:

```python
def rejudge(result, rt, judge_model, judge_name, case_ids=None, limit=None, source_run=None):
    cases = golden_cases(result)  # the dataset the experiment record names, by case id
    rows = [r for r in result["cases"] if not case_ids or r["id"] in case_ids][: limit or None]
    agent = build_judge_agent(judge_model)
    ex = Excerpts(rt)
    out_rows, how = [], Counter()
    for row in rows:
        new = copy.deepcopy(row)
        new["scores"] = {k: v for k, v in row["scores"].items() if k not in ("faithfulness", "coverage")}
        reasons = {k: v for k, v in (row.get("reasons") or {}).items() if k not in ("faithfulness", "coverage")}
        new.pop("judge_error", None)
        case = cases.get(row["id"])
        if row.get("status") != "answered" or not row.get("answer") or case is None:
            out_rows.append(new)  # refusals and crashes are not judged; the row is kept as is
            continue
        try:
            hits, source = ex.for_row(row)
            how[source] += 1
            seen = EngineResult(engine=result["engine"], question=row["question"], status="answered",
                                answer=Answer(answer=row["answer"], citations=[], refused=False), retrieved=hits)
            run = agent.run_sync(judge_prompt(case.question, seen, case.key_points))
        except Exception as exc:
            new["judge_error"] = str(exc) if isinstance(exc, JudgeError) else str(judge_error(exc, judge_model))
        else:
            for key, scored in verdict_scores(run.output, case.key_points).items():
                new["scores"][key] = scored.value
                reasons[key] = scored.reason
        new["reasons"] = reasons
        out_rows.append(new)
    s = rt.settings
    return {**{k: v for k, v in result.items() if k not in ("cases", "summary", "experiment")},
            "judge_model": judge_name, "created": now(), "duration_s": ...,
            "rejudged_from": {"run": source_run, "created": result.get("created"), "judge_model": result.get("judge_model")},
            "excerpts": dict(how),
            "summary": aggregate(out_rows, resamples=s.bootstrap_resamples, seed=s.bootstrap_seed),
            "cases": out_rows}
```

Pairwise judging shows the judge the union of the two runs' excerpts and both answers, twice:

```python
_SHOWN_AB = {"A": "a", "B": "b", "tie": "tie"}  # the verdict when run A was shown first
_SHOWN_BA = {"A": "b", "B": "a", "tie": "tie"}  # and when run B was
_B_SCORE = {"a": 0.0, "tie": 0.5, "b": 1.0}

for cid in ids:  # shared case ids both runs answered
    context = format_context(union_of_excerpts(ra, rb))
    first = agent.run_sync(pair_prompt(q, context, ra["answer"], rb["answer"], key_points)).output
    swapped = agent.run_sync(pair_prompt(q, context, rb["answer"], ra["answer"], key_points)).output
    shown_ab, shown_ba = _SHOWN_AB[first.winner], _SHOWN_BA[swapped.winner]
    pairs.append({"id": cid, "shown_ab": shown_ab, "shown_ba": shown_ba,
                  "consistent": shown_ab == shown_ba,
                  "b_score": (_B_SCORE[shown_ab] + _B_SCORE[shown_ba]) / 2,
                  "coverage_a": ra["scores"].get("coverage"), "coverage_b": rb["scores"].get("coverage")})
```

The summary is `bootstrap_mean()` over `b_score` (the win rate), over `0/1` inconsistency
(the position bias), the count of inconsistent pairs that took the first-shown answer both
times versus the second-shown, `paired_bootstrap()` on the absolute `coverage` of the same
case ids, and "of the pairs with a consistent, non-tie winner whose absolute coverage
differs, how many does the pairwise winner agree with".

Agreement takes two raters as `({case id: [bool per key point]}, {case id: faithfulness})`,
from a report (`judge_marks()`) or a YAML file (`load_hand_labels()`, lab 04's format: per
case id, `faithfulness` on the 1-5 scale and `covered` as 1-based point numbers), and
returns the kappa with its interval, plain agreement, the two directions of disagreement,
the paired coverage and faithfulness biases, and the list of points the raters disagree on.

The three commands in `cli.py` are thin: load the run(s) with `load_eval_run`, run the VRAM
preflight with the judge standing in for the chat model (a judge-only command never loads the
engine's model), call the function, write a run directory (`write_run` for a re-judge, so
`./slop eval list` and `diff` see it; `pairwise-<stamp>/pairwise.json` for a pairwise
comparison), and record `rejudged_from` or the pair of run names in the experiment record.

Tests: `tests/test_stats.py` checks kappa against the textbook 2x2 table (0.40), perfect and
inverse agreement, and that the case-resampled interval excludes zero for a noisy-but-real
rater, contains it for a coin flip, and narrows with eight times the cases.
`tests/test_rejudge.py` runs the chain engine with fakes and a `TestModel` judge, re-judges
with a different `TestModel`, and checks that only `faithfulness` and `coverage` moved in
`diff_results()`; the retrieval fallback when `retrieved_ids` is missing; a judge failure
recorded as `judge_error` with the row kept; a content-reading `FunctionModel` pairwise judge
that is consistent across the swap and agrees with absolute coverage, next to a `TestModel`
that always says "A" and is therefore 100% inconsistent with all of it first-position
preference; agreement against a hand-label file with hand-computed kappa; and the
`agreement` command through `CliRunner`.

## Measurement

All runs are `chain` with the default local 4B model as both engine and judge, on the committed
golden set (258 cases; `-n` takes the first N, which are the LangChain and LangGraph questions).

```sh
./slop eval run -e chain -n 150 -x lab19-judge-n150 --note "absolute judge, local 4B, 150 cases"
./slop eval run -e chain -n 40 -x lab19-judge-n40 --note "same, 40 cases"
./slop eval run -e chain -n 10 -x lab19-judge-n10 --note "same, 10 cases"
```

### Interval width against n

From the 150-case run's `report.json`: `bootstrap_mean()` over the first n per-case values
(what a `-n` run is), the mean width over 200 random subsets of n cases from the same 150
(what the square-root rule assumes), and the rule itself, `width(150) * sqrt(150 / n)`. The
count is lower than n where the judge did not score a case (refusals, one judge error).

| metric | n | first n: mean [lo, hi] | width | random n: mean width | sqrt rule from 150 |
|---|---|---|---|---|---|
| coverage | 138 | 0.80 [0.75, 0.84] | 0.095 | 0.096 | 0.095 |
| coverage | 34 | 0.62 [0.50, 0.73] | 0.230 | 0.176 | 0.184 |
| coverage | 9 | 0.69 [0.46, 0.91] | 0.444 | 0.319 | 0.367 |
| faithfulness | 138 | 0.89 [0.86, 0.92] | 0.063 | 0.064 | 0.063 |
| faithfulness | 34 | 0.76 [0.68, 0.84] | 0.162 | 0.117 | 0.123 |
| faithfulness | 9 | 0.83 [0.67, 1.00] | 0.333 | 0.203 | 0.246 |
| citations_valid | 142 | 0.77 [0.70, 0.83] | 0.134 | 0.136 | 0.134 |
| citations_valid | 34 | 0.71 [0.56, 0.85] | 0.294 | 0.254 | 0.259 |
| hit@5 | 146 | 0.92 [0.88, 0.96] | 0.082 | 0.088 | 0.082 |
| hit@5 | 36 | 0.75 [0.61, 0.89] | 0.278 | 0.160 | 0.159 |
| hit@5 | 10 | 0.80 [0.50, 1.00] | 0.500 | 0.222 | 0.318 |

Two things to read off it. Random subsets follow the square-root rule closely at n = 40 and
run narrower than it at n = 10 (the percentile bootstrap under-covers on very small samples;
that is the rule being optimistic, not the judge being precise). The first-n columns do not
follow it: the first 40 golden cases score 0.62 on coverage against 0.80 for the full 150,
and 0.75 on hit@5 against 0.92, so they are the hard block of the set, with more spread and
wider brackets than a random 40. A `-n 40` run is not a sample of the golden set; it is a
fixed, harder subset, and its interval says so.

The real re-runs agree with the subsampled widths: the `-n 40` run gives coverage 0.57
[0.45, 0.69] (width 0.235) and faithfulness 0.76 [0.67, 0.84]; the `-n 10` run gives 0.73
[0.46, 0.94] (width 0.479) and 0.81 [0.59, 0.97].

### Run-to-run noise, measured with `slop eval diff`

The same engine, model, judge and settings, run twice, paired over the shared case ids. The
committed baseline (258) was `20261021-161835-chain-golden` (then `chain/golden/258` in
`evals/baseline.json`), the committed baseline (40) was the chain half of the `rebaseline`
comparison `compare-20261021-165910` (then `chain/golden/40`), and the n150, n40 and n10 runs are
the experiments `lab19-judge-n150`, `lab19-judge-n40` and `lab19-judge-n10`:

| comparison | shared | coverage | faithfulness | citations ok | flips | score moves |
|---|---|---|---|---|---|---|
| committed baseline (258) vs n150 run | 150 | -0.02 [-0.04, +0.00] | -0.01 [-0.03, -0.00], "worse" | -0.01 [-0.06, +0.04] | 19 | 26 coverage, 11 faithfulness |
| n150 run (first 40) vs n40 run | 40 | -0.06 [-0.11, -0.01], "worse" | -0.01 [-0.02, +0.00] | +0.03 [-0.12, +0.18] | 8 | 7 coverage, 1 faithfulness |
| committed baseline (40) vs n40 run | 40 | -0.04 [-0.11, +0.05] | +0.01 [+0.00, +0.02] | +0.00 [-0.12, +0.12] | 6 | 11 coverage, 1 faithfulness |
| n150 run (first 10) vs n10 run | 10 | -0.01 [-0.12, +0.09] | -0.06 [-0.12, +0.00] | -0.12 [-0.38, +0.00] | 2 | 2 coverage, 2 faithfulness |
| n40 run (first 10) vs n10 run | 10 | +0.03 [+0.00, +0.09] | -0.06 [-0.12, +0.00] | -0.12 [-0.38, +0.00] | 1 | 1 coverage, 2 faithfulness |

`hit@5`, `recall@5` and `MRR` are +0.00 [+0.00, +0.00] in every row: retrieval is
deterministic, so every move above is generation plus judge. Nothing changed between any two
runs in a row, and still two of the five comparisons earned a verdict. At n = 150 the paired
interval is tight enough that a 0.01 faithfulness drift just excludes zero; at n = 40 the
first-40-versus-rerun comparison moved coverage by 0.06 and called it worse. A 95% interval
is built to do this one time in twenty, and on 0-1 judge scores from a sampling model the
per-case noise is not the symmetric kind the bootstrap assumes between runs taken fifty
minutes apart.

So the number every other lab's verdict depends on: at n = 40 the paired coverage interval
has a half-width of about 0.05 to 0.08 (the three 40-case rows above), which is the smallest
consistent shift a diff can call "better", and run-to-run noise alone has produced a shift of
that size. Read a 40-case coverage verdict under 0.10 as "repeat the run", and a 10-case run
as a smoke test: its coverage bracket is half a point wide.

### Hand labels

Lab 04's fifteen hand-labelled cases are answers from the committed baseline's 258-case run
(`20261021-161835-chain-golden`), so the judge they calibrate is that run's.
`./slop eval agreement RUN --labels hand-labels.yaml` over the 50 key points:

| measure | judge vs hand labels |
|---|---|
| coverage: plain agreement per key point | 0.78 |
| coverage: Cohen's kappa [interval over cases] | 0.50 [0.18, 0.78] |
| judge covered, hand missed / judge missed, hand covered | 7 / 4 |
| coverage, hand minus judge (paired) | -0.05 [-0.17, +0.07] |
| faithfulness: exact agreement (1-5 levels) | 0.73 |
| faithfulness: kappa on the 1-5 levels | 0.57 [0.25, 0.89] |
| faithfulness: mean absolute difference | 0.08 [0.02, 0.17] |

A kappa of 0.50 is "moderate" on the usual scale, and its interval runs from "slight" to
"substantial": fifteen cases cannot say which. The direction is the one lab 04 saw by eye
(the judge gives points an answer does not state more often than it withholds points it
does), and the paired bias of -0.05 still straddles zero.

The same fifteen answers re-judged by the same judge (`./slop eval judge RUN --case ID ...`,
experiment `lab19-rejudge-hand15-retest`; that run predates `retrieved_ids`, so the excerpts
were retrieved again, and all 15 matched the stored locators) and compared with the labels
again:

| measure | original verdicts | re-judged, same judge | original vs re-judged |
|---|---|---|---|
| coverage: plain agreement | 0.78 | 0.86 | 0.92 |
| coverage: kappa [interval] | 0.50 [0.18, 0.78] | 0.68 [0.36, 0.91] | 0.80 [0.60, 1.00] |
| faithfulness: kappa on the levels | 0.57 [0.25, 0.89] | 0.67 [0.33, 1.00] | 0.88 [0.62, 1.00] |

Nothing changed but the judge's sampling, and its kappa against the hand labels moved by
0.18. That is the honest size of a 15-case calibration: one more run of the same judge can
move it from "moderate" to "substantial", and the two intervals overlap almost entirely.

### Test-retest: the judge against itself

The 40-case run re-judged twice by the same judge (`lab19-rejudge-n40-retest-1` and `-2`),
so the answers and excerpts are identical and only the judge's sampling differs. First the
diff the lab asks for, which is also the check that the re-judge did not touch anything else:

```sh
./slop eval judge 20261021-191253-chain-golden -x lab19-rejudge-n40-retest-1
./slop eval judge 20261021-191253-chain-golden -x lab19-rejudge-n40-retest-2
./slop eval diff 20261021-191253-chain-golden <retest-1 run>
```

| metric | n40 run | retest 1 | B minus A (paired) | verdict |
|---|---|---|---|---|
| citations_valid | 0.73 | 0.73 | 0.00 [0.00, 0.00] | no detectable difference |
| coverage | 0.57 | 0.61 | +0.05 [-0.00, +0.10] | no detectable difference |
| faithfulness | 0.76 | 0.77 | +0.01 [+0.00, +0.02] | no detectable difference |
| recall@5 | 0.71 | 0.71 | 0.00 [0.00, 0.00] | no detectable difference |
| mean_llm_calls | 1.62 | 1.62 | 0.00 [0.00, 0.00] | no detectable difference |

`recall@5`, `citations_valid`, `hit@5`, `MRR`, latency and `mean_llm_calls` are exactly
+0.00 with zero-width intervals, no case flipped status, and the only score moves are the
judge's: six coverage moves of 0.25 or more (lc-07, lc-11, lg-06, lg-07 twice over, pai-02,
pai-04) and one faithfulness move (adk-02). Retest 1 against retest 2: coverage -0.03 [-0.08,
+0.02], four coverage moves and one faithfulness move.

| pair | key points (cases) | coverage agreement | coverage kappa [interval] | faithfulness kappa |
|---|---|---|---|---|
| n40 verdicts vs retest 1 | 106 (33) | 0.93 | 0.86 [0.75, 0.96] | 0.95 [0.84, 1.00] |
| retest 1 vs retest 2 | 106 (33) | 0.95 | 0.90 [0.80, 0.98] | 0.95 [0.84, 1.00] |
| 15 hand-labelled cases, original vs re-judged | 50 (15) | 0.92 | 0.80 [0.60, 1.00] | 0.88 [0.62, 1.00] |

So the ceiling is a coverage kappa of about 0.85 to 0.90: the judge disagrees with itself on
5 to 7 key points in a hundred, and a judge-versus-hand kappa of 0.50 to 0.68 sits well under
it, which means a real share of the disagreement with the labels is systematic (the judge's
reading of "covered"), not noise. Note also the coverage drift on the first re-judge,
+0.05 with a lower bound at -0.00: five of the six moved points went from missed to covered,
and one more decision that way would have had a judge-only re-run called "better". The
excerpts were identical (the re-judge reports `{"stored": 33}`: every prompt was rebuilt
from the rows' `retrieved_ids`), so that drift is the judge alone.

### What pairing buys

The same per-case coverage values, once through `paired_bootstrap()` and once through
`unpaired_bootstrap()` as if the two runs were on different cases:

| comparison | cases | paired | unpaired |
|---|---|---|---|
| n40 run vs its re-judge | 33 | +0.05 [-0.00, +0.10] | +0.05 [-0.12, +0.21] |
| chain vs pydantic-ai, 40 cases | 31 | +0.06 [-0.02, +0.17] | +0.06 [-0.12, +0.24] |

Pairing makes the interval a third as wide when only the judge moved and half as wide
between two engines. Without it, no 40-case comparison in this lab could call anything.

### A second judge model

Not measured. A second judge has to fit the GPU budget alone, so the candidates were 3B
models: `llama3.2:3b` failed every verdict in a two-case smoke run, and `qwen2.5:3b`
(`num_ctx` 8192, fully on the GPU) failed 14 of the 15 hand-labelled cases with "no valid
verdict after retries"; both were removed again. `JudgeVerdict` is a nested list of
per-point checks returned through a tool call, and models of that size do not fill it
reliably. The pipeline for the comparison is all there; with a key it is one variable:

```sh
SLOP_JUDGE_MODEL=google:gemini-2.5-flash ./slop eval judge <n40 run> -x judge-n40-gemini
./slop eval diff <n40 run> <judge-n40-gemini run>
./slop eval agreement <retest-1 run> <judge-n40-gemini run>
./slop eval agreement 20261021-161835-chain-golden --labels hand-labels.yaml  # and the gemini re-judge of those 15
```

Read the judge-versus-judge kappa against the 0.86 to 0.90 test-retest ceiling above: a
second judge at 0.85 is as close as the 4B judge is to itself; one at 0.60 is a different
rubric reading, and the hand labels decide which one to trust.

### Pairwise against absolute

The 40-case `chain` run against a 40-case `pydantic-ai` run of the same golden cases (lab
10's), 31 shared case ids both engines answered, each pair judged twice with the order
swapped (62 verdicts, experiment `lab19-pairwise-chain-vs-pai`):

```sh
./slop eval pairwise 20261021-191253-chain-golden 20261021-174856-pydantic-ai-golden -x lab19-pairwise-chain-vs-pai
```

| measure | value |
|---|---|
| `pydantic-ai` win rate (win 1, tie 0.5, both orders) | 0.58 [0.44, 0.71] |
| consistent pairs: chain wins / pydantic-ai wins / ties | 8 / 13 / 0 |
| inconsistent between orders (position bias) | 0.32 [0.16, 0.48] |
| of the inconsistent: took the first shown / the second shown | 4 / 6 |
| absolute coverage, pydantic-ai minus chain (paired) | +0.06 [-0.02, +0.17], no detectable difference |
| pairwise winner agrees with absolute coverage | 4 of 7 decided pairs |

The two methods agree on the headline (a slight lean to `pydantic-ai` that neither can
separate from zero) and on almost nothing else. A third of the pairs change winner when the
answers swap places, with no strong lean to either slot (4 first, 6 second), so it is not a
simple first-position bias but plain instability: the verdict depends on the order. The
judge never said "tie" in 62 verdicts, while the absolute scores are tied on 20 of the 31
pairs; a pairwise judge forced to choose manufactures a winner, and averaging the two orders
is what turns those into the 0.5 they should be. Where both methods pick a winner, they
agree on 4 of 7, which is a coin flip at that count.

So the rule for this judge: never trust a single-order pairwise verdict, report the
inconsistency rate next to any win rate, and at 31 pairs the win rate's interval is as wide
as the absolute paired interval, so pairwise buys nothing here except a second opinion that
needs its own calibration.

## Gotchas

- `llama3.2:3b` and `qwen2.5:3b` cannot fill `JudgeVerdict` through tool-call output; the
  failure is "Exceeded maximum output retries", recorded per case as `judge_error`, and a
  summary built from the one case that did score looks like a real number (coverage kappa
  0.00 on 4 points). The re-judge prints how many cases the judge failed on; treat more than
  a handful as "no judge", not as a score.
- A row's `retrieved` locators are not unique (`path` repeats for every chunk of a markdown
  file), so they cannot rebuild the prompt the judge saw. Use `retrieved_ids`; older runs
  without them fall back to retrieving again and say whether the locators matched.
- Moving code between functions moves the code chunker's headings. A refactor of `judge.py`
  broke a golden-hard case whose expected source was a method heading; run
  `tests/test_golden_hard.py` after any refactor of code the hard set cites.
- `-n` takes the first N cases, and the first 40 are the hardest block of the golden set
  (coverage 0.62 against 0.80 over 150). Width-against-n has to be read on random subsets;
  the first-N brackets mix the sample size with a harder sample.
- Run-to-run noise earns verdicts. Two of five same-config comparisons were called "worse",
  and a judge-only re-run stopped one key point short of "better". One 40-case run is a
  draft.
- The judge sometimes returns fewer coverage checks than there are key points; the
  original scorer counts the missing ones as missed, and the agreement parser has to pad
  the same way or a kappa compares lists of different lengths.
- Kappa and agreement go through the cases both raters scored. Refusals and judge errors
  drop out silently unless the table prints the counts, which is why every agreement run
  starts with "key points: N over M cases".

## What to try next

- Ask small judges for `NativeOutput` (JSON schema in the request) instead of a tool call,
  or flatten `JudgeVerdict` to a list of point numbers, and see whether a 3B model becomes a
  usable second judge.
- Hand-label 40 cases rather than 15: the judge-versus-hand kappa interval is 0.6 wide at
  15 and is the number the whole rubric rests on.
- The stretch goal: an ensemble of three verdicts per case (the 4B judge at two temperatures
  plus one with the key points shuffled), majority vote per point, and its kappa against the
  labels next to the single judge's; test-retest already says how much room there is.
- Pairwise with the answers' lengths recorded, to separate verbosity bias from position
  bias in the inconsistent pairs.

## Changelog

- 2026-10-22: named the baseline runs and experiments behind the run-to-run noise table and
  the hand-label comparison.
- 2026-10-22: cited the module under `src/slop_academy/evals/` by its full path; a bare
  `evals/` is the datasets directory at the top of the repository.
- 2026-10-23: the baselines were re-recorded, so the baseline entry named here now holds a newer
  run; the comparison still stands against the run it names.
