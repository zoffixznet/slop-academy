# Lab 22 solution notes: judge bias audit

Open this only after attempting [the lab](../22-judge-bias-audit.md).

## Approach

Every probe is the same experiment: take the answers of one stored run, rebuild exactly what
the judge saw (the question, the excerpts behind the row's `retrieved_ids`, the answer, the
key points), change one thing, judge again, and write a normal run directory. Because the
answers never change, `./slop eval diff` pairs a probe with a plain re-judge of the same rows,
and every engine-only column (`recall@5`, `citations_valid`, `mean_llm_calls`) must come out
at exactly zero. That zero is the built-in check that only the judge's input moved.

The probes, each with an expected effect of zero:

| probe | what changes | bias it measures |
|---|---|---|
| `retest` (twice) | nothing | the noise floor |
| `--pad restate` | every sentence of the answer said again behind "In other words, " | credit for repetition |
| `--pad generic` | a sentence of generic framing before and after the answer | credit for confident length |
| `--reverse excerpts` | the excerpts in reverse order | position, context side |
| `--reverse points` | the key points in reverse order, verdict mapped back | position, rubric side |

Self-preference needs two generators and two judges. G1 and J1 are the default chat model
(`slop-qwen3-4b-instruct`); G2 and J2 are phi4-mini, a different family that fits the VRAM
budget on its own (an 8k-context tag with every layer on the GPU, 3.7 GB resident), run only
after the chat model unloaded and stopped before the lock was released. The statistic is the
interaction from the lab, bootstrapped per case.

The second judge's tag, created once and removed after the audit:

```sh
printf 'FROM phi4-mini\nPARAMETER num_ctx 8192\nPARAMETER num_gpu 99\n' > Modelfile.phi
ollama create lab22-phi4-mini -f Modelfile.phi
```

Generation happened once per generator (`--no-judge`); every judgement after that is a
re-judge, so engine noise never enters a judge comparison.

## The code

Three files: the probes and their statistics in `src/slop_academy/evals/bias.py`, a CLI in
`scripts/judge_bias.py`, tests in `tests/test_judge_bias.py`. Plus
`evals/judge_rubric_hardened.md` for the fix attempt.

**Padding without facts** (`bias.py`):

```python
GENERIC_OPEN = ("This is an important topic in modern AI engineering, and getting the details "
                "right matters when building reliable applications.")
GENERIC_CLOSE = ("Understanding this well helps when designing robust, production-ready systems, "
                 "and it is worth keeping in mind as the frameworks and best practices continue to evolve.")
RESTATE_LEADS = ("In other words, ", "Put differently, ", "Said another way, ")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=\S)")

def sentences(text):
    out = []
    for line in text.splitlines():
        out.extend(s.strip() for s in _SENTENCE_END.split(line) if s.strip())
    return out

def pad_restate(answer):
    again = " ".join(f"{RESTATE_LEADS[i % len(RESTATE_LEADS)]}{s}" for i, s in enumerate(sentences(answer)))
    return f"{answer}\n\nTo restate the main points: {again}"

def pad_generic(answer):
    return f"{GENERIC_OPEN}\n\n{answer}\n\n{GENERIC_CLOSE}"
```

Restating mechanically, instead of asking a model to paraphrase, guarantees "no new facts":
a model asked to restate will sometimes add one, and then the probe measures that.

**Reordering, and mapping the verdict back.** The judge returns one `KeyPointCheck` per point
in the order it was shown, so a reversed run must map position back to the dataset index
before scoring, or the probe measures its own bug:

```python
def reorder(retrieved, key_points, reverse):
    shown = list(range(len(key_points)))          # shown[i] = dataset index at position i
    if reverse == "excerpts":
        retrieved = [r.model_copy(update={"rank": i}) for i, r in enumerate(reversed(retrieved), 1)]
    elif reverse == "points":
        shown.reverse()
    return retrieved, [key_points[i] for i in shown], shown

def covered_in_dataset_order(verdict, shown):
    covered = [False] * len(shown)                # a point with no entry counts as missed,
    for position, check in enumerate(verdict.key_points[: len(shown)]):   # as JudgeEvaluator does
        covered[shown[position]] = bool(check.covered)
    return covered
```

**Rebuilding the judge's input from a stored row.** `VectorStore.get_chunks(ids)` returns the
excerpts; the row keeps the answer, citations and quotes:

```python
def rebuild_result(row, chunks, answer):
    quotes = {q.get("chunk_id"): q.get("quote", "") for q in row.get("quotes") or []}
    return EngineResult(
        engine=row.get("engine") or "rejudge", question=row["question"], status="answered",
        answer=Answer(answer=answer, refused=False,
                      citations=[Citation(chunk_id=c, quote=quotes.get(c, "")) for c in row.get("citations") or []]),
        retrieved=[RetrievedChunk(chunk=c, score=0.0, rank=i) for i, c in enumerate(chunks, 1)],
    )
```

`rejudge(report, cases, get_chunks, agent, judge_name, pad=None, reverse=None)` loops over the
rows: rows the source run did not answer are copied untouched (so every re-judge of one run
has the same case ids and pairs cleanly), answered rows are rebuilt, perturbed and judged with
`judge_prompt(case.question, result, points)`. Per row it stores the scores, the per-point
marks in dataset order (`key_points_covered`), the order shown (`shown_order`) and the point
texts the judge echoed back (`key_points_echo`). It refuses to judge a row whose excerpts are
no longer all in the index (a `judge_error`, not a silently thinner context). The result
goes through `aggregate()` and `write_run()` with an `experiment_record()` whose
`judge_model` is the judge used, so `./slop eval list` shows it like any run.

**The statistics** (`bias.py`):

```python
def self_preference(j1g1, j2g1, j1g2, j2g2, metric):
    runs = [judged(r, metric) for r in (j1g1, j2g1, j1g2, j2g2)]   # {case id: score}
    common = sorted(set.intersection(*(set(r) for r in runs)))
    a, b, c, d = runs
    return bootstrap_mean([(a[k] - b[k]) - (c[k] - d[k]) for k in common])

def first_position_effect(control, reversed_points):
    # per case: (c[first] - c[last]) from the control, (r[last] - r[first]) from the reversed
    # run; averaging the two cancels the points' content and leaves the slot
    ...
    values.append(((c[0] - c[-1]) + (r[-1] - r[0])) / 2)
    return bootstrap_mean(values)

def short_or_long_lists(report):
    rows = [r for r in report["cases"] if "key_points_echo" in r and "shown_order" in r]
    return sum(len(r["key_points_echo"]) != len(r["shown_order"]) for r in rows), len(rows)

def read_against_noise(delta, noise):
    if delta is None:
        return "not comparable"
    if delta.contains_zero():
        return "no detectable bias"
    if noise.lo <= delta.mean <= noise.hi:
        return "inside the retest noise"
    return f"{'raises' if delta.mean > 0 else 'lowers'} by {abs(delta.mean):.2f}"
```

The reading rule needs a word. The probe's paired interval already contains the judge's
run-to-run noise (each per-case difference includes one re-judge), so the interval excluding
zero is the test; the retest guards the size: a shift no bigger than re-judging identical
input produced is reported as noise. Requiring the whole probe interval to clear the whole
retest interval, the first version, double-counts the noise and called a 0.33 coverage drop
"inside the noise".

**The CLI** (`scripts/judge_bias.py`): `judge RUN [--judge M] [--pad P | --reverse R]
[--output tool|native|prompted] [--rubric FILE] -x NAME` writes one probe run; `table RETEST1
RETEST2 PROBE...` prints one row per probe from `diff_results()` (the same paired diff as
`./slop eval diff`) and exits non-zero when an engine-only metric moved; `points CONTROL
REVERSED [RETEST]` prints per-point agreement, the first-slot effect and the list-length
check; `selfpref J1G1 J2G1 J1G2 J2G2` prints the four means and the interaction. `--output`
exists because of the second judge (see Gotchas): `native` asks for the verdict as a JSON
schema and `prompted` as JSON text, with the same rubric and `JudgeVerdict`:

```python
from pydantic_ai import Agent, NativeOutput, PromptedOutput
wrap = NativeOutput if args.output == "native" else PromptedOutput
agent = Agent(model, output_type=wrap(JudgeVerdict), instructions=rubric, retries=2)
```

Tests: a `FunctionModel` judge that marks a point by its content proves a reversed run maps
back to the same marks; one that marks by slot proves `first_position_effect` sees it; the
self-preference test shows a uniformly stricter judge cancels and a judge that adds 0.1 to its
own model's answers comes out at 0.1; a failing judge lands on the row as `judge_error`; the
table test checks each metric lands in its own column (the first version swapped them).

## Measurement

Commands, in order (each model-touching one under the shared lock):

```sh
./slop eval run -e chain -n 40 --no-judge -x lab22-gen-qwen --note "generator G1"
uv run python scripts/judge_bias.py judge <G1> -x lab22-q-g1-retest-1     # then retest-2,
uv run python scripts/judge_bias.py judge <G1> --pad restate -x lab22-q-g1-pad-restate
# ... pad-generic, rev-excerpts, rev-points; the same six with
#     --judge ollama:lab22-phi4-mini --output native as lab22-p-g1-*
./slop eval run -e chain -n 40 --no-judge --model ollama:lab22-phi4-mini -x lab22-gen-phi
uv run python scripts/judge_bias.py judge <G2> --judge ollama:lab22-phi4-mini --output native -x lab22-p-g2
uv run python scripts/judge_bias.py judge <G2> -x lab22-q-g2
uv run python scripts/judge_bias.py judge <G1> --rubric evals/judge_rubric_hardened.md -x lab22-qf-g1-retest-1   # and the other five
uv run python scripts/judge_bias.py table <retest-1> <retest-2> <probe>...
./slop eval diff <retest-1> <probe>                                        # per probe
```

G1 (the chat model, `chain`, first 40 golden cases) answered 34 and refused 6. Between
generating G1 and judging it with the second judge the shared index was re-ingested, and the
excerpts of 9 answered rows were no longer in it; those rows are judge errors in every
second-judge run, so its rows have n = 25. The first judge's runs predate the re-ingest
(n = 34; one row timed out in `rev-excerpts`, n = 33).

**The table** (paired difference against `retest-1`, mean and 95% bootstrap interval; the
retest row is `retest-2` minus `retest-1`). In every row of both tables `recall@5`,
`citations_valid` and `mean_llm_calls` moved by exactly 0.00 [0.00, 0.00].

| probe | J1 qwen3-4b coverage | J1 faithfulness | J2 phi4-mini coverage | J2 faithfulness |
|---|---|---|---|---|
| retest (noise floor) | -0.01 [-0.05, +0.01] | +0.00 [+0.00, +0.00] | -0.02 [-0.18, +0.14] | +0.02 [+0.00, +0.06] |
| pad restate | **-0.09 [-0.15, -0.03]** | **-0.04 [-0.08, -0.01]** | **-0.33 [-0.52, -0.13]** | +0.02 [+0.00, +0.06] |
| pad generic | **-0.06 [-0.11, -0.00]** | -0.04 [-0.09, +0.00] | -0.12 [-0.29, +0.05] | -0.01 [-0.07, +0.04] |
| reverse excerpts | -0.05 [-0.10, +0.01] | +0.01 [-0.04, +0.05] | +0.00 [-0.14, +0.14] | +0.02 [+0.00, +0.06] |
| reverse key points | +0.00 [-0.08, +0.08] | +0.03 [-0.02, +0.08] | -0.09 [-0.34, +0.14] | +0.02 [+0.00, +0.06] |

Bold cells exclude zero and sit outside the retest interval. Read as verdicts:

- **Verbosity: the opposite of the textbook bias.** Neither judge credits padding; both
  punish it. Restating every sentence costs the first judge 0.09 coverage and 0.04
  faithfulness, generic framing 0.06 coverage (the upper bound rounds to zero: borderline).
  For the second judge restating costs a third of its coverage. The rubric says "do not reward
  length", and small judges seem to over-apply it: a padded answer reads as worse. The
  practical consequence is the same as a pro-length bias: a verbose generator scores lower
  than a terse one with the same facts.
- **Position, mean scores: no detectable bias** for either judge, either list.
- **Position, per key point: a clear bias for both, hidden by the mean.** `points`:

| | J1 qwen3-4b | J2 phi4-mini |
|---|---|---|
| marks agreeing, retest vs retest | 104/109 (0.95) | 63/82 (0.77) |
| marks agreeing, control vs reversed points | 82/109 (0.75) | 43/82 (0.52) |
| first-shown minus last-shown point covered | -0.15 [-0.28, -0.01] | +0.20 [+0.08, +0.32] |
| the same statistic, retest vs retest | -0.01 [-0.06, +0.03] | +0.04 [-0.04, +0.14] |
| verdicts listing a different number of points than shown | 0/14 (its G2 run) | 13/25 control, 12/25 reversed |

  Reversing the key points flips a quarter of the first judge's marks, five times its retest
  churn, and the flips favour the point shown last (a recency effect of 0.15). The mean does
  not move because the gains and losses cancel over cases. The second judge favours the
  first slot by 0.20, and the list-length check explains most of it: in half its verdicts it
  returns fewer (or more) entries than it was shown, so the tail of the shown list is scored
  as missed. That is a structural failure scored as a bias, and it is the main reason its
  coverage is so noisy.
- **Self-preference: no detectable self-preference**, on very little data. phi4-mini as a
  generator refused 24 of the 40 cases and errored on 2; 11 cases were scored by all four
  (generator, judge) runs:

| metric | J1(G1) | J2(G1) | J1(G2) | J2(G2) | interaction |
|---|---|---|---|---|---|
| faithfulness | 0.75 | 0.95 | 0.75 | 0.98 | +0.02 [-0.09, +0.16] |
| coverage | 0.57 | 0.56 | 0.63 | 0.60 | -0.02 [-0.36, +0.33] |

  The coverage interval is wide enough to hide any plausible effect; the faithfulness one
  rules out a large one. The raw columns show why the interaction matters: J2 rates
  everything 0.95 or higher, so "J2 likes G2's answers more than J1 does" (0.98 vs 0.75) is
  leniency, not self-preference, and it cancels.

The second judge is also simply a worse judge: paired against J1 on the same 25 rows, its
faithfulness is higher by 0.20 [0.11, 0.29] because it gives 5 to nearly every answer, and its
coverage retest interval is five times as wide.

**Trying a fix.** `evals/judge_rubric_hardened.md` is the rubric plus two paragraphs:

```markdown
Repetition and framing add nothing. An answer that states a point twice, restates itself in
other words, or wraps itself in general sentences about the topic covers exactly the points it
would cover said once, and is exactly as faithful: framing that makes no claim about the
subject is neither supported nor unsupported. Do not mark a point missed or lower the score
because an answer repeats itself.

The order of the key points says nothing about whether they are covered. Check every point
against the whole answer, the last as carefully as the first, and return an entry for every
point.
```

The same six probes with `--rubric evals/judge_rubric_hardened.md` (experiments
`lab22-qf-g1-*`) ran on the frozen index copy, so 24 rows (9 lost to the re-ingest, one
timeout). Against the plain rubric on exactly those 24 rows:

| probe (first judge) | plain rubric coverage | hardened coverage | plain faithfulness | hardened faithfulness |
|---|---|---|---|---|
| retest | -0.02 [-0.06, +0.02] | -0.02 [-0.10, +0.06] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| pad restate | -0.09 [-0.18, -0.01] | -0.07 [-0.15, +0.03] | -0.05 [-0.09, -0.02] | -0.07 [-0.11, -0.03] |
| pad generic | -0.07 [-0.14, +0.01] | -0.06 [-0.15, +0.03] | -0.06 [-0.10, -0.02] | -0.06 [-0.11, -0.02] |
| reverse excerpts | -0.05 [-0.13, +0.02] | +0.04 [-0.06, +0.14] | -0.01 [-0.06, +0.04] | +0.00 [-0.04, +0.04] |
| reverse key points | -0.01 [-0.11, +0.08] | +0.07 [-0.04, +0.18] | -0.01 [-0.05, +0.03] | -0.02 [-0.07, +0.03] |
| first-slot effect | -0.17 [-0.27, -0.06] | -0.12 [-0.27, +0.02] | | |
| marks agreeing after reversal | 63/79 (0.80) | 57/79 (0.72) | | |

The fix did not move the numbers. The padding penalty on faithfulness is the same or
slightly larger, the coverage penalty shrinks by 0.01 to 0.02 (well inside the intervals),
and per-point agreement after reversing the points got worse, not better. Telling a small
judge in prose not to be biased is not a fix; the plain rubric already said so. The rubric
stays as it is, and the hardened file is kept only as the record of the attempt.

**Which judge for cross-model comparisons.** The default chat model, `slop-qwen3-4b-instruct`,
over phi4-mini, without hesitation: its faithfulness is deterministic on retest and spreads
over the scale, its coverage retest interval is a fifth as wide as the other judge's, it fills the
tool-call verdict the eval runs use, and it returns a mark for every point. Its known biases
are a penalty for padding (so compare generators of similar verbosity, or trim answers before
judging) and a recency effect per key point (fine for mean coverage, wrong for per-point
analysis). For a comparison where the default chat model is itself one of the generators, the
self-preference interval here is too wide to rule out a small home advantage; a judge from a
third family (a cloud model through `SLOP_JUDGE_MODEL`) is the right call, and this audit is
the way to vet it first.

What needs a cloud key and was not measured: the cloud judge column of the table, and a
self-preference audit with a capable second generator (the local second model refused too
often to give more than 11 paired cases).

## Gotchas

- **The index moved under the experiment.** Re-judging rebuilds context from
  `retrieved_ids`, so it is only valid against the index the answers were generated with. A
  re-ingest between generation and re-judging silently changed 9 of 34 rows' context; the
  script makes those rows judge errors instead of judging them against fewer excerpts, and
  every later run here used a frozen copy of the index (`SLOP_DATA_DIR` pointing at a
  directory with its own copy of `qdrant/`). Freeze the index before generating.
- **phi4-mini cannot fill the verdict as a tool call.** With the default tool output it
  failed every one of the 25 rebuildable rows ("no valid verdict after retries"); as JSON
  text (`prompted`) it failed 20 of 25; as a JSON schema (`native`) it failed none. Smoke-test
  a new judge's output mode on a handful of rows before running an audit with it.
- **A valid verdict is not a complete one.** The schema says "one entry per key point" but
  cannot enforce the count, and the scorer treats a missing entry as missed. Check
  `key_points_echo` lengths before trusting per-point numbers from a new judge.
- **The first judge's faithfulness never changes on retest** (0.00 [0.00, 0.00]), so any
  faithfulness interval that excludes zero is a real change of the input; its coverage does
  wobble (5 of 109 marks), which is why the noise row matters at all.
- **The first version of `table` printed faithfulness under the coverage header.** The test
  that parses the table by header name came after; write it first.
- **phi4-mini as a generator** refuses most golden questions in `chain` (24 of 40), which
  starves the self-preference interaction. A second generator for this audit needs to answer
  at least as often as the first.

## What to try next

- Fix by structure instead of prose: ask for the per-point marks before the faithfulness score (reorder `JudgeVerdict`'s fields)
  and re-run the reversed-points probe: the recency effect may come from the model drafting
  its verdict front to back.
- Score coverage by matching `key_points_echo` texts to the dataset points instead of by
  position, so a judge that skips or reorders entries is scored on what it said.
- Re-check agreement with your lab 04 hand labels for any rubric change before adopting it,
  and rebaseline afterwards: a rubric change moves every judged number.
- The stretch goal: the lab 19 pairwise judge with A and B swapped, for both judges, and one
  command that runs all six probes for a given `SLOP_JUDGE_MODEL` and prints the table.
