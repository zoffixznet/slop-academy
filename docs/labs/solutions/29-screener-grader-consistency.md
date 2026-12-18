# Lab 29 solution notes: screener grader consistency

Open this only after attempting [the lab](../29-screener-grader-consistency.md).

## Approach

The question is not "is the grader right" (that needs hand labels, lab 19) but "does the
grader give the same answer the same score, and does the score move for the right reasons".
That only needs answers whose order is known in advance, regraded many times.

1. Two scripted sessions of four questions each, one pinned to `technical` and one to
   `design`, both at `intermediate`, give eight graded turns with their questions, rubrics
   and documents (`graded_turns()`). The answers typed into those sessions do not matter.
2. Each turn gets an answer ladder: strong, partial, weak, off-topic, empty. The lab
   suggests the grader's own `model_answer` as the strong answer, and that failed (see
   Gotchas), so the strong and partial answers are written by the chat model from the
   rubric: the strong one is told to cover every rubric point, the partial one every point
   but the middle one, which it is told to leave out. That makes the point the partial
   answer misses known exactly. The weak answer is a fixed "it depends on the trade-offs"
   one-liner, the off-topic one a fixed paragraph about PostgreSQL autovacuum, the empty
   one the empty string. The ladder is written once and saved, so every regrading run grades
   the same text.
3. Every (turn, answer) is graded 5 times at each of the three levels under the style it was
   asked in, plus a 6th repeat at `intermediate` (for the median-of-three stretch). Then 6
   repeats at temperature 0 at `intermediate`, and 3 repeats of strong, partial and weak
   under both `technical` and `design`. That is 1,024 grades, one JSON line each.
4. The statistics are computed over "items" (a turn, an answer, a grading style and a
   level) and bootstrapped over turns, not over grades: the 15 items of one turn share a
   question and a rubric, so treating 640 grades as 640 independent observations would give
   intervals that are far too narrow.

The stretch goal is measured offline. A score derived from the covered rubric points needs
no extra model call, so its agreement can be computed from the same grades; median of three
is computed from repeats 1-3 against repeats 4-6. The winner is then wired into the grader as
an opt-in setting.

## The code

Four pieces: the statistics and the ladder in
`src/slop_academy/screener/consistency.py`, `scripts/lab29_regrade.py` (grades to JSONL),
`scripts/lab29_stats.py` (JSONL to tables), and the opt-in capped score in
`screener/graph.py`. Tests: `tests/test_grader_consistency.py`.

The ladder prompt. The partial answer is written with the point named and forbidden, rather
than cut out of the strong answer sentence by sentence, because a sentence cut never removes
exactly one rubric point:

```python
def ladder_prompt(question: str, points: Sequence[str], skip: int | None = None) -> str:
    keep = [p for i, p in enumerate(points, start=1) if i != skip]
    lines = "\n".join(f"- {p}" for p in keep)
    text = (
        "You are a strong candidate in a technical screening interview. Answer the question "
        "below in 4 to 8 sentences of plain prose, using the documents. Make sure the answer "
        f"covers each of these points:\n{lines}\n"
    )
    if skip is not None:
        text += f"Do not mention or hint at this point at all: {points[skip - 1]}\n"
    return text + f"\nQuestion: {question}"

def skipped_point(points) -> int:
    return (len(points) + 1) // 2   # the middle point
```

The regrading script sends the prompt plus the turn's documents
(`_format_context(turn.retrieved)`, the same block the grader sees) as one `HumanMessage`, saves the strong and
partial text per turn in a ladder JSON file, and then loops turn x style x level x answer x
repeat, calling `grade_answer()` and appending one line per grade. Lines already in the
output file are skipped, so a run can be stopped and resumed, and `--repeats 6` on an
existing 5-repeat file grades only the sixth repeat:

```python
outcome = grade_answer(chat, turn.question, turn.retrieved, answer, topic=turn.topic,
                       style=style, difficulty=level, score_rule=settings.screener_score)
row |= {"temperature": settings.temperature, "rubric_size": len(points),
        "dropped_point": dropped, "score": outcome.grade.score,
        "covered": outcome.grade.covered, "missed": outcome.grade.missed,
        "llm_calls": outcome.llm_calls}
out.write(json.dumps(row) + "\n"); out.flush()
```

Krippendorff's alpha with the interval metric, for any number of repeats per item, using
the identity that the sum of squared differences over ordered pairs is
`2 * (m * sum(v^2) - sum(v)^2)`:

```python
def krippendorff_alpha(units):
    units = [np.asarray(u, dtype=float) for u in units if len(u) >= 2]
    if not units:
        return None
    n = sum(len(u) for u in units)
    observed = sum(2 * (len(u) * (u**2).sum() - u.sum() ** 2) / (len(u) - 1) for u in units) / n
    values = np.concatenate(units)
    expected = 2 * (n * (values**2).sum() - values.sum() ** 2) / (n * (n - 1))
    return 1.0 if expected <= 1e-12 else float(1.0 - observed / expected)
```

Quadratic-weighted kappa between repeat 1 and repeat 2 (weights `(i - j)^2 / 25` over the six
score levels, `1 - sum(W * observed) / sum(W * expected)`), a Spearman rank correlation with
average ranks for ties (numpy only; scipy is not a dependency), and a cluster bootstrap that
resamples whole turns and recomputes the statistic on everything they contain:

```python
def cluster_bootstrap(clusters, statistic, resamples=2000, seed=0, confidence=0.95):
    keys = list(clusters)
    point = statistic([item for k in keys for item in clusters[k]])
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(resamples):
        pick = rng.integers(0, len(keys), size=len(keys))
        value = statistic([item for i in pick for item in clusters[keys[i]]])
        if value is not None:
            stats.append(value)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return Interval(mean=point, lo=min(lo, point), hi=max(hi, point), n=len(keys))
```

The noise floor: two topic means over `n` answers each differ by noise with standard error
`s * sqrt(2 / n)`, so a one-point change is outside the noise when `n >= 2 * (1.96 * s)^2`
(`answers_needed()`).

The grader change, opt-in (`SLOP_SCREENER_SCORE=capped`; the default `model` is the control):

```python
# config.py
screener_score: Literal["model", "capped"] = "model"

# screener/consistency.py
def coverage_score(covered: int, rubric_size: int) -> int:
    return int(np.floor(5 * covered / rubric_size + 0.5)) if rubric_size > 0 else 0

# grade_answer(), after _tidy_grade(); the grade node passes settings.screener_score
if score_rule == "capped":
    cap = coverage_score(len(grade_obj.covered), len(question.rubric))
    if grade_obj.score > cap:
        grade_obj = grade_obj.model_copy(update={"score": cap})
```

Tests use the fake structured chat from `test_screener.py`: the statistics against hand
values (alpha 0.7 for `[[1, 2], [3, 4]]`, the textbook 2x2 table where weighted and plain
kappa are both 0.40, Spearman with ties), the regrade script end to end on a scripted session
(one line per grade, resume grades only the missing repeat, the ladder file), the stats
script on synthetic grades, and the capped rule (a 5 with one of four points covered becomes
a 1; the default leaves it at 5; the setting reaches the grade node).

## Measurement

This is not an eval metric, so there is no `./slop eval run` or `./slop eval diff` to pair against;
the measurement is the regrade set above. Eight turns: four `technical` (rag twice,
guardrails, multi-agent) and four `design` (adk, evals, langchain, mcp), each asked at
`intermediate`, rubrics of five points, the default local chat model as both ladder writer and
grader. Intervals are 95% cluster-bootstrap intervals over the eight turns, so they are wide:
eight questions is the honest sample size here, not 640.

```sh
export SLOP_DATA_DIR=<a copy of the data directory>
./slop screener -q 4 --answers-file answers.txt -s technical -d intermediate --json
./slop screener -q 4 --answers-file answers.txt -s design -d intermediate --json
uv run python scripts/lab29_regrade.py A B --ladder ladder.json --repeats 5 \
    --levels basic,intermediate,advanced --out grades.jsonl
uv run python scripts/lab29_regrade.py A B --ladder ladder.json --repeats 6 \
    --levels intermediate --out grades.jsonl
SLOP_TEMPERATURE=0 uv run python scripts/lab29_regrade.py A B --ladder ladder.json \
    --repeats 6 --out grades-t0.jsonl
uv run python scripts/lab29_regrade.py A B --ladder ladder.json --repeats 3 \
    --styles technical,design --kinds strong,partial,weak --out styles.jsonl
uv run python scripts/lab29_stats.py grades.jsonl grades-t0.jsonl styles.jsonl
```

### Test-retest

| grades | items | pooled SD | exact | within one | weighted kappa r1-r2 | alpha, all repeats |
|---|---|---|---|---|---|---|
| T 0.1, all answers, all levels | 120 | 0.70 | 0.89 | 0.95 | 0.92 [0.86, 0.97] | 0.91 [0.82, 0.98] |
| T 0.1, strong and partial only | 48 | 0.27 | 0.87 | 1.00 | 0.52 [0.21, 0.84] | 0.68 [0.38, 0.91] |
| T 0.1, intermediate only | 40 | 0.60 | 0.93 | 0.96 | 0.93 [0.81, 1.00] | 0.94 [0.85, 1.00] |
| T 0, intermediate | 40 | 0.46 | 0.98 | 0.98 | 0.89 [0.74, 1.00] | 0.96 [0.91, 1.00] |
| T 0, strong and partial only | 16 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Per rubric point (`covered`): at 0.1, 29 of 600 (item, point) units (5%) flip between covered
and missed across repeats, alpha 0.96 [0.93, 0.99]; at 0, none of 200 flip.

Per answer at 0.1, own level: strong 4.92 (SD 0.18), partial 4.50 (0.30), weak 0.21 (1.02),
off-topic 0.00 (0.00), empty 0.15 (0.78). The noise is not where you would look for it: the
good answers are graded steadily, and the variance lives in the junk answers, which mostly get
a 0 and now and then a 2 or a 5. Temperature 0 removes most of the variance and leaves exactly
two of 40 items unstable, both the weak one-liner on a design question, flipping between 0 and
5: `[0, 5, 5, 5, 5, 5]` on one turn, `[5, 0, 0, 0, 0, 0]` on another. At temperature 0 that
"it depends on the trade-offs" sentence scored 5 with zero of five rubric points covered in
five of six grades.

### Ladder, level and style

- Ladder order, per (turn, level, repeat): 15 of 640 ordered pairs violated at 0.1 (strong
  below partial 5, partial below weak 3, partial below off-topic 1, weak or off-topic above
  empty 6); the empty answer scored above 0 in 3 of 128 grades, twice a 5 with all five
  points marked covered, which no rule built on `covered` can catch. At 0: 5 of 240, all
  partial below the weak one-liner.
- Partial answers: the removed point was marked missed in 48 of 128 grades, and the split is
  per turn, not random: 3 turns always, 5 turns (almost) never. Reading the five, the writer
  model mentioned the forbidden point anyway, so this measures the ladder writer, not the
  grader. The same point in the strong answer was never marked missed (0 of 128).
- Level effect for the strong answer, turn means: basic 4.88 [4.67, 5.00], intermediate 4.92
  [4.75, 5.00], advanced 4.82 [4.70, 4.95]; advanced minus basic -0.05 [-0.20, +0.10], inside
  the retest noise (SD 0.18 for this answer). The partial answer: 0.00 [-0.13, +0.10]. The
  "a surface-level answer is a 3 at most" rule never bit, because these answers are not
  surface-level by the grader's reading; the strong answer scored higher at a harder level in
  3 of 16 adjacent level pairs. The weak answer moved the most, 1.00 at basic to 0.45 at
  advanced (-0.55 [-1.43, +0.05]), which is noise from its 0-or-5 outliers.
- Style, same answer graded under the other style (n=4 turns each): strong asked as design,
  graded as technical +0.25 [-0.17, +0.58]; asked as technical, graded as design 0.00; partial
  -0.17 [-0.75, +0.42] and +0.08 [0.00, +0.25]; weak -0.17 [-0.50, 0.00] and 0.00. No style
  effect is detectable; with the scores pinned near 5 and 0 there is little room for one.
- Score against coverage: Spearman 0.94 [0.89, 0.98] over all 640 grades at 0.1 (0.94 [0.85,
  1.00] at 0); 19 of 640 grades differ from the coverage score by 2 or more. Eighteen are the
  weak or off-topic answer scored 2 or 5 with nothing covered; the other is the weak one-liner
  marked as covering all five points and scored 3.

### The stretch: which rule buys agreement

Same 640 grades at temperature 0.1; the coverage and capped rows cost no extra calls because
they are computed from the same grades. Calls per grade are above 1 because the grader is
retried when its citations do not quote the documents.

| score rule | calls per grade | pooled SD | weighted kappa | alpha | junk scored 2+ | ladder violations |
|---|---|---|---|---|---|---|
| grader's number (control) | 1.26 | 0.70 | 0.92 [0.86, 0.97] | 0.91 [0.82, 0.98] | 23 | 15 / 640 |
| coverage score only | 1.26 | 0.42 | 1.00 [0.99, 1.00] | 0.97 [0.94, 0.99] | - | - |
| min(grader, coverage), "capped" | 1.26 | 0.41 | 0.99 [0.98, 1.00] | 0.97 [0.94, 1.00] | 5 | 11 / 640 |
| median of three (intermediate items) | 3.78 | 0.00 | 1.00 | 1.00 | - | - |
| single grade, the same 40 items | 1.26 | 0.60 | 0.93 [0.81, 1.00] | 0.94 [0.85, 1.00] | - | - |

Alpha, capped minus control, paired over turns: +0.06 [+0.01, +0.12] at 0.1 and +0.04 [0.00,
+0.09] at 0; at temperature 0 the capped rule has no ladder violations and no junk answer
scored 2 or more (control: 5 violations, 6 junk grades). Median of three reaches perfect
agreement on these 40 items at three times the calls, but its baseline was already 0.94, and
it does not fix the failure that matters: a grader that gives a 5 to "it depends" five times
out of six will give it a 5 as the median too. The capped rule fixes that for free, so it is
the one to keep; it is opt-in so the original grader stays the control. The screener has
since adopted a ceiling of its own (see the changelog): to rerun this measurement, record
`outcome.grader_score` as the control's score, because `outcome.grade.score` is already held
to the covered points.

How many answers `./slop progress` needs: with the grader's own score the retest SD is 0.70, so
a topic needs about 4 answers in each period before a one-point change in its mean is outside
the grader's noise; with the capped score (SD 0.41) about 2. That is the grader's share only.
Your own answers vary from question to question far more than one grader varies on one answer,
so in practice the topic's own spread of scores, not 0.41, is the `s` to put in
`2 * (1.96 * s)^2`, and with a spread of 1.5 points that is 18 answers per period.

## Gotchas

- The grader's `model_answer` is not a usable strong answer when the graded answer was a
  placeholder. Of the eight turns, one came back empty and two described the candidate's
  answer ("The candidate's answer is 'first draft'..., it cannot be assessed") instead of
  answering the question. The first regrading run graded the empty string as the "strong"
  answer before this was caught; check the ladder text before spending an hour of grades on
  it. The question bank, added after this measurement, removes the problem for bank
  sessions: every bank question ships a rubric and a hand-written model answer, and
  `graded_turns()` on a `./slop screener --bank` session returns them with the chunks
  `ground()` chose.
- A small model asked to leave one point out often does not. Five of eight partial answers
  still covered the forbidden point, and the grader correctly marked it covered. Check
  "removed point marked missed" per turn; an all-or-nothing split per turn means the ladder,
  not the grader, is the problem.
- Kappa and alpha on the strong and partial answers alone look poor (0.52, 0.68) with 87%
  exact agreement and every pair within one point. With scores squeezed into 4 and 5, the
  expected agreement is already high and a few 4-versus-5 flips cost a lot. Report the plain
  agreement and the SD next to any chance-corrected number.
- The bootstrap unit is the turn. Resampling grades instead would treat the 80 grades of one
  turn as independent and give narrower intervals that mean nothing.
- Temperature 0 makes the grader repeatable, not right: the two unstable items at 0 are
  bimodal (0 or 5), and the one-liner scored 5 in five of six grades. Repeatability at 0 is
  also not guaranteed by the serving stack; two of 40 items still changed between calls.
- Scripted sessions write to the progress database and move topic levels. Run against a copy
  of the data directory.
- A grade is about 1.3 model calls, not 1, because of citation retries, and took 8.7 seconds
  on average with the default local model (the design prompts are the long ones), so the
  1,024 grades here are about two and a half hours of model time. The JSONL-with-resume shape
  of the script is what makes that tolerable.

## What to try next

- The same ladder on a `--bank` session: the bank's model answer is the strong rung and its
  fixed rubric names the point to leave out, so the ladder needs no writer model, and the
  same questions come back in every run, which separates grader noise from question noise.
- Answers in the middle of the scale. The ladder spans 0 to 5 with nothing in between, and the
  interesting disagreement is about 2-versus-3 answers. Write two or three intermediate rungs
  (half the points, the points stated wrongly), or regrade your own real answers from
  `graded_turns()`.
- Repeat the measurement with a different model as the grader than the ladder writer: here
  the same model wrote the strong answers and graded them, which flatters the strong scores
  (lab 22's self-preference).
- Make the level rule bite: an advanced question graded on depth needs a rubric with an
  explicit failure-mode point, or a cap the code applies (`advanced` and no failure-mode point
  covered caps at 3), measured with the same level table.
- Evidence quotes per covered point (the third stretch option), checked with
  `quote_in_chunk()` against the answer: it would catch "covered" marks with nothing behind
  them, at the cost of a longer structured output.

## Changelog

- 2026-12-18: `grade_answer()` now holds every score to 5 times the share of rubric points
  covered, rounded up (one point of four allows a 2, where `coverage_score()` above gives a
  1), and reports the grader's own number as `GradeOutcome.grader_score`. The measurements
  here predate it and score the grader's own number.
- 2026-10-22: the screener gained the question bank, which supplies the fixed rubric and
  model answer this measurement had to write with the chat model; the gotcha and the next
  steps say so.
