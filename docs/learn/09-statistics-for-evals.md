# Is the difference real? Just enough statistics for evals

About 30 minutes. This guide builds on
[How do you know it works? Evals from scratch](08-evals-from-scratch.md), which showed how to build an eval: a
fixed set of questions, a score for each answer, and an average you compare across runs. This
guide is about reading that average: how much of it is luck, and when a change between two
runs is real. It assumes no statistics; if you can write a `for` loop, you can follow it.

## Why this matters

You change one setting and run your eval on 100 questions again. The share of answers it marks
correct was 0.71; now it is 0.74. Is the new setting better?

You cannot tell yet. Three points on 100 questions is three questions. Maybe the change fixed
three questions and broke none. Maybe it fixed twelve and broke nine. Maybe nothing changed
at all and the model answered three borderline questions differently this time. The two
averages look the same in all three cases, and they call for different decisions.

You already know this problem from performance work. Nobody trusts a single timing of a
function: you run it many times and look at the spread before you claim a speed-up. Eval scores
are noisy in the same way, with one twist that catches people out. Most of the noise comes from
*which questions you happened to pick*, and running the same questions again does not remove it.

By the end of this guide you will be able to:

- read a score such as `0.72 [0.61, 0.82]` and say what it does and does not claim;
- compute that interval yourself with a short loop, for any score;
- compare two runs the way that actually detects a change, question by question;
- estimate how many questions you need before you run anything.

## A score is a sample

Start with a system you know everything about, because you made it up: it answers 80% of
questions correctly. Give it 30 questions and score it. Then do that 1,000 times, each time with
30 fresh questions:

```python
import random
from collections import Counter

random.seed(42)
scores = []
for run in range(1000):                    # 1,000 imaginary eval runs
    right = sum(random.random() < 0.80 for question in range(30))
    scores.append(round(right / 30, 2))

counts = Counter(scores)
for score in sorted(counts):
    print(f"{score:.2f} {counts[score]:4d} {'#' * (counts[score] // 5)}")
print("runs at 0.70 or below:", sum(s <= 0.70 for s in scores))
```

```text
0.53    1
0.57    5 #
0.60   10 ##
0.63   13 ##
0.67   36 #######
0.70   58 ###########
0.73  102 ####################
0.77  148 #############################
0.80  179 ###################################
0.83  179 ###################################
0.87  147 #############################
0.90   83 ################
0.93   29 #####
0.97    6 #
1.00    4
runs at 0.70 or below: 123
```

Nothing about the system changed between those 1,000 runs. Its score still ranged from 0.53 to
1.00. One run in eight came out at 0.70 or lower, and only about half landed within a question
of the "real" 0.80. If you had run it once, got 0.70, changed a setting and got 0.80, you would
have believed you had found a ten-point improvement.

The general picture: your eval set is a small sample from a much larger collection of questions
your system could be asked. An article from Anthropic on eval statistics calls it the "question
universe". The number you care about is the system's average over that whole universe; call it
the **true score**. You never see it. You see the score on your sample, which wobbles around the
true score, and how far it wobbles depends above all on how many questions you have.

The simulation treated every question as a coin that lands "right" 80% of the time. That merges
two kinds of luck that are worth keeping apart, because they behave differently later:

1. **Which questions you drew.** Some questions are easy for your system and some are hard.
   Draw a different 30 and you get a different mix.
2. **Randomness in the answers.** A model that samples its output, or a judge model that
   scores it, can give a different result on the same question each time.

## The confidence interval: the wobble next to the number

An eval tool that prints `0.72 [0.61, 0.82]` is giving you two things: the score on your
questions (0.72), and a **95% confidence interval** around it (0.61 to 0.82). Read it like this:
the true score could plausibly be anywhere from about 0.61 to 0.82; values well outside that
range are unlikely given what this eval saw.

The width is the resolution of your eval. With an interval about ±0.10 wide, a change of 0.03
is below what the eval can see, the way a bathroom scale cannot weigh a letter.

What does "95%" refer to? Not to this particular interval: it either contains the true score
or it does not. The 95% describes the recipe. If you could repeat the whole eval many times on
fresh questions and compute an interval each time, about 95% of those intervals would contain the
true score. You can check that by brute force once you can compute an interval, in the next
section. In day-to-day use, "the plausible range" is the right way to read it.

What the interval does **not** claim:

- **That 95% of the cases scored inside it.** The interval is about the *average*, not about
  individual questions. With right-or-wrong scoring, every question scored 0 or 1, so none of
  them is inside `[0.61, 0.82]` at all.
- **That a rerun on new questions will land inside it 95% of the time.** The rerun has its own
  wobble on top. In a simulation with 30 questions, a fresh run landed inside the first run's
  interval about 87% of the time.
- **Anything about questions unlike yours.** If your set has no questions that need two
  documents, the interval says nothing about how the system does on those. It covers the luck of
  the draw, from the kind of questions you drew from.
- **Anything about systematic errors.** A judge that is too generous, a wrong expected answer
  in the dataset, test questions that leaked into the prompt: these shift the score the same way
  every run, and no interval shows them. [Can you trust the grader?](20-judging-the-judge.md), a later guide,
  covers the judge.
- **Protection from questions that share a fate.** The usual interval assumes each question is
  a separate piece of evidence. If ten questions all ask about one document, and the system
  either handles that document or does not, they are closer to one piece of evidence than to
  ten, and the interval comes out too narrow. The Anthropic article reports that intervals which
  ignore such groups can be more than three times too narrow. The fix is to resample whole
  groups (all the questions of a document together) in the recipe below.

## The bootstrap: an interval from a for-loop

How do you get the interval when you have only one set of results? You cannot go back to the
question universe for 1,000 fresh sets.

Suppose your eval scored 30 questions and got 24 right:

```text
1 1 1 0 1 1 1 1 0 1 1 1 1 1 0 1 1 1 1 0 1 1 1 1 1 0 1 1 1 0
```

These 30 results are the best picture you have of the universe they came from. So use them as
a stand-in for it. Put the 30 results in a bag. Draw one, write it down, **put it back**, and
draw again, 30 times. That is a **resample**: the same size as your data, where some questions
appear twice or three times and others not at all, because each one went back in the bag.
Compute its average. Do this 10,000 times, sort the 10,000 averages, and read off the value 2.5%
of the way up the list and the value 97.5% of the way up (the 2.5th and 97.5th **percentiles**).
The middle 95% of the resampled averages is your interval.

```mermaid
flowchart LR
    D["Your 30 results<br/>24 right, 6 wrong"] --> R["Draw 30 with replacement<br/>(a resample)"]
    R --> M["Average it"]
    M -->|"repeat 10,000 times"| R
    M --> S["Sort the 10,000 averages"]
    S --> I["2.5th and 97.5th percentiles<br/>= the 95% interval"]
```

This recipe is the **bootstrap**, named by Bradley Efron in 1979 after the idea of lifting
yourself by your own bootstraps: the data is used to estimate its own uncertainty. Here it is in
Python, standard library only:

```python
import random

def bootstrap_interval(values, resamples=10_000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]

results = [1] * 24 + [0] * 6          # 24 of 30 questions right
low, high = bootstrap_interval(results)
print(f"{sum(results) / len(results):.2f} [{low:.2f}, {high:.2f}]")
```

```text
0.80 [0.63, 0.93]
```

`rng.choices(values, k=n)` is the bag: it draws `n` values with replacement. The rest is
sorting and indexing. The later snippets in this guide reuse `bootstrap_interval`, so keep it
at the top of your file.

Now the brute-force check promised above. Take the made-up system whose true score is 0.80,
draw 1,000 fresh sets of 30 questions, compute an interval for each, and count how many contain
0.80:

```python
random.seed(7)
caught = 0
for trial in range(1000):
    results = [int(random.random() < 0.80) for _ in range(30)]  # a fresh set of 30 questions
    low, high = bootstrap_interval(results, resamples=1000, seed=trial)
    caught += low <= 0.80 <= high
print(caught, "of 1000 intervals contain the true 0.80")
```

```text
943 of 1000 intervals contain the true 0.80
```

About 95%, as promised. Each interval was computed from its own 30 results alone, without
knowing the true score.

Why a loop and not a formula? For a plain right-or-wrong average there is a textbook formula,
and it gives nearly the same answer (about ±0.14 here). The paper behind the Anthropic article
calls the bootstrap unnecessary in that simple case. The loop earns its place because it works
unchanged for any score you can compute from per-question values: a mean reciprocal rank, a
judge's 1-to-5 grade, a median latency, or the difference between two runs, which is next. You
do not need to know the formula for any of them.

The bag analogy breaks down in two places, and both matter:

- **The bag holds only what you saw.** If all 30 results are 1, every resample averages 1.00
  and the interval is `[1.00, 1.00]`. That is plainly wrong: a system with a 5% failure rate
  passes 30 questions in a row about one time in five. When you see no failures in `n` cases, a
  rough upper limit on the true failure rate is 3/`n` (the "rule of three"): up to about 10% for
  30 clean passes.
- **Very small samples give intervals that are too narrow.** With 10 questions, the same
  brute-force check catches the true score only about 89% of the time instead of 95%. Below a
  few dozen questions, treat the interval as optimistic.

## Comparing two runs: look at the differences, question by question

Here are two runs over the same 30 questions. Run B fixed 8 questions that run A got wrong, and
broke none:

```python
def show(label, values):
    low, high = bootstrap_interval(values)
    print(f"{label}: {sum(values) / len(values):.2f} [{low:.2f}, {high:.2f}]")

# 30 questions, 1 = right. Run B fixes questions 16 to 23 and breaks none.
run_a = [1] * 15 + [0] * 15
run_b = [1] * 15 + [1] * 8 + [0] * 7
diffs = [b - a for a, b in zip(run_a, run_b)]   # +1 fixed, -1 broken, 0 same

show("run A", run_a)
show("run B", run_b)
show("B - A", diffs)
```

```text
run A: 0.50 [0.33, 0.67]
run B: 0.77 [0.60, 0.90]
B - A: 0.27 [0.13, 0.43]
```

Drawn on a line:

```text
                     0.3     0.4     0.5     0.6     0.7     0.8     0.9     1.0
run A                  [-------------*-------------]
run B                                        [-------------*---------]

                    -0.1     0.0     0.1     0.2     0.3     0.4     0.5     0.6
B - A, paired                          [-----------*-----------]
                             ^ zero
```

The two separate intervals overlap. Someone comparing them would say the runs cannot be told
apart. Yet the interval on the per-question differences sits well clear of zero: B is better,
by somewhere between 0.13 and 0.43.

The second view is a **paired comparison**: both runs answered the same questions, so you pair
each question's two results, take the difference, and put the interval on the average
difference. It is the same bootstrap, run on the list of differences.

Why does it see what the separate intervals miss? Most of the width of each separate interval
comes from the first kind of luck: which questions were drawn, easy or hard. Both runs got the
same questions, so that luck is identical in both. In the per-question differences it cancels:
a hard question that both runs miss contributes 0. Comparing two separate intervals counts that
luck twice, once per run, and buries the change under it.

An analogy: to test whether a new running shoe is faster, you could give it to ten runners and
the old shoe to ten others. The differences in fitness between runners would swamp a small
difference between shoes. Better to have the same ten runners run in both and compare each
runner's two times. The analogy breaks down in your favour: runners get tired or learn the
course, so the order of the two runs matters; questions do not, so evals pair even more cleanly.
It breaks down against you in one way: pairing needs the *same* questions in both runs. If the
dataset changed between runs, only the questions both runs share can be paired.

The per-question view also separates stories the averages cannot. Keep the same two scores,
0.50 and 0.77, but suppose B fixed 15 questions and broke 7:

```python
diffs = [1] * 15 + [-1] * 7 + [0] * 8   # same averages: 0.50 before, 0.77 after
show("B - A", diffs)
```

```text
B - A: 0.27 [-0.03, 0.53]
```

```text
                    -0.1     0.0     0.1     0.2     0.3     0.4     0.5     0.6
8 fixed, 0 broken                      [-----------*-----------]
15 fixed, 7 broken         [-----------------------*-------------------]
                             ^ zero
```

Same averages, different verdict. With this much churn (questions flipping in both
directions), the interval includes zero, so the data are consistent with no improvement at all.
And the 7 broken questions are worth reading whatever the interval says: they are what the
change cost.

How to read a paired comparison:

- **The interval excludes zero:** the change is detectable. Its size is the interval, not the
  middle value: `+0.08 [+0.01, +0.15]` means "better, by somewhere between a little and a fair
  amount".
- **The interval includes zero:** no detectable difference *at this sample size*. The next
  section explains why that is not the same as "no difference".
- **Either way:** read the questions that flipped. The average tells you whether something
  happened; the flipped questions tell you what.

## "No detectable difference" is not "no difference"

Take a change that really helps: on the whole question universe, it fixes 6% of questions and
breaks 2%, a true gain of 4 points. You run a paired comparison. How often does the interval
come out clear of zero? Simulating it 1,000 times at each size:

| Questions | Chance the paired comparison detects the gain |
|---|---|
| 30 | 5% |
| 100 | 29% |
| 200 | 49% |
| 400 | 81% |
| 800 | 98% |

At 30 questions, a real 4-point gain is detected 5% of the time, and 5% is also how often a
95% interval is built to give a verdict by luck to a change that does nothing at all. "No
detectable difference" from a small eval mostly means the eval was too small to look. The
chance that an eval detects an effect that is really there is called its **power**, and a
common target is 80%.

### How width shrinks with size

The interval narrows as you add questions, but slowly. For a score of 0.80, using the
bootstrap above:

```python
for n in (25, 100, 400, 1600):
    right = round(0.8 * n)
    low, high = bootstrap_interval([1] * right + [0] * (n - right))
    print(f"{n:5d} cases: 0.80 [{low:.2f}, {high:.2f}]  about ±{(high - low) / 2:.3f}")
```

```text
   25 cases: 0.80 [0.64, 0.96]  about ±0.160
  100 cases: 0.80 [0.72, 0.87]  about ±0.075
  400 cases: 0.80 [0.76, 0.84]  about ±0.039
 1600 cases: 0.80 [0.78, 0.82]  about ±0.019
```

Each step multiplies the cases by four and halves the width. The width shrinks with the square
root of the number of cases: **to halve the interval, you need four times the questions.** A
quick estimate for a right-or-wrong score is ±1/√n at worst (when the score is near 0.5), and
less when it is nearer 0 or 1: ±0.18 at 30 questions, ±0.10 at 100, ±0.05 at 400.

### How many questions a change needs

Before you run an experiment, decide the smallest change you would care about. Call it `d`,
written as a fraction: 4 points is 0.04. Then estimate how many questions a paired comparison
needs to detect it with 80% power:

> questions ≈ 8 × s² / d²

where `s` is the **standard deviation** (the typical distance from the average) of the
per-question differences. If you have run a paired comparison before, take `s` from its
differences with `statistics.stdev(diffs)`.

For right-or-wrong scores there is a shortcut, because each difference is +1, −1 or 0. Write
`f` for the fraction of questions the change flips either way. Then `s²` is `f − d²`, close to
just `f`:

```python
def cases_needed(fixed, broken):
    d = fixed - broken                      # the net gain
    return round(8 * (fixed + broken - d * d) / d ** 2)

print(cases_needed(0.06, 0.02))   # 392
```

That is the change from the table: about 400 questions, which matches the 81% the simulation
found there. Two things to notice. The answer grows with the square of `1/d`: half the effect
needs four times the questions. And churn costs you: a change that fixes 10% and breaks 6% has
the same 4-point gain but needs about 800 questions.

Where the 8 comes from: it is (1.96 + 0.84)², rounded. The 1.96 belongs to the 95% interval; the
0.84 buys the 80% chance of detection. With 4 instead of 8 you get a coin flip's chance.
Anthropic's eval paper gives the same calculation, and for telling apart two models that differ
by 3 points it arrives at about 1,000 questions.

### Reruns are not new questions

When an eval set is small, it is tempting to run it several times and pool the results. Here
is what that buys, in a simulation where questions differ in difficulty (most almost always
right, a few almost always wrong, the rest in between), for a system whose true score is 0.80:

| What you run | Model calls | Interval, about |
|---|---|---|
| 30 questions, once each | 30 | ±0.14 |
| 30 questions, 10 times each | 300 | ±0.09 |
| 30 questions, 100 times each | 3,000 | ±0.08 |
| 300 different questions, once each | 300 | ±0.045 |

Reruns shrink only the second kind of luck, the randomness in each answer. They cannot change
the first kind: which 30 questions you have, and how hard they happen to be. After a few reruns
the interval stops narrowing, while 300 different questions for the same number of model calls
do far better. If your system is deterministic (a retrieval score from a fixed index, say),
reruns return identical results and add nothing at all.

Two practical rules follow. When you do rerun, average each question's reruns first and compute
the interval over questions: treating 10 reruns of 30 questions as 300 independent results gives
an interval that is far too narrow. And use reruns for what they are good at: measuring how
consistent the system is on each question (does it pass 5 times out of 5, or 3?), and calming a
noisy judge or a model that samples with high randomness.

## Change one thing at a time, and write down what you ran

Statistics tells you whether a difference is bigger than luck. It cannot tell you what caused
it. That part is experiment discipline.

Suppose you change the chunk size and the embedding model in one go, and recall goes up by
0.06. Which change did it? You cannot know. One might have gained 0.10 while the other lost 0.04,
and you would ship the loss. **Change one thing per comparison.** If you want to test two
changes, that is two comparisons against the same baseline.

**Record what each run was made with:** the model and its exact version, the prompt, every
setting, the dataset version, the code commit, and the judge model if there is one. A
comparison against a run you cannot reproduce is not evidence. The usual surprises are a model
tag that now points at a different file, a dataset someone edited between the runs, and a setting
left over from a previous experiment.

**Decide what counts as a win before you look:** which metric, and the smallest change you care
about. Then the run answers a question you asked, instead of you finding a question the run
answers.

**Do not keep rerunning until the verdict says "better".** Every rerun is another chance for
luck to produce one. The same trap is well known in web A/B testing, where checking the results
every day and stopping at the first good-looking day greatly inflates false wins.

**Be suspicious of the best of many tries.** Try ten variants and keep the one with the best
verdict, and luck gets ten chances. In a simulation of ten changes that did nothing, compared on
100 questions, at least one of the ten got a "better" verdict in about one experiment in seven.
Confirm a winner with a fresh run on questions you did not use to choose it.

## Common misconceptions

**"0.74 beats 0.71."** Not on its own. On 100 questions that gap is three questions, well inside
the noise of either run. A claim needs an interval on each score and a paired comparison of the
difference, and the flipped questions are worth reading before you believe it.

**"Overlapping intervals mean no difference; non-overlapping is the test."** Two separate
intervals can overlap while the paired comparison clearly excludes zero, as in the example
above: the separate intervals count the shared luck of question difficulty twice. Intervals that
do not overlap do indicate a difference, but as a test it is needlessly strict and misses real
effects. For two runs on the same questions, the paired interval is the test.

**"A 95% interval contains 95% of the cases."** It is a range for the average, not for
individual questions. On a right-or-wrong score, no question scores anywhere inside it. The 95%
is how often the recipe catches the true average.

**"More reruns of the same 30 questions fix a small dataset."** Reruns average away randomness
in the answers. They do nothing about which questions you have, which is usually the larger part
of the noise. More questions shrink the interval; more reruns of the same ones soon stop helping.

**"No detectable difference means the change did nothing."** It means the eval could not see an
effect of that size. A real 4-point gain (6% of questions fixed, 2% broken) goes undetected on
30 questions about 95% of the time. Before concluding that a change does nothing, check whether
the eval was big enough to notice.

**"With enough questions, the number is the truth."** More questions remove luck, not bias. A
lenient judge, a skewed question set or leaked test questions move every run the same way, and a
narrow interval around a biased score is precisely wrong.

## Check yourself

1. Your eval has 30 questions. Yesterday it scored 0.70, today 0.73, and you changed nothing.
   What happened?

   <details><summary>Answer</summary>

   One question flipped (1/30 is about 0.033). With a model that samples, or a judge that does,
   that is expected noise. It is well inside a 30-question interval of about ±0.16.

   </details>

2. A report says `faithfulness 0.72 [0.61, 0.82]` on 30 questions. A colleague says "so 95% of
   the answers scored between 0.61 and 0.82". What is wrong, and what is the right reading?

   <details><summary>Answer</summary>

   The interval is about the average, not about individual answers; individual scores can be
   anywhere, including 0 and 1. The right reading: the average over questions like these is
   plausibly between 0.61 and 0.82, and the recipe that produced the range catches the true
   average about 95% of the time.

   </details>

3. Your results are `[1, 1, 0, 1]`. Which of these are possible bootstrap resamples:
   `[1, 1, 1, 1]`, `[0, 0, 0, 1]`, `[1, 0, 1]`?

   <details><summary>Answer</summary>

   The first two. Drawing with replacement can pick the same result several times, including the
   single 0 three times. The third is not a resample: it has 3 values, and a resample always has
   the same size as the data.

   </details>

4. Two runs over the same 80 questions: A scored `0.60 [0.49, 0.71]`, B scored `0.66 [0.56,
   0.76]`. Is B better?

   <details><summary>Answer</summary>

   You cannot tell from these numbers. The overlap does not settle it either way. Compute the
   per-question differences and bootstrap their average. If B fixed five questions and broke
   none, the paired interval excludes zero even though the separate intervals overlap; if it
   fixed fifteen and broke ten, it does not.

   </details>

5. Your 100-question eval gives intervals about ±0.08 wide. You want ±0.04. How many questions
   do you need?

   <details><summary>Answer</summary>

   About 400. The width shrinks with the square root of the number of questions, so halving it
   takes four times as many.

   </details>

6. You expect a new reranker to fix about 5% of questions and break about 1%. Roughly how many
   questions does a paired comparison need to detect that reliably?

   <details><summary>Answer</summary>

   The net gain is d = 0.04 and the fraction flipped is f = 0.06, so about 8 × (0.06 − 0.0016) /
   0.0016 ≈ 290 questions. With 30 or 50 you would most likely see "no detectable difference"
   even though the reranker helps.

   </details>

7. All 40 of your safety test cases pass. Can you report a failure rate of zero?

   <details><summary>Answer</summary>

   You can report zero failures in 40 cases, but the true failure rate could still be up to
   about 3/40, or 7.5% (the rule of three). The bootstrap interval `[1.00, 1.00]` is misleading
   here because the bag holds only passes.

   </details>

8. To get more data, you run your 30 questions 10 times each, put all 300 results in one list
   and bootstrap it. What is wrong?

   <details><summary>Answer</summary>

   The 300 results are not 300 independent questions: the 10 reruns of a hard question are all
   hard. The interval comes out far too narrow. Average each question's 10 reruns first, then
   bootstrap the 30 per-question averages.

   </details>

## Go deeper

- [A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals),
  Anthropic, 2024. Five recommendations for eval statistics in a short post: standard errors,
  grouped questions, reruns, paired differences and power. The best next read for anyone.
- [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640), Evan Miller, 2024. The paper
  behind that post, with the formulas: how the noise splits into question difficulty and answer
  randomness, why pairing helps, and how to size an eval. For when you want the algebra.
- [Statistics for Hackers](https://www.youtube.com/watch?v=Iq9DzN6mvYA), Jake VanderPlas,
  PyCon 2016. A talk built on the idea that if you can write a `for` loop you can do
  statistics: simulation, shuffling and the bootstrap, with code. Made for programmers.
- [Think Stats, chapter 8: Estimation](https://allendowney.github.io/ThinkStats/chap08.html),
  Allen Downey. Free online. Sampling distributions, standard errors and confidence intervals
  built by simulation in Python, for readers who want a book chapter at a gentle pace.
- [Seeing Theory: Frequentist Inference](https://seeing-theory.brown.edu/frequentist-inference/index.html),
  Brown University. Interactive pictures of confidence intervals and of the bootstrap, where you
  choose the sample size and draw the samples yourself. For visual learners.
- [Statistical tests, P values, confidence intervals, and power: a guide to misinterpretations](https://pmc.ncbi.nlm.nih.gov/articles/PMC4877414/),
  Greenland and others, 2016. Twenty-five common misreadings, each with an explanation; items
  19 to 23 are about confidence intervals, including the overlap mistake. For precise wording
  when you need to settle an argument.
- [With Little Power Comes Great Responsibility](https://aclanthology.org/2020.emnlp-main.745/),
  Card and others, 2020. Evidence that many published comparisons in language-processing
  research used test sets too small to detect the differences they studied, with notebooks for
  power analysis.
- [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/),
  Philipp Koehn, 2004. The short paper that introduced the paired bootstrap for comparing two
  translation systems on one test set; the method is still in wide use.
- [How Not To Run an A/B Test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html),
  Evan Miller. Why checking results repeatedly and stopping when they look good produces false
  wins. Written about web experiments; it applies unchanged to rerunning an eval until it
  passes.

## Try it here

- The first hour's [step 4](../first-hour.md#4-change-one-thing-and-measure-it-about-20-minutes)
  had you measure, change the chunk size and measure again. Compare those two runs again with
  `./slop eval diff` (`./slop eval list` shows their names) and read the output with this guide:
  the verdict beside each score comes from the paired difference and its interval, and the
  questions listed under it are the ones that flipped. Every score in a run's report is printed
  as `mean [lo, hi]`, a bootstrap interval. Retrieval scores involve no chat model, so rerunning
  that eval barely changes them, yet their intervals stay as wide as before: the width comes
  from which questions are in the set.
- [Lab 01](../labs/01-tune-chunking-and-recall.md) is the first lab where you make a claim
  backed by a paired comparison. Before you run it, try `cases_needed` with a few guesses at how
  many questions a chunking change fixes and breaks, and compare the answers with the size of the
  course's golden set, 258 questions.
- [Judge statistics](../field-guide/judge-statistics.md) in the field guide is the reference for
  how the course's tools compute intervals and paired differences, and
  [`slop eval run`](../cli.md#slop-eval-run) describes `--repeat` (reruns, with intervals kept
  over questions) and `--sample` with `--sample-offset` (a second, separate set of questions to
  confirm a winner on).
- [Lab 19](../labs/19-judge-statistics.md), in the evals track, measures interval widths at
  different sizes on the course's own judge.
- The snippets in this guide need only Python's standard library: paste them into a file in
  order and run it with `python3`.
