# Why the same prompt gives different answers: sampling, temperature and confidence

Level 1, about 25 minutes. Read [guide 1](01-how-language-models-work.md) and
[guide 2](02-tokens-context-and-chat.md) first, and the statistics guide (guide 9 in
[the guide list](README.md)) for the part about evals. Snippets marked "offline" run with plain
Python. The others need Ollama running with the course's chat model, `slop-qwen3-4b-instruct`,
and the `lm.py` helper from guide 1 saved next to them.

## Why this matters

Ask the course's local model for the opening sentence of a mystery novel twenty times and you
get twenty different sentences. Ask it for the capital of Australia twenty times, with the same
settings, and you get "Canberra" twenty times. Ask it whether 4183 is a prime number and how
sure it is, and it replies "yes, 4183, 99.9%". 4183 is 47 × 89.

All three come from the same small step at the end of every token: turning the model's scores
into one pick. You control that step with a handful of settings (temperature, top-k, top-p, a
seed), and you will set them in everything you build. They decide whether your extraction job
gives the same JSON twice, whether your eval scores are comparable from one run to the next, and
whether a test passes on Tuesday and fails on Wednesday. The same step also exposes the model's
own probabilities, which are free on many servers and tell you where it guessed. This guide
shows what the settings do, what they cannot do, and how far you can trust the probabilities.

## From scores to a choice

[Guide 1](01-how-language-models-work.md) said the model returns a probability for every token.
There is one step before that. The model's last layer produces a plain score for every token in
its vocabulary, any real number, positive or negative. These raw scores are called **logits**.
Higher means "more likely next", and that is all a logit means on its own.

Here is a toy model with a five-token vocabulary, continuing `My favourite colour is`:

| Token | `' blue'` | `' green'` | `' red'` | `' purple'` | `' orange'` |
|---|---|---|---|---|---|
| Logit | 2.0 | 1.0 | 0.5 | 0.0 | -1.0 |

To turn scores into probabilities, the model uses **softmax**: raise e (2.718...) to the power of
each score, then divide each result by their total. Raising e to a power makes every number
positive and keeps the order; dividing by the total makes them add up to 1.

| Token | `' blue'` | `' green'` | `' red'` | `' purple'` | `' orange'` | Total |
|---|---|---|---|---|---|---|
| e to the logit | 7.39 | 2.72 | 1.65 | 1.00 | 0.37 | 13.12 |
| ÷ 13.12 | 56.3% | 20.7% | 12.6% | 7.6% | 2.8% | 100% |

Then a **sampler**, a small piece of code in the server, picks one token: a random draw weighted
by those probabilities, the way `random.choices(tokens, weights=probabilities)` would. Blue wins
a bit more than half the time; orange about one time in 36.

A real model does exactly this, with about 150,000 tokens instead of five, once per generated
token. The settings in this guide all act between the logits and the draw:

```mermaid
flowchart LR
    A["Logits: one score<br>per token"] --> B["Divide by<br>temperature"]
    B --> C["Softmax:<br>probabilities"]
    C --> D["Trim the tail:<br>top-k, top-p, min-p"]
    D --> E["Weighted<br>random draw"]
    E --> F["One token"]
```

The two middle boxes are drawn in the textbook order. Some servers trim first and apply the
temperature afterwards, and that turns out to matter; more on it below.

## Temperature: sharpen or flatten before the draw

**Temperature** is a number the logits are divided by before the softmax. Here it is on the toy
vocabulary (offline):

```python
import math

tokens = [" blue", " green", " red", " purple", " orange"]
logits = [2.0, 1.0, 0.5, 0.0, -1.0]


def softmax(scores, temperature=1.0):
    exps = [math.exp(s / temperature) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


for t in (0.5, 1.0, 2.0):
    probs = softmax(logits, t)
    print(f"T={t}: " + "  ".join(f"{tok.strip()} {p:5.1%}" for tok, p in zip(tokens, probs)))
```

```text
T=0.5: blue 82.9%  green 11.2%  red  4.1%  purple  1.5%  orange  0.2%
T=1.0: blue 56.3%  green 20.7%  red 12.6%  purple  7.6%  orange  2.8%
T=2.0: blue 37.5%  green 22.7%  red 17.7%  purple 13.8%  orange  8.4%
```

Dividing by 0.5 doubles the gaps between scores, and exponentiating turns bigger gaps into a
much bigger winner: blue goes from 56% to 83%. Dividing by 2 halves the gaps, and the five
colours move towards equal shares. The general rule:

- **Temperature 1** leaves the model's own probabilities as they are.
- **Below 1** sharpens them: the likely tokens get likelier, the rest fade.
- **Above 1** flattens them: unlikely tokens get picked more often.
- **Temperature 0** would mean dividing by zero, so servers treat it as a special case: skip the
  draw and always take the single most likely token. That is called **greedy decoding**, and it
  is what guide 1's snippets used.

An analogy: the sampler rolls a loaded die with one face per token. Temperature exaggerates the
loading (below 1) or evens it out (above 1), and temperature 0 swaps the die for "always the
heaviest face". The analogy breaks in one important way: the die is different at every token,
and each roll changes the next die, because the picked token becomes part of the text. One
unlucky roll early on sends the whole answer down another path, and the loop never goes back.

The numbers are not portable. OpenAI's API takes 0 to 2 and defaults to 1. Ollama uses whatever
the model's own settings say, 0.7 for the course's model. llama.cpp's server defaults to 0.8.
"Temperature 0.7" is a recipe for one server and model, not a universal dial setting.

## Top-k, top-p and min-p: cut off the tail

Most of the 150,000 tokens are nonsense in any given position. Each has a tiny probability, but
there are so many that together they add up, and at every token there is a real chance the draw
lands somewhere bad. Over a 300-token answer those chances compound. The fix is to remove the
tail before drawing. Three common ways, on the toy vocabulary at temperature 1 (offline):

```python
import math

tokens = [" blue", " green", " red", " purple", " orange"]
logits = [2.0, 1.0, 0.5, 0.0, -1.0]


def softmax(scores, temperature=1.0):
    exps = [math.exp(s / temperature) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def top_k(probs, k):
    keep = sorted(range(len(probs)), key=lambda i: -probs[i])[:k]
    return renormalise(probs, keep)


def top_p(probs, p):
    keep, running = [], 0.0
    for i in sorted(range(len(probs)), key=lambda i: -probs[i]):
        keep.append(i)
        running += probs[i]
        if running >= p:
            break
    return renormalise(probs, keep)


def min_p(probs, fraction):
    floor = fraction * max(probs)
    return renormalise(probs, [i for i, q in enumerate(probs) if q >= floor])


def renormalise(probs, keep):
    total = sum(probs[i] for i in keep)
    return [probs[i] / total if i in keep else 0.0 for i in range(len(probs))]


def show(name, probs):
    print(f"{name:<12}" + "  ".join(f"{t.strip()} {q:5.1%}" for t, q in zip(tokens, probs)))


probs = softmax(logits)
show("as is", probs)
show("top_k=2", top_k(probs, 2))
show("top_p=0.8", top_p(probs, 0.8))
show("min_p=0.1", min_p(probs, 0.1))
```

```text
as is       blue 56.3%  green 20.7%  red 12.6%  purple  7.6%  orange  2.8%
top_k=2     blue 73.1%  green 26.9%  red  0.0%  purple  0.0%  orange  0.0%
top_p=0.8   blue 62.9%  green 23.1%  red 14.0%  purple  0.0%  orange  0.0%
min_p=0.1   blue 57.9%  green 21.3%  red 12.9%  purple  7.8%  orange  0.0%
```

- **Top-k** keeps the k most likely tokens. Simple, but blind: k = 2 keeps two candidates whether
  the model is torn between ten or certain of one.
- **Top-p**, also called **nucleus sampling**, keeps the smallest set of top tokens whose
  probabilities add up to at least p. Blue and green make 77%, short of 0.8, so red joins.
  Holtzman and colleagues introduced it in 2019, after showing that always taking likely tokens
  makes text "bland and strangely repetitive" while plain sampling wanders into the tail.
- **Min-p** keeps every token with at least a fraction of the top token's probability: here 10%
  of 56.3%, so anything under 5.6% goes.

After trimming, the survivors are scaled back up to add to 100%, and the draw happens among them.

Top-p and min-p adapt to how sure the model is; top-k does not. If the scores were 6.0, 1.0,
0.5, 0.0 and -1.0, blue would get 98.6%. Top-p 0.8 would keep blue alone, an exact pick, while
top-k 2 would still leave green a chance.

Two practical details:

- **The order varies by server.** Hugging Face's `transformers` library applies temperature
  first and trims the reshaped probabilities. llama.cpp's server trims the model's own
  probabilities first and applies temperature last, to the survivors only. With the first order a
  high temperature lets more tokens through top-p; with the second it cannot let in a single
  extra one. The same settings behave differently on different servers.
- **Model makers publish recommended settings.** The model card for Qwen3 4B Instruct, the
  course's chat model, suggests temperature 0.7, top-p 0.8, top-k 20 and min-p 0 (off). Ollama
  ships the first three as the model's defaults: `ollama show slop-qwen3-4b-instruct --parameters`
  prints them, and they apply to any setting your request leaves out.

## Watching it happen: twenty runs at three temperatures

Ask three questions twenty times each at three temperatures, leaving top-k and top-p at the
model's defaults, and count the distinct answers:

```python
from collections import Counter

from lm import ollama

questions = [
    "What is the capital of Australia? Reply with the city name only.",
    "Suggest a name for a pet goldfish. Reply with the name only.",
    "Write the opening sentence of a mystery novel. Reply with the sentence only.",
]
for question in questions:
    print(question)
    for temperature in (0, 0.7, 1.5):
        answers = Counter()
        for _ in range(20):
            reply = ollama("chat", messages=[{"role": "user", "content": question}],
                           options={"temperature": temperature})
            answers[reply["message"]["content"].strip()] += 1
        top, count = answers.most_common(1)[0]
        print(f"  temperature {temperature}: {len(answers):2} different, "
              f"most common {count:2}x {top[:40]!r}")
```

```text
What is the capital of Australia? Reply with the city name only.
  temperature 0:  1 different, most common 20x 'Canberra'
  temperature 0.7:  1 different, most common 20x 'Canberra'
  temperature 1.5:  1 different, most common 20x 'Canberra'
Suggest a name for a pet goldfish. Reply with the name only.
  temperature 0:  1 different, most common 20x 'Nemo'
  temperature 0.7:  2 different, most common 17x 'Nemo'
  temperature 1.5:  3 different, most common 13x 'Nemo'
Write the opening sentence of a mystery novel. Reply with the sentence only.
  temperature 0:  1 different, most common 20x 'The body was found in the attic, lying f'
  temperature 0.7: 20 different, most common  1x 'The letter arrived with no return addres'
  temperature 1.5: 20 different, most common  1x 'The rain fell in silver sheets that nigh'
```

Your counts will differ a little; the pattern will not.

**Canberra never changes.** The model is close to certain at every token, so there is nothing
for temperature to redistribute. When the model is sure, temperature barely matters.

**The goldfish is a surprise.** A question with thousands of good answers gets two names at the
model's recommended settings, and only three at more than twice the temperature. Run it sixty
times instead of twenty and it is still the same three: Nemo, Pepper and Nimble. The first token
explains it. The model gives `'N'` (the start of "Nemo" and "Nimble") about 62%, `'Pe'` (the
start of "Pepper") about 22%, and spreads the rest over many others. Top-p 0.8 keeps `'N'` and
`'Pe'`, because 62 plus 22 passes 80, and throws everything else away. This server trims before
it applies temperature, so temperature can only shift the balance between the two survivors:
`'N'` is drawn about 82% of the time at 0.7 and about 67% at 1.5. No temperature brings the
discarded tokens back.

**The mystery sentence is never the same twice** above temperature 0. Many openings are
plausible at almost every word, so small differences early on grow into different sentences.

Now switch the trimming off for the goldfish, by adding `"top_p": 1.0, "top_k": 0` to the
options (0 turns top-k off):

```text
temperature 0.7:  4 different: {'Nemo': 14, 'Pepper': 3, 'Nimble': 2, 'Bubbles': 1}
temperature 1.5: 15 different: {'Nemo': 3, 'Nimble': 2, 'Finny': 2, 'Nimbus': 2, 'Foxy': 1, 'Pepper': 1, 'Mr. Flash': 1, 'Sunshine': 1, 'N эксель': 1, 'Sunbeam': 1, 'Pipapphire': 1, 'Splish.amazon': 1, 'Sparkle': 1, 'Bluebell': 1, 'Nimmy': 1}
```

More variety, and then the tail: `'N эксель'` (a Russian word glued to an N) and
`'Splish.amazon'` are the low-probability tokens top-p exists to remove. Temperature 1.5 gave
three names with the trimming on and fifteen with it off. The rule to take away:
**how much answers vary depends on how spread out the model's probabilities are at each step,
and on the trimming, at least as much as on temperature.**

## Seeds, and why temperature 0 is not a guarantee

The sampler's "random" draw comes from a pseudo-random number generator: a deterministic
sequence that only looks random. A **seed** is the number that starts that sequence. The same
seed gives the same sequence of draws, so the same picks:

```python
from lm import ollama

question = "Write the opening sentence of a mystery novel. Reply with the sentence only."
for options in ({"temperature": 1.0, "seed": 42}, {"temperature": 1.0}):
    replies = {ollama("chat", messages=[{"role": "user", "content": question}],
                      options=options)["message"]["content"] for _ in range(5)}
    print(options, "->", len(replies), "different replies in 5")
```

```text
{'temperature': 1.0, 'seed': 42} -> 1 different replies in 5
{'temperature': 1.0} -> 5 different replies in 5
```

A seed fixes the draws, not the probabilities being drawn from. It reproduces an answer only when
everything else is identical too: the prompt, the model file, every setting, the server software
and, as it turns out, what the hardware happened to compute. Temperature 0 removes the draw
altogether, and still does not promise identical output, for three reasons.

**1. The arithmetic is not exact.** A graphics card adds up thousands of numbers for every score,
in floating point, where (a + b) + c can differ from a + (b + c) in the last digits. Servers run
the same sum in different ways depending on how the work is split up: how many requests arrive
together, and how much of your prompt the server can reuse from its cache of earlier requests.
On a local Ollama, the goldfish request gave `'N'` 54% the first time it was sent and 62% on
every repeat, with the same model file and the same settings; the repeats reused the server's
earlier work on the prompt. That is a bigger shift than rounding in the last digits usually
causes, and this guide does not claim to know everything behind it. The lesson holds either way:
the probabilities are not a pure function of your request. Greedy decoding still picked `'N'`
both times, because the gap was wide. Where two tokens are nearly tied, a shift like that flips
the pick, and the rest of the answer follows the new path. In one batch of twenty temperature-0 runs of the mystery prompt, one sentence came
out different from the other nineteen; the next batch of twenty was identical.

**2. Busy servers make it worse.** A hosted server batches your request with other people's, and
the batch size changes the arithmetic. Researchers at Thinking Machines ran one prompt 1,000
times at temperature 0 on a large Qwen3 model and got 80 different completions. All 1,000
agreed for 102 tokens and split at the 103rd: 992 said Feynman was born in "Queens, New York"
and 8 said "New York City". They showed a fix (arithmetic that gives the same result at any
batch size), at a cost: the same job took 42 seconds instead of 26.

**3. You may not control the settings at all.** OpenAI documents its `seed` as "best effort" and
says determinism "is not guaranteed". Anthropic's API, from the version dated 2026-10-21, rejects
`temperature`, `top_p` and `top_k` with an error and always samples at the default temperature
1.0; it recommends steering behaviour with the prompt instead. Some hosted reasoning models
(models that work through a problem in hidden text before they answer) accept only their default
temperature too.

So design for variation. A test that asserts the exact text of a reply will fail some day for
no reason you can fix. Assert properties instead (the JSON parses, the label is one of four, the
cited passage exists), or record a reply once and replay it in tests.

## Which settings for which job

| Job | Settings | Why |
|---|---|---|
| Extracting fields, classifying, routing, grading answers | temperature 0, or as low as the API allows | You want the single most likely answer, every time |
| Answering from documents you supply | low (0 to 0.3), or the model's recommended defaults | Stay close to the sources; a little variety in wording is harmless |
| Drafting, naming, brainstorming | the model's recommended defaults or a bit higher; ask for several | Variety is the point; trimming keeps it readable |
| Hard reasoning where you can afford several calls | sample 5 to 10 answers at the defaults and take the most common | "Self-consistency" (Wang and colleagues, 2022) beat one greedy answer on arithmetic and commonsense reasoning benchmarks |

Two things temperature 0 does not buy. It does not make answers more correct: a 2024 study of
nine models on multiple-choice problem solving found no statistically significant difference in
accuracy anywhere between temperature 0 and 1. And greedy decoding can loop, repeating a phrase,
because the most likely next token after a repetition is often another repetition.

Randomness also changes what an eval score means. With sampling on, a score includes some luck
from the draws, so two runs of the same system give two different numbers. Three habits follow:

- **Evaluate with the settings you will ship.** A score measured at temperature 0 can flatter or
  undersell a product that runs at 0.7.
- **Keep the grader still.** If a model grades the answers, run it at temperature 0, or as close
  as its API allows, so the ruler does not wobble along with the thing it measures.
- **Run the same configuration twice before believing a difference.** The gap between two
  identical runs is your noise floor. Guide 9 explains why reruns shrink only the luck of the
  draws, never the luck of which questions you happened to pick.

## Logprobs: the model's probability for what it wrote

Guide 1 introduced the **logprob**: the natural logarithm of the probability the model gave a
token. A few values to recognise: 0 is certainty, -0.69 is 50%, -2.3 is 10%, and
`math.exp(logprob)` turns any of them back into a probability. Servers report logs because the
probabilities of rare tokens are tiny numbers, and adding logs is safer than multiplying tiny
numbers.

Ollama returns the logprob of each generated token and, with `top_logprobs`, the alternatives it
was choosing between (Ollama 0.12.11 or later). These are the model's own probabilities before
temperature and trimming: ask at temperature 0.3 and at 1.5 and you get the same numbers. Here
is the question from guide 1 that the model answered wrongly, with every step where its top
choice had less than 60%:

```python
import math

from lm import ollama

question = ("What does PEP 750 add to Python, and which Python version is it in? "
            "Answer in one sentence.")
reply = ollama("chat", messages=[{"role": "user", "content": question}],
               options={"temperature": 0}, logprobs=True, top_logprobs=3)
print(reply["message"]["content"])
for step in reply["logprobs"]:
    if math.exp(step["logprob"]) < 0.6:  # the model's own top choice was weak here
        alternatives = ", ".join(f"{alt['token']!r} {math.exp(alt['logprob']):.0%}"
                                 for alt in step["top_logprobs"])
        print(f"  {step['token']!r:>15}  <- choices were {alternatives}")
```

```text
PEP 750 adds support for the `__future__` module to enable the use of the `annotations` feature in Python 3.7, and it is part of Python 3.7.
           ' the'  <- choices were ' the' 57%, ' type' 14%, ' a' 6%
         'future'  <- choices were 'future' 25%, 'init' 15%, 'slots' 12%
            ' to'  <- choices were ' to' 51%, "'s" 48%, '’s' 1%
    'annotations'  <- choices were 'annotations' 56%, 'typing' 14%, 'import' 4%
```

(PEP 750 adds template strings to Python 3.14. Run the snippet twice and the percentages move by
a few points, which is the effect from the seeds section.) Read the steps:

- **`'future'` at 25%** is where the answer was decided. The model was choosing between dunder
  names, `__future__`, `__init__`, `__slots__`, and none of them got even a quarter. That is a
  guess, and the logprobs show it.
- **`' to'` at 51%** against `"'s"` at 48% is only phrasing: "module to enable" or "module's".
  A low probability is not always a weak fact.
- **"3.7" does not appear at all.** Its tokens came out at 98% to 100%. Once the sentence said
  `__future__` and annotations, 3.7 was the version that fitted the sentence so far (that import
  did arrive in Python 3.7, from another PEP). The model was sure of a wrong number.

That last point is the one to keep. **A token's probability measures how well it fits the text
before it, not whether the claim is true.** A low-probability step is a good place to look for
a guess. A high-probability step proves nothing.

### A confidence score for one-token decisions

Logprobs are most useful when the whole decision is one token: yes or no, a category name, a
route. The probability of that token is then a confidence score you can act on: accept the
confident decisions automatically and send the rest to a person or a bigger model. OpenAI's
cookbook shows this pattern for classifying headlines, with the warning that the score "measures
certainty in the classification, not whether the classification is correct".

The code that reads it has to be careful in three ways, all visible in the next snippet:

- **Ask for exactly one word.** Asked "Answer yes or no", the model often started with `'To'`
  ("To determine whether...") and put the answer later. "Reply with one word: yes or no." put
  all of the probability on yes and no.
- **Add up the variants.** `'Yes'`, `'yes'` and `' yes'` are different tokens. Sum them.
- **Check where the probability went.** If yes and no together get little of it, the model was
  not answering in your format, and the score means nothing.

Hosted APIs differ. OpenAI's chat API returns logprobs for some of its models, with up to 20
alternatives per token, and Google's Gemini API for some of its; Anthropic's API does not return
them. Local servers (Ollama, llama.cpp, vLLM) return them for any model they run.

## Calibration: is "80% sure" right 80% of the time?

A weather forecaster is **calibrated** if, of all the days they said "70% chance of rain", it
rained on about 70%. A model's confidence is calibrated in the same sense: of all the decisions
it made with about 80% confidence, about 80% should be right. That is a property of many
decisions, never of one, and you check it with a **reliability table**: sort the decisions by
confidence, cut them into groups, and put each group's average confidence next to the fraction
it got right. (The analogy breaks on feedback: a forecaster sees whether it rained and adjusts
for years. A model's probabilities were never tuned against outcomes on your task.)

Prime numbers make a good test, because code can check every answer. This asks about 40 odd
numbers that are not multiples of 3 or 5, half of them prime, half with three digits (easier)
and half with four (harder):

```python
import math
import random

from lm import ollama


def is_prime(n):
    return n > 1 and all(n % d for d in range(2, int(n**0.5) + 1))


def p_yes(question):
    """The model's probability of 'yes', out of 'yes' plus 'no', for its first token."""
    reply = ollama("chat", messages=[{"role": "user", "content": question}],
                   options={"temperature": 0, "num_predict": 1},
                   logprobs=True, top_logprobs=20)
    yes = no = 0.0
    for alt in reply["logprobs"][0]["top_logprobs"]:
        word = alt["token"].strip().lower()
        if word == "yes":
            yes += math.exp(alt["logprob"])
        elif word == "no":
            no += math.exp(alt["logprob"])
    return yes / (yes + no)


# 40 odd numbers not divisible by 3 or 5, half prime, from easy (3 digits) to hard (4).
rng = random.Random(0)
numbers = []
for low, high in ((101, 1000), (1001, 10000)):
    pool = [n for n in range(low, high, 2) if n % 3 and n % 5]
    numbers += rng.sample([n for n in pool if is_prime(n)], 10)
    numbers += rng.sample([n for n in pool if not is_prime(n)], 10)

decisions = []  # (confidence, was it right?)
for n in numbers:
    p = p_yes(f"Is {n} a prime number? Reply with one word: yes or no.")
    said_yes = p >= 0.5
    decisions.append((max(p, 1 - p), said_yes == is_prime(n)))

decisions.sort()
print("group  confidence from  to        average   right  gap")
for i in range(0, 40, 10):
    group = decisions[i:i + 10]
    average = sum(c for c, _ in group) / 10
    right = sum(ok for _, ok in group)
    print(f"{i // 10 + 1:>5}  {group[0][0]:.4f}  {group[-1][0]:.4f}"
          f"    {average:7.2%}  {right:2}/10  {average - right / 10:+.0%}")
print(f"overall: {sum(ok for _, ok in decisions)}/40 right, "
      f"mean confidence {sum(c for c, _ in decisions) / 40:.1%}")
```

```text
group  confidence from  to        average   right  gap
    1  0.5288  0.9864     82.84%   5/10  +33%
    2  0.9887  0.9998     99.54%   4/10  +60%
    3  0.9998  1.0000     99.99%   8/10  +20%
    4  1.0000  1.0000    100.00%   9/10  +10%
overall: 26/40 right, mean confidence 95.6%
```

Run it again and a few decisions near the group borders can swap groups (one run gave 3, 7, 7
and 9 right), for the reason in the seeds section; the total was 26 of 40 every time. Read the
table row by row, as you would by hand:

- **Group 4**: the ten decisions it was most sure of, all printed as 1.0000 after rounding. It
  was right 9 times. A calibrated model at that confidence would essentially never be wrong.
- **Group 2**: an average of 99.5% sure, right 4 times out of 10. Worse than a coin.
- **Overall**: 95.6% sure on average, right 65% of the time. Every group is above its accuracy,
  so the model is **overconfident** on this task, by a lot.
- **As a ranking it still says something**: the two more confident groups got 17 of 20 right, the
  two less confident ones 9 of 20. But not in a tidy order (group 2 did worse than group 1), and
  ten decisions per group is a small sample; guide 9 shows how wide the uncertainty on 10 is.

The **expected calibration error** (ECE) compresses the table into one number: the average size
of the gap, ignoring its sign, each group weighted by how many decisions it holds. Here the
groups are equal, so it is (33 + 60 + 20 + 10) ÷ 4, about 31 percentage points. Zero is perfect.
(The usual recipe cuts the confidence scale into equal-width bands, 0 to 10%, 10 to 20% and so
on. Nearly every decision here would land in the top band, so this table uses equal-size groups
instead.) Use the table to see where the gap is; the single number hides that.

None of this is peculiar to a small model. OpenAI's GPT-4 report found the pretrained model
"highly calibrated" on a multiple-choice test, and that the further training that turned it into
a chat model "hurts calibration significantly". Neural networks in general tend to overconfidence, and a
standard repair, from Guo and colleagues in 2017, is called temperature scaling: fit one
temperature on a set of labelled examples so that the softened probabilities match the observed
accuracy. It is the same knob as before, set from data instead of taste.

The practical rule: **choose a confidence threshold from a reliability table on your own
labelled examples, never from the number alone.** A few hundred examples is a reasonable
start. If the table shows that above 0.9999 the router was right 99 times in 100, that
threshold means something; "0.9999" on its own does not.

### What about asking the model how sure it is?

Asking on the same kind of task: "Is 4183 a prime number? Reply with only yes or no, a comma,
and how confident you are that your answer is right, as a percentage." Across forty four-digit
numbers, the model was right 24 times, and every stated confidence was 99% or higher. In an
earlier version of the prompt, an example reply in the instructions read "yes, 80", and the
model answered "80" almost every time, right or wrong: it copied the example.

A stated confidence is generated text, produced by the same next-token loop as the answer.
Research gives a mixed picture. A 2024 study found models stating their confidence "tend to be
overconfident", possibly imitating the way people express confidence, though less so as models
get more capable. A
2023 study found that for large chat models, a confidence stated in words was often better
calibrated than the token probabilities, cutting the calibration error by about half. Both
results point to the same practice: a confidence number, stated or computed, is a claim to test
with a reliability table, not a fact to pass on.

## Common misconceptions

**"Temperature 0 makes the model correct."** It makes the model pick its likeliest token at every
step, which is not the same as the true one. The PEP 750 answer above was generated at
temperature 0, and a 2024 study across nine models found no significant accuracy difference
between temperatures 0 and 1 on problem solving.

**"Temperature 0, or a fixed seed, makes output identical forever."** On one server, with no
other traffic, it usually does. Arithmetic that depends on what else the server is computing,
batching on hosted servers, and silent model updates all break it, and some hosted APIs no
longer let you set temperature at all. Tests should check properties of a reply, not its text.

**"Temperature is the creativity setting."** It changes how often less likely tokens are picked,
nothing more. A 2024 study of story writing found temperature "weakly correlated with novelty"
and moderately correlated with incoherence. And as the goldfish showed, raising it
gives little variety when the trimming has already left only two candidates. For more
varied output, change the prompt (ask for ten names, or for an unusual one) before you touch the
temperature.

**"A high token probability means the statement is true."** It means the token fits the text
before it. The model wrote "3.7" at 98% to 100% because the sentence it had already written made
3.7 the natural continuation. Probability measures fit; only a check against a source measures
truth.

**"Asking the model how confident it is gives a calibrated number."** It gives more generated
text. The course's model said 99% or more about every number it was asked about and was right
60% of the time. Some large models do better, but you only know by measuring.

## Check yourself

1. Two tokens have logits 1.0 and 0.0. What are their probabilities at temperature 1, and at
   temperature 0.5?

   <details><summary>Answer</summary>

   At temperature 1: e¹ = 2.718 and e⁰ = 1, a total of 3.718, so 73.1% and 26.9%. At 0.5 the
   logits become 2.0 and 0.0: e² = 7.389 and 1, a total of 8.389, so 88.1% and 11.9%. Lowering
   the temperature widened the gap.

   </details>

2. A step's probabilities are 50%, 30%, 15% and 5%. Which tokens survive top-p 0.9, and with
   what probabilities after renormalising?

   <details><summary>Answer</summary>

   The first two add up to 80%, short of 90%; the third brings the total to 95%, so the first
   three survive. Divided by 0.95: about 52.6%, 31.6% and 15.8%. The 5% token can no longer be
   picked.

   </details>

3. At temperature 1.5 the goldfish prompt gave three names with top-p at the model's 0.8, and
   fifteen with the trimming switched off. Why did the trimming matter more than the temperature?

   <details><summary>Answer</summary>

   The model puts most of its probability on two first tokens, and top-p 0.8 discards everything
   else before the temperature is applied on this server. Temperature can then only shift the
   balance between the survivors. More variety needs a wider top-p (or a different prompt), not
   just more temperature.

   </details>

4. A unit test calls the model at temperature 0 and compares the reply to a saved string. It
   fails about once a week with a slightly different wording. Is something broken, and what should
   the test check instead?

   <details><summary>Answer</summary>

   Nothing is broken. Temperature 0 removes the random draw, but tiny differences in the
   server's arithmetic can flip a near-tie, and the rest of the reply follows. Check properties
   that matter (it parses, the label is valid, the required facts appear), or record a reply and
   replay it so the test does not call the model.

   </details>

5. Pick settings for: (a) pulling invoice totals into JSON, (b) ten ideas for a product name,
   (c) a model grading answers in an eval.

   <details><summary>Answer</summary>

   (a) Temperature 0 or as low as allowed: one correct reading is wanted every time. (b) The
   model's recommended defaults or a bit higher, and ask for all ten in one reply or sample
   several. (c) Temperature 0 or as low as allowed, so that the grader's noise does not add to the
   noise of what it grades.

   </details>

6. A routing classifier answers `billing` with a logprob of -0.01. What probability is that, and
   what does it tell you about whether the route is right?

   <details><summary>Answer</summary>

   e^-0.01 is about 0.99, so 99%. It says the model strongly preferred that token. It says
   nothing on its own about how often 99% decisions are right; only a reliability table on
   labelled examples tells you that, and the prime numbers showed a model wrong 3 times in 20
   even at confidences of 99.98% and above.

   </details>

7. In your reliability table, the group with average confidence 90% was right 62 times out of
   100. Is the model over- or underconfident there, and how would you pick a threshold for
   automatic acceptance?

   <details><summary>Answer</summary>

   Overconfident: it claimed 90% and delivered 62%. Pick the threshold from the table, not the
   number: find the lowest confidence above which the observed accuracy meets your requirement,
   with enough examples in that range to trust it, and send everything below it to review.

   </details>

8. An eval of one unchanged system at temperature 0.7 scores 0.72 on Monday and 0.68 on Tuesday.
   What does that tell you about a change that later scores 0.74?

   <details><summary>Answer</summary>

   That the same system moves by about 4 points between runs from sampling alone, so a 2-point
   gain over 0.72 is inside that noise. Run each configuration more than once, compare per
   question, and use the methods in guide 9 before calling it a win.

   </details>

## Go deeper

- [Generation configurations: temperature, top-k, top-p, and test time compute](https://huyenchip.com/2024/01/16/sampling.html),
  Chip Huyen. The settings in this guide plus sampling several answers and choosing among them,
  written by a practitioner for engineers. The best next read.
- [How to generate text](https://huggingface.co/blog/how-to-generate), Patrick von Platen,
  Hugging Face. Greedy decoding, beam search, top-k and top-p side by side, with runnable code and
  the text each produces. For readers who want to try every option on a small model.
- [The GPT lesson](https://www.3blue1brown.com/lessons/gpt), 3Blue1Brown. The softmax and its
  temperature, animated, as part of a visual walk through a transformer. For readers who think
  in pictures.
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751), Holtzman and
  colleagues. The paper that introduced top-p, with striking examples of what greedy and plain
  sampling produce. Sections 1 to 3 are readable without the maths.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/),
  Thinking Machines. The 1,000-run experiment and why batching changes results, explained from
  floating-point sums up. For anyone who needs reproducible output.
- [Using logprobs](https://developers.openai.com/cookbook/examples/using_logprobs), OpenAI
  Cookbook. Classification with confidence thresholds, checking whether retrieved text answers a
  question, and highlighting low-probability tokens, with code.
- [Understanding Model Calibration](https://iclr-blogposts.github.io/2025/blog/calibration/),
  ICLR Blogposts 2025. Reliability diagrams and the expected calibration error built step by step
  on a tiny example, and where the ECE misleads.
- [Just Ask for Calibration](https://arxiv.org/abs/2305.14975) (Tian and colleagues) and
  [Can LLMs Express Their Uncertainty?](https://arxiv.org/abs/2306.13063) (Xiong and
  colleagues). The two sides of asking a model for its confidence. Read the abstracts first.

## Try it here

- `ollama show slop-qwen3-4b-instruct --parameters` prints the sampler defaults the local model
  ships with: the temperature, top-k and top-p from this guide.
- [Lab 65](../labs/65-tokens-sampling-logprobs.md) (Level 1) measures all of this on the course's
  own questions: a sweep of temperature, top-p and seed through a real engine, the distinct
  answers and eval differences each produces, and a one-token answer-or-refuse classifier built
  from logprobs with its own reliability table and expected calibration error.
- The field guide's [tokens, sampling and logprobs](../field-guide/tokens-and-sampling.md) is the
  reference for later: which sampling settings the course's engines send, and where.
