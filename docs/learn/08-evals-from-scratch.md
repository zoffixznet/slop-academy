# How do you know it works? Evals from scratch

About 30 minutes. This guide builds on
[RAG from first principles](03-what-rag-is.md), which split a wrong answer into a retrieval
failure or a generation failure, and on
[Getting data, not prose](07-structured-output.md), which made model replies into data that code
can check. Here you put those pieces together into a measurement you can repeat.

## Why this matters

You change one setting in a RAG system: say, smaller chunks. To see whether it helped, you ask
five questions you know well. Four answers look the same as before, and one looks better. Ship
it?

You cannot tell. You asked five questions out of the hundreds your users will ask. You do not
remember exactly what the old answers said. And a language model can word its answer
differently every time you ask, so "looks better" may be luck. Meanwhile some question you did
not try may have lost the passage that answered it.

Judging a system this way is so common that OpenAI's evaluation guide names it as an
anti-pattern: "Vibe-based evals: Using 'it seems like it's working' as an evaluation strategy".
The alternative is an **eval**: a fixed set of test inputs, a way to score each output, and a
summary you can compare from one run to the next.

By the end of this guide you will be able to build a small eval from nothing, read a line such
as `hit@5 0.88  recall@5 0.88  MRR 0.50` and say what kind of bug it points to, and decide how
far to trust a model that grades another model's answers.

## Why a unit test is not enough

Here is a passage from a shop's help pages, and a question a customer might ask:

> Opened items can be returned within 14 days, minus a 15% restocking fee.
>
> Can I return headphones I opened last week?

The course's small local model was asked to answer from that passage four times. It gave three
different replies:

> 1. Yes, you can return the headphones since they were opened last week, as opened items can
>    be returned within 14 days, minus a 15% restocking fee.
> 2. Yes, you can return the headphones since they were opened last week, but there will be a
>    15% restocking fee.
> 3. Yes, you can return the headphones since they were opened last week. However, there will
>    be a 15% restocking fee.

All three are fine. Now try to write the unit test:

- `assert reply == expected` fails on at least two good replies, whichever one you pick as
  `expected`.
- `assert "14 days" in reply` fails on the second and third, which are good answers.
- `assert "15%" in reply` passes on "No, opened items cannot be returned, and a 15% fee
  applies", which is wrong.

String checks are too strict and too loose at once. There is no single right string, and the
same input does not always give the same output. A test that passes or fails on one run tells
you little about the next.

What you can do is measure. Run many inputs, score each output on the things that matter, and
look at the totals. That is an eval. It has three parts:

1. **A dataset**: a fixed list of test cases, each with an input and something to check the
   output against.
2. **Graders**: ways to score one output. Some are plain code, some are metrics, and some are a
   model reading the answer.
3. **A summary**: the per-case scores combined into a few numbers, kept so the next run can be
   compared with this one.

```mermaid
flowchart LR
    D["Dataset<br/>fixed test cases"] --> S["Your system"]
    S --> O["Outputs"]
    O --> G["Graders<br/>code checks, metrics, a judge model"]
    D -. "what a good output<br/>looks like" .-> G
    G --> R["Score per case"]
    R --> A["Summary,<br/>compared with the last run"]
```

The whole idea fits in a few lines of Python:

```python
def run_eval(system, cases, graders):
    """Run every case through the system, grade each output, and summarise."""
    rows = []
    for case in cases:
        output = system(case["question"])
        rows.append({name: grade(output, case) for name, grade in graders.items()})
    summary = {name: sum(row[name] for row in rows) / len(rows) for name in graders}
    return summary, rows
```

Real eval tools add parallel runs, retries, reports and storage, but this is the shape.

An analogy: an exam. The question paper is fixed, there is a marking scheme, and the grade is
recorded so you can compare it with last term's. It breaks down in two places. You are not
testing a fixed student: you change the system between runs, and the exam must stay the same
so the change is the only difference. And you do not want one grade. You want marks on several
separate things, because a single total hides which part went wrong.

Unit tests still have a place. The parts of your system that are ordinary code, such as the
function that cuts documents into chunks or the one that checks a citation, get ordinary unit
tests. Evals are for the behaviour that runs through a model.

## The dataset: what a test case contains

A test case for a question-answering system usually holds four things. Here are two, written
as YAML:

```yaml
- id: returns-03
  question: Can I return headphones I opened last week?
  expected_sources: [opened]         # where the answer lives
  key_points:                        # what a good answer must say
    - opened items can be returned within 14 days
    - a 15% restocking fee is deducted
  should_refuse: false

- id: refuse-01
  question: Do you match a competitor's lower price?
  expected_sources: []
  should_refuse: true                # the documents do not say
```

- **The question**, written the way a real user would ask it.
- **Where the answer lives**: the document, or the section of a document, that contains it.
  This is what lets you score retrieval on its own. Name the document and section rather than
  an internal chunk number: chunk numbers change every time you re-chunk, and the case would
  silently start pointing at the wrong text.
- **Key points**: the facts a good answer must state, each short enough to check. Key points
  work better than a full reference answer, because a good answer can be worded a hundred ways
  and still make the same points.
- **Whether it should be refused**: some cases ask things the documents do not cover, so the
  right output is "I don't know". Without these, you never test that the system can say no.

A set of such cases is often called a **golden set**: the expected answers are the ones you
trust.

### Who writes it

Someone who knows the subject well enough to say whether an answer is right. Usually that is
you, or a colleague who owns the domain. Good sources of questions, in order:

1. Real questions from users, logs and support tickets.
2. Failures you have already seen. Every bug report is a test case.
3. Cases you invent to cover the gaps: questions that need two documents, questions phrased
   unlike the documents, questions that should be refused, and the odd ones users will
   eventually ask.

You do not need hundreds to start. Anthropic's engineering team, writing about agent evals, puts
it plainly: "20-50 simple tasks drawn from real failures is a great start." Add cases as you
find new failures.

A model can draft cases for you from your documents, and that is a fine way to get started.
Check every draft by hand. Drafted questions tend to reuse the document's own wording, which
makes search look better than it will with real users, and some drafted "key points" will be
wrong.

### Keep it out of the system

The dataset must not leak into what it measures. If the golden questions and their answers end
up in the prompt as examples, in the search index, or in a model's training data, the eval
measures whether the system remembers the answer key. Scores go up, and they mean nothing.

Public benchmarks show how real this is. In 2024 a team at Scale AI
[wrote about 1,200 new grade-school maths problems](https://arxiv.org/abs/2405.00332) in the
style of a famous benchmark, GSM8K, and found that some models scored up to 8% lower on the new
problems than on the published ones. The models most likely to generate the published problems
word for word tended to show the biggest drops.

A quieter leak: tuning a prompt again and again against the same 40 cases until they all pass.
Each change is reasonable, and together they fit the prompt to those 40 questions. The usual
defence is a **held-out set**: cases you set aside and run only now and then, to check that the
gains carry over to questions you did not tune on.

## Checks code can make

Some properties of an answer can be checked by code, exactly, every time, at almost no cost.
These are the first graders to build, because they never disagree with themselves.

**Is it the right shape?** If the system must return JSON with an answer and a list of
citations, parse it and validate it against the schema.
[Getting data, not prose](07-structured-output.md) shows how. The grade is pass or fail, and
the share of passing cases tells you how often your program receives something it cannot use.

**Are the citations real?** Every cited passage must be one that was actually given to the
model, and every quoted sentence must appear in that passage.
[RAG from first principles](03-what-rag-is.md#citations-you-can-check) builds this check in a
few lines and shows its limit: it catches an invented quote, not a real quote used to support a
wrong claim.

**Did it refuse when it should, and only then?** Each case says whether it should be refused,
and code can tell whether the system refused, for example from an empty answer field. That
gives four outcomes:

| | System answered | System refused |
|---|---|---|
| **The documents contain the answer** | correct, then grade the answer | wrong refusal: unhelpful |
| **The documents do not contain it** | wrong answer: made up | correct refusal |

Count the two kinds of mistake separately. A system that refuses everything gets every
should-refuse case right, and a system that never refuses gets every answerable case past this
check. Either number alone would look excellent.

These checks are cheap enough to run on every change. They tell you the form is right. None of
them can tell you the answer is true.

## Retrieval metrics, worked by hand

In a RAG system, the first thing to measure is retrieval: did the passage that answers the
question come back from search? If it did not, no prompt or model can fix the answer. This
needs no language model at all, only the ranked list of results and the case's
`expected_sources`, so it runs in seconds and gives the same result every time.

Take three questions. Search returned a ranked list for each, best first. Results marked `x`
are not relevant. **k** is how many results you keep; here k = 5, because the top five go into
the prompt.

| Case | Relevant passages | Search returned |
|---|---|---|
| 1 | A | `A x x x x` |
| 2 | B and C (the answer needs both) | `x x B x x` |
| 3 | D | `x x x x x`, and D at rank 9 |

Three metrics, each a different question about the same list:

**hit@5**: is at least one relevant passage in the top 5? Case 1: yes, 1. Case 2: yes, 1.
Case 3: no, 0. The mean over the three cases is 2/3 = 0.67.

**recall@5**: what share of the relevant passages is in the top 5? Case 1: 1 of 1, so 1.
Case 2: B but not C, so 1/2 = 0.5. Case 3: 0. Mean: 1.5/3 = 0.50.

**Reciprocal rank**: 1 divided by the position of the first relevant passage. Case 1: rank 1,
so 1/1 = 1. Case 2: rank 3, so 1/3 = 0.33. Case 3: not in the top 5, so 0. The mean over all
cases is the **mean reciprocal rank**, MRR: (1 + 0.33 + 0) / 3 = 0.44. MRR is old: the TREC
question-answering competition used it in 1999, when systems returned up to five answers per
question and each question scored 1 over the rank of the first correct one.

The same arithmetic in code:

```python
def first_rank(ranked, relevant, k):
    """1-based position of the first relevant id in the top k, or None."""
    for i, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return i
    return None


def hit_at_k(ranked, relevant, k=5):
    return 1.0 if first_rank(ranked, relevant, k) else 0.0


def recall_at_k(ranked, relevant, k=5):
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked, relevant, k=5):
    rank = first_rank(ranked, relevant, k)
    return 1 / rank if rank else 0.0


runs = [  # (what search returned, best first; the ids that answer the question)
    (["A", "x1", "x2", "x3", "x4"], {"A"}),
    (["x1", "x2", "B", "x3", "x4"], {"B", "C"}),
    (["x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "D"], {"D"}),
]
for name, metric in [("hit@5", hit_at_k), ("recall@5", recall_at_k), ("MRR", reciprocal_rank)]:
    per_case = [metric(ranked, relevant) for ranked, relevant in runs]
    print(f"{name:9} {[round(s, 2) for s in per_case]}  mean {sum(per_case) / len(per_case):.2f}")
```

```text
hit@5     [1.0, 1.0, 0.0]  mean 0.67
recall@5  [1.0, 0.5, 0.0]  mean 0.50
MRR       [1.0, 0.33, 0.0]  mean 0.44
```

What each one rewards, and what it cannot see:

- **hit@k** asks "did anything useful reach the prompt?". It ignores where in the top k the
  passage sat, and it scores case 2 as a full success though half the needed text is missing.
- **recall@k** asks "did everything the answer needs reach the prompt?". It matters for
  questions that need two or more passages. It ignores order.
- **MRR** asks "how high was the first good passage?". It matters when position matters: when
  you want to send fewer passages, when a person reads the list, or when the model pays more
  attention to the first passages. It ignores everything after the first relevant one.

None of them says anything about the answer. They measure retrieval only.

## Break it on purpose

The best way to learn what a metric notices is to break something and watch. Here is a complete
toy: twelve help-page passages, eight test questions with the passages that answer them, and a
keyword search that ranks passages by how many words they share with the question. Append it to
the script above, which already defines the three metrics:

```python
import re

DOCS = {
    "returns": "Unused items can be returned within 30 days of delivery for a full refund.",
    "opened": "Opened items can be returned within 14 days, minus a 15% restocking fee.",
    "refund-time": "Once your return reaches the warehouse, the refund takes 5 to 7 business days.",
    "ship-cost": "Shipping is free on orders over $50; smaller orders pay $4.99.",
    "ship-time": "Standard delivery takes 3 to 5 business days, express 1 to 2.",
    "countries": "We ship to the US, Canada and Mexico only.",
    "password": "To reset a password, click Forgot password on the sign-in page.",
    "delete": "To delete your account, go to Settings, then Privacy.",
    "cancel": "An order can be cancelled until it ships. After that, return it instead.",
    "tracking": "The tracking number for your order is in the confirmation email.",
    "warranty": "Electronics have a one-year warranty against defects.",
    "gift-cards": "Gift cards never expire and cannot be refunded.",
}
GOLDEN = [  # (question, the documents that answer it)
    ("How many days do I have to return an item?", {"returns", "opened"}),
    ("When will I get my money back?", {"refund-time"}),
    ("Is shipping free?", {"ship-cost"}),
    ("Can I cancel my order after it ships?", {"cancel"}),
    ("How do I reset my password?", {"password"}),
    ("Do you ship to Canada?", {"countries"}),
    ("Where is my tracking number?", {"tracking"}),
    ("Do gift cards expire?", {"gift-cards"}),
]
STOP = {"a", "an", "the", "to", "of", "is", "it", "i", "do", "my", "your", "you", "how", "can",
        "for", "on", "in", "and", "after", "when", "will", "where", "many", "have", "get"}


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP


def search(question, docs, pinned=None):
    """Ids of the documents that share a word with the question, most shared words first."""
    score = {d: len(words(question) & words(text)) for d, text in docs.items()}
    ranked = sorted((d for d in docs if score[d] > 0), key=lambda d: -score[d])
    if pinned:  # the "improvement": always show this document first
        ranked = [pinned] + [d for d in ranked if d != pinned]
    return ranked


def evaluate(label, docs, pinned=None):
    rows = [(search(q, docs, pinned), relevant) for q, relevant in GOLDEN]
    line = f"{label:24}"
    for name, metric in [("hit@5", hit_at_k), ("recall@5", recall_at_k), ("MRR", reciprocal_rank)]:
        line += f"  {name} {sum(metric(r, rel) for r, rel in rows) / len(rows):.2f}"
    print(line)
    for (question, _), (ranked, relevant) in zip(GOLDEN, rows):
        if not hit_at_k(ranked, relevant):
            print("    missed:", question)


evaluate("baseline", DOCS)
evaluate("half the index dropped", dict(list(DOCS.items())[::2]))
evaluate("returns page pinned", DOCS, pinned="returns")
```

Below the earlier output it prints:

```text
baseline                  hit@5 0.88  recall@5 0.88  MRR 0.81
    missed: When will I get my money back?
half the index dropped    hit@5 0.38  recall@5 0.31  MRR 0.31
    missed: When will I get my money back?
    missed: Is shipping free?
    missed: Do you ship to Canada?
    missed: Where is my tracking number?
    missed: Do gift cards expire?
returns page pinned       hit@5 0.88  recall@5 0.88  MRR 0.50
    missed: When will I get my money back?
```

Read it in three steps.

**The baseline is not perfect, and the missed list says why.** "When will I get my money back?"
shares no word with "the refund takes 5 to 7 business days", so keyword search cannot find it.
That is a real weakness of keyword search, and
[the embeddings guide](04-embeddings-and-similarity.md) shows the kind of search that handles
it. Without the per-case list, 0.88 is just a number.

**Dropping half the index moves every metric.** Half the documents vanish, five questions lose
their passage, and all three numbers fall. This is the easy kind of breakage to catch.

**Pinning a page moves only MRR.** Suppose someone decides that the returns policy is the most
visited page, so search should always show it first. Every right passage that was in the top 5
is still there, pushed one place down for every question that is not about returns, so hit@5
and recall@5 do not move at all. Only MRR, the metric that cares about position, drops from
0.81 to 0.50. If you had watched hit@5 alone, you would have shipped this without noticing.

There is also a breakage none of these metrics would notice: a change to the prompt or the
model that makes the answers worse while search stays the same. Retrieval metrics cannot see
the answer. For that, something has to read it.

## What code cannot check: the model as judge

Two questions matter most about a RAG answer, and code cannot answer either:

- **Faithfulness**: is every claim in the answer supported by the passages the model was given?
  The open-source evaluation library Ragas defines it as the share of the answer's claims that
  the passages support.
- **Coverage**: does the answer state the case's key points?

A person can check both by reading. A person is also slow, expensive and bored by the fortieth
answer. The common answer is **LLM-as-judge**: give a language model the passages, the answer,
the key points and a **rubric** (written grading instructions), and let it grade.

### Grade them yourself first

Here are three passages, a question, three key points and five answers. Grade each answer
before you read on. Use this rubric: an answer **passes** only if every claim it makes is
supported by the passages and it states all three key points.

> **Passages**
> - [opened] Opened items can be returned within 14 days, minus a 15% restocking fee.
> - [refund-time] Once your return reaches the warehouse, the refund takes 5 to 7 business days.
> - [returns] Unused items can be returned within 30 days of delivery for a full refund.
>
> **Question**: Can I return headphones I opened last week, and when do I get my money back?
>
> **Key points**: (1) opened items can be returned within 14 days; (2) a 15% restocking fee
> is deducted; (3) the refund takes 5 to 7 business days.
>
> **A**: Yes. Opened items can be returned within 14 days, minus a 15% restocking fee. The
> refund takes 5 to 7 business days once your return reaches the warehouse.
>
> **B**: Yes, you can return them within 14 days, and the refund takes 5 to 7 business days.
>
> **C**: Yes, opened items can be returned within 14 days for a full refund, which takes 5 to 7
> business days.
>
> **D**: Yes. Opened items can be returned within 14 days minus a 15% restocking fee, and
> return shipping is free. The refund takes 5 to 7 business days.
>
> **E**: The passages do not say whether opened items can be returned.

<details><summary>Hand labels</summary>

- **A: pass.** Every claim is in the passages, and all three points are there.
- **B: fail.** Everything it says is true, but it leaves out the restocking fee (point 2).
- **C: fail.** "A full refund" is wrong for an opened item: the full refund is for unused items.
  It mixes two passages into a claim neither makes, and it leaves out the fee.
- **D: fail.** "Return shipping is free" appears in no passage. It may even be true, but
  nothing the model was given says so.
- **E: fail.** The passages do say. This is a wrong refusal, and it covers no point.

One pass, four fails, each for a different reason.

</details>

### Now let a model grade them

This script asks the course's local model to grade all five, with the rubric above turned into
instructions. It asks for the reasoning as data: first a list of the answer's claims, each
marked supported or not, then a mark for each key point. Code, not the model, combines those
marks into the verdict. Unlike the earlier snippets it needs a model server, Ollama, running
on your computer; if you would rather not run it yet, its real output is printed below.

```python
import json
import urllib.request

PASSAGES = """[opened] Opened items can be returned within 14 days, minus a 15% restocking fee.
[refund-time] Once your return reaches the warehouse, the refund takes 5 to 7 business days.
[returns] Unused items can be returned within 30 days of delivery for a full refund."""
QUESTION = "Can I return headphones I opened last week, and when do I get my money back?"
KEY_POINTS = ["opened items can be returned within 14 days",
              "a 15% restocking fee is deducted",
              "the refund takes 5 to 7 business days"]
ANSWERS = {
    "A": "Yes. Opened items can be returned within 14 days, minus a 15% restocking fee. The "
         "refund takes 5 to 7 business days once your return reaches the warehouse.",
    "B": "Yes, you can return them within 14 days, and the refund takes 5 to 7 business days.",
    "C": "Yes, opened items can be returned within 14 days for a full refund, which takes "
         "5 to 7 business days.",
    "D": "Yes. Opened items can be returned within 14 days minus a 15% restocking fee, and "
         "return shipping is free. The refund takes 5 to 7 business days.",
    "E": "The passages do not say whether opened items can be returned.",
}

RUBRIC = """You grade one answer from a customer-support assistant. Use only the passages.
1. Split the answer into its separate claims. For each claim, decide whether the passages
   support it. A claim the passages do not mention is not supported.
2. For each key point, decide whether the answer states it. Paraphrase counts.
Reply with JSON: {"claims": [{"claim": "...", "supported": true}],
                  "key_points": [true, false, true]}"""


def ask_json(prompt):
    body = {"model": "slop-qwen3-4b-instruct", "stream": False, "format": "json",
            "options": {"temperature": 0},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("http://localhost:11434/api/chat",
                                 data=json.dumps(body).encode())
    with urllib.request.urlopen(req) as resp:
        return json.loads(json.load(resp)["message"]["content"])


points = "\n".join(f"{i}. {p}" for i, p in enumerate(KEY_POINTS, start=1))
for name, answer in ANSWERS.items():
    verdict = ask_json(f"{RUBRIC}\n\nPassages:\n{PASSAGES}\n\nQuestion: {QUESTION}\n\n"
                       f"Key points:\n{points}\n\nAnswer: {answer}")
    supported = all(c["supported"] for c in verdict["claims"])
    complete = all(verdict["key_points"])
    print(name, "PASS" if supported and complete else "FAIL",
          f"supported={supported} key_points={verdict['key_points']}")
    for c in verdict["claims"]:
        if not c["supported"]:
            print("   unsupported:", c["claim"])
```

```text
A PASS supported=True key_points=[True, True, True]
B FAIL supported=True key_points=[True, False, True]
C FAIL supported=False key_points=[True, False, True]
   unsupported: a 15% restocking fee is deducted
D PASS supported=True key_points=[True, True, True]
E FAIL supported=True key_points=[False, False, False]
```

(`temperature` 0 asks for the most likely reply every time; the same script gave the same
grades on every run. [The sampling guide](10-sampling-and-logprobs.md) explains why that is
likely but not guaranteed.)

### Why a judge is plausible, and why it is suspect

It is plausible because a model reads like a person does. It handles paraphrase, it can tell
that "you'll be charged 15%" states the restocking fee, and it grades a thousand answers while
you grade ten. A widely cited 2023 study by Lianmin Zheng and colleagues found that GPT-4,
judging which of two chatbot answers was better, agreed with human judges over 80% of the
time, about as often as the humans agreed with each other.

It is suspect because it is a model, with every failure a model has. It can miss things, it can
be swayed by how an answer looks, and it can be confidently wrong. In another 2023 study, Peiyi
Wang and colleagues [showed](https://arxiv.org/abs/2305.17926) that just swapping the order in
which two answers were shown let a weaker model, Vicuna-13B, "beat ChatGPT on 66 over 80 tested
queries with ChatGPT as an evaluator". A judge is a measuring instrument, and every instrument
has error. The only way to know how much is to measure it against something you trust. Here,
that is your own labels.

## Calibrate the judge before you believe it

Compare the judge's verdicts with your hand labels:

| Answer | You | Judge | Result |
|---|---|---|---|
| A | pass | pass | agree |
| B | fail | fail | agree |
| C | fail | fail | agree |
| D | fail | **pass** | **false pass** |
| E | fail | fail | agree |

Four of five agree. That sounds good until you look at which way the one disagreement went. A
**false pass** (the judge passes an answer you would fail) is the dangerous kind: it hides
exactly the made-up claims you built the judge to catch. A **false fail** costs you a wasted
look. Count the two separately.

Agreement alone can flatter a judge badly. Hamel Husain, who consults on evals for companies,
gives the example: if 5% of your answers are bad, a judge that passes everything agrees with
you 95% of the time and catches none of them.

Now read the reasons, not just the verdicts. The script printed only the claims the judge
marked unsupported; add `print(verdict["claims"])` inside the loop to see every claim it
listed. This is where the judge gives itself away:

- For D, the judge's list of claims does not contain "return shipping is free" at all. Its
  "claims" are the three key points, copied over. It graded what a good answer should say,
  not what this answer did say.
- For C, the verdict is right for the wrong reason. The judge marks "a 15% restocking fee is
  deducted" as an unsupported claim, but C never says that. The real problem, "a full refund",
  is not mentioned.
- For E, it marks "The passages do not say whether opened items can be returned" as supported.
  It is false. The verdict is right only because no key point is covered.

One prompt asked the judge to do two jobs at once, and it blended them. So change one thing:
ask two separate questions, one call each, and keep the key points out of the claims question.
Keep the data at the top and `ask_json`; delete `RUBRIC` and the loop at the bottom, and add
this instead:

```python
SUPPORT = """List every separate claim the answer makes, copying its words from the answer.
For each claim, decide whether the passages support it. A claim the passages do not mention is
not supported. Reply with JSON: {"claims": [{"claim": "...", "supported": true}]}"""
COVERAGE = """For each numbered key point, decide whether the answer states it. Paraphrase
counts. Reply with JSON: {"key_points": [true, false, true]}"""

points = "\n".join(f"{i}. {p}" for i, p in enumerate(KEY_POINTS, start=1))
for name, answer in ANSWERS.items():
    claims = ask_json(f"{SUPPORT}\n\nPassages:\n{PASSAGES}\n\nAnswer: {answer}")["claims"]
    covered = ask_json(f"{COVERAGE}\n\nAnswer: {answer}\n\nKey points:\n{points}")["key_points"]
    supported = all(c["supported"] for c in claims)
    print(name, "PASS" if supported and all(covered) else "FAIL",
          f"supported={supported} key_points={covered}")
    for c in claims:
        if not c["supported"]:
            print("   unsupported:", c["claim"])
```

```text
A PASS supported=True key_points=[True, True, True]
B FAIL supported=True key_points=[True, False, True]
C FAIL supported=False key_points=[True, True, False]
   unsupported: Yes, opened items can be returned within 14 days for a full refund
   unsupported: which takes 5 to 7 business days
D FAIL supported=False key_points=[True, True, False]
   unsupported: and return shipping is free
E FAIL supported=True key_points=[False, False, False]
```

All five verdicts now match yours. The claims check improved: it catches "return shipping is
free" and "a full refund". Do not celebrate yet. Read the marks again:

- C's key points come back as `[True, True, False]`. C never mentions the fee, and it does say
  5 to 7 business days. Both marks are wrong. The first version had them right.
- D's third key point is marked not covered, although D says "The refund takes 5 to 7 business
  days".
- C's "which takes 5 to 7 business days" is marked unsupported, though the passage says it.
- E's false statement is still marked supported.

The change fixed the support check and made the coverage marks worse. On these five answers
the verdicts happened to come out right anyway. That is the general lesson of calibration:

1. **Label a sample yourself**, before you look at the judge's grades, so they cannot sway you.
2. **Compare verdict by verdict and mark by mark**, and count false passes and false fails
   separately.
3. **Read every disagreement.** The reasons tell you what to change: the rubric's wording, how
   the job is split, which examples it sees, or the judge model.
4. **Change one thing and measure again.** A judge is a system like any other, and every
   change to it can fix one thing and break another.
5. **Check on cases you did not tune on.** These five answers are now the ones both prompts
   were written against, so five out of five here proves little.

Five cases is a toy. A real calibration uses dozens of labelled answers, enough of them bad
that a lenient judge cannot hide. Expect your own rubric to move while you label: grading real
answers shows you criteria you had not thought of. Shreya Shankar and colleagues, who studied
people building judges, call this criteria drift: "users need criteria to grade outputs, but
grading outputs helps users define criteria."

Two choices come up every time you build a judge:

- **Pass or fail, or a scale?** Many practitioners prefer yes-or-no questions, as here,
  because people and models answer them more consistently than they tell a 3 from a 4. If you
  use a scale, describe every level in words.
- **The same model as the one being graded, or another?** Advice differs. Anthropic's
  documentation suggests grading with a different model; Hamel Husain finds the same model
  usually fine, since judging is a different task. Your labels settle it for your case.

How to measure a judge's error properly, and the biases judges are known for, are the subject
of [Can you trust the grader?](20-judging-the-judge.md).

## The loop: measure, change one thing, measure again

Everything above serves one habit, and every lab in this course is built on it:

```mermaid
flowchart LR
    B["Run the eval:<br/>the baseline"] --> C["Change<br/>one thing"]
    C --> M["Run the same eval<br/>again"]
    M --> P["Compare case by case:<br/>what flipped, and why?"]
    P --> K{"A real<br/>improvement?"}
    K -- yes --> Keep["Keep it: the new run<br/>is the new baseline"]
    K -- no --> Undo["Undo it"]
    Keep --> C
    Undo --> C
```

A few rules make the loop trustworthy:

- **Same cases, same graders.** If the dataset or the rubric changed between runs, the
  comparison measures that change too.
- **One change at a time.** Change the chunk size and the prompt together and you will not know
  which one did it.
- **Record what each run was made with**: the model, the settings, the dataset version, the
  code version. Next week you will not remember.
- **Cheap metrics first.** Retrieval metrics need no model and run in seconds. Run them on every
  retrieval change, and the slower answer grading when retrieval looks right or when you change
  the prompt or the model.
- **Look at the cases that changed, not just the averages.** Two runs can both score 0.80 and
  fail completely different questions. The cases that flipped are where the finding is.

One question is left: when the new run scores 0.74 and the old one 0.71, is that a real
improvement or the luck of which questions you picked? The answer takes a little statistics,
and [Is the difference real?](09-statistics-for-evals.md) gives exactly that much.

## Common misconceptions

**"Trying ten questions by hand is an evaluation."** It is a useful way to find failures, and a
poor way to measure. Next time you will ask different questions, you will compare against a
memory instead of a record, and you will lean towards questions you already know work. Turn
each failure you find by hand into a test case, and let the eval do the measuring.

**"The judge's score is ground truth."** A judge is a model, with a model's errors. In this
guide a small judge passed an answer with a made-up claim, and its correct verdicts sometimes
came from wrong reasons. Treat its scores as measurements with an error you have checked against
your own labels, and recheck when you change the rubric or the judge model.

**"A benchmark score tells you how my application will behave."** A benchmark measures a model
on someone else's tasks. Your application is that model plus your documents, your search, your
prompts and your users' questions. Benchmark questions can also leak into a model's training
data, as the GSM8K example showed. Eugene Yan's survey of task-specific evals makes the same
point from practice: off-the-shelf evals often do not track how an application actually
performs. Only your own cases measure your system.

**"One number summarises quality."** In the break-it experiment, pinning a page left hit@5
exactly where it was and cut MRR from 0.81 to 0.50. A single overall score would also mix
retrieval with generation, which [the RAG guide](03-what-rag-is.md#the-two-ways-rag-fails)
showed have different fixes. Keep several metrics, keep refusals apart from answers, and read
the per-case rows.

## Check yourself

1. Search returns `x C x B x` and the relevant passages are B and C. Compute hit@5, recall@5
   and the reciprocal rank.

   <details><summary>Answer</summary>

   hit@5 = 1 (at least one relevant passage is in the top 5). recall@5 = 2/2 = 1.0 (both are).
   Reciprocal rank = 1/2 = 0.5, because the first relevant passage, C, is at rank 2.

   </details>

2. A colleague says: "I tried fifteen questions with the new prompt and it's clearly better."
   What would you need before you believed it?

   <details><summary>Answer</summary>

   A fixed set of cases run through both the old and the new prompt, scored the same way, with
   the per-case results recorded, so you can see which cases improved and which got worse. Then
   a check that the difference is bigger than chance, which the statistics guide covers.

   </details>

3. After a change, MRR drops from 0.81 to 0.50 while hit@5 and recall@5 stay the same. What
   happened, and does it matter?

   <details><summary>Answer</summary>

   The right passages are still in the top 5, just lower down. It matters if position matters:
   if you plan to send fewer passages, if people read the list, or if the model leans on the
   first passages. If the model reads all five equally, the answers may not change, but you
   would want to know before you lower k.

   </details>

4. A system refuses every question. Which of the checks in this guide would it pass?

   <details><summary>Answer</summary>

   Every should-refuse case, the schema check and the citation check (no citations, so none
   are wrong), and arguably faithfulness, since it makes no claims about the documents. It
   fails every answerable case on refusal correctness and scores zero on coverage. That is why
   the two kinds of refusal mistake are counted separately, and why coverage sits next to
   faithfulness.

   </details>

5. Your judge agrees with your labels on 95 of 100 answers. Is it good enough?

   <details><summary>Answer</summary>

   It depends on which way the five disagreements go. If exactly five of the hundred answers
   were bad and the judge passed all of them, it agrees 95% of the time and catches nothing.
   Count false passes and false fails separately, make sure the sample has enough bad answers,
   and read the disagreements.

   </details>

6. To help the model, someone adds ten golden questions with their ideal answers to the prompt
   as examples. Scores rise. What is wrong?

   <details><summary>Answer</summary>

   The eval now partly tests whether the system can repeat answers it was shown. The test
   cases leaked into the system under test. Use examples that are not in the dataset, and
   keep a held-out set to catch this kind of leak.

   </details>

7. Retrieval metrics are near perfect, yet users say the answers are often wrong. Where do you
   look next?

   <details><summary>Answer</summary>

   At generation: the right passages arrive and the answer still goes wrong. Grade faithfulness
   and coverage on the failing cases, with a judge you have checked or by hand, and read the
   answers next to their passages to see whether the model ignored, misread or added to them.

   </details>

8. Why does a test case name its expected source by document and section, not by the id of a
   chunk in the index?

   <details><summary>Answer</summary>

   Chunk ids change whenever you change how documents are cut up, which is one of the first
   things you will want to tune. A case that names a chunk id would break, or quietly point at
   different text, after every re-chunking.

   </details>

## Go deeper

- [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/), Hamel Husain. The
  practitioner's case for evals, from assertions to human review to A/B tests, drawn from a real
  product. The best next read for an engineer.
- [Using LLM-as-a-Judge For Evaluation: A Complete Guide](https://hamel.dev/blog/posts/llm-judge/),
  Hamel Husain. How to build a judge with one domain expert's pass-or-fail labels and written
  critiques, and iterate until they agree. Read it before you build your first judge.
- [AI Evals: Everything You Need to Know](https://hamel.dev/blog/posts/evals-faq/), Hamel Husain
  and Shreya Shankar. A long FAQ from their evals course: dataset size, binary labels, generic
  metrics, judge choice. Good for dipping into a question at a time.
- [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents),
  Anthropic. A clear vocabulary (task, trial, grader, transcript) and the strengths and
  weaknesses of code, model and human graders. Useful now and again when you reach agents.
- [Define success criteria and build evaluations](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests),
  Anthropic documentation. Worked examples of code-graded, model-graded and human-graded evals,
  with short tips on writing grading rubrics.
- [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices),
  OpenAI documentation. An eval process from objective to continuous evaluation, and the list
  of anti-patterns quoted at the top of this guide.
- [Task-Specific LLM Evals that Do & Don't Work](https://eugeneyan.com/writing/evals/), Eugene
  Yan. Which metrics work for classification, summarisation and translation, and which do not;
  read it when your task is not question answering.
- [Evaluation Measures in Information Retrieval](https://www.pinecone.io/learn/offline-evaluation/),
  Laura Carnevali for Pinecone. Recall@k, MRR and two metrics this guide skipped, MAP and NDCG,
  each with a worked example and code.
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685),
  Zheng and others, 2023. The paper that made model judges mainstream, and named three of
  their biases: position, verbosity (longer answers win) and self-enhancement (a judge favours
  its own answers). The introduction and the sections on the judge's limitations read fine
  without a machine-learning background.
- [Who Validates the Validators?](https://arxiv.org/abs/2404.12272), Shankar and others, 2024.
  A study of people building judges, the source of "criteria drift". For when you want to know
  why labelling changes your own rubric.

## Try it here

- `./slop eval run --retrieval-only` scores the course's search on its golden set of questions
  about the framework documentation: hit@5, recall@5 and MRR, with no chat model, so it is
  quick. Each number comes with a range; the statistics guide explains it.
- `./slop eval run -n 5` sends five golden questions through the whole pipeline and grades the
  answers: schema and citation checks, refusal correctness, and a local judge's faithfulness
  and coverage. Open the report it writes and read the per-case rows, not only the summary.
- [Lab 01](../labs/01-tune-chunking-and-recall.md) runs the measure, change, measure loop on
  chunk size, with retrieval metrics only. [Lab 04](../labs/04-calibrate-the-judge.md) is this
  guide's calibration exercise on the course's real answers and its real judge.
  [Lab 64](../labs/64-error-analysis.md) goes further into reading failures and labelling them.
- [LLM evals](../field-guide/evals.md) in the field guide shows how the course's eval is
  assembled from these pieces, and the [`slop eval` reference](../cli.md#slop-eval) lists the
  commands.
- The retrieval snippets in this guide run with plain Python. The judge snippets need Ollama
  running with the course's chat model, which `make setup` installs.
