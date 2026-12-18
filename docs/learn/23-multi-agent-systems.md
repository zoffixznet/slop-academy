# More than one agent: when splitting the work helps and when it does not

*Level 3, about 30 minutes. Read it after [Tools and agents: letting the model decide what to do
next](13-tool-calling-and-the-agent-loop.md), [Graphs, state and checkpoints: workflows that
branch, pause and resume](16-graphs-state-and-checkpoints.md) and [Memory is just text you choose
to send again](19-memory-and-context-management.md) (Level 2 of the RAG depth and Agents tracks;
read it now if your track left it out): it assumes you know the agent loop and its limits, what
a reducer is, and why a smaller context gives better answers.* The experiment calls
the course's chat model, `slop-qwen3-4b-instruct`, through Ollama, using only Python's standard
library; your numbers will differ from the ones shown, but not their shape. The arithmetic
snippet near the end runs offline. Save the files in one new folder and run each with
`python NAME.py`.

## Why this matters

In June 2025, on consecutive days, two companies that build agents published opposite advice.
Cognition, which makes the coding agent Devin, posted "Don't Build Multi-Agents". The next day
Anthropic described the research feature of its Claude app: a lead agent that hands parts of a
question to several sub-agents searching at the same time. On Anthropic's own set of research
test questions it beat a single agent by 90.2%, and it used about 15 times the tokens of a chat.

Both are right, about different kinds of task. Here is a small version of the same tension,
measured for this guide: one question comparing three price plans, ten runs of each of four
setups, counting how often the answer recommended the right plan.

- One agent, as first written: 0 of 10.
- The same agent with one more sentence in its prompt: 8 of 10, in two model calls.
- A planner model that splits the question among three worker agents: 0 of 10, in eight calls.
- Three workers again, with the split written in code: 10 of 10, in seven calls.

The number of agents did not decide the result. How the work was cut, and what each part could
see, did.

After this guide you can:

- say what a multi-agent system is in terms of model calls, prompts and your own code;
- name what splitting buys and costs, and recognise the tasks where it pays;
- draw the four common shapes and say who is in control in each;
- decide what is shared, how results merge and how the whole thing stops;
- test whether a team of agents beat one agent, instead of assuming it.

## An agent is a prompt and some tools

In [guide 13](13-tool-calling-and-the-agent-loop.md) an agent was a loop in your code: call the
model with a list of messages and some tool definitions, run the tools it asks for, append the
results, repeat until it answers. Now call that loop, and then the model, with different
arguments (a sketch; the next section has the runnable version):

```python
report = run_agent("Research one question by searching the help pages. Reply with a short "
                   "report, with the exact numbers.", "What does the Team plan cost?")
answer = chat([{"role": "system", "content": "Answer the user's question from the reports."},
               {"role": "user", "content": question + "\n\n" + report}])
```

That is two agents; people would call them a researcher and a writer. They use the same model,
on the same server, in the same Python process. What makes them different agents is only a
different system prompt, a different set of tools (the writer has none), a separate list of
messages, and a place in your program's control flow. The "conversation" between them is the
variable `report`: a string returned by one function and pasted into the next one's messages.
Nobody talks to anybody. Your code copies text.

So a **multi-agent system** is several model calls, usually several agent loops, each with its
own prompt, tools and message list, joined by control flow that your code or a model decides.
The agent that splits the work and combines the results is the **orchestrator** (also called the
supervisor, manager or lead agent). The agents it gives work to are **workers**, or sub-agents.

An analogy: each worker is a contractor you never meet, with no memory. It knows only the brief
you hand it, and you learn only what it writes in its report. The analogy breaks in a useful
place: a real contractor phones you with questions, remembers last week and can see what the
other contractors are doing. A worker can do none of that unless your code builds it in.

## One question, four ways

Twelve short help pages for a file-storage service, a keyword search that returns the two
best-matching pages, and one question that needs facts from three of them:

```text
Compare the Basic, Team and Enterprise plans on price, storage and support response time.
Which one suits a 12-person team that needs support answers within 4 hours, weekends included?
```

The right answer is Enterprise. Basic allows only 3 users, and Team's support answers within 3
hours on weekdays only. Each plan has one page, so a complete answer needs at least two searches.

<details><summary>plans.py: the pages, the search and the checks</summary>

```python
"""Twelve short pages about a file-storage service, a keyword search, and the answer checks."""
import re

PAGES = {
    "basic": "Basic plan. Basic costs $6 per user per month and allows up to 3 users. It "
             "includes 50 GB of storage. Support is by email, with a reply within 2 business days.",
    "team": "Team plan. Team costs $15 per user per month for up to 25 users. It includes 1 TB "
            "of storage. Chat support replies within 3 hours on weekdays; requests sent at the "
            "weekend are answered on the next business day.",
    "enterprise": "Enterprise plan. Enterprise costs $32 per user per month, with no limit on "
                  "users. It includes 5 TB of storage. Phone support is open 24 hours a day, "
                  "every day, and answers within 1 hour.",
    "extra-storage": "Extra storage. Any plan can add storage at $2 per 100 GB each month.",
    "contact": "Contacting support. Open a ticket from the Help menu and include your account "
               "name; the support team answers in the order tickets arrive.",
    "prices": "Prices and tax. Prices exclude sales tax, which is added to each invoice.",
    "refunds": "Refunds. Any plan can be cancelled within 30 days for a full refund.",
    "security": "Security. All plans encrypt files at rest and in transit. Enterprise adds "
                "single sign-on.",
    "export": "Data export. Every plan can export all files as a zip archive from Settings.",
    "api": "API limits. Basic allows 1,000 API calls a day, Team 10,000 and Enterprise 100,000.",
    "billing": "Billing. Plans are billed monthly for each user; paying for a year saves 15%.",
    "trial": "Free trial. Team and Enterprise come with a 14-day free trial.",
}
STOP = {"the", "a", "an", "is", "it", "of", "in", "on", "at", "to", "and", "for", "do", "does",
        "what", "which", "how", "much", "are", "with", "per", "plan", "plans", "each"}


def words(text):  # lower case, a crude plural rule ("costs" matches "cost"), no stop words
    return {w.removesuffix("s") for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


def search_docs(query, k=2):
    """The k pages sharing the most words with the query."""
    ranked = sorted(PAGES.values(), key=lambda page: -len(words(query) & words(page)))
    return [page for page in ranked[:k] if words(query) & words(page)]


QUESTION = ("Compare the Basic, Team and Enterprise plans on price, storage and support "
            "response time. Which one suits a 12-person team that needs support answers within "
            "4 hours, weekends included?")
FACTS = {  # nine facts, one pattern each
    "Basic $6": r"\$6\b", "Team $15": r"\$15\b", "Enterprise $32": r"\$32\b",
    "Basic 50 GB": r"50 ?GB", "Team 1 TB": r"\b1 ?TB", "Enterprise 5 TB": r"\b5 ?TB",
    "Basic 2 days": r"\b(2|two) business days", "Team 3 h": r"\b(3|three) hours",
    "Enterprise 1 h": r"\b(1|one) hour\b",
}


def score(answer):
    """How many of the nine facts the answer states, and the plan it recommends."""
    found = sum(bool(re.search(p, answer, re.I)) for p in FACTS.values())
    pick = re.search(r"Recommendation:\W*(Basic|Team|Enterprise)", answer, re.I)
    return found, pick.group(1).title() if pick else None
```

</details>

<details><summary>loop.py: guide 13's model call and agent loop, cut down to one tool</summary>

```python
"""Guide 13's model call and agent loop, cut down to one tool, with counters threads can share."""
import json
import threading
import urllib.request

from plans import search_docs

MODEL = "slop-qwen3-4b-instruct"
USAGE = {"model calls": 0, "tokens in": 0, "tokens out": 0}
LOCK = threading.Lock()  # two workers may finish a call at the same moment
SEARCH = {"type": "function", "function": {
    "name": "search_docs",
    "description": "Search the storage service's help pages by keywords. Returns the two "
                   "best-matching pages.",
    "parameters": {"type": "object", "required": ["query"],
                   "properties": {"query": {"type": "string"}}}}}


def chat(messages, tools=None, schema=None):
    """One call to the model. With a schema, the reply is JSON that matches it."""
    body = {"model": MODEL, "messages": messages, "tools": tools or [], "stream": False,
            "think": False, "options": {"num_predict": 600}}
    if schema:
        body["format"] = schema
    request = urllib.request.Request("http://localhost:11434/api/chat",
                                     data=json.dumps(body).encode())
    with urllib.request.urlopen(request) as response:
        data = json.load(response)
    with LOCK:
        USAGE["model calls"] += 1
        USAGE["tokens in"] += data["prompt_eval_count"]
        USAGE["tokens out"] += data["eval_count"]
    return data["message"]


def run_agent(system, question, max_steps=8):
    """Call the model, run the searches it asks for, repeat until it answers."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    for _ in range(max_steps):
        reply = chat(messages, [SEARCH])
        messages.append(reply)
        if not reply.get("tool_calls"):
            return reply["content"]
        for call in reply["tool_calls"]:
            pages = search_docs(**call["function"]["arguments"])
            messages.append({"role": "tool", "tool_name": "search_docs",
                             "content": json.dumps(pages)})
    return "(no answer: out of steps)"
```

</details>

The four setups are short enough to read in full. Save this as `team.py`:

```python
"""One agent, and teams of agents, on the same question with the same model and search."""
import json
from concurrent.futures import ThreadPoolExecutor

from loop import chat, run_agent

RULES = ("Use only facts from the help pages, with the exact numbers. "
         "End with a line 'Recommendation: <plan name>'.")


def one_agent(question, thorough=False):
    system = "You answer questions about a file-storage service's plans. Search its help pages. "
    if thorough:  # the only difference between the first two setups
        system += "Search for each plan separately, and check every point the question asks. "
    return run_agent(system + RULES, question)


WORKER = ("Research one question about a file-storage service by searching its help pages. "
          "Reply with a short report of what you found, with the exact numbers.")


def fan_out_and_merge(question, subquestions, log):
    with ThreadPoolExecutor() as pool:  # the workers run side by side
        reports = list(pool.map(lambda sub: run_agent(WORKER, sub, max_steps=5), subquestions))
    log.update(subquestions=subquestions, reports=reports)
    notes = "\n\n".join(f"Report on '{s}':\n{r}" for s, r in zip(subquestions, reports))
    return chat([{"role": "system", "content": "Answer the user's question from the research "
                                               "reports. " + RULES},
                 {"role": "user", "content": f"{question}\n\n{notes}"}])["content"]


MAX_WORKERS = 3
PLAN = {"type": "object", "required": ["subquestions"],
        "properties": {"subquestions": {"type": "array", "items": {"type": "string"}}}}


def planner_and_workers(question, log):
    """A model chooses the split."""
    plan = chat([{"role": "system", "content": "Split the user's question into at most 3 "
                  "sub-questions that can be researched separately. Reply in JSON."},
                 {"role": "user", "content": question}], schema=PLAN)
    planned = json.loads(plan["content"])["subquestions"]
    log["planned"] = planned
    return fan_out_and_merge(question, planned[:MAX_WORKERS], log)  # the bound is in code


def fixed_split(question, log):
    """Your code chooses the split: one worker per plan."""
    subquestions = [f"What does the {plan} plan cost, how much storage does it include, and "
                    f"how fast does its support reply?" for plan in ("Basic", "Team", "Enterprise")]
    return fan_out_and_merge(question, subquestions, log)
```

The team adds little: a planner, which is one model call with a JSON schema ([guide
07](07-structured-output.md)); three ordinary agent loops in threads; and one call that sees the
question and the three reports. Each worker sees one sub-question and nothing else. Sending the
parts out side by side is called a **fan-out**, and combining what comes back is the **merge**.

<details><summary>compare.py: ten runs of each setup</summary>

```python
"""Ten runs of each setup on the same question, with quality and cost side by side."""
import json
import re
import time
from statistics import mean

from loop import USAGE
from plans import FACTS, QUESTION, score
from team import fixed_split, one_agent, planner_and_workers

SETUPS = {
    "one agent": lambda question, log: one_agent(question),
    "one agent, one more sentence": lambda question, log: one_agent(question, thorough=True),
    "planner and 3 workers": planner_and_workers,
    "fixed split, 3 workers": fixed_split,
}
RUNS = 10

with open("runs.jsonl", "a") as saved:
    for name, setup in SETUPS.items():
        rows = []
        for _ in range(RUNS):
            USAGE.update({key: 0 for key in USAGE})
            log = {}
            start = time.perf_counter()
            answer = setup(QUESTION, log)
            seconds = time.perf_counter() - start
            facts, pick = score(answer)
            reports = "\n".join(log.get("reports", []))
            lost = sum(bool(re.search(p, reports, re.I)) and not re.search(p, answer, re.I)
                       for p in FACTS.values())  # in a worker's report, not in the answer
            rows.append(dict(setup=name, seconds=seconds, facts=facts, pick=pick, lost=lost,
                             answer=answer, **USAGE, **log))
            saved.write(json.dumps(rows[-1]) + "\n")
        print(f"{name}: {mean(r['model calls'] for r in rows):.1f} calls, "
              f"{mean(r['tokens in'] for r in rows):.0f} tokens in, "
              f"{mean(r['tokens out'] for r in rows):.0f} out, "
              f"{mean(r['seconds'] for r in rows):.1f} s, "
              f"{mean(r['facts'] for r in rows):.1f} of 9 facts, "
              f"{mean(r['lost'] for r in rows):.1f} lost, "
              f"Enterprise in {sum(r['pick'] == 'Enterprise' for r in rows)} of {RUNS}")
```

</details>

Ten runs of each, averaged. The model samples its words as usual, so no two runs are the same:

| Per run | One agent | One agent, one more sentence | Planner and 3 workers | Fixed split, 3 workers |
|---|---|---|---|---|
| Model calls | 2.0 | 2.0 | 8.0 | 7.0 |
| Tokens in | 707 | 882 | 2,088 | 1,920 |
| Tokens out | 166 | 334 | 629 | 501 |
| Seconds | 1.5 | 2.6 | 4.9 | 4.0 |
| Facts stated, of 9 | 3.0 | 9.0 | 4.2 | 9.0 |
| Recommends Enterprise | 0 of 10 | 8 of 10 | 0 of 10 | 10 of 10 |

What happened in each column:

- **One agent** searched once. In half the runs it replied with the single line
  "Recommendation: Team plan"; in the other half it compared the plans with facts missing. It
  recommended Team every time.
- **One more sentence** ("Search for each plan separately, and check every point the question
  asks") fixed the searching: the model asked for all its searches in one reply, still two calls,
  and stated all nine facts every time. Its two wrong picks came after it had written that Team's
  weekend support misses the requirement: a small model's reasoning slip, not a retrieval one.
- **The planner** split the question by topic: prices, storage, support. Each topic needed all
  three plan pages, but each worker searched once and reported whatever its two results lacked
  as missing: "Team plan: Not specified in the provided results", or that the pages "do not
  contain information about the price differences". The final call believed them and answered,
  in 8 of 10 runs, that no plan meets the requirement. Told "at most 3" sub-questions, the
  planner wrote 4 in 6 runs; the code kept the first three.
- **The fixed split** gave each worker one plan, which one search answers completely. It was
  right every time, at 3.5 times the calls, twice the input tokens and 1.5 times the wait of the
  improved single agent.

A second batch of ten runs gave 1, 10, 0 and 10: the same shape, different details. Ten runs on
one question show a shape, not a verdict ([guide 09](09-statistics-for-evals.md) covers how many
you need).

The general rule: **a team of agents is not smarter than its best brief. Splitting helps when the
parts are independent and each part fits one worker well; otherwise it adds calls and adds places
to lose information.** On this small question, one well-prompted agent was the best design.

## What splitting buys

The experiment is too small to show the real benefits: one agent's context never came close to
full. Here is where they come from.

**A smaller context for each worker.** Suppose a research task needs 30 searches of about 3,000
tokens each. One agent ends up carrying 90,000 tokens of results, re-reading them on every call
and answering worse as the list grows ([guide
19](19-memory-and-context-management.md#more-text-can-make-the-answer-worse)). Split between five
workers, none holds more than 18,000 tokens, and the lead agent reads five short reports. In a
support example from Anthropic's 2026 article on multi-agent design, a sub-agent reads a long
order history and "the main agent receives only the 50-100 tokens it actually needs".

**Parallelism.** Independent workers can run at the same time, so a fan-out takes about as long
as its slowest worker. Anthropic reports that parallel sub-agents, each making parallel tool
calls, cut research time "by up to 90% for complex queries". On one GPU, though, parallel
requests share the hardware. The three fixed-split workers took 0.7 seconds each when run one
after another, 2.1 seconds in all; run in three threads they took 1.6 seconds, a quarter saved,
not two thirds. (How many requests Ollama works on at once is a setting, `OLLAMA_NUM_PARALLEL`,
and each slot needs memory.) The planner and the final call overlap with nothing. Anthropic's 2026 article: "The primary benefit of parallelization is thoroughness, not
speed."

**A focused prompt and fewer tools per worker.** [Guide
13](13-tool-calling-and-the-agent-loop.md#every-tool-costs-tokens-on-every-call) showed that each
tool definition costs tokens on every call and that many tools confuse small models. OpenAI's
guide to building agents notes that "some implementations successfully manage more than 15
well-defined, distinct tools while others struggle with fewer than 10 overlapping tools", and
suggests splitting only when clearer tool names and descriptions do not help.

Which tasks have those properties? The evidence points one way:

- **Broad, read-heavy questions.** Anthropic's system won on questions that need many
  independent searches, such as finding all the board members of the companies in the S&P 500's
  information-technology sector. Harrison Chase of LangChain draws the lesson from both June
  posts: "read actions are inherently more parallelizable than write actions".
- **Not step-by-step work.** Researchers at Google and MIT compared one agent with four kinds of
  team on six benchmarks, with the same prompts, tools and token budget for every setup. Teams
  with a central coordinator gained 81% on financial analysis, whose subtasks can run side by
  side. On a crafting-plan benchmark where each step depends on the last, every team design did
  39% to 70% worse than one agent. And where one agent already solved more than about 45% of the
  tasks, adding agents tended to hurt.

Part of any gain is simply spending more. On BrowseComp, a benchmark of hard web searches,
Anthropic found that the number of tokens used explained 80% of the variation in performance.
Several agents are one way to spend more tokens; one agent allowed more searches is another.

## What splitting costs

**Calls, tokens and time.** Every agent is at least one more model call, plus the planner and
the final call: 7 or 8 calls instead of 2 above. Anthropic measured its single agents at about 4
times the tokens of a chat and its multi-agent system at about 15 times, and its 2026 article
says multi-agent versions "typically use 3-10x more tokens than single-agent approaches for
equivalent tasks".

**Information lost at every hand-over.** Each report is a summary by a model that knows only its
own sub-question, and the next model reads only the summary. In one of the planner runs made for
this guide, the workers sent to research storage and support reported:

```text
storage worker:  Team plan: Not explicitly mentioned in the provided results
support worker:  Team Plan: Chat support replies within 3 hours on weekdays. [...] This plan
                 supports up to 25 users and includes 1 TB of storage.
```

Under storage, the final answer said "Team: Not available". It believed the report whose topic
matched, not the stray fact in the other one. The 8 "no plan meets the requirement" answers above
are the same loss: "not in the two pages I saw" became "does not exist" one hand-over later.

A simple count catches only part of this. `compare.py` counts the facts that appear in a
worker's report but not in the answer. It caught the dropped "1 TB" in that run, yet it printed
0.0 for every setup in the table, while 8 of the planner's 10 answers there were wrong. No fact
was dropped in those: a worker's "not specified" was believed. You find that by reading the
reports beside the answer, which is why `compare.py` saves both.

LangChain measured this kind of loss in 2025. On a customer-service benchmark, their supervisor
retold each worker's answer to the user in its own words and dropped details, which they compared
to the game of telephone. A few changes, among them a `forward_message` tool that passes a
worker's reply on word for word, gave a "nearly 50% increase in performance".

**Mistakes that spread.** A wrong report becomes the next agent's facts. With `MAX_WORKERS = 4`,
the planner's fourth sub-question, whenever it wrote one, was like "Based on the above, which plan
best meets the requirements...?". That step depends on the other three, but it ran beside them
with no "above" to read. One such worker replied "I don't have information about file-storage
service plans"; another decided that next-business-day weekend support "satisfies the
requirement for support within 4 hours including weekends". At scale, the Google and MIT study
found errors amplified 17.2 times in teams whose results were merged unchecked, against 4.4 times
with a coordinator that checked them. And a study of over 1,600 annotated runs of seven
multi-agent frameworks (Cemri and others, 2025) sorted the failures into 14 kinds under three
headings: the system's design, agents misaligned with each other, and weak checking of results.

## Four shapes

Almost every design is one of four shapes, or a mix. They differ in who decides the split and in
whether control comes back.

**Supervisor and workers.** A model decides at run time which sub-tasks to give out, reads the
reports, may give out more, and writes the final answer. Workers never talk to the user or to
each other. The planner above is a one-round version; Anthropic's research system is the full
one.

```mermaid
flowchart TD
    U([user]) --> S[supervisor model]
    S -- "sub-task" --> W1[worker A]
    S -- "sub-task" --> W2[worker B]
    W1 -- "report" --> S
    W2 -- "report" --> S
    S --> A([answer])
```

**Fan-out and merge.** Your code splits the work, runs the workers side by side and merges the
results, with code or one model call. No model decides the shape, so it is predictable. The fixed
split above is this shape; if you know map and reduce, you know it already. A common variant
runs the same task several times and takes a vote.

```mermaid
flowchart LR
    Q([question]) --> P["split<br>(your code)"]
    P --> W1[worker 1]
    P --> W2[worker 2]
    P --> W3[worker 3]
    W1 --> M["merge<br>(code or one model call)"]
    W2 --> M
    W3 --> M
    M --> A([answer])
```

**Hand-off.** One agent passes the conversation to another and steps out. The new agent talks to
the user from then on; control does not come back on its own. A triage agent handing a customer
to a refund agent is the classic case. In OpenAI's Agents SDK a hand-off is a tool the model
calls, named `transfer_to_refund_agent` by default for an agent called "Refund agent", and the
receiving agent "gets to see the entire previous conversation history" unless you filter it.

```mermaid
flowchart LR
    U([user]) --> T[triage agent]
    T -- "transfer_to_refund_agent<br>(the conversation so far)" --> R[refund agent]
    R --> U2([the same user, now talking to the refund agent])
```

**Agent as a tool.** An ordinary agent gets another agent in its tool list, say
`ask_researcher(question)`. To the outer model it is just a tool. Behind it, the inner agent runs
its own loop with a fresh message list and returns only its final text. Supervisors are usually
built this way, and it is the sub-agent of [guide
19](19-memory-and-context-management.md#returning-less-from-tools): a way to keep a messy
subtask's tokens out of the main conversation.

```mermaid
flowchart TD
    U([user]) --> O["outer agent<br>tools: search, ask_researcher"]
    O -- "ask_researcher(...)" --> I["inner agent<br>its own loop and messages"]
    I -- "final text only" --> O
    O --> A([answer])
```

| Shape | Who decides the split | Does control come back? | Who answers the user |
|---|---|---|---|
| Supervisor and workers | a model, at run time | yes, after each report | the supervisor |
| Fan-out and merge | your code | yes, at the merge | the merge step |
| Hand-off | the current agent, by calling a transfer tool | no | whoever holds the conversation |
| Agent as a tool | the outer model, by calling the tool | yes, as a tool result | the outer agent |

Frameworks spell these differently (in LangGraph, for example, `Send` starts a fan-out whose
size is known only at run time, and `Command` jumps to another agent's node), but the ideas
underneath are these four.

## Three decisions every design makes

### What each agent sees, and what comes back

A worker knows only its brief. Give it too little and workers duplicate each other or pull
apart. Anthropic's lead agent first wrote briefs like "research the semiconductor shortage"; one
sub-agent then studied the 2021 car-industry chip crisis while two others both covered 2025
supply chains. In Cognition's example, two workers built the background and the bird of a Flappy
Bird clone, and the pieces matched neither the game nor each other. Their first principle:
"Share context, and share full agent traces, not just individual messages". Share everything,
though, and you lose the small context that was the point. A good brief states the goal, this
part's boundaries, what the other parts cover and the form of the report.

What comes back matters as much. Ask for findings with exact numbers and sources, keep "I
searched and it is not there" apart from "I did not look", and give the reports to the step that
writes the answer word for word, not through another model's paraphrase. For long outputs,
Anthropic has workers save their work to storage and pass back only a reference to it.

Two rules of thumb follow. **Split by context, not by role.** In an experiment with planner,
implementer, tester and reviewer agents, Anthropic found that "the subagents spent more tokens on
coordination than on actual work", and it advises that "an agent handling a feature should
also handle its tests".
The experiment above shows it in small: split by plan, each worker owned everything one page
answers; split by topic, every worker needed every page. **Let many read, but one write.**
Anthropic's sub-agents only search and read, and the lead agent alone puts the findings
together; Cognition's second principle is "Actions carry implicit decisions, and conflicting
decisions carry bad results".

### How parallel results merge

Several results arrive and one answer must leave. Decide in code, before you need it:

- **The rule for each kind of result.** Lists are joined and deduplicated, numbers compared,
  verdicts counted as votes: the reducer of [guide
  16](16-graphs-state-and-checkpoints.md#when-two-nodes-write-the-same-key), applied to agents.
- **What happens on a conflict.** Two workers report different prices for one plan; a merge
  that is one model call may pick one without a word. Keep both with sources, and say so.
- **What happens when a worker fails.** A timeout or "(no answer: out of steps)" must reach the
  merge as "no report on X", never vanish from the list.

Framework defaults can lose data quietly here. The docstring of Google ADK's `ParallelAgent`
(version 2.14) warns that its branches share one session state, "so branches writing the same
key leave only the value written last".

### How the whole thing stops

[Guide 13](13-tool-calling-and-the-agent-loop.md#stop-conditions-are-not-optional) gave one loop
its limits. A team multiplies loops, and agents that may start agents multiply them again. No
model needed for this one; save it as `bound.py`:

```python
def agents_started(branching, depth):
    """Each agent may start `branching` workers, down to `depth` layers below the first."""
    return sum(branching**layer for layer in range(1, depth + 1))


for branching, depth in [(3, 1), (5, 1), (5, 2), (5, 3), (10, 3)]:
    loops = agents_started(branching, depth)
    print(f"{branching:>2} workers each, {depth} layer(s): {loops:>5} agent loops, "
          f"up to {5 * loops:>5} model calls at 5 steps each")
```

```text
 3 workers each, 1 layer(s):     3 agent loops, up to    15 model calls at 5 steps each
 5 workers each, 1 layer(s):     5 agent loops, up to    25 model calls at 5 steps each
 5 workers each, 2 layer(s):    30 agent loops, up to   150 model calls at 5 steps each
 5 workers each, 3 layer(s):   155 agent loops, up to   775 model calls at 5 steps each
10 workers each, 3 layer(s):  1110 agent loops, up to  5550 model calls at 5 steps each
```

This happens in practice. Anthropic's early lead agents were "spawning 50 subagents for simple
queries". Their fix began in the prompt, with rules for how much effort a query deserves: one
agent and 3 to 10 tool calls for a simple fact, 2 to 4 sub-agents for a direct comparison, more
than 10 only for complex research. But a prompt is advice: the planner above was told "at most 3"
and wrote 4 in 6 runs of 10. The limits that hold are in code:

- **A cap on each fan-out**, like `planned[:MAX_WORKERS]`.
- **A depth limit.** Claude Code lets a sub-agent start sub-agents of its own only "up to three
  layers below the main conversation", and withholds the tool at that depth.
- **One budget for the whole run**: model calls, tokens and a deadline, drawn from one counter
  that every agent shares, like `USAGE` behind its lock in `loop.py`. Pydantic AI does this by
  passing the parent's usage counter, and optionally its limits, into each delegated run.
- **A status for every way it can end**, as in guide 13, so "worker 2 timed out" reaches the
  merge and the logs.

## Did it beat one agent? Measure the same questions

A multi-agent demo rarely shows the single agent it should be compared with. The experiment above
is the pattern to copy:

- **The same questions, model, tools and data** for every setup, ideally your real questions
  ([guide 08](08-evals-from-scratch.md) builds such a set).
- **The strongest single agent you can make.** Work on its prompt first. Here one sentence closed
  the gap; Anthropic's 2026 article tells of teams that spent months on multi-agent designs before
  finding that a better prompt for one agent did as well.
- **The same search budget**, or a run that lets the single agent make as many tool calls as the
  team did, to tell better decomposition apart from more searching.
- **Several runs per question, with quality beside cost**: right answers next to calls, tokens and
  seconds, compared in pairs with an interval ([guide 09](09-statistics-for-evals.md)).
- **A look at the hand-overs.** Compare what the workers found with what reached the answer. A
  count like `lost` in `compare.py` is a start, but it read zero here while workers' "not
  specified" was turning into wrong answers, so also read each agent's calls in a trace ([guide
  17](17-tracing-and-observability.md)).

OpenAI's guide gives the order to work in: "Our general recommendation is to maximize a single
agent's capabilities first."

## Common misconceptions

**"More agents means more intelligence."** Every agent here is the same model with a different
prompt, and a team knows nothing that none of its members was shown. Published gains come from
tasks that split into independent parts, and from spending several times the tokens. On
step-by-step tasks, every team design in the Google and MIT study did worse than one agent.

**"Agents talk to each other like people."** They pass strings through your code. A worker cannot
ask a follow-up question, does not see what the others found and has not read the conversation,
unless your code puts that text in its messages. Every hand-over is a summary you designed, and it
loses whatever the summary leaves out.

**"Multi-agent is the next level after single-agent."** It is a shape for one kind of task: broad,
parallel, mostly reading, too big for one context. It is not an upgrade. You learn it late
because it builds on everything before it, not because good systems end up there. OpenAI,
Anthropic and LangChain all advise starting with one agent.

## Check yourself

1. In the experiment, the planner's team did worse than one agent. Give two causes you can see in
   the data.

   <details><summary>Answer</summary>

   It split by topic, so every sub-question still needed all three plan pages; each worker
   searched once and reported the plan it missed as "not specified". The final call then read
   "not in my two pages" as "does not exist" and answered that no plan meets the requirement.
   (The planner also ignored "at most 3" in 6 runs of 10, and its extra question depended on the
   others' answers.)

   </details>

2. On your laptop, a fan-out of three workers takes 4 seconds, though each worker alone takes 1.5
   seconds. Give two reasons, and say what changes on a hosted API.

   <details><summary>Answer</summary>

   The workers share one GPU and one server, which serves one request at a time or splits its
   speed between them; and the planner and merge run before and after the fan-out. On a hosted
   API the fan-out takes about as long as its slowest worker; the planner and merge still add
   their time.

   </details>

3. A triage agent sends billing questions to a billing agent, and the customer carries on talking
   to the billing agent. Which shape is this, and what does the billing agent need to see?

   <details><summary>Answer</summary>

   A hand-off. The billing agent needs the conversation so far, or a filtered version with the
   problem and the account details, because it now talks to the customer and control does not
   return to triage on its own.

   </details>

4. Two workers return different prices for the same plan. What should the merge do?

   <details><summary>Answer</summary>

   Follow a rule written in code beforehand, not a model's silent choice: keep both values with
   their sources, and say in the answer that they disagree, or send that point back for a
   check.

   </details>

5. Your planner's prompt says "use at most 4 workers, and workers must not start workers of their
   own". Is that a bound? What is?

   <details><summary>Answer</summary>

   No: it is a request the model may ignore, as the planner here ignored "at most 3". Bounds live
   in code: cut the plan to a maximum, do not give workers the tool that starts agents, and draw
   every agent's calls, tokens and time from one shared budget with a deadline.

   </details>

6. Which suits a team of agents better: collecting twelve competitors' prices from their websites,
   or refactoring one module in five dependent steps? Why?

   <details><summary>Answer</summary>

   The price survey: twelve independent, read-only lookups that can run side by side, each small
   enough for one worker. The refactoring is sequential, each step depends on the last, and
   parallel edits make conflicting decisions; one agent working step by step suits it better.

   </details>

## Go deeper

- [Anthropic, "How we built our multi-agent research system"](https://www.anthropic.com/engineering/multi-agent-research-system)
  (2025): the lead agent and its sub-agents, the token costs, the prompting rules for effort and
  delegation, and how they evaluated it. The best account of a team of agents that works.
- [Cognition, "Don't Build Multi-Agents"](https://cognition.com/blog/dont-build-multi-agents)
  (2025): the two principles about shared context and conflicting decisions, with the Flappy Bird
  example. Short; read it right after Anthropic's post.
- [Harrison Chase, "How and when to build multi-agent systems"](https://www.langchain.com/blog/how-and-when-to-build-multi-agent-systems)
  (2025): reads the two posts side by side and draws out the read-versus-write distinction. The
  synthesis in eight minutes.
- [Anthropic, "Building multi-agent systems: When and how to use
  them"](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them) (2026):
  the three situations where a team pays, splitting by context instead of by role, and agents
  that verify. The most practical checklist of the lot.
- [OpenAI, "A practical guide to building agents"](https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf)
  (2025, PDF): when to split an agent, and the manager and decentralised patterns. The Agents
  SDK's [orchestration page](https://openai.github.io/openai-agents-python/multi_agent/) shows
  agents as tools and hand-offs in code. For one vendor's whole picture.
- [LangChain, "Benchmarking multi-agent architectures"](https://www.langchain.com/blog/benchmarking-multi-agent-architectures)
  (2025): a single agent, a supervisor and a swarm (agents that hand off to one another, with
  nobody in charge) compared as unrelated tools pile up, and the supervisor fixes worth nearly
  50%. For a hand-over loss measured and repaired.
- [Cemri and others, "Why Do Multi-Agent LLM Systems Fail?"](https://arxiv.org/abs/2503.13657)
  (2025): 14 failure modes found in over 1,600 annotated runs of seven frameworks. A checklist for
  reading your own traces.
- [Kim and others, "Towards a Science of Scaling Agent Systems"](https://arxiv.org/abs/2512.08296)
  (2025, revised 2026), with Google Research's
  [summary](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/):
  one agent against four team designs under the same budget. The summary describes the paper's
  first version, with four benchmarks; the revision has six. For evidence on which tasks a team
  helps.

## Try it here

- [Lab 13](../labs/13-multi-agent-orchestration.md) builds a supervisor, fan-out workers and a
  synthesis step in two frameworks and measures them against the single-agent engines on the
  course's coverage questions: key points covered, model calls and latency, the comparison this
  guide argues for.
- The field guide's [Multi-agent orchestration](../field-guide/multi-agent-orchestration.md) page
  is the reference for those patterns in the course's code, with what a fan-out cost on the
  coverage set.
- [Lab 23](../labs/23-query-rewriting-hyde-multi-query.md) tests the same idea, splitting a
  question before searching, inside the retriever instead of across agents.
- Then check yourself on the topic:

  ```sh
  ./slop screener -t multi-agent -q 5
  ```
