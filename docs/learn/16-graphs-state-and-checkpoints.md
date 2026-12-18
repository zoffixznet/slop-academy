# Graphs, state and checkpoints: workflows that branch, pause and resume

*Level 2, about 30 minutes. Read it after [Tools and agents: letting the model decide what to
do next](13-tool-calling-and-the-agent-loop.md) and [LangChain, LangGraph, PydanticAI and Google ADK: what each is and why there are
four](15-why-frameworks.md): it assumes you know what a tool call and an agent loop are, and that LangGraph is a
library for writing an LLM program as a graph.* No snippet here calls a model. Each model call
is replaced by a stand-in that returns a fixed answer, so everything runs offline, in well under
a second, with the same output every time. Some snippets need only Python's standard library;
the others use LangGraph, which the course installs. Save them all in one new folder and run
each from there with `uv run --project PATH python NAME.py`, where PATH is your checkout of the
course.

## Why this matters

A support assistant drafts a reply to a customer who wants a refund. The company's rule is that
a person approves every refund email before it goes out. The person who approves them is in a
meeting and answers two hours later. In those two hours the server is redeployed.

Three questions follow:

- Where does the half-finished run live for two hours?
- After the restart, how does it carry on without asking the model to write the draft again?
- How do you make sure the customer gets the email the person approved, and gets it once?

Written as one ordinary Python function, the program has no good answer to any of them. A
running function keeps its progress in its call stack: the line it is on and its local
variables. The call stack lives in the memory of one process. You cannot write it to a
database, and it disappears when the process stops.

This guide is about the standard way out. You write the program as a **graph**: small steps,
and rules that say which step runs next. Everything the steps know goes into one shared object,
the **state**. A runner, not your code, keeps track of which step is next, so it can save that,
together with the state, after every step. That saved copy is a **checkpoint**, and it is all a
run needs in order to stop, wait for hours, survive a crash and carry on.

There is a price, and a trap. When a run resumes, part of your code runs a second time. Near the
end you will see an approval step, written carelessly, that sends the customer an email nobody
approved, and then the fix.

After this guide you can:

- draw an LLM workflow as steps and arrows, and say when that is worth doing and when a plain
  function is better;
- design the state the steps share, including what happens when two steps write the same field;
- explain what a checkpoint holds and what a thread is, and continue a run after a crash;
- put an approval step in front of an action and say exactly which code runs again on resume.

## From a function to a graph

### The program as a function

Here is a pattern from RAG ([RAG from first principles](03-what-rag-is.md) explains the basic
idea): search the documents, then ask the model whether what came back is relevant. If it is
not, ask the model to rewrite the question as a better search query and search again, at most
twice. Then answer. It is called **corrective RAG**, after a 2024 paper, and it is a common
first graph.

As a plain function, it looks like this (not runnable; the helpers come later):

```python
def answer_question(question):
    query, rewrites = question, 0
    while True:
        passage = search(query)
        if is_relevant(question, passage) or rewrites >= 2:
            break
        query = rewrite(question)
        rewrites += 1
    return compose_answer(question, passage)
```

That is a fine program. Keep it in mind: nothing in this guide makes it wrong.

### The same program as a picture

```mermaid
flowchart TD
    S([start]) --> retrieve
    retrieve --> grade
    grade -- "relevant, or 2 rewrites done" --> answer
    grade -- "not relevant" --> rewrite_query
    rewrite_query --> retrieve
    answer --> E([end])
```

The words for the parts:

- A **node** is one step, written as a function. This graph has four: `retrieve`, `grade`,
  `rewrite_query` and `answer`.
- An **edge** is an arrow: when this node finishes, run that one.
- A **conditional edge** is an arrow whose target is chosen while the program runs, by a small
  function that looks at the data so far. That function is called a **router**. A conditional
  edge is the graph's `if`, and an edge that points back to an earlier node is its loop.

If you have met state machines before: a node here plays the part of a state there, and the
picture is a state machine. In LangGraph, and in the rest of this guide, the word *state* means
something else: the data the nodes share.

### The same program as data

To see that a graph runner holds no magic, write one. First the nodes. Save this as
`rag_nodes.py`:

```python
import os

DOCS = [
    "Back up your notes: get a zip file of them from Settings.",
    "Refunds: you can get a full refund within 30 days of purchase.",
    "Billing happens on the first day of each month.",
]


def words(text):
    return {w.strip(".,:?!").lower() for w in text.split()}


def search(query):  # a tiny keyword search: the passage sharing most words with the query
    return max(DOCS, key=lambda doc: len(words(query) & words(doc)))


# Stand-ins for two model calls, so the output is the same on every run.
def is_relevant(question, passage):  # a real one asks the model "does this answer it?"
    return "refund" in passage.lower()


def rewrite(question):  # a real one asks the model for a better search query
    return "refund policy"


# The nodes: each takes the state and returns only the keys it changes.
def retrieve(state):
    return {"passage": search(state["query"])}


def grade(state):
    return {"relevant": is_relevant(state["question"], state["passage"])}


def rewrite_query(state):
    return {"query": rewrite(state["question"]), "rewrites": state["rewrites"] + 1}


def answer(state):
    if os.environ.get("CRASH_IN_ANSWER"):  # used by the crash demo later on
        os._exit(1)  # the process dies on the spot, as if killed
    if not state["relevant"]:
        return {"answer": "I could not find this in the docs."}
    return {"answer": f"From the docs: {state['passage']}"}  # a real one asks the model


# The router: reads the state and returns the name of the node to run next.
def after_grade(state):
    if state["relevant"] or state["rewrites"] >= 2:
        return "answer"
    return "rewrite_query"
```

Now the runner. Save this as `runner.py` in the same folder:

```python
from rag_nodes import after_grade, answer, grade, retrieve, rewrite_query

NODES = {"retrieve": retrieve, "grade": grade, "rewrite_query": rewrite_query, "answer": answer}
EDGES = {"retrieve": "grade", "grade": after_grade, "rewrite_query": "retrieve", "answer": None}


def run(state, node="retrieve"):
    while node is not None:
        update = NODES[node](state)
        state = {**state, **update}  # merge the partial update into the state
        print(f"{node:<14} -> {update}")
        edge = EDGES[node]
        node = edge(state) if callable(edge) else edge  # a router or a fixed next node
    return state


question = "How do I get my money back?"
final = run({"question": question, "query": question, "rewrites": 0})
print(final)
```

`NODES` maps each name to its function. `EDGES` says what comes after each node: a fixed name,
a router to call, or `None` for the end. The loop runs a node, merges what it returned into the
state, prints what changed and picks the next node. The output:

```text
retrieve       -> {'passage': 'Back up your notes: get a zip file of them from Settings.'}
grade          -> {'relevant': False}
rewrite_query  -> {'query': 'refund policy', 'rewrites': 1}
retrieve       -> {'passage': 'Refunds: you can get a full refund within 30 days of purchase.'}
grade          -> {'relevant': True}
answer         -> {'answer': 'From the docs: Refunds: you can get a full refund within 30 days of purchase.'}
{'question': 'How do I get my money back?', 'query': 'refund policy', 'rewrites': 1, 'passage': 'Refunds: you can get a full refund within 30 days of purchase.', 'relevant': True, 'answer': 'From the docs: Refunds: you can get a full refund within 30 days of purchase.'}
```

The first search matched "get" and "back" and found the backup page. The grader said no, the
rewrite asked for "refund policy", the second search found the right passage, and the answer
used it. The state after any step is the state before it plus that step's update.

Now compare this with the function. In the function, *where the program is* is the line Python
is running, and *what it knows* sits in local variables. In the runner, where the program is
is a string in a variable (`node`), and what it knows is a dictionary (`state`). Both are plain
data. Plain data can be printed after every step, as above. It can also be written to a
database and read back by another process next week. That is the real reason to write a
workflow as a graph. The picture is a bonus.

### When a function is the better choice

Most multi-step LLM programs do not need a graph. Three model calls in a row is a function. A
retry loop that finishes in a few seconds is a function. Anthropic's widely read guide to agents
advises starting with plain API calls and adding structure only when it makes results better.

Reach for a graph when at least one of these is true:

- **A run must wait for something slow**: a person's approval, a long job, or the user's next
  message tomorrow.
- **A run must survive the process stopping** (a deploy, a crash, a timeout) without starting
  over, because the steps already done cost real time or money.
- **You need each step's data afterwards**, to debug a bad answer or to re-run from the middle.
- **The control flow has enough branches and loops** that you want them in one place, visible
  in a diagram and in traces.

The cost is real: a library and its vocabulary, more indirection between your code and what
runs, and the re-run rules in the last part of this guide.

## State: the one object every node reads and updates

### Partial updates

Each node above returns only the keys it changed. `grade` returns `{"relevant": False}`, not a
copy of everything. The runner merges the update into the state. This keeps nodes small, and
easy to test on their own: call `grade({"question": "...", "passage": "..."})` and check the
one key that comes back.

Writing the state's keys down is the first design step for any graph. For this one:

| Key | Written by | Read by |
|---|---|---|
| `question` | the caller | `grade`, `rewrite_query` |
| `query` | the caller, then `rewrite_query` | `retrieve` |
| `passage` | `retrieve` | `grade`, `answer` |
| `relevant` | `grade` | the router, `answer` |
| `rewrites` | the caller, then `rewrite_query` | the router, `rewrite_query` |
| `answer` | `answer` | the caller |

### When two nodes write the same key

The toy runner merges with `{**state, **update}`: a new value replaces the old one. That is
fine while one node runs at a time. Graph libraries can also run nodes side by side. Say you
search the docs and a support forum at the same time, and both nodes return a `passages` key.
Which value should the state keep?

A runner cannot guess, so you declare a merge rule for that key. The rule is called a
**reducer**: a function that takes the current value and the new one and returns the merged
value. Save this as `reducers.py`:

```python
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class Plain(TypedDict):
    passages: list[str]


class Merged(TypedDict):
    passages: Annotated[list[str], operator.add]  # the merge rule: old + new


def search_docs(state):
    return {"passages": ["Refunds: you can get a full refund within 30 days."]}


def search_forum(state):
    return {"passages": ["Forum: support refunded me after 10 days, no questions."]}


def build(schema):
    builder = StateGraph(schema)
    builder.add_node(search_docs)
    builder.add_node(search_forum)
    builder.add_edge(START, "search_docs")  # two edges from START:
    builder.add_edge(START, "search_forum")  # both nodes run in the same step
    builder.add_edge("search_docs", END)
    builder.add_edge("search_forum", END)
    return builder.compile()


print(build(Merged).invoke({"passages": []}))
try:
    build(Plain).invoke({"passages": []})
except Exception as err:
    print(type(err).__name__, "-", str(err).splitlines()[0])
```

It prints:

```text
{'passages': ['Refunds: you can get a full refund within 30 days.', 'Forum: support refunded me after 10 days, no questions.']}
InvalidUpdateError - At key 'passages': Can receive only one value per step. Use an Annotated key to handle multiple values.
```

With the rule, `operator.add` joins the two lists. Without it, LangGraph refuses to pick a
winner and stops the run. `Annotated[list[str], operator.add]` is standard Python typing: it
says "a list of strings", and attaches the reducer as extra information LangGraph reads.

A reducer applies to every write to that key, not only to writes from parallel nodes. The most
common one appends chat messages: each node returns just the new messages, and the history
grows. The flip side surprises people: a node that returns `{"passages": [p]}` adds `p` to the
list. With that rule in place, returning a list no longer replaces the old one.

### State is not what the model sees

The model sees only the text a node puts into a request. In this graph, `grade` would send the
question and one passage; `rewrites` and `relevant` never reach the model at all. The other way
round, a state can hold a conversation of 200 messages while a node sends the model only the
last ten. The state is your program's working memory. The model's context is the input of one
request ([Tokens, the context window and what a chat really
is](02-tokens-context-and-chat.md) covers what that holds). When a model seems to have
forgotten something, read what the node sent, not what the state held.

## Branches and loops, with a bound

The router `after_grade` is ordinary Python that reads the state. Notice how the work is split:
the model's verdict is made in a node (`grade`) and stored in the state, and the router only
reads it. That way the verdict is saved and visible with every other step, and the router is a
pure function you can test with a dictionary.

The other thing to notice is `rewrites >= 2`. Every lap of the loop costs a search and two model
calls. Take that check out, ask a question the documents cannot answer, and the grader says "not
relevant" forever.

What would stop it? LangGraph has a **recursion limit**: the most steps one run may take before
it raises `GraphRecursionError`. In LangGraph 1.2 the default is 10,007 steps: over 3,300 laps
of this loop, or more than 6,600 model calls. (Older releases stopped at 25, the number many
tutorials still quote.) Either way that limit is a crash barrier, not a budget. Keep the real
bound in the state, where the router can see it, so the run ends with an answer ("I could not
find this in the docs") instead of an exception.

The 2024 paper that named corrective RAG (Yan and others) uses a small trained model as the
grader and, when retrieval looks wrong, searches the web with a rewritten query. Retrying the
same documents with a rewritten query, as here, is a simpler version common in tutorials. The
shape is what matters: grade, then branch.

## The same graph in LangGraph

Here is the same graph with LangGraph doing the running. Save this as `rag_graph.py`:

```python
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from rag_nodes import after_grade, answer, grade, retrieve, rewrite_query


class State(TypedDict, total=False):
    question: str
    query: str
    passage: str
    relevant: bool
    rewrites: int
    answer: str


builder = StateGraph(State)
for node in (retrieve, grade, rewrite_query, answer):
    builder.add_node(node)  # the function's name becomes the node's name
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade")
builder.add_conditional_edges("grade", after_grade, ["answer", "rewrite_query"])
builder.add_edge("rewrite_query", "retrieve")
builder.add_edge("answer", END)
graph = builder.compile()

if __name__ == "__main__":
    question = "How do I get my money back?"
    start = {"question": question, "query": question, "rewrites": 0}
    for update in graph.stream(start, stream_mode="updates"):
        print(update)
```

It prints the same six steps as the toy runner:

```text
{'retrieve': {'passage': 'Back up your notes: get a zip file of them from Settings.'}}
{'grade': {'relevant': False}}
{'rewrite_query': {'query': 'refund policy', 'rewrites': 1}}
{'retrieve': {'passage': 'Refunds: you can get a full refund within 30 days of purchase.'}}
{'grade': {'relevant': True}}
{'answer': {'answer': 'From the docs: Refunds: you can get a full refund within 30 days of purchase.'}}
```

The node functions did not change at all. `State` lists the keys and their types (`total=False`
because not every key exists at the start). `add_conditional_edges` takes the source node, the
router and the nodes the router may return. `compile()` checks the wiring, so an edge to a node
that does not exist fails there and not halfway through a run, and returns an object you can
run. `stream(..., stream_mode="updates")` hands you each node's update as it happens, which is
what the toy runner printed. `graph.get_graph().draw_mermaid()` returns the text of a diagram
like the one above.

What LangGraph adds over the toy: nodes that run side by side (all the nodes that run together
form one **super-step**), reducers, streaming, hooks that let other tools record every step,
and the subject of the next two sections.

## Checkpoints: saving the run after every step

### What a checkpoint holds

A checkpoint is the state plus the name of the node to run next, saved after a step and filed
under a name for the run. The toy runner needs about twenty more lines to do it with SQLite.
Save this as `toy_ckpt.py`:

```python
import json
import sqlite3

from rag_nodes import after_grade, answer, grade, retrieve, rewrite_query

NODES = {"retrieve": retrieve, "grade": grade, "rewrite_query": rewrite_query, "answer": answer}
EDGES = {"retrieve": "grade", "grade": after_grade, "rewrite_query": "retrieve", "answer": None}

db = sqlite3.connect("toy-checkpoints.db")
db.execute("CREATE TABLE IF NOT EXISTS checkpoint (thread TEXT, step INT, next TEXT, state TEXT)")


def save(thread, step, node, state):
    with db:  # one transaction per checkpoint
        db.execute("INSERT INTO checkpoint VALUES (?, ?, ?, ?)", (thread, step, node, json.dumps(state)))


def latest(thread):
    sql = "SELECT step, next, state FROM checkpoint WHERE thread = ? ORDER BY step DESC LIMIT 1"
    return db.execute(sql, (thread,)).fetchone()


def run(thread, state):
    row = latest(thread)
    if row:  # this thread ran before: pick up where it stopped
        step, node, saved = row
        state = json.loads(saved)
    else:
        step, node = 0, "retrieve"
        save(thread, step, node, state)
    while node is not None:
        update = NODES[node](state)
        state = {**state, **update}
        print(f"{node:<14} -> {update}", flush=True)
        edge = EDGES[node]
        node = edge(state) if callable(edge) else edge
        step += 1
        save(thread, step, node, state)  # the state, and where to go next
    return state


question = "How do I get my money back?"
print(run("question-1", {"question": question, "query": question, "rewrites": 0})["answer"])
```

The name each run's checkpoints are filed under is its **thread** (LangGraph calls it the
`thread_id`). One thread is one run, or one conversation that spans many runs. Calling `run`
with a thread that has checkpoints continues it; a new thread starts from the input you pass.

Now kill the process in the middle. The `answer` node in `rag_nodes.py` exits on the spot when
`CRASH_IN_ANSWER` is set, the way a process does when it is killed:

```sh
CRASH_IN_ANSWER=1 uv run --project PATH python toy_ckpt.py; echo "exit code $?"
uv run --project PATH python toy_ckpt.py
```

```text
retrieve       -> {'passage': 'Back up your notes: get a zip file of them from Settings.'}
grade          -> {'relevant': False}
rewrite_query  -> {'query': 'refund policy', 'rewrites': 1}
retrieve       -> {'passage': 'Refunds: you can get a full refund within 30 days of purchase.'}
grade          -> {'relevant': True}
exit code 1
answer         -> {'answer': 'From the docs: Refunds: you can get a full refund within 30 days of purchase.'}
From the docs: Refunds: you can get a full refund within 30 days of purchase.
```

The second run did not search, grade or rewrite again. It loaded the newest checkpoint (step 5:
next node `answer`, with the state as it was) and ran only `answer`. With real model calls, the
two grades and the rewrite were three calls you did not pay for twice. (To run the demo again,
delete `toy-checkpoints.db` or change the thread name.)

Notice what did run twice: `answer`, from its first line. The crash happened inside it, and a
half-finished node leaves nothing behind. The node is the unit of saving: work inside a node
that was cut off is lost and done again. Hold on to that; it comes back below.

### The same with LangGraph

LangGraph does the same when you compile the graph with a **checkpointer**, the object that
saves checkpoints. Save this as `crash.py`, next to `rag_graph.py`:

```python
import sqlite3
import sys

from langgraph.checkpoint.sqlite import SqliteSaver

from rag_graph import builder

saver = SqliteSaver(sqlite3.connect("checkpoints.db", check_same_thread=False))
graph = builder.compile(checkpointer=saver)
config = {"configurable": {"thread_id": "question-1"}}

if sys.argv[1] == "start":
    question = "How do I get my money back?"
    start = {"question": question, "query": question, "rewrites": 0}
else:
    start = None  # no new input: carry on from the thread's last checkpoint

for update in graph.stream(start, config, stream_mode="updates", durability="sync"):  # see below
    print(update, flush=True)
```

Crash it and continue it, as before:

```sh
CRASH_IN_ANSWER=1 uv run --project PATH python crash.py start; echo "exit code $?"
uv run --project PATH python crash.py continue
```

The output has the same shape as the toy's: five updates, `exit code 1`, then only the `answer`
update. Passing `None` as the input means "no new input, continue this thread".

Every checkpoint stays in the database, not only the newest, so you can read the whole run back.
Save this as `history.py`:

```python
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from rag_graph import builder

saver = SqliteSaver(sqlite3.connect("checkpoints.db", check_same_thread=False))
graph = builder.compile(checkpointer=saver)
config = {"configurable": {"thread_id": "question-1"}}

for snap in graph.get_state_history(config):  # newest first
    step, query, relevant = snap.metadata["step"], snap.values.get("query"), snap.values.get("relevant")
    print(f"step {step:>2}  next={snap.next}  query={query!r}  relevant={relevant}")
```

```text
step  6  next=()  query='refund policy'  relevant=True
step  5  next=('answer',)  query='refund policy'  relevant=True
step  4  next=('grade',)  query='refund policy'  relevant=False
step  3  next=('retrieve',)  query='refund policy'  relevant=False
step  2  next=('rewrite_query',)  query='How do I get my money back?'  relevant=False
step  1  next=('grade',)  query='How do I get my money back?'  relevant=None
step  0  next=('retrieve',)  query='How do I get my money back?'  relevant=None
step -1  next=('__start__',)  query=None  relevant=None
```

Each line is one checkpoint: the step number, the node due next and part of the state. Step -1
holds the input. At step 4 `relevant` is still `False` from the first lap, because the second
grade has not run yet. This history is how you answer "what did the grader say on the first
lap?" a week later. LangGraph can also start a run again from any past checkpoint, or from a
copy with the state changed, which it calls **time travel**: useful for asking "what if the
rewrite had been different?" without redoing the steps before it.

Two settings decide how much a crash can lose:

- **Durability.** `durability="sync"` makes LangGraph wait until each checkpoint is written
  before the next step starts. The default, `"async"`, writes in the background while the next
  step runs: faster, but a sudden kill can lose the newest checkpoints. Run with the default,
  the crash above lost all five steps (only the input survived) and `continue` redid everything.
  With a search that took half a second, it lost the last two. A node that raises an ordinary
  exception loses nothing in either mode, because LangGraph finishes its writes before the
  error reaches you; the gap only shows when the process itself dies (killed, out of memory,
  power cut). Use `"sync"` when steps are expensive or touch the outside world.
- **Where checkpoints live.** `InMemorySaver` keeps them in the process's memory, so they
  vanish when it exits: fine for tests and demos. `SqliteSaver` uses one file. Shared databases
  such as Postgres serve many processes. By default each checkpoint stores every key in full, so
  keep large blobs out of the state and store an id that points to them.

### What a checkpoint is not

A checkpoint is not long-term memory. It belongs to one thread. A user's new conversation is a
new thread, and a new thread starts empty: the name they gave you yesterday, in another thread,
is not in it. Memory that crosses threads is a separate thing, which LangGraph calls a *store*;
the guide [Memory is just text you choose to send again](19-memory-and-context-management.md) covers it.

It is not the model's context either: it holds the state, and the model only sees what a node
sends.

And it is not an undo button for the world. Restoring a checkpoint restores the state. An
email a node sent, a payment it made or a row it wrote stays sent, made and written.

## Pausing for a person

### Why approval needs a checkpoint

Back to the refund email. While the person is in their meeting, nothing should be running. A
web request cannot stay open for two hours. A process cannot be trusted to live that long. And
if a hundred refunds are waiting, a hundred sleeping processes is no way to run a service.

With checkpoints, a pause is simple: save, stop, and tell the caller "waiting for approval,
here is the draft". The process is now free. When the person answers, maybe through a different
server, load the thread's newest checkpoint and carry on. A paused run is a row in a database.

### How LangGraph pauses and resumes

Inside a node you call `interrupt(payload)`, where the payload is whatever the person needs to
see. Here is what happens next:

```mermaid
sequenceDiagram
    participant App as Your app
    participant G as LangGraph
    participant N as The node
    participant DB as Checkpointer
    App->>G: invoke(input, thread_id)
    G->>N: run the node
    N->>G: interrupt(draft) stops it
    G->>DB: save: state, next node = this one
    G-->>App: paused, here is the draft
    Note over App: hours pass, the process may restart
    App->>G: invoke(Command(resume=approve), thread_id)
    G->>DB: load the newest checkpoint
    G->>N: run the node again, from its first line
    N->>N: interrupt() now returns approve
    N-->>G: update
```

The first time, `interrupt()` does not return. It raises a special exception, LangGraph catches
it, saves a checkpoint whose next node is this one, and hands the payload back to your app. To
resume, you call the graph again with the same thread id and `Command(resume=value)`. LangGraph
then runs the node again **from its first line**, and this time `interrupt()` returns `value`
instead of stopping.

The checkpointer is not optional here. A graph compiled without one still hands back the
payload on the first call, so the pause looks as if it worked; the resume then fails with
"Cannot use Command(resume=...) without checkpointer", because nothing was saved to resume.

Why from the first line? For the same reason as the crash: the node had not finished, and all
that was saved is the state and the node's name. The line it stopped on and its local variables
were in the call stack of a process that may no longer exist. A checkpoint works like a
bookmark: it marks the page, not the line. The comparison breaks down in one place, and it is
the one that matters: when you reread a page you do not do things twice, but code does.
Everything above the `interrupt()` call runs again.

### A careless approval step

Three stand-ins for the outside world. The draft stand-in returns a different text each time,
because a model asked twice rarely writes the same thing twice ([Why the same prompt gives
different answers](10-sampling-and-logprobs.md) explains why). Save this as `services.py`:

```python
DRAFTS = iter([
    "Hi Sam, your $40 refund is approved and will reach your card within 5 days.",
    "Hi Sam, we have refunded $40. It can take up to 10 days to show up.",
])
SENT = set()


def draft_reply(question):  # stand-in for a model call: no two drafts are alike
    text = next(DRAFTS)
    print("  model drafted:", text)
    return text


def notify_customer(text):
    print("  NOTIFIED:", text)


def send_email(text, key):
    if key in SENT:  # the mail service remembers keys it has seen
        print("  already sent, skipped:", key)
        return
    SENT.add(key)
    print("  SENT:", text)
```

Now one node that does it all: draft, tell the customer a person is looking, pause for approval,
send. Save this as `careless.py`:

```python
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from services import draft_reply, notify_customer, send_email


class State(TypedDict, total=False):
    ticket: str
    question: str
    sent: bool


def review_and_send(state):
    draft = draft_reply(state["question"])
    notify_customer("Sam, a person is checking your refund now.")
    decision = interrupt({"draft": draft})  # pause here until a person answers
    if decision == "approve":
        send_email(draft, key=f"reply:{state['ticket']}")
    return {"sent": decision == "approve"}


builder = StateGraph(State)
builder.add_node(review_and_send)
builder.add_edge(START, "review_and_send")
builder.add_edge("review_and_send", END)
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "ticket-1001"}}

result = graph.invoke({"ticket": "T-1001", "question": "Where is my refund?"}, config)
print("PAUSED. The reviewer sees:", result["__interrupt__"][0].value)
print("The reviewer approves.")
result = graph.invoke(Command(resume="approve"), config)
```

The pause and the resume happen in one process here to keep the demo short; with a database
checkpointer they could be days and servers apart. The output:

```text
  model drafted: Hi Sam, your $40 refund is approved and will reach your card within 5 days.
  NOTIFIED: Sam, a person is checking your refund now.
PAUSED. The reviewer sees: {'draft': 'Hi Sam, your $40 refund is approved and will reach your card within 5 days.'}
The reviewer approves.
  model drafted: Hi Sam, we have refunded $40. It can take up to 10 days to show up.
  NOTIFIED: Sam, a person is checking your refund now.
  SENT: Hi Sam, we have refunded $40. It can take up to 10 days to show up.
```

Two things went wrong, and no error was raised for either:

- **The customer was notified twice.** The notification sat above the `interrupt()`, so it ran
  again on resume.
- **The email sent is not the one approved.** The model call also sat above the `interrupt()`,
  so on resume the model drafted again and produced different words. The person approved
  "within 5 days"; the customer was promised "up to 10 days". The logs say "approved" and
  "sent", and both are true.

### The fix: split the node

Give each kind of work its own node. Save this as `fixed.py`:

```python
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from services import draft_reply, notify_customer, send_email


class State(TypedDict, total=False):
    ticket: str
    question: str
    draft: str
    decision: str
    sent: bool


def draft(state):  # finishes before the pause, so its result is saved
    text = draft_reply(state["question"])
    notify_customer("Sam, a person is checking your refund now.")
    return {"draft": text}


def approve(state):  # only the pause: re-running it costs nothing
    return {"decision": interrupt({"draft": state["draft"]})}


def send(state):  # sends the saved draft, the one the person read
    if state["decision"] == "approve":
        send_email(state["draft"], key=f"reply:{state['ticket']}")
    return {"sent": state["decision"] == "approve"}


builder = StateGraph(State)
for node in (draft, approve, send):
    builder.add_node(node)
builder.add_edge(START, "draft")
builder.add_edge("draft", "approve")
builder.add_edge("approve", "send")
builder.add_edge("send", END)
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "ticket-1001"}}

result = graph.invoke({"ticket": "T-1001", "question": "Where is my refund?"}, config)
print("PAUSED. The reviewer sees:", result["__interrupt__"][0].value)
print("The reviewer approves.")
result = graph.invoke(Command(resume="approve"), config)
send(graph.get_state(config).values)  # as if a crash made the send node run again
```

```text
  model drafted: Hi Sam, your $40 refund is approved and will reach your card within 5 days.
  NOTIFIED: Sam, a person is checking your refund now.
PAUSED. The reviewer sees: {'draft': 'Hi Sam, your $40 refund is approved and will reach your card within 5 days.'}
The reviewer approves.
  SENT: Hi Sam, your $40 refund is approved and will reach your card within 5 days.
  already sent, skipped: reply:T-1001
```

One draft, one notification, and the email sent is the one approved. The rules behind it:

- **Keep the pause in a node of its own**, with nothing above the `interrupt()` that costs money
  or touches the outside world. Running it again is then free.
- **Do expensive or random work in an earlier node.** When `draft` finished, its result went
  into the state and the checkpoint, so the resume reads the saved draft instead of asking the
  model again.
- **Act after the pause, on what was saved.** `send` uses `state["draft"]`, the exact text the
  person read.
- **Give every action a key made from saved data, and let the receiver drop repeats.** A node
  can still run twice: if the process dies after the email has gone but before `send` returns,
  `send` runs again on the next attempt. An action is **idempotent** when doing it twice has the
  same effect as doing it once. The key `reply:T-1001` makes the second send a no-op, which is
  what the last line of output shows. Build the key from data already saved (the ticket number),
  never from a fresh random id made inside the node: after a crash, a new id would look like a
  new email. This only works if the receiving service honours such keys; many payment APIs do,
  so check before you rely on it. The notification in `draft` has no key yet: a crash between
  it and the end of `draft` would send it twice, so it needs the same treatment.
- **After a long pause, check the world again before acting.** A price, a stock level or a
  permission may have changed while the run waited.

One more trap: do not put `interrupt()` inside a `try` block that catches `Exception`. The pause
is an exception, so a broad `except` swallows it, and the node carries on as if no one had been
asked. Call `interrupt()` outside the `try`, or catch only the errors you expect.

The resume value can be any JSON value, not only "approve": `{"action": "edit", "text": "..."}`
lets the person correct the draft, and the `send` node then sends their version.

## The same ideas in other frameworks

Every framework that pauses for a person answers three questions: what pauses, what is saved,
and what runs again on resume.

| Framework | What pauses | What is saved | What runs on resume |
|---|---|---|---|
| LangGraph | a node that calls `interrupt()` | a checkpoint after every step, per `thread_id` | the paused node, from its first line |
| LangChain agents (`create_agent` with `HumanInTheLoopMiddleware`) | the agent, before a tool you named runs | the same LangGraph checkpoints: it is built on LangGraph | the paused step, under the same rules |
| PydanticAI | the run ends early: a tool marked `requires_approval=True` comes back as a `DeferredToolRequests` result | nothing by itself: you keep the message history | a new run, given that history and your decisions |
| Google ADK 2.x | a workflow node that yields a `RequestInput` | the session's event log | by default nothing: the reply becomes the node's output; `rerun_on_resume=True` re-runs the node |
| Durable execution engines (Temporal, DBOS, Restate) | a workflow function, wherever it waits | the result of every completed step, in a log | the whole function from the top, with completed steps returning their saved results |

The last row is the same idea taken further. A **durable execution engine** runs an ordinary
function and records the result of each step it completes (a model call, an HTTP request, a
timer). After a crash or a wait it runs the function again from the top and feeds the recorded
results back in, so the code arrives where it left off without redoing the work. Because the
function re-runs from the top, its decisions must come out the same every time, and side
effects still need idempotency keys.
And with no framework at all, a table with one row per run and a `status` column (`drafted`,
`awaiting_approval`, `sent`), plus a worker that moves rows along, is a state machine with
checkpoints. For a single approval step it may be all you need.

## Common misconceptions

**"A graph is needed for any multi-step LLM program."** A graph earns its keep when a run has
to wait, survive a restart, be inspected step by step, or branch and loop in ways you want to
see. A chain of calls that finishes in seconds is a function, and simpler as one.

**"Resume continues from the exact line that paused."** The line and the local variables were
in the call stack, and the checkpoint does not hold them: it holds the state and the node's
name. LangGraph runs the paused node again from its first line, so everything above
`interrupt()` runs again: that is why the careless node drafted twice and notified twice. Other
designs make other choices (ADK by default does not re-run the paused node; durable execution
engines re-run the whole function and replay saved results), and none of them restores a
stopped call stack.

**"A checkpoint is long-term memory."** It is one thread's saved state. A new conversation is a
new thread and starts empty. Memory across threads is a separate store that you design, fill
and read on purpose.

**"Graph state and the model's context are the same thing."** The state is your program's data.
The context is the text one node sends in one request. A key the node does not put into the
prompt is invisible to the model, however long it has been in the state.

**"Restoring a checkpoint undoes what the run did."** It restores the state. Emails, payments
and database writes made by nodes are outside it. That is why they need to be safe to repeat.

## Check yourself

1. A teammate's pipeline makes three model calls in a row, finishes in about four seconds and
   runs inside an HTTP request. They want to rewrite it as a graph "for reliability". What do
   you ask them?

   <details><summary>Answer</summary>

   Whether any of the reasons for a graph apply: does a run ever wait for a person or a slow
   job, must it survive a restart without redoing work, or do they need each step's data
   afterwards? If not, a crash costs four seconds and a retry of the request, and a function
   with a bounded retry around each call is simpler and just as reliable.

   </details>

2. Two nodes run in the same step, and both return `{"notes": [...]}`. What happens if `notes`
   has no reducer, and what happens with `Annotated[list[str], operator.add]`?

   <details><summary>Answer</summary>

   Without a reducer, LangGraph stops the run with `InvalidUpdateError`: a key can receive only
   one value per step. With `operator.add`, the two lists are joined. The same reducer also
   applies to later single writes: a node that returns `{"notes": [x]}` appends `x` rather than
   replacing the list.

   </details>

3. You remove the `rewrites` check from the router, and a user asks a question the documents
   cannot answer. What happens, and where should the bound live?

   <details><summary>Answer</summary>

   The grader says "not relevant" on every lap, so the loop runs until LangGraph's recursion
   limit (10,007 steps by default in version 1.2) raises `GraphRecursionError`, after thousands
   of model calls. Keep a counter in the state, have the router send the run to `answer` when it
   reaches the limit, and let `answer` say it could not find the information.

   </details>

4. The corrective RAG graph runs with a SQLite checkpointer and `durability="sync"`. The
   process is killed while `grade` runs for the second time. You continue the thread. Which
   nodes run?

   <details><summary>Answer</summary>

   `grade`, from its first line, because it had not finished, then `answer`. The first
   `retrieve`, `grade` and `rewrite_query` and the second `retrieve` all finished and were saved,
   so they do not run again.

   </details>

5. A node reads: `log_id = db.insert_audit_row(...)`, then `ok = interrupt(...)`, then
   `if ok: refund(order)`. The approver answers two days later with "yes". What goes wrong, and
   how do you fix it?

   <details><summary>Answer</summary>

   On resume the node starts from its first line, so the audit row is inserted a second time.
   Move the insert into an earlier node (or make it an upsert keyed on the thread or order id),
   keep only the `interrupt()` in the approval node, and do the refund in a later node with an
   idempotency key built from saved data, such as the order id. Also check the refund is still
   valid after two days before making it.

   </details>

6. A user says the assistant knew their name in Monday's chat and not in Tuesday's. The graph
   has a working checkpointer. What is the likely reason?

   <details><summary>Answer</summary>

   The two chats are different threads, and checkpoints belong to one thread, so Tuesday's
   thread started empty. Remembering things across conversations needs a separate memory store
   that a node reads from and writes to on purpose.

   </details>

7. The `answer` node's reply ignores a passage found on the first lap, though the passage is in
   the state under `passages`. Where do you look first?

   <details><summary>Answer</summary>

   At the request the `answer` node built: which passages it put into the prompt. The model
   sees only that text, not the state. A common cause is a node that puts only the latest
   search's results into the prompt. Check the state too: if `passages` has no reducer, the
   second search replaced the list instead of adding to it.

   </details>

8. You port the approval step to Google ADK 2.x: a node yields a `RequestInput`, with default
   settings. On resume, does the code above the `yield` run again?

   <details><summary>Answer</summary>

   No. By default ADK does not re-run the waiting node: the person's reply becomes that node's
   output and goes to the next node. Only a node built with `rerun_on_resume=True` runs again.
   The safe design is the same in both frameworks, though: the pause alone in its node, and the
   action in the next one.

   </details>

## Go deeper

- [LangGraph, "Graph API overview"](https://docs.langchain.com/oss/python/langgraph/graph-api):
  state, reducers, nodes, edges, super-steps, what re-runs after a pause or retry, and the
  recursion limit, in one page. For anyone about to write a LangGraph graph.
- [LangGraph, "Interrupts"](https://docs.langchain.com/oss/python/langgraph/interrupts): pausing
  and resuming, approve, reject and edit patterns, and the rules of interrupts, including why side
  effects before `interrupt()` must be idempotent. Read it before building an approval step.
- [LangGraph, "Checkpointers"](https://docs.langchain.com/oss/python/langgraph/checkpointers):
  threads, checkpoints, state history, the ways to continue a thread, durability modes and
  storage. For when you run graphs in a real service.
- [LangGraph, "Fault tolerance"](https://docs.langchain.com/oss/python/langgraph/fault-tolerance):
  retries, why a node runs at least once rather than exactly once, and how to build an
  idempotency key from saved state. For anything with payments, emails or writes.
- [Anthropic, "Building effective agents"](https://www.anthropic.com/engineering/building-effective-agents)
  (2024): workflows against agents, five common workflow shapes, and the case for starting
  simple. For deciding whether you need a graph at all.
- [Yan and others, "Corrective Retrieval Augmented Generation"](https://arxiv.org/abs/2401.15884)
  (2024): the paper behind the pattern, with a trained grader and web search as the fallback.
  For readers who want the original rather than the tutorial version.
- [Brandur Leach, "Implementing Stripe-like Idempotency Keys in Postgres"](https://brandur.org/idempotency-keys)
  (2017): recovery points, atomic phases and idempotency keys, built on a plain database with no
  LLM in sight. For engineers who want to see the same ideas without a framework.
- [Jack Vanlightly, "Demystifying determinism in durable execution"](https://jack-vanlightly.com/blog/2025/11/24/demystifying-determinism-in-durable-execution)
  (2025): what re-runs when a workflow recovers, and which code must therefore be deterministic
  and which idempotent. For readers comparing LangGraph with Temporal-style engines.
- [Google ADK, "Human input for agent workflows"](https://adk.dev/graphs/human-input/): ADK's
  graph workflows pausing for a person, and what `rerun_on_resume` changes. For ADK users, or to
  see a second design next to LangGraph's.
- [Pydantic AI, "Deferred tools"](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/):
  approval by ending the run and starting a new one with the decisions. For the design with no
  checkpointer at all.

## Try it here

- The course's mock screener is a LangGraph graph that pauses for your answer with
  `interrupt()` and keeps a checkpoint per session in SQLite. Start one, press Ctrl-C at the
  second question, then list and resume it: the question comes back without being written
  again.

  ```sh
  ./slop screener -q 2
  ./slop screener --list
  ./slop screener --resume ID
  ```

- The `langgraph` engine is corrective RAG with a bound on rewrites. Its result lists the nodes
  it visited:

  ```sh
  ./slop ask -e langgraph --json "What is an output validator?" | jq '{status, trace}'
  ```

- [LangGraph](../field-guide/langgraph.md) in the field guide shows both graphs the course
  builds, with the mistakes "Side effects before `interrupt()`" and "A node that is not safe to
  replay"; [Human-in-the-loop](../field-guide/human-in-the-loop.md) compares pausing in every
  framework; and the [langgraph walkthrough](../field-guide/walkthroughs/langgraph.md) follows one
  run through the nodes. Then [lab 15](../labs/15-human-in-the-loop-tool-approval.md) puts an
  approval step in front of a tool in every framework.
