# Memory is just text you choose to send again

*Level 2, about 30 minutes. Read it after [Tokens, the context window and what a chat really
is](02-tokens-context-and-chat.md), [Tools and agents: letting the model decide what to do
next](13-tool-calling-and-the-agent-loop.md) and [Graphs, state and checkpoints: workflows that
branch, pause and resume](16-graphs-state-and-checkpoints.md): it assumes you know that a chat
API keeps nothing between calls, what an agent loop is, and what a checkpoint and a thread
are.* Most snippets need only Python's standard library and run offline. Two call the course's
local model through Ollama's HTTP API; your numbers from those will differ a little from the
ones shown, but not their shape. Save each snippet in a new folder and run it with
`python NAME.py`.

## Why this matters

On Monday you plan a trip with an assistant. Early on you mention that your sister is allergic
to shellfish and that you travel in the second week of May. Forty messages later it suggests
flights for the first week. On Thursday, in a brand-new chat, you ask for a restaurant, and it
steers you away from seafood without being told.

So it forgot something from an hour ago in the same chat, and remembered something from days
ago in a different one. That looks like a mind with a patchy memory. It is three separate
pieces of ordinary code, each choosing text to put into the next request. The model takes no
part in any of them: as [guide 02](02-tokens-context-and-chat.md) showed, it reads the request
in front of it and keeps nothing afterwards.

That is good news for you as the engineer. Memory is not a property of the model that you hope
for. It is a data problem you own: what to keep, where, for how long, and which part of it to
send on each call. Get it wrong and you pay in three ways: requests that grow until they no
longer fit, bills that grow faster than the conversation, and answers that get worse, not
better, as you send more.

After this guide you can:

- tell apart the three things people call memory, by how long each lives and how it reaches the
  model;
- predict how fast a conversation or an agent run grows, and name the two numbers to watch;
- keep a conversation small with trimming, summaries, smaller tool results and lookups, and say
  what each one loses;
- design a long-term memory: what one item is, who writes it, how it gets into a prompt, when it
  is forgotten and who may read it;
- explain why more context can make answers worse, and lay out a prompt so that a server can
  reuse its work from the last call.

## Three things called memory

Start with three moments from the trip chat:

1. **Turn 6.** You ask "Any day trips you would suggest?", and the answer takes into account
   the wheelchair you mentioned in turn 2.
2. **The next morning.** You open the same chat and carry on where you stopped. The server was
   restarted overnight.
3. **A week later.** In a new chat you ask for a restaurant, and the answer avoids shellfish.

Each moment uses a different mechanism, and the clearest way to tell them apart is how long
each one lives:

| | Lives for | Kept in | What the model gets |
|---|---|---|---|
| 1. The message list | one conversation, while the program runs | a list in your program | all of it, or the part you choose, on every call |
| 2. The saved state of a conversation | one conversation, across restarts | a database: a checkpoint per thread ([guide 16](16-graphs-state-and-checkpoints.md)) | the same as 1: the list is loaded back, then sent |
| 3. Facts kept across conversations | as long as you keep them | a store you design: a table, a document, a search index | only the items picked for this call |

Frameworks name these differently. LangGraph calls the first two together **short-term memory**
(it belongs to one thread and the checkpointer saves it) and the third **long-term memory**
(kept in a **store** that every thread can read). Other tools say *session memory* and *user
memory*. The names vary; the three lifetimes do not.

Now the rule that matters most: all three reach the model in the same way, as text in the
request.

```mermaid
flowchart LR
    C[("Checkpoint<br/>saved list and state")] -. "loaded on resume" .-> L["Message list<br/>this conversation"]
    L --> B["Your code builds<br/>the request"]
    S[("Long-term store<br/>facts and notes")] -- "a few chosen items" --> B
    B -- "one request, text only" --> M["Model"]
    M -- "the reply is appended" --> L
```

Nothing on the left of the model in that picture is inside it. The model's weights, the numbers
it learned in training, do not change between your calls. "The model remembered" always means
"some code put the text back into the prompt".

ChatGPT's memory feature shows this from the outside. OpenAI's Memory FAQ describes two parts:
*saved memories*, short facts it has written down that you can view and delete, and *reference
chat history*, which draws on your past conversations. Deleting a chat does not delete a saved
memory that came from it; you remove that separately. A temporary chat does not create or
update memories. None of that would make sense if the model learned from you. All of it makes
sense if memory is a store of text that gets pasted into new prompts.

An analogy: a stand-in doctor who has never met you sees you at every visit. Before each
appointment, the receptionist hands over your file. Whatever the doctor "knows" about you is
whatever is in the file that day. The analogy breaks in two places, and both are instructive. A
real doctor remembers a little; the model remembers nothing at all. And a real doctor can ask
for older records, while the model can only read what it was handed, unless you give it a tool
for looking things up. One part holds exactly: a wrong note in the file is believed.

## Why the list keeps growing

[Guide 02](02-tokens-context-and-chat.md#a-chat-is-a-list-you-send-again-every-time) measured a
chat: every call resends every earlier turn, so ten turns of 300 tokens send about 16,500 tokens
in total. An agent loop grows faster, because each tool result joins the list too
([guide 13](13-tool-calling-and-the-agent-loop.md)), and tool results are often the biggest
things in it: a web page, a file, a page of search results.

Here is the arithmetic for one agent run. It starts with 400 tokens (system prompt, tool
definitions, question), takes six tool steps, then writes the answer. Each tool call the model
writes adds 60 tokens, and each tool result adds whatever the tool returns:

```python
def agent_run(steps, tool_result_tokens, start=400, model_turn=60):
    """Tokens the model reads on each call of an agent loop that makes one tool call per step."""
    prompt, sizes = start, []
    for _ in range(steps):
        sizes.append(prompt)  # this call reads everything so far
        prompt += model_turn + tool_result_tokens  # its tool call and the result join the list
    sizes.append(prompt)  # the last call writes the answer
    return sizes


for result in (3000, 200):
    sizes = agent_run(steps=6, tool_result_tokens=result)
    print(f"tool returns {result:5} tokens: calls read {sizes}")
    print(f"    largest prompt {max(sizes):6,}   total read {sum(sizes):7,}")
```

```text
tool returns  3000 tokens: calls read [400, 3460, 6520, 9580, 12640, 15700, 18760]
    largest prompt 18,760   total read  67,060
tool returns   200 tokens: calls read [400, 660, 920, 1180, 1440, 1700, 1960]
    largest prompt  1,960   total read   8,260
```

Two numbers come out of every run, and they fail in different ways:

- **The largest single prompt** decides whether the run fits at all. With an 8,192-token
  window, the 3,000-token tool overflows on the fourth call. If the server drops the oldest
  messages without telling you, as Ollama does by default, the first message to go after the
  system prompt is the user's question, and the run carries on without it.
- **The total read** decides cost and time. You pay for every input token on every call, and
  the server spends time reading each one. 67,060 tokens against 8,260 is eight times the bill
  for the same six tool calls.

The general rule: a token added to the list is read again on every later call. The real cost of
a tool result is its size times the number of calls left in the run.

## Four ways to keep it small

You own the list, so you can change it before each call. There are four common moves. Each one
saves tokens, and each one loses something.

### Trimming: drop the oldest messages

The simplest move is to keep the system message and the last few messages. Guide 02 showed a
server doing this for you, silently; doing it yourself means you choose what goes, and can log
it.

One detail catches people out. In an agent conversation, a tool result belongs to the assistant
message that asked for it. Cut between the two and the request becomes invalid: OpenAI's and
Anthropic's APIs reject a tool result whose call is missing. So move the cut forward to a safe
place, the next user message:

```python
def trim(messages, keep):
    """Keep the system message and about the last `keep` messages, never splitting a tool call
    from its result."""
    system, rest = messages[:1], messages[1:]
    cut = max(0, len(rest) - keep)
    # A tool result whose call was dropped is an error on most APIs, so move the cut
    # forward to the next user message.
    while cut < len(rest) and rest[cut]["role"] != "user":
        cut += 1
    return system + rest[cut:]


history = [
    {"role": "system", "content": "You are a support assistant."},
    {"role": "user", "content": "Where is order 1182?"},
    {"role": "assistant", "tool_calls": [{"name": "track", "arguments": {"order": 1182}}]},
    {"role": "tool", "content": '{"status": "in transit", "eta": "Friday"}'},
    {"role": "assistant", "content": "It is in transit and should arrive on Friday."},
    {"role": "user", "content": "Can I change the address?"},
    {"role": "assistant", "content": "Yes, until it reaches the local depot."},
]
for m in trim(history, keep=4):
    print(m["role"], "|", m.get("content") or m.get("tool_calls"))
```

```text
system | You are a support assistant.
user | Can I change the address?
assistant | Yes, until it reaches the local depot.
```

A plain "last four messages" would have started at the tool result, with the call that asked
for it gone.

The rule needs a later user message to cut at. One long agent run has a single user message,
the question, followed by nothing but tool calls and results, so this `trim` would find no safe
place and drop everything after the system message. In a run like that, always keep the
question, and cut just before an assistant message that makes a tool call, so each remaining
result still has its call.

What trimming loses is everything before the cut, completely. The order number 1182 has gone,
so "Can I change the address?" no longer says of which order. That is fine for small talk and
bad when the user stated something important early, which users usually do.

### Summarising: replace old turns with a short summary

Instead of dropping old turns, you can ask the model to summarise them, then send the summary
and the recent turns. Here is a test with the course's local model: the trip chat, ten turns,
run twice. The first run keeps the full history. The second replaces turns 1 to 5 with a
summary of at most 40 words, written by the model:

```python
import json
import sys
import urllib.request

URL = "http://localhost:11434/api/chat"
MODEL = "slop-qwen3-4b-instruct"  # or any chat model you have pulled
SYSTEM = {"role": "system", "content": "You help plan trips. Answer in at most three sentences."}

TURNS = [
    "I'm planning a weekend in Lisbon for my sister's 40th birthday.",
    "There will be six of us, and my uncle uses a wheelchair.",
    "Our budget is 900 euros per person, flights included.",
    "My sister is allergic to shellfish.",
    "We'd like to go in the second week of May.",
    "Any day trips you would suggest?",
    "What should we pack?",
    "Should we rent a car?",
    "What kind of place should we book for the birthday dinner?",
    "Remind me: whose birthday is it, and which week of May do we travel?",
]


def chat(messages):
    body = {"model": MODEL, "messages": messages, "stream": False, "options": {"temperature": 0}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode())
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)


def run(summarise_after=None):
    messages = [SYSTEM]
    total = 0
    for n, text in enumerate(TURNS, start=1):
        messages.append({"role": "user", "content": text})
        reply = chat(messages)
        messages.append({"role": "assistant", "content": reply["message"]["content"]})
        total += reply["prompt_eval_count"]
        print(f"turn {n:2}: tokens in {reply['prompt_eval_count']:5}   total so far {total:6}")
        if n == summarise_after:
            ask = messages + [{"role": "user", "content":
                               "Summarise our conversation so far in at most 40 words."}]
            summary = chat(ask)["message"]["content"]
            print("SUMMARY:", summary)
            messages = [SYSTEM, {"role": "user", "content": f"Summary of our chat so far: {summary}"},
                        {"role": "assistant", "content": "Thanks, I have that in mind."}]
    print("LAST REPLY:", messages[-1]["content"])
    print()


run(int(sys.argv[1]) if len(sys.argv) > 1 else None)
```

Run it as `python summary.py` for the full history and `python summary.py 5` for the summary
after turn 5. The tokens the model read on each turn:

| Turn | Full history | Summary after turn 5 |
|---|---|---|
| 1 | 42 | 42 |
| 2 | 124 | 123 |
| 3 | 243 | 226 |
| 4 | 390 | 327 |
| 5 | 516 | 429 |
| 6 | 629 | 105 |
| 7 | 768 | 228 |
| 8 | 889 | 331 |
| 9 | 1,027 | 450 |
| 10 | 1,175 | 567 |
| **Total** | **5,803** | **2,828**, plus the call that wrote the summary |

Turns 2 to 5 differ a little between the runs because the model's replies came out slightly
differently, even at temperature 0, and your counts will differ too. The summary run read less
than half the tokens. Now the summary itself:

> We're planning a wheelchair-accessible, shellfish-free, 900€/person weekend in Lisbon in
> early May for a sister's 40th birthday, with inclusive sights, dining, and comfortable,
> affordable travel options.

And the replies to turn 10, "Remind me: whose birthday is it, and which week of May do we
travel?":

- **Full history:** "It's your sister's 40th birthday, and you're traveling in the second week
  of May."
- **With the summary:** "It's your sister's 40th birthday, and you're traveling in early May,
  ideally the first week (May 1-7) for pleasant weather, fewer crowds, and peak season
  availability."

Read the summary again. "The second week of May" became "early May", and the six travellers and
the uncle disappeared. The model then filled the gap with a confident, specific, wrong week.
Nothing failed, and nothing in the output looks wrong unless you already know the answer. A
second run of both versions wrote a slightly different summary, which kept the six guests but
again said "early May", and the reply again named the first week.

The rule: a summary is lossy compression, written by a model that cannot know which details will
matter later. Dates, numbers, names and decisions are exactly what a short summary rounds off.
Anthropic calls summarising a long agent conversation and carrying on from the summary
**compaction**, and puts the difficulty in one line: "The art of compaction lies in the
selection of what to keep versus what to discard". Ways to lose less:

- keep the most recent turns word for word and summarise only the older ones;
- tell the summariser what must survive: "Keep every date, number, name, constraint and
  decision exactly as stated";
- keep the key facts outside the summary, as a small record your code maintains (travel dates,
  party size, allergies) and sends on every call;
- summarise rarely, when the list nears a size limit, not on every turn;
- test it: replay long conversations with and without the summary and ask about early details,
  as above.

### Returning less from tools

The 200-token tool in the agent arithmetic does not have to be a different tool. It can be the
same tool with better output:

- a search tool that returns titles, ids and a one-line snippet each, plus a second tool that
  fetches one document in full;
- a database tool that returns the three columns asked for and a row count, not every column;
- a web tool that extracts the article text instead of returning the page's HTML;
- a long result cut short with a note saying so: "showing 20 of 1,340 rows; call again with
  page=2". Without the note, the model treats the 20 rows as all of them.

Two more moves deal with results that are already in the list:

- **Clearing old tool results.** Once the model has used a result, the raw text rarely matters
  again. Replace it with a placeholder such as "[result of search('Lisbon hotels') removed; call
  again if needed]". Anthropic's article on context engineering calls tool result clearing "one
  of the safest lightest touch forms of compaction".
- **Sub-agents.** Hand a messy subtask to a separate loop with its own fresh list. It can read
  tens of thousands of tokens while it works, and returns only a short report: in Anthropic's
  words, "a condensed, distilled summary of its work (often 1,000-2,000 tokens)". The main
  conversation sees the report, never the exploration.

### Looking things up instead of always sending them

The last move concerns the long-term store. Suppose you have saved 300 facts about a user.
Pasting all 300 into every system prompt costs thousands of tokens on every call, and drags
facts about the user's dentist into a question about trains (a later section shows why that
hurts). Send the few that this question needs instead. There are two ways to choose them:

- **Your code looks them up before the call:** by topic, by keyword, by date, or by meaning with
  embeddings. It is the same idea as retrieval in RAG ([guide 03](03-what-rag-is.md)).
- **The model asks for them:** give it a `search_memory` tool, and it calls it when it decides
  it needs to. Anthropic calls this "just in time" context: keep short references such as ids,
  file paths or queries in the list, and load the data behind them only when it is needed.

The first is predictable and costs no extra model call. The second handles questions you did
not foresee, but depends on the model choosing to look, and small models often answer without
looking ([guide 13](13-tool-calling-and-the-agent-loop.md#how-tool-calling-fails) showed one
doing exactly that).

## Long-term memory is a design problem

Here is a working long-term memory with nothing but Python's built-in SQLite:

```python
import sqlite3
from datetime import date

db = sqlite3.connect(":memory:")  # a file name here would keep memories between runs
db.execute("""CREATE TABLE memory (user TEXT, topic TEXT, fact TEXT,
              source TEXT, written TEXT)""")


def remember(user, topic, fact, source):
    db.execute("INSERT INTO memory VALUES (?, ?, ?, ?, ?)",
               (user, topic, fact, source, date.today().isoformat()))


def recall(user, topics):
    marks = ",".join("?" * len(topics))
    rows = db.execute(f"SELECT fact FROM memory WHERE user = ? AND topic IN ({marks})",
                      (user, *topics))
    return [fact for (fact,) in rows]


def forget(user, topic):
    db.execute("DELETE FROM memory WHERE user = ? AND topic = ?", (user, topic))


remember("ada", "diet", "Allergic to shellfish.", "chat on the Lisbon trip")
remember("ada", "travel", "Travels with a wheelchair user.", "chat on the Lisbon trip")
remember("ada", "style", "Prefers short answers.", "settings page")

# A new conversation, days later. The code decides which memories this question needs.
question = "Suggest a restaurant for Friday."
facts = recall("ada", ["diet", "style"])
system = "You help plan trips.\nWhat you know about this user:\n" + "\n".join(
    f"- {f}" for f in facts)
print(system)
print("user:", question)

forget("ada", "diet")  # the user asked you to forget it
print(recall("ada", ["diet", "style"]))
```

```text
You help plan trips.
What you know about this user:
- Allergic to shellfish.
- Prefers short answers.
user: Suggest a restaurant for Friday.
['Prefers short answers.']
```

Twenty lines and no vector database, and it already raises every design question there is. There
are five decisions to make.

**1. What is one item?** A fact ("Allergic to shellfish."), an event ("On 3 March we booked
Hotel Avenida; she found it noisy."), or an instruction about how to behave ("Prefers short
answers."). LangGraph's documentation borrows the psychology terms *semantic*, *episodic* and
*procedural* memory for these three kinds. Items also come in two shapes. A **profile** is one
document per user that you update in place: small, and easy to send whole on every call. A
**collection** is many small items that you add to and search: it can grow without limit, so it
needs a lookup.

**2. Who writes it, and when?** One option is *in the conversation*: the model has a
`save_memory` tool and writes while it talks to the user, which is what ChatGPT's "Memory
updated" notice shows. The user sees the result at once, but it slows the reply, and the model
decides what is worth keeping in the middle of another task. The other option is *in the
background*: a separate job reads finished conversations and extracts what to keep. That adds
no delay and can be more careful, but the memory arrives later. Either way, record where each
item came from and when, as the `source` and `written` columns do, so you can explain it, audit
it and expire it.

**3. How does it reach the model?** Either always (a short profile in every system prompt) or
on demand (looked up as in the previous section). The lookup can be a `WHERE` clause, a keyword
search or embeddings, and the choice follows how the items are asked for. Exact keys such as
"diet" or "time zone" need no embeddings. Embeddings help when the question and the memory use
different words, such as "somewhere to eat" and "restaurant" ([guide
04](04-embeddings-and-similarity.md)). The 2023 Generative Agents paper ranks its memories by a
mix of three scores: how recent, how important, and how relevant to what is happening now.

**4. What gets forgotten?** Memories go stale ("lives in Porto", and then she moves), get
contradicted ("vegetarian", and later "eats fish now"), or the user asks you to forget them. A
store that only ever adds ends up holding both sides of a contradiction, and the model has to
guess which one is true now. Update or replace items rather than only adding, keep the date,
and when two items disagree, send the newer one.

**5. Who may read it?** Memory is personal data you keep on purpose, so it needs the same care
as any other:

- Scope every read and write to one user. The `user = ?` in `recall` is a security boundary,
  not a filter: leave it out and one user's allergies appear in another user's prompt.
- Text from outside (a web page, an email, an uploaded file) can try to get itself saved. A
  planted memory is a prompt injection that comes back in every later conversation
  ([guide 11](11-prompt-injection-and-guardrails.md)). Decide what is allowed to write to
  memory, and from which sources.
- Deleting has to delete everywhere the item lives: the store, any summary that contains it, a
  search index, backups. ChatGPT's FAQ makes the point itself: deleting a chat leaves the saved
  memories that came from it in place.
- Let people see and edit what you keep about them.

## More text can make the answer worse

Guide 02 covered the research: models use the middle of a long prompt less well than its ends,
and get less reliable as the input grows, long before the window is full. Memory makes this
worse in a particular way, because it adds text that was useful once and keeps being sent. Drew
Breunig gives four useful names to what goes wrong. Each has an example in the trip chat:

- **Poisoning:** an error gets into the context and is then referred to again and again. The
  summary above put "early May" into the list, and every later turn reads it as fact. A wrong
  memory saved to the store does the same across conversations.
- **Distraction:** the history grows so long that the model leans on it instead of thinking.
  Breunig cites a Gemini agent playing Pokémon that, once its context grew well beyond 100,000
  tokens, tended to repeat its past actions instead of making new plans.
- **Confusion:** material that has nothing to do with the task, which the model uses anyway.
  The 28 unneeded tools in guide 13 are one case; 300 facts about the user, sent along with a
  question about trains, are another.
- **Clash:** parts of the context disagree. The old address and the new one are both in the
  list; an early wrong guess and the later correction are both there. In a 2025 study by
  researchers at Microsoft and Salesforce, giving a task piece by piece over several turns,
  instead of all at once, lowered performance by 39% on average, and every model they tested did
  worse. The models guessed early and committed to the guess. The paper's summary: "when LLMs
  take a wrong turn in a conversation, they get lost and do not recover."

That study suggests a practical move people often discover by instinct: when a conversation has
gone wrong, start a new one with a clean statement of everything decided so far, instead of
correcting the old one turn by turn.

The rule: the window is a ceiling, not a target. Anthropic's article on context engineering
puts the target as "the smallest possible set of high-signal tokens that maximize the
likelihood of some desired outcome". Where things sit matters too: [guide
06](06-prompting-basics.md) covered putting long material first and the question last.

## Prompt caching: put what does not change first

One last effect of the layout, and it is about speed and money rather than quality. Try this
experiment. The system prompt is a handbook of 120 policy lines, about 3,500 tokens, plus one
line with the current time. Ask the same short question twice, changing only the time between
the calls, and measure the **time to first token**: how long until the first piece of the reply
arrives. Do it with the time line at the top of the system prompt, then at the bottom:

```python
import json
import statistics
import time
import urllib.request

URL = "http://localhost:11434/api/chat"
MODEL = "slop-qwen3-4b-instruct"  # or any chat model you have pulled
TOPICS = ["refund", "shipping", "warranty", "invoice", "password", "delivery", "exchange", "billing"]


def handbook(edition):
    """About 3,500 tokens of policy lines. A new edition is text the server has not seen."""
    return "\n".join(
        f"Policy {i}: {TOPICS[i % 8]} requests from region {i % 7} are answered within "
        f"{i % 5 + 1} working days and logged under code {1000 * edition + i}."
        for i in range(1, 121)
    )


def seconds_to_first_token(system):
    body = {"model": MODEL, "stream": True, "options": {"temperature": 0, "num_predict": 8},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": "Which code is policy 42 logged under?"}]}
    request = urllib.request.Request(URL, data=json.dumps(body).encode())
    start, first = time.perf_counter(), None
    with urllib.request.urlopen(request) as resp:
        for line in resp:  # one JSON object per line while the reply streams
            if first is None and json.loads(line).get("message", {}).get("content"):
                first = time.perf_counter() - start
    return first


for where, offset in (("top", 10), ("bottom", 20)):
    first_calls, second_calls = [], []
    for edition in range(offset, offset + 5):
        book = handbook(edition)
        for clock, results in (("14:03:10", first_calls), ("14:04:20", second_calls)):
            line = f"Current time: {clock}."
            system = f"{line}\n{book}" if where == "top" else f"{book}\n{line}"
            results.append(seconds_to_first_token(system))
    print(f"time line at the {where:6}: first call {statistics.median(first_calls):.2f} s, "
          f"second call {statistics.median(second_calls):.2f} s")
```

```text
time line at the top   : first call 0.44 s, second call 0.44 s
time line at the bottom: first call 0.45 s, second call 0.13 s
```

The same text and the same number of tokens (Ollama's `prompt_eval_count` is 3,528 either
way), yet the second call is more than three times faster when the changing line comes last.
The time spent reading the prompt almost disappears; what remains is the rest of the work in
a call. Your times depend on your hardware, and the gap grows with the length of the prompt.

Here is why. When the model reads a prompt, its work on each token depends on every token
before it ([guide 12](12-running-models-locally.md#the-kv-cache-work-the-model-does-not-redo)
called the stored result of that work the KV cache). A server can keep that work after a call
and reuse it on the next one, but only for the part of the new prompt that starts exactly the
same way, token for token. From the first token that differs, everything is computed again,
even text that is identical to last time. With the time at the top, the prompts differ within
the first few tokens, so all 3,500 are read again. With the time at the bottom, everything up to
the last line matches, and only a dozen or so tokens are new. This reuse is called **prompt
caching**.

An analogy for engineers: git commit ids. A commit's id depends on its own content and on every
commit before it. Change a commit near the start of a branch, and every later commit gets a new
id, even those whose changes are identical. Add a commit at the end, and every earlier id
stays. Where the analogy breaks: git keeps commits for good, while a server keeps cached work
for minutes or hours, and only while it has memory to spare.

Hosted APIs do the same, and pass the saving on in the price:

- **OpenAI** caches by default, with no change to your request, once a prompt passes a minimum
  length (1,024 tokens on its current models). Cached input tokens are "discounted up to 95%",
  and `usage.input_tokens_details.cached_tokens` in the response says how many there were. On
  its newest models, writing to the cache costs 1.25 times the normal input price. Its
  documentation gives the same advice as the experiment: stable instructions and reference
  material first, timestamps and per-user content at the end.
- **Anthropic** caches when you ask, with a `cache_control` marker on the request or on up to
  four places in the prompt. Reading from the cache costs a tenth of the normal input price, or
  less on some newer models. Writing to it costs 1.25 times the normal price for the default
  five-minute lifetime, which is renewed each time the cache is used, or twice the price for one
  hour. The prefix runs in a fixed order: tools, then the system prompt, then the messages.
  Prompts shorter than a minimum, which depends on the model, are silently not cached. The
  response's `cache_creation_input_tokens` and `cache_read_input_tokens` tell you what happened.
- **Ollama**, on your own computer, keeps the work from recent prompts while the model stays
  loaded and reuses the longest matching start, as in the experiment.

Anything that changes the start of the prompt breaks the cache:

- a timestamp, a request id or the user's name near the top of the system prompt;
- memories looked up for this question and pasted in above instructions that never change.
  Put them after the stable part, as the SQLite example did;
- adding, removing or reordering tools, which come first;
- editing or deleting an old message. Trimming the oldest turn and replacing old turns with a
  summary both change the list near its start, so the next call reads everything after the
  system prompt again;
- building the same content in a different order each time, such as tool lists generated from
  a Python `set`;
- waiting longer than the cache's lifetime, or, on a hosted API, landing on another server.

That creates a tension with the previous sections: trimming one message on every turn defeats
the cache on every turn. Trim or compact in steps instead: when the list reaches, say, 80% of
your budget, cut it to 40%, then let it grow again by appending, so most calls reuse the cached
start.

Caching saves time and money. It saves no room. Cached tokens still count against the window,
which is why Ollama reported 3,528 tokens either way, and they still compete for the model's
attention.

## Common misconceptions

**"The model remembers earlier sessions."** The weights do not change between calls. Anything
remembered from an earlier session was saved by an application and pasted into this session's
prompt. Delete it from the store and it is gone; no trace of it remains in the model. (A
provider may use old conversations as training data for a later model. That is a different
model, released later, and not something the one you are calling does.)

**"Memory is a vector database."** A vector database is one way to look items up by meaning.
Long-term memory is the whole design: what an item is, who writes it, how it is chosen for a
prompt, when it is forgotten and who may read it. Plenty of good memories are a table with a
`WHERE` clause, or one profile document per user.

**"Summarising history is lossless."** A summary is a model's guess at what matters, made before
anyone knows what will. In the trip test, "the second week of May" became "early May", and the
next answer named the wrong week with full confidence.

**"If it fits in the window, send it."** Every token is paid for again on every later call, and
extra text makes answers worse through poisoning, distraction, confusion and clash. The window
is the ceiling; the goal is the smallest set of text that gets the answer right.

## Check yourself

1. A friend says: "My assistant brought up my dog's name from a chat last month, so the model
   learns from me." What actually happened?

   <details><summary>Answer</summary>

   An application saved the fact, either as a saved memory or by searching old chats, and put
   it into the new conversation's prompt. The model's weights did not change. With memory
   switched off, or in a temporary chat, the same model would not know the name.

   </details>

2. An agent run takes eight tool steps. At step 1 it calls a tool that returns about 5,000
   tokens. Where does that hurt, and what are two fixes?

   <details><summary>Answer</summary>

   Those 5,000 tokens are read again on each of the eight later calls, about 40,000 tokens for
   one result, and on an 8,192-token window it takes well over half the room from step 2 on.
   Fixes: make the tool return only what the task needs, with a note when more is available;
   clear the result once it has been used; or give the subtask to a sub-agent that returns a
   short report.

   </details>

3. You trim a support chat to its last six messages, and some requests start failing with HTTP
   400. What is the likely cause?

   <details><summary>Answer</summary>

   The cut sometimes falls between an assistant message with a tool call and the tool result
   that answers it, leaving a result without its call, which the API rejects. Move the cut
   forward to the next user message.

   </details>

4. After you add summarising, users report that the assistant gets dates wrong late in long
   chats. What do you change, and how do you check that it worked?

   <details><summary>Answer</summary>

   Keep the recent turns word for word, tell the summariser to keep every date, number and name
   exactly, and keep key facts in a small record that is sent on every call, outside the
   summary. Check by replaying long conversations with and without summarising and asking about
   details from early turns, as the trip test did.

   </details>

5. A user told your assistant "I'm vegetarian" in March and "I eat fish now" in June. Your
   store only appends, and `recall` returns every item for the topic. What does the prompt
   contain, and what should the design do instead?

   <details><summary>Answer</summary>

   Both statements, which contradict each other, so the model has to guess (clash). Update or
   replace the item for that topic, or keep dates and send only the newest, and record the
   source of each item so you can explain where it came from.

   </details>

6. A system prompt begins "Current time: 14:03:10. You are a support assistant for..." and
   continues with 4,000 tokens of policy. What does that do to prompt caching, and what is the
   fix?

   <details><summary>Answer</summary>

   The time changes on every call, so the prompt differs from the previous one within its first
   few tokens and nothing can be reused: every call pays the full price and the full wait. Move
   the time to the end, or into the user message, and round it to what the task needs, such as
   the date.

   </details>

7. A teammate puts every user's memories into one vector database and adds the 20 most similar
   to every prompt. Name three risks.

   <details><summary>Answer</summary>

   Unless every search is filtered by user, one user's memories can reach another user's prompt.
   Twenty items on every call cost tokens and add irrelevant or outdated facts (confusion and
   clash), and "most similar" is not "most recent", so an old fact can outrank its correction.
   And if memories can be written from untrusted text, an injected one is retrieved again and
   again.

   </details>

## Go deeper

- [Anthropic, "Effective context engineering for AI agents"](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
  (2025): compaction, tool result clearing, structured note-taking, sub-agents and just-in-time
  retrieval, from a team that builds long-running agents. For anyone whose agent runs for more
  than a few steps.
- [LangChain, "Memory overview"](https://docs.langchain.com/oss/python/concepts/memory):
  short-term and long-term memory, semantic, episodic and procedural items, profiles and
  collections, writing in the conversation or in the background. For seeing this guide's design
  decisions as one framework names them.
- Drew Breunig, ["How Long Contexts Fail"](https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html)
  and ["How to Fix Your Context"](https://www.dbreunig.com/2025/06/26/how-to-fix-your-context.html)
  (2025): the four failures with their sources, then the fixes. A short practitioner's tour, for
  readers who want examples rather than theory.
- [Anthropic, "Prompt caching"](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
  and [OpenAI, "Prompt caching"](https://developers.openai.com/api/docs/guides/prompt-caching):
  the exact rules, prices and usage fields for each API. Read the one you use before you design
  a prompt layout.
- [OpenAI, "Memory FAQ"](https://help.openai.com/en/articles/8590148-memory-faq): how a shipped
  product's memory behaves from the user's side: saved memories, chat history, deleting, and
  temporary chats. For seeing every design decision above made in a real product.
- [Laban and others, "LLMs Get Lost In Multi-Turn Conversation"](https://arxiv.org/abs/2505.06120)
  (2025): the study behind the 39% drop, with an analysis of why models fail to recover. For
  readers who want the evidence that long conversations go wrong.
- [Packer and others, "MemGPT: Towards LLMs as Operating Systems"](https://arxiv.org/abs/2310.08560)
  (2023): the model moves text between a small working context and external storage by calling
  tools, the way an operating system moves memory between RAM and disk. For the idea behind
  memory tools.
- [Park and others, "Generative Agents: Interactive Simulacra of Human Behavior"](https://arxiv.org/abs/2304.03442)
  (2023): a memory stream ranked by recency, importance and relevance, plus reflection that
  writes higher-level memories. For the classic design of a long-term memory.

## Try it here

- `./slop study` answers every question on its own, with no history. Ask a question, then a
  follow-up such as "and how does LangGraph do that?", and see the follow-up answered as if the
  first question had never been asked:

  ```sh
  ./slop study
  ```

- [Lab 41](../labs/41-conversational-study.md) turns that into a real conversation, with
  history, summarising and reuse of earlier search results inside the 8,192-token window.
  [Lab 35](../labs/35-context-engineering.md) measures how close the course's agents come to the
  window and compares trimming, clearing old tool results and summarising.
  [Lab 14](../labs/14-agent-memory.md) gives the mock screener a memory that outlives a
  session, and measures whether it uses it.
- In the field guide, [Agent memory](../field-guide/agent-memory.md) shows the course's
  checkpoints and where long-term stores fit, and [Context
  engineering](../field-guide/context-engineering.md#prompt-caching-across-turns) covers prompt
  caching across the turns of an agent run on the course's model.
