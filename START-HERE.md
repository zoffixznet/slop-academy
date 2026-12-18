# Start here

## What this is

Slop Academy is a place to learn, by doing, how software that uses large language models
is built and kept honest. It runs on your own computer with free, open models, and it comes
with a working application to learn on: a study tool that answers questions about four
popular Python frameworks for building with language models (LangChain, LangGraph,
PydanticAI and Google ADK) by looking the answer up in their official documentation and
showing you exactly which passages it used. The same answering tool is built five times, once
with each framework and once more as a LangChain agent, so you can run them side by side and
see what each one does differently with the same question.

It is a course, not a tutorial you read. The learning happens in labs: each one asks you to
change the application's code (make retrieval better, make the answers more trustworthy, make
the system cheaper or safer) and then measure whether your change actually helped, with a
measuring tool that is part of the application. A mock interviewer asks you questions about
what you have learned and grades your answers. Nothing is solved for you in advance; reference
notes exist for after you have tried.

## Who it is for

- Developers who can read Python and are comfortable with a terminal and git, and who want to
  understand how these systems really work rather than how a demo makes them look.
- People preparing for interviews for roles that mention retrieval, agents, evals or
  guardrails: the mock interviewer covers the same ground, and every term in a job description
  maps to a lab here.
- Anyone who has used a chat assistant and wants to know what happens behind one. No machine
  learning background is assumed. The [glossary](docs/glossary.md) defines every term the
  course uses, in a sentence or two each, with a pointer to the code that shows it.

## What you need

- A computer running Linux or macOS with about 10 GB of free disk. A graphics card (GPU) with
  5 GB of memory to spare makes the models answer in seconds; without one, everything still
  works on the processor, only slower, and the time estimates below grow.
- [Ollama](https://ollama.com), the program that runs the language models locally; Python
  3.12 with [uv](https://docs.astral.sh/uv/); git and make. The README's
  [Quick start](README.md#quick-start) lists them, and `make deps` checks for them.
- Twenty minutes to an hour to set up, depending on your connection, most of it downloads: the models, the documentation the tool
  answers from, and the index it builds over that documentation.
- No account and no API key. Cloud models are optional, and the few labs that want one say so.

Every `slop` command in the course is written as `./slop ...` and run from the root of your
checkout: `./slop` is a small launcher there that runs the course's command from the project's
own environment, so nothing needs installing system-wide. `make install-cli` is optional, for
anyone who wants a global `slop` on their PATH; with it, the `./` can be dropped.

## The words you will meet first

Eight terms carry most of the course. Each links to its glossary entry.

- A **model** here means a language model: the program that writes text. It runs through
  [Ollama](docs/glossary.md#o) on your machine.
- **Retrieval**, or **RAG** ([retrieval-augmented generation](docs/glossary.md#r)): instead of
  answering from memory, the tool first searches the documentation for relevant passages and
  hands those to the model, which answers from them.
- A **citation** ([glossary](docs/glossary.md#c)) is the passage an answer points at, with a
  quote copied from it. Here every quote is checked mechanically against the passage, so a
  citation is something you can trust rather than decoration.
- An **engine** ([glossary](docs/glossary.md#e)) is one of the five builds of the answering
  tool. You pick one by name: `chain`, `langgraph`, `pydantic-ai`, `adk` or `lc-agent`.
- An **eval** ([eval run](docs/glossary.md#e)) is a measurement: a fixed set of questions with
  known good answers, run through an engine and scored. Every lab ends with one, and a
  [judge](docs/glossary.md#j), a model that grades answers against a rubric, scores the parts
  that cannot be checked mechanically.
- **Guardrails** ([glossary](docs/glossary.md#g)) are the checks on what goes into the model
  and what comes out: attacks hidden in a question, personal data, an answer that cites nothing.
- The **screener** ([glossary](docs/glossary.md#s)) is the mock interviewer.
- A **lab** is one hands-on exercise with a goal, hints, a measurement and a stretch goal. The
  code is yours to change; the measurement says whether the change worked.

## The levels at a glance

The course is arranged in levels, not weeks, so it fits a free weekend and one evening a week
alike. After Level 1 you pick a track (RAG depth, agents, evals, safety or serving) and go
deep in that one area; the other tracks keep for later. The hours are time at the keyboard;
model work that runs unattended (building an index, running an eval) is counted separately
and is time you spend reading.

| Level | What you can do afterwards | Time at the keyboard |
|---|---|---|
| Level 0: get it running | Everything is installed, you have asked your first question and read the whole answer, and you have measured one change. | 3.1 h, plus the downloads |
| Level 1: foundations | You can measure retrieval, tell a trustworthy answer from a confident one, calibrate a judge before believing it, say what the guardrails miss, and count a prompt's real tokens and check a model's own confidence. | 29.9 h |
| Level 2: practitioner | You can build an agent in any of the four frameworks that calls tools reliably and pauses for a person, read a trace, and put a price on an answer. | 40.9 h for the shared part, then 8.2 h to 39.3 h for one track |
| Level 3: advanced | You can orchestrate several agents, audit a judge for bias, run the loop that turns real feedback into test cases, and fine-tune, serve or attack a model inside the same budget. | 11.8 h for the shared part, then 26.8 h to 54.9 h for one track |
| Level 4: capstone | You can take documents nobody has measured for you, decide what good enough means, build the eval set, find and fix the failure that matters, and show the result with numbers someone else can check. | 17 h |

Everything, every track included, is about 429.2 h at the keyboard: fourteen weeks full time, or
nearly three years of one evening a week. Nobody needs all of it: Level 1 plus one track's
Level 2 part is a few months of evenings, and [the learning path](docs/learning-path.md) adds
up every unit so you can see what any route costs before you start.

## How the screener works

The screener asks you questions the way an interviewer would, in five styles (a recruiter's
question, a technical one, a debugging scenario, a design problem, and a question about a real
function in this repository) across sixteen topics, and grades your typed answer against a
rubric grounded in the documentation. It remembers your scores per topic and asks more about
the ones you are weakest on, and it raises the difficulty of a topic as you improve.

Use it like this: one short session before Level 1, answered honestly without looking anything
up, so you have a baseline; one session at the end of each level or track on that section's
topics (the learning path gives the exact command each time); and `./slop progress` whenever you
want to see where you stand. A low score is information, not a verdict: it tells you which labs
to go back to.

## How to use the solution notes

Most labs have reference notes under `docs/labs/solutions/`: one approach, the key code, the
measured difference, the mistakes made along the way. They are written for after your own
attempt. Each lab ends with checkpoint questions; answer those first, then open the notes and
compare. The curriculum screen (`./slop curriculum`) shows the link to a lab's notes only once
you have marked the lab attempted, which is a small nudge in the right direction. Reading a
solution first turns a lab into a tutorial, and tutorials do not stick.

## What to do first

**First, install.** Clone the repository and install the tools the
[Quick start](README.md#quick-start) lists. Then, from the checkout:

```sh
make setup       # installs, pulls the models, fetches the docs, builds the index: up to an hour of downloads
./slop doctor    # every required check should say ok
```

`--` in the doctor's status column marks an optional check, such as a cloud API key you have
not set; only `FAIL` needs fixing.

**While it downloads, read.** The [concept guides](docs/learn/README.md) explain the ideas
the course is built on, from first principles. Start with
[What a language model actually does with your text](docs/learn/01-how-language-models-work.md),
then the other Level 0 guides in the index.

Some pages include diagrams written as Mermaid: code blocks that start with `` ```mermaid ``
and a line such as `flowchart LR`. GitHub shows them as pictures, and so does VS Code with the
"Markdown Preview Mermaid Support" extension; any other viewer shows them as text, which is
still readable.

**Second, Level 0.** Do [your first hour](docs/first-hour.md). It takes you from setup to
your first question, shows you where the answer came from, and has you measure your first
change the way every lab does. The rest of Level 0 on
[the learning path](docs/learning-path.md#level-0-get-it-running) is a short read on what fits
on your GPU and on `./slop explain`, then the baseline below.

**Third, a baseline.** Take one short screener session, without looking anything up, and see
it recorded. A first session asks basic questions on the Level 1 topics. When you do not know
an answer, say so: "I don't know" scores 0 and shows what a strong answer covers and where to
read about it.

```sh
./slop screener -q 3
./slop progress
```

**Fourth, Level 1.** Open [the learning path](docs/learning-path.md) at Level 1 and work down
the checklist: read first, then the labs in order, then the exercises, then the screener
session. Mark each lab as you go (`./slop curriculum 1 --set attempted`), or use the
Curriculum screen in the web app (`./slop serve`, then http://127.0.0.1:8420).

**Fifth, a track.** When Level 1 is done, pick one. If you do not know which, take the one
whose screener score is lowest.

**Last, the capstone.** After Level 3 of your track, Level 4 is one project on documents
you choose, measured end to end and written up. It is the answer to "walk me through a
system you built".

Something not working? The first hour's setup section has a table of the messages you might
see and what to do about each, and `./slop doctor` names the step that is missing.
