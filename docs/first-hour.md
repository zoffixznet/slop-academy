# Your first hour

From a fresh checkout to your first answer and your first measured change. It assumes the
requirements from the README are installed (Python 3.12, uv, Ollama, git and make) and that
you are in the checkout's root directory. Nothing here needs an API key. This page is Level 0
of [the learning path](learning-path.md).

What you will do:

1. set up: install, download the models and the documentation, build the index (20 to 60
   minutes, mostly downloads; read the first [learning guides](learn/README.md) while they run),
2. ask your first question and see where the answer came from (5 minutes),
3. optionally, see in the web app what the model was shown (5 minutes),
4. change one setting and measure whether it helped, the way every lab does (about 20
   minutes, a few of them waiting for the index to rebuild).

At the keyboard that is under an hour, plus the downloads. The model calls take seconds each
on a GPU that fits the default budget, longer on a smaller one. Sample output on this page is
abridged, and yours will differ: the wording of an answer, the ids, scores and timings depend
on the documentation snapshot, the model and the hardware.

## 1. Set up (20 to 60 minutes, mostly downloads)

```sh
make deps        # optional: checks for git, curl, make, uv and Ollama (DRY_RUN=1 only prints fixes)
make setup       # install, models, corpus fetch, ingest, doctor
make install-cli # optional: links ~/.local/bin/slop so you can type `slop` instead of `./slop`
```

`make setup` runs five steps in order, and you can run any of them on its own later:

| Step | What it does |
|---|---|
| `make install` | `uv sync`: creates `.venv` with the pinned dependencies |
| `make models` | pulls the base models and creates the budgeted tags (`slop-qwen3-4b-instruct`, `slop-nomic-embed-text`, `slop-llama-guard3`) from `ollama/*.Modelfile` |
| `slop corpus fetch` | shallow, sparse git checkouts of the pinned documentation sources into the data dir |
| `slop ingest` | chunks, embeds and indexes the docs, the field guide and this repository's own code. The first run takes a few minutes; later runs only re-embed what changed |
| `slop doctor` | checks the data dir, Ollama, each model, the vector store and the optional API keys |

The rest of this page writes `./slop`, the checkout's own launcher, which works without
installing anything; after `make install-cli` you can type `slop` instead. `./slop --help`
lists every command, and every command has `--help` with examples.

`slop doctor` prints one row per check with `ok`, `FAIL` or `--`. `FAIL` is a required check
and makes the command exit non-zero; the detail column says what to run (usually
`make models` or `slop ingest`). `--` marks an optional check, such as a cloud API key you
have not set. Run `slop vram` once too: it estimates what each configured model needs in VRAM
and compares the total with the budget (`SLOP_VRAM_BUDGET_MB`, 5000 by default). If anything
else uses the same GPU, read
[Sharing the GPU with other applications](../README.md#sharing-the-gpu-with-other-applications)
before your first long eval run.

### If setup fails

| Message | What to do |
|---|---|
| cannot reach Ollama at ... | Start Ollama (`ollama serve`, or its system service), then `./slop doctor` |
| model ... is not available in Ollama | `make models` creates the budgeted tags |
| the vector store has not been built | `./slop corpus fetch`, then `./slop ingest` |
| the vector store at ... is in use by another slop process | another `./slop` command, or a web app job, has the index open; wait for it to finish |
| a VRAM budget warning | `./slop vram` shows what is loaded and what each model needs; [field-guide/vram-budget.md](field-guide/vram-budget.md) explains the numbers |

`./slop --verbose COMMAND` logs to stderr and `./slop --debug COMMAND` shows the traceback
when a one-line error is not enough.

## 2. Your first question

```sh
./slop ask "How do I install LangGraph?"
```

LangGraph is one of the Python libraries whose documentation the tool has indexed, and this
question has an answer you can check at a glance. The answer comes back like this:

```text
╭─ answered via chain ────────────────────────────────────────────────────────────────╮
│ To install LangGraph, run: `pip install -U langgraph` or `uv add langgraph`.        │
╰─────────────────────────────────────────────────────────────────────────────────────╯
Sources
 [1] b663aa82ac9e langchain:src/oss/langgraph/install.mdx
     https://docs.langchain.com/oss/python/langgraph/install
guard output/citations: warn (removed 1 quote(s) not found verbatim in the cited chunk)
3 LLM call(s), 0 tool call(s), 2 retries, tokens in/out 3105/337, 3.8s; path: input_guard > retrieve > generate > generate_retry > generate_retry > output_guard
```

What just happened: the model did not answer from memory. The tool first searched the
documentation it indexed during setup to retrieve five chunks (short passages) that match
your question, then gave them to a small model running on your own machine with the
instruction to answer only from them and to name the one it used: that is `[1]`, with the
address of the published page, so you can check the answer yourself. The program also checks
the model's work: here the model's quote from the page did not match the page word for word,
so it was sent back to try again (`2 retries`) and the quote it still got wrong was dropped
(the `guard` line), and the last line counts the model calls, the tokens (pieces of text)
sent and received, and the time. Searching first and then answering from what was found is
called retrieval-augmented generation, or RAG; [RAG from first principles](learn/03-what-rag-is.md) explains why it works and where it breaks.

Ask a question of your own about LangChain, LangGraph, PydanticAI or Google ADK. When the
documents do not cover it, the answer says `refused` and explains that it will not guess,
which is what you want from a tool you rely on. For later: `./slop study` is the same thing
as a conversation in the terminal, and the web app below shows it in a browser.
The `0 tool call(s)` on the last line is for the course's other engines, which let the model
decide when to search instead of searching first; Level 2's guide
[Tools and agents](learn/13-tool-calling-and-the-agent-loop.md) explains how.

## 3. See what the model was shown (optional, 5 minutes)

```sh
./slop serve
```

Open http://127.0.0.1:8420, ask the same question on the Study screen and look at the panel
beside the answer: the five passages retrieval found, with their scores, are everything the
model knew when it answered. When an answer is wrong, that list is the first place to look.
Stop the server with Ctrl-C before the next section, so the commands there have the index to
themselves.

## 4. Change one thing and measure it (about 20 minutes)

Every lab in the course follows one loop: measure, change one thing, measure again, and check
whether the difference is bigger than chance. [Lab 01](labs/01-tune-chunking-and-recall.md)
is the cheapest place to try it, because its main number needs no language model: for each
of a fixed set of test questions, it checks whether search found the passage that answers it.
A fixed question set scored the same way every time is called an eval; the Level 1 guide
[How do you know it works? Evals from scratch](learn/08-evals-from-scratch.md) builds one from zero.

The change: before indexing, the tool cuts every page into chunks of up to 1,200 characters.
Smaller chunks are more focused, so some questions should now find their passage; but a
passage cut in two can lose the words that matched, so a few questions will lose theirs.
Which effect wins is what you are about to measure.

Record the baseline (under a minute, no chat model involved):

```sh
./slop eval run --retrieval-only -x lab01-baseline --note "default chunking, 1200/150"
```

It prints one row of scores, each as `mean [lo, hi]`: the range shows how far that number
could move by chance with this many questions. Keep the run name it prints. Then change one
setting, rebuild the index and measure again:

```sh
echo "SLOP_CHUNK_SIZE=800" >> .env
./slop ingest      # the chunks changed, so the whole index is rebuilt: a few minutes
./slop eval run --retrieval-only -x lab01-chunk800 --note "chunk_size 800"
```

Compare the two runs, question by question:

```sh
./slop eval list -n 2
./slop eval diff 20260101-120000-retrieval@k5-golden 20260101-121500-retrieval@k5-golden
```

Put the baseline first and the new run second, with the names `./slop eval list` shows (the
ones above are placeholders). Read the diff in this order: the verdict beside each score ("B
better by ...", "B worse by ..." or "no detectable difference"); then the questions that
gained or lost their passage, which is usually where the real finding is; then
`Settings that differ (A -> B)`, which should list only `chunk_size: 1200 -> 800`. Anything
else there means the comparison is not the one you think it is.
[Is the difference real? Just enough statistics for evals](learn/09-statistics-for-evals.md) explains how the verdict is reached.

Put the index back and mark the lab as started:

```sh
sed -i.bak '/^SLOP_CHUNK_SIZE=800$/d' .env && rm .env.bak && ./slop ingest
./slop curriculum 1 --set attempted
```

That loop, measure, change one thing, measure again, is the whole course; the labs make the
change harder and the measurement sharper. Lab 01's own page has the rest of it, in Level 1.

## Next

1. Read the Level 0 guides you have not read yet, starting with
   [What a language model actually does with your text](learn/01-how-language-models-work.md).
   [The guides index](learn/README.md) lists them all.
2. Then [the learning path](learning-path.md): the rest of Level 0, then Level 1, which starts
   with its own guides. `./slop curriculum` shows the same list in the terminal.
