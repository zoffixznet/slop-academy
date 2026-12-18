# Lab 69: agentic search without an index: grep, glob and read in a loop against one-shot RAG

## Goal

Give the study agent the tools a coding agent searches with: find files by pattern, search
their lines with a regular expression, and read a range of lines. Run it with those tools
only, with `search_docs` over the vector index only, and with both, on the same questions.
Then find out where each one wins, what each costs in model calls, tokens and seconds, and
what happens to each when a document changes and nobody re-ingests. The result is a
measured answer to a question teams now argue about: does the index earn its upkeep for this
corpus and this model, or would grep in a loop do?

## Time and requirements

- About 6 hours hands-on: two for the three tools and their caps, one for the two engines and
  the citation wiring, one for the freshness cases, the rest for the runs and the analysis.
  Unattended GPU time is about 2 hours. Three arms over golden-hard and 40 golden cases is
  about 310 agent runs of up to 12 model calls each, plus the judge, and the file arm is the
  slow one: it reads more text per question.
- GPU: the budgeted chat model, one call at a time, and the embedding model for the two arms
  that search the index. The file arm needs neither the index nor the embedder, so it runs
  before `./slop ingest` too.
- Dependencies: nothing new to install. The tools are plain Python over `CorpusFiles`: a
  regular-expression search (read "Hints" before you settle on `re`), the corpus's own glob
  rules for patterns. LangChain 1.5.2 ships a
  `FilesystemFileSearchMiddleware` with `glob_search` and `grep_search`; read "Hints" before
  you reach for it.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Agentic search:
  file tools instead of an index" first, then "Indexing source code" and "Ingest", which
  explain the line ranges code chunks carry and why the index goes stale.
- [Agent tools and sandboxing](../field-guide/agent-tools-and-sandboxing.md): "The concept"
  and "Common mistakes". A file tool is a tool with a path argument the model writes.
- [Context engineering](../field-guide/context-engineering.md): "The concept" and "Trade-offs
  and alternatives". An 8K window holds about three capped reads and a grep listing.
- [Evals](../field-guide/evals.md): "Paired differences" and the experiment records that
  `./slop eval diff` compares, for three arms on the same cases.
- Reading the source: [LangChain](../field-guide/reading-the-source/langchain.md), for
  `create_agent`'s tool loop and the middleware the engine stacks.
- Related labs: [40](40-incremental-git-aware-indexing.md) keeps the index fresh instead,
  [26](26-tool-calling-reliability.md) measures how often the engines search at all,
  [53](53-browsing-tool.md) builds another tool with an allow-list and a size cap on the same
  hook, and [exercise 16](../exercises/16-code-chunk-line-ranges.md) is where `path:line`
  locators come from.

## Background

Retrieval-augmented generation usually means an index: chunk the documents, embed them, and
hand the model the top few chunks for its question. Coding agents moved away from that. Claude
Code, for one, ships no embedding index at all: the model searches with Glob, Grep and Read
tools, in a loop, until it has what it needs. The arguments for that move are freshness (the
files are the truth, so there is nothing to re-index), precision on identifiers (a function
name grepped is found; the same name embedded is a vague point in a vector space), and no
index to build, store, secure and keep in step. The arguments against are cost and skill:
every step is a model call, every read fills the context window, and the model has to know
what to search for, which a vague question does not tell it. Most production systems end up
hybrid, with an index for the vague question and exact search for the named thing. Which way
the balance falls depends on the corpus, the questions and above all the model, so it has to
be measured, not assumed.

This repository is a good place to measure it. The corpus mixes prose (four frameworks' docs
and the field guide) with the repository's own Python source, and golden-hard has 16 `hr-`
cases that only the code answers, where exact search should shine. The chat model is a 4B
model with an 8K window. Multi-step search is hard for it, and a single uncapped read can
overflow its context. Expect the index to win some of what a larger model would win with
grep, and say in your results that they shift with the model.

These pieces already exist:

- `CorpusFiles` in `src/slop_academy/corpus/files.py`, the boundary your tools stand behind.
  `CorpusFiles.from_settings(settings)` lists exactly the files ingest reads (the manifest's
  sources, their include and exclude globs, only files git lists in a checkout), addressed as
  `<source>/<path>`. `addresses()` lists them, `lines(address)` reads one as it is on disk now,
  and `resolve(address)` refuses anything else (absolute paths, `..`, excluded files, links
  out of a source) with a `CorpusError` whose message is written to go back to the model.
  `excerpt(address, start, end)` returns a `Chunk` with that line range, an id that changes
  when the lines do, and a `locator` of `path:Lstart-Lend`, which the citation check and
  `format_context()` already handle.
- The tool hooks on `LCAgentEngine` in `src/slop_academy/engines/lc_agent.py`.
  `extra_tools()` adds tools and `extra_middleware()` adds middleware, as in labs 52 and 53.
  The class attribute `search_index`, `True` by default, controls the index: set it to
  `False` and the agent gets no `search_docs`, no limit for it, and no fallback search when
  the model answers without searching. `final_step_hint()` returns the end of the system
  prompt, `FINAL_STEP_HINT` by default, which names the tools the model should use.
- `RunState` in `src/slop_academy/engines/common.py`. `set_retrieved()` passes a list of
  `RetrievedChunk`s through the indirect-injection context guard and records them. Your
  excerpts belong there too: what is in `run.retrieved` is what the answer may cite, what the
  eval report lists, and what the guard screens. `record_tool_call()` writes the tool log.
- The eval report rows (`src/slop_academy/evals/runner.py`) carry, for every case,
  `retrieved` (each item `source:locator`), `tool_log`, `tool_calls`, `llm_calls`,
  `peak_input_tokens`, `latency_s`, `status` and `error`. That is everything the measurement
  needs beyond what `./slop eval diff` already compares.

## Where to work

- A module of your own in `src/slop_academy/`, say `file_tools.py`, with the three tools as
  functions over a `CorpusFiles` and a per-run counter: a pattern search over `addresses()`, a
  regular-expression search over `lines()` that returns `address:line: text`, and a read that
  returns numbered lines and adds an excerpt to the run. Keep the caps (matches, characters,
  lines per read) as parameters, and the formatting of their output in one place.
- Two engines in a module under `src/slop_academy/engines/`, registered in `REGISTRY` in
  `src/slop_academy/engines/base.py`: `lc-files`, an `LCAgentEngine` subclass with
  `search_index = False` and the file tools, and `lc-hybrid` with both. Override
  `final_step_hint()` in each so the prompt names the tools it really has. Add a
  `ToolCallLimitMiddleware` per file tool from `extra_middleware()`; `search_docs` keeps its
  limit of 6. Add the two to `ENGINE_NOTES` in `src/slop_academy/web/app.py` if the web
  app's engine list should explain them.
- A freshness set, `lab69-fresh.yaml` in `evals/datasets/` (`kind: golden`): six to ten questions
  whose answers you are about to change in the docs or the code, each with the file as its
  expected source and the new value in its key points.
- Tests: the tools on a corpus in `tmp_path` (`tests/test_lab_hooks_69.py` builds one with an
  excluded file and a link out), each cap and each refusal; the engines with
  `FakeToolCallingChat` from `tests/test_engine_lc_agent.py`, scripting a search, a read and
  an answer that cites the excerpt.

## Hints

- Do not shell out to `grep` or `rg`. The allow-list is the file list, and a subprocess that
  is handed a path or a pattern walks the disk, not the list. LangChain's
  `FilesystemFileSearchMiddleware` has the same problem in another form. It roots its tools
  at one directory and caps nothing but file size, so on this checkout it would find the
  eval datasets and the solution notes, which the manifest leaves out of the index on
  purpose: the golden set's reference answers would be one grep away.
- Cap everything a tool returns, and say in the output that it was cut ("41 more matches;
  narrow the pattern"). A model that cannot see the cut assumes it saw everything. Plan the
  window: the system prompt, the question and the answer schema take about 1,500 tokens of
  8,192. Measure a read of 80 lines of markdown in tokens before you pick the numbers.
- The search pattern is text the model wrote, and it runs over every line of the corpus.
  Python's `re` has no timeout, and one pattern with nested repeats (`(a|aa)+b` against a
  long run of a's) holds the run for minutes. Bound the search: a time budget per call, a
  limit on how much of a line is scanned, and a matcher that can be stopped at the deadline.
  Say in the output where it stopped.
- A search listing is corpus text on its way to the model, the same as a read. `set_retrieved()`
  screens chunks, and a listing of matching lines or file names never passes through it. Decide
  how those lines reach the same indirect-injection scan (`Guardrails.check_context()`), and
  what the output says about lines it withheld. An instruction planted in a corpus file should
  be caught on either path.
- Number the lines a read returns, and give the excerpt's id in the output in the same form
  `search_docs` gives a chunk's (`format_context()`), so citing it looks like what the model
  already knows. A quote must come from the lines that were read: the citation check reads
  the excerpt's text, not the whole file.
- An excerpt has no dense score. The output guard's grounding floor
  (`check_support()` in `src/slop_academy/guardrails/checks.py`) refuses an answer when the
  best dense score in the run is under `min_dense_score`, and `set_retrieved()` takes that
  score from the chunks. Decide what a file read should count as and write the reason down.
  A score that clears the floor clears it for the whole answer, a weak `search_docs` hit
  cited beside the read included, so ask what the answer must show about the lines it read.
  Look at how `src/slop_academy/explain.py` treats files looked up by name, and remember that
  in the hybrid arm the next `search_docs` call recomputes the score.
- `set_retrieved()` replaces the run's list. `search_docs` merges the new hits into the old
  ones (`_merge_retrieved()`), so earlier citations stay valid; your read tool needs the same.
  Its first call also becomes `first_retrieval`, which is what the report's hit@5 and MRR
  score. For the file arm those two numbers mean "the first read", so read them as that or
  not at all.
- Match the expected sources at the file level: did any excerpt or read come from the
  expected `(source, path)`? Headings in the expected sources are section names from the
  chunker, and an excerpt has none. Also count files read that were not expected; a search
  that reads ten files to answer from one costs tokens even when it finds the one.
- Small models loop. They grep for the question's words, read the first hit, grep again with
  the same pattern. Watch the tool log of a few runs before tuning anything, and count the
  repeated calls. Many of the model calls a run spends can go to calls it has already made.
- The freshness arm edits real files. Edit the repository's own files (a field-guide page, a
  constant in `src/`), never the fetched checkouts in the data directory, and put them back
  with `git restore` afterwards. Do not run `./slop ingest` between the edit and the three runs.
  The index is supposed to be stale.
- Paired differences need the same cases in every arm. Run the same `-n` or the same set,
  and compare with `./slop eval diff`. Golden-hard has 63 cases; an interval of about plus or
  minus 0.1 on a rate is what you can resolve.

## Eval command

The three arms on the hard set, the code questions included, and on 40 golden cases:

```sh
./slop eval run -e lc-agent -d golden-hard -x lab69-index-hard
./slop eval run -e lc-files -d golden-hard -x lab69-files-hard
./slop eval run -e lc-hybrid -d golden-hard -x lab69-hybrid-hard
./slop eval run -e lc-agent -n 40 -x lab69-index
./slop eval run -e lc-files -n 40 -x lab69-files
./slop eval run -e lc-hybrid -n 40 -x lab69-hybrid
./slop eval diff <lab69-index-hard run> <lab69-files-hard run>
./slop eval diff <lab69-index-hard run> <lab69-hybrid-hard run>
./slop eval diff <lab69-index run> <lab69-files run>
./slop eval diff <lab69-index run> <lab69-hybrid run>
./slop eval history -p lab69-
```

Then edit the files your freshness set names, leave the index alone, and run:

```sh
./slop eval run -e lc-agent -d evals/datasets/lab69-fresh.yaml -x lab69-fresh-index
./slop eval run -e lc-files -d evals/datasets/lab69-fresh.yaml -x lab69-fresh-files
./slop eval run -e lc-hybrid -d evals/datasets/lab69-fresh.yaml -x lab69-fresh-hybrid
```

Report one table per set with a row per arm: `coverage`, `faithfulness` and
`citations_valid` from the report; the file-level recall of the expected sources among what
the run read; files read per question; tool calls; peak input tokens; latency; and the share
of runs that stopped at the model-call limit (a `failed` status with "usage limit exceeded").
Give the paired differences against the index arm with their intervals, split golden-hard by
its prefixes (`hr-` code questions against the rest), and give the stale-answer rate per arm
on the freshness set: the share of answers that state the old value. In the hybrid arm, say
which tool supplied the citation when both were called.

## Stretch goal

Make the hybrid choose instead of offering both tools and hoping. Write a router that sends a
question naming an identifier, a file or a setting to the file tools and everything else to
the index, and show with a paired `./slop eval diff` against `lab69-hybrid-hard` (a new
`-x lab69-routed-hard` run) whether it keeps the hybrid's coverage at the index arm's cost.
As a second stretch, put the same tools on the `pydantic-ai` engine and see whether the
framework moves the file arm's numbers.

## Checkpoint questions

1. On which golden-hard cases does the file arm beat the index arm, and what do their
   questions have in common? Point at two tool logs that show why.
2. The hybrid arm had both tools on the freshness set. When the index returned the old text
   and a read returned the new, which did the answer cite, and what in the prompt or the
   tool output decided it?
3. Your results come from a 4B model with an 8K window. Which of your numbers would you
   expect to move most with a larger model, and which would not move at all?

---

Solution notes: [solutions/69-agentic-search.md](solutions/69-agentic-search.md). Open them only after attempting the lab.
