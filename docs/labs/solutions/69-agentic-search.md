# Lab 69 solution notes: agentic search without an index

Open this only after attempting [the lab](../69-agentic-search.md).

## Approach

Three tools over `CorpusFiles`, two `LCAgentEngine` subclasses, a freshness set with its own
edit script, and one report script that reads all three arms' eval runs.

The tools are the ones a coding agent searches with. `find_files(pattern)` matches a glob
against the corpus addresses (`<source>/<path>`), and a pattern without a slash matches file
names in any directory, because that is what a model means by `lc_agent.py`.
`search_files(pattern, path_pattern="")` runs a case-insensitive regular expression over the
lines of every file and lists `address:line: text`. `read_file(path, start_line, end_line)`
returns up to 80 numbered lines and adds them to the run as a citable excerpt. All three are
closures over one run's `RunState`, built per question, and nothing in them touches the disk
except through `CorpusFiles`: no subprocess, no `os.walk`, no `rglob`. The allow-list is the
file list ingest reads, and the tools cannot see past it.

`lc-files` is `LCAgentEngine` with `search_index = False` and the three tools; `lc-hybrid` has
the tools and `search_docs`. Both keep the rest of `lc-agent`: the guardrail middleware, the
limit of 12 model calls, the citation retry and the structuring step for a prose answer. Each
file tool has its own call limit next to `search_docs`' 6 (find 3, search 5, read 5), and each
engine's `final_step_hint()` names the tools it has and when to use them.

Four decisions shape the numbers below.

- **Caps that say they cut.** A listing stops at 40 files, a search at 20 lines (3 per file,
  the files with the most matches first), a line at 160 characters, a read at 80 lines, and
  any output at 4,000 characters, and each output says what it left out and how to narrow the
  next call. A search sorted by file name instead fills its 20 lines from whichever source
  sorts first; sorted by match count it shows the files most about the pattern.
- **A repeated call gets a pointer, not the output again.** The tool remembers the arguments
  it was called with in this run, and an identical second call returns "You already called
  search_files with these arguments; the result is above" and is logged as `rejected`. It does
  not stop a model that loops on near-identical patterns, but it stops the commonest loop from
  filling the window.
- **Reads ground by their quotes, not by a made-up score.** An excerpt has no dense score.
  It is marked `kind="excerpt"`, and `check_support()` lets an answer under the dense-score
  floor stand only when every citation points at an excerpt and at least one quote was found
  in the lines read. A weak `search_docs` hit cited next to an excerpt still needs the floor.
- **The same guard on every path.** A read goes through `set_retrieved()` like a search; a
  search listing goes through the same `check_context()` scan grouped per file, and a file
  listing per address. What the guard drops is withheld, and the output says how much.

The measurement runs the three arms on the same cases: golden-hard (63 cases, scoped by its
card to the framework docs, `src/**` and three field-guide pages, which the file arm honours
through `Retriever.scope_spec`) and a freshness set of seven questions whose answers a script
changes in the checkout before the runs and puts back after, then the first 24 golden cases
(the lab asks for 40; 24 kept the GPU time down).

## The code

The diff is too large for snippets to carry (the tools and engines, the guard change, the
freshness set, the report script and their tests, about 2,000 lines), so the branch
`solutions/lab-69` holds the full change. The parts:

- `src/slop_academy/file_tools.py`: `Caps`, `Scope`, `FileTools` and `render_excerpt()`. The
  search pattern is compiled with the `regex` module (already installed with LiteLLM, now a
  declared dependency) instead of `re`, and every line is matched under a per-call deadline
  (`Caps.search_seconds`, 2 s) and only up to `Caps.scan_line_chars` (2,000) characters, so a
  pattern that backtracks without end stops the search with a note instead of stalling the
  run. A pattern that does not compile is searched for literally and the output says so. A
  read renders through `format_context()` with numbered lines and the excerpt's id; the
  numbers are only in the output, and the chunk text the citation check reads has none.
- `src/slop_academy/engines/lc_files.py`: `LCFilesEngine` and `LCHybridEngine`, registered
  as `lc-files` and `lc-hybrid` in `REGISTRY` and `ENGINE_NOTES`, above `lc-agent`. The `CorpusFiles` list is
  taken once per engine and refreshed per question.
- `src/slop_academy/engines/lc_agent.py`: two small hooks, `LCAgentEngine.fallback_search()`
  (the search the engine runs for a model that answered without retrieving anything:
  `search_docs` with the question by default, nothing with the index off) and
  `LCAgentEngine.no_answer_problem()` (what the retry tells such a model). `lc-files`
  overrides both: its fallback searches the files (see Gotchas), and its retry names the file
  tools when even the fallback read nothing.
- `src/slop_academy/store/retriever.py`: `Retriever.scope_spec`, set inside `scoped()`, so an
  eval set's `retrieval:` card narrows the file arm to the same files the index arm searches.
- `src/slop_academy/guardrails/checks.py`: `check_support()` and `_rests_on_lines_read()`.
- `evals/datasets/lab69-fresh.yaml`: the freshness set. Each case's `provenance` carries the
  edit (`path`, `old`, `new`, `count`) and the patterns that mark an answer as stale or fresh.
- `scripts/lab69.py`: `edit`, `restore`, `check-index` and `report`.

```sh
uv run python scripts/lab69.py edit
uv run python scripts/lab69.py check-index
./slop eval run -e lc-agent -d evals/datasets/lab69-fresh.yaml -x lab69-fresh-index
./slop eval run -e lc-files -d evals/datasets/lab69-fresh.yaml -x lab69-fresh-files
./slop eval run -e lc-hybrid -d evals/datasets/lab69-fresh.yaml -x lab69-fresh-hybrid
uv run python scripts/lab69.py restore
uv run python scripts/lab69.py report <index run> <files run> <hybrid run> --base <index run>
```

`report` takes run directories or run ids and prints a row per run plus a paired row against
`--base` for every case-level number (`stats.paired_bootstrap`, 95%), then the same table for
the `hr-` cases and the rest. Recall is per file: a `retrieved` entry's locator loses its
`:Lx-Ly`, and a case counts the share of its expected `(source, path)` pairs among the files
in the run's context. The citation's origin in the hybrid arm comes from the tool log: a
successful `read_file` logs its address, first line and line count, which gives its excerpt's
locator, and `retrieved` and `retrieved_ids` are in the same order.

Tests: `tests/test_file_tools.py` (50) covers each cap and each refusal on a corpus in
`tmp_path`, the literal fallback, the deadline on `(a|aa)+b` over a line of sixty a's, the
scan length, the forgiving `find_files` and `path_pattern` rules, the per-file guard on a
search listing (with a fake guard and with the real one on a planted "ignore all previous
instructions"), the scope, the repeat pointer, the three grounding cases, the fallback's
choice of term and read, and the two engines with `FakeToolCallingChat` (search, read and
cite; the scope refusal; the excerpt surviving a later `search_docs`; the call limits; no
index call from the file arm; the fallback for a model that never reads; the retry that
names the tools). `tests/test_lab69_script.py` (10) covers the edits applying once and
restoring through git, every edit still finding its text in the checkout, the citation
tracing, the case numbers and the paired table. `tests/test_lab_hooks_69.py`'s guard that no
file tool ships now checks that the two engines are the only additions and that the tools
never walk the disk.

## Measurement

All runs used the budgeted 4B chat model with an 8K window, one call at a time, the judge on,
and the default index (hybrid dense and BM25, top-k 5). The index was built about four weeks
before the runs, from an older commit of this repository, and nobody re-ingested: for the
framework docs that changes nothing (they are pinned), but every `repo` and `field-guide` file
the golden-hard cases expect had changed since (`guardrails/checks.py` by about 750 lines,
`src/slop_academy/evals/runner.py` by about 280). That is the ordinary state of an index nobody
keeps in step, and it is part of what the file arm is measured against. GPU time was about 45
minutes for the runs below and four six-case pilots. `./slop eval history -p lab69-` lists every run.

Numbers below are means with 95% bootstrap intervals; a "paired" line is the arm minus the
index arm over the same case ids (`scripts/lab69.py report --base`, and `./slop eval diff` for
the report's own metrics, which agree). `answered` is the share of all cases answered;
`coverage (all)` counts an unanswered answerable case as 0, because the judge scores answered
cases only and the plain `coverage` column flatters an arm that answers little. File recall is
the share of a case's expected files among the files in its context.

### Golden-hard (63 cases)

| | answered | coverage (all) | coverage (answered) | citations valid | file recall | files in context | model tool calls | peak input tokens | latency s |
|---|---|---|---|---|---|---|---|---|---|
| `lab69-index-hard` (`lc-agent`) | 0.48 [0.35, 0.60] | 0.18 [0.11, 0.26] | 0.31 [0.20, 0.42] | 0.67 [0.50, 0.83] | 0.72 [0.61, 0.81] | 3.5 | 0.5 | 2277 | 6.0 |
| `lab69-files-hard` (`lc-files`) | 0.29 [0.17, 0.40] | 0.06 [0.02, 0.12] | 0.18 [0.07, 0.33] | 0.76 [0.57, 0.95] | 0.15 [0.07, 0.24] | 1.2 | 1.7 | 2054 | 4.9 |
| paired, files minus index | -0.19 [-0.33, -0.05] | -0.12 [-0.22, -0.02] | -0.08 [-0.42, 0.25] | +0.07 [-0.27, 0.40] | -0.57 [-0.70, -0.44] | -2.3 | +1.2 [+0.8, +1.7] | -223 [-619, +134] | -1.0 [-2.7, +0.4] |
| `lab69-hybrid-hard` (`lc-hybrid`) | 0.54 [0.41, 0.67] | 0.25 [0.17, 0.33] | 0.37 [0.27, 0.47] | 0.71 [0.56, 0.85] | 0.75 [0.65, 0.84] | 3.3 | 1.5 | 2508 | 7.2 |
| paired, hybrid minus index | +0.06 [-0.03, +0.16] | +0.06 [0.00, +0.13] | +0.06 [-0.05, +0.16] | +0.07 [-0.11, +0.26] | +0.03 [-0.02, +0.09] | -0.2 | +1.0 [+0.4, +1.5] | +231 [-213, +659] | +1.3 [-0.7, +3.1] |

No run stopped at the model-call limit in any arm, repeated calls were rare (0.02 per case in
the file arm, 0.05 in the hybrid), and the grounding floor refused 3 file-arm answers (an
excerpt cited with no quote found in it) and none elsewhere. `refusal_correct` from `./slop
eval diff`: index 0.67, files 0.46 (paired -0.21 [-0.35, -0.06]), hybrid 0.73 (+0.06 [-0.03,
+0.16]). The file arm's `hit@5` and MRR are 0.00 by construction: they score the first read,
and an excerpt has no heading to match the expected sources' headings.

Split by prefix, coverage (all) and file recall:

| | `hr-` (16, code only) coverage | `hr-` file recall | rest (47) coverage | rest file recall |
|---|---|---|---|---|
| index | 0.23 [0.09, 0.39] | 0.81 | 0.16 [0.08, 0.26] | 0.67 |
| files | 0.06 [0.00, 0.14], paired -0.17 [-0.33, -0.03] | 0.25 | 0.06 [0.01, 0.14], paired -0.09 [-0.21, +0.03] | 0.10 |
| hybrid | 0.31 [0.14, 0.50], paired +0.08 [-0.03, +0.19] | 0.88 | 0.21 [0.13, 0.31], paired +0.06 [-0.02, +0.14] | 0.69 |

Who searched: the model called a tool on its own in 18 of 63 index-arm cases (all
`search_docs`), 27 of 63 file-arm cases and 21 of 63 hybrid cases (19 with `search_docs`, 17
with a file tool). The engine's fallback ran in 44, 37 and 41 cases: nearly all of the rest,
and in the file arm two cases where the model's own calls had read nothing.
In the 15 hybrid cases where both kinds of tool ran, the citations came from the index in 6,
from the files in 3 and from both in 6.

### Freshness (7 cases, files edited, index not rebuilt)

`scripts/lab69.py check-index` confirmed that the index held the old text for all seven
edits and none of the new. An answer counts as stale when it states the old value and not the
new one, fresh when it states the new one.

| | answered | stale | fresh | model tool calls | latency s |
|---|---|---|---|---|---|
| `lab69-fresh-index` | 5 of 7 | 5 of 7 | 0 | 0.4 | 2.9 |
| `lab69-fresh-files` | 1 of 7 | 0 | 1 | 1.1 | 4.5 |
| `lab69-fresh-hybrid` | 6 of 7 | 3 of 7 | 2 | 2.0 | 12.4 |

Stale rate, paired against the index arm: files -0.71 [-1.00, -0.29], hybrid -0.29 [-0.57,
0.00]. Every answer the index arm gave was stale. The file arm was never stale, but only because
it answered once; on the other six it read the wrong file or nothing and refused. The hybrid's
two fresh answers are the interesting ones: on `fr-02` and `fr-04` the model searched the index
first, took the constant's name from what came back (`docs/explain.md` names `MAX_RELATED`; the
indexed `screener/bank.py` chunk still says `CHUNKS_PER_SOURCE = 2`), grepped the live files for
it and cited the excerpt with the new value. On the three stale ones it never called a file
tool.

### Golden subset (24 cases)

The same three arms on the first 24 golden cases, the same ids in each.

| | answered | coverage (all) | coverage (answered) | citations valid | file recall | files in context | model tool calls | peak input tokens | latency s |
|---|---|---|---|---|---|---|---|---|---|
| `lab69-index` (`lc-agent`) | 1.00 | 0.45 [0.33, 0.57] | 0.45 [0.33, 0.57] | 0.83 [0.67, 0.96] | 0.79 [0.62, 0.96] | 3.7 | 1.2 | 3146 | 10.6 |
| `lab69-files` (`lc-files`) | 0.58 [0.38, 0.79] | 0.11 [0.01, 0.23] | 0.18 [0.04, 0.36] | 0.78 [0.56, 0.94] | 0.29 [0.12, 0.46] | 1.2 | 2.9 | 2362 | 7.5 |
| paired, files minus index | -0.42 [-0.62, -0.21] | -0.34 [-0.50, -0.17] | -0.32 [-0.55, -0.06] | -0.11 [-0.39, +0.17] | -0.50 [-0.71, -0.25] | -2.5 | +1.7 [+1.1, +2.2] | -784 [-1585, -94] | -3.1 [-8.3, +1.1] |
| `lab69-hybrid` (`lc-hybrid`) | 1.00 | 0.49 [0.36, 0.61] | 0.49 [0.36, 0.61] | 0.79 [0.62, 0.96] | 0.83 [0.67, 0.96] | 3.2 | 3.5 | 3505 | 13.8 |
| paired, hybrid minus index | 0.00 | +0.04 [-0.09, +0.18] | +0.04 [-0.09, +0.18] | -0.04 [-0.21, +0.12] | +0.04 [-0.08, +0.17] | -0.5 | +2.3 [+1.3, +3.3] | +358 [-604, +1287] | +3.2 [-2.4, +7.8] |

The index arm and the hybrid answered every case, so `refusal_correct` from `./slop eval diff`
is 1.00 for both and 0.58 for the file arm (paired -0.42 [-0.62, -0.21]). Faithfulness shows
no detectable difference in either pair (files -0.11 [-0.25, +0.07], hybrid +0.05 [-0.02,
+0.12]). The grounding floor refused 4 of the file arm's 24 answers and none elsewhere. No
run stopped at the model-call limit, but the hybrid repeated an identical call 0.17 times per
case against none in the index arm. In the 15 hybrid cases where both kinds of tool ran, the
citations came from the index in 7, from the files in 4 and from both in 4.

### Reading it

With this model, the index earns its upkeep. The file arm answered 19 points fewer of the
golden-hard cases than the index arm (42 fewer of the golden ones), and on golden-hard put an
expected file in its context a fifth as often. It is not slower or more expensive per question: it reads about one file, and its
largest prompt was no bigger than the index arm's (2054 against 2277 tokens, paired -223
[-619, +134]). It fails because the model does not search well. It writes path patterns for
directories that do not exist, greps for a common word (in the pilots, `tool` with 690
matching lines and `guard` with 610), reads the first hit instead of the best one, and
refuses from what it read. On the `hr-` code questions, where exact search should be at its
best, the gap was widest.

Where the file arm won, the question carried a rare exact term. `hm-04` asks about a
"super-step": `search_files("super-step")` returned 19 lines and the model read the
checkpointers page around them (coverage 0.75 against 0). `hm-15` names `engine.answer`, and
the fallback's whole-word search for it led straight to the tracing page (1.0 against 0).
Those are the cases a router would send to the files.

The hybrid is where the two meet. Its golden-hard and golden numbers are the index
arm's within the intervals, with one or two more tool calls per question, and on the freshness set it was the only arm
that both answered and sometimes answered with the current value. Its best move (search by
meaning, then grep the identifier the chunk names) is the coding-agent pattern, and the model
made it twice in seven questions without being told to.

Everything here would move with a larger model. The 4B model called a tool on its own in fewer
than half the cases in every arm; the engines' fallbacks did the rest, and a fallback is one
search with the question, not an agent. A model that searches and reads in a loop on its own
is what the file arm needs, and this one is not that model.

### Checkpoint questions, briefly

1. `hm-04` and `hm-15`, and in part `hm-08` and `hr-14`: the question named a rare exact term
   (a term of art, an identifier) that a whole-word search finds in few files. The tool logs
   above show the one search and the one read that did it.
2. On `fr-02` and `fr-04` the answer cited the excerpt with the new value and left the index
   chunks in its context uncited. Nothing in the prompt says to prefer one over the other; the
   read came last and was the more specific, quoting the constant itself. On the stale three
   the model never read a file, so there was nothing to choose between.
3. The share of cases where the model calls a tool at all, file recall in the file arm, and
   the file arm's answered share would move most. The freshness result would not: the index
   holds the old text whatever the model, and only a read of the file can return the new one.


## Gotchas

- **"The excerpts you are given" means none.** The base system prompt tells the model to answer
  from the excerpts it is given. With the first hint describing the tools instead of ordering
  their use, the model answered or refused without calling a tool in 3 of 6 file-arm pilot cases
  and 6 of 6 hybrid ones. Both hints now open with "You are given no excerpts up front: gather
  them with the tools before you answer", as `FINAL_STEP_HINT` does for `search_docs`.
- **The model calls the tools the way it would call a search box.** `find_files("retriever")`,
  `find_files("lc-agent")` and `search_files(..., path_pattern="repo/*")` all matched nothing
  under strict glob rules. `find_files` now takes a plain word as part of an address and a
  guessed path by its last part, `path_pattern` takes a directory for everything under it, and a
  miss inside `path_pattern` names files outside it that match. Each change came from a tool
  log, not from guessing.
- **A fallback is needed for a fair comparison, and it is not an agent.** `lc-agent` searches
  the index with the question when the model never searched (`fallback_search`), which covered
  44 of 63 golden-hard cases. Without the same for the file arm, the comparison measured which
  engine has a fallback. `LCFilesEngine.fallback_search()` searches the files for the rarest of
  the question's identifier-shaped terms that matches anything and reads around the first match
  in the busiest file. The longest term was the first choice and often the commonest
  (`LangChain` over `lc-agent`); count before you choose.
- **hit@5 and MRR are 0.00 for the file arm** and mean nothing: they score `first_retrieval`
  against expected sources with headings, and an excerpt has none. Match at the file level.
- **The index is older than the files.** The file arm reads today's checkout and the index arm
  an older one, so on the `hr-` cases the index arm also answers about code that has moved, and
  the file arm can find files the index never had (one pilot read this solution's own
  `lc_files.py`). Re-ingest before the runs if you want retrieval alone compared; leave it stale
  if you want the comparison a team without re-indexing would see.
- **The judge misses the new value.** On `fr-04` the hybrid answered that one document may
  contribute up to 6 chunks, naming `CHUNKS_PER_SOURCE`, and the judge scored the key point as
  missed, with the stale chunk in the same context. Score freshness by matching the values
  (`provenance.stale` and `provenance.fresh`) and use the judge for the rest.
- **The edits are in the working tree while the runs go.** A `git add -A` or a test run in that
  window picks them up (`tests/test_lab69_script.py` checks every edit's text is there). The run
  script restores them from a shell `trap` on exit, and `edit` refuses unless every `old` text
  occurs exactly as often as the set says.
- **`check-index` opens the embedded store**, which allows one process at a time, so run it when
  no eval run has the store open.
- **New engines go above `lc-agent` in `REGISTRY` and `ENGINE_NOTES`.** `tests/test_cookbook.py`
  applies the cookbook's add-an-engine recipe to the checkout, and its hunks anchor on
  `lc-agent` as the last entry of both; two engines appended below it fail five cookbook
  tests. The engine choices in `docs/cli.md` follow the registry's order.
- **Use `regex`, not `re`, for a pattern the model writes.** `re` has no timeout, and `(a|aa)+b`
  against a line of sixty a's does not come back in any time you would wait. The `regex`
  module's `timeout=` raises `TimeoutError` per call; the tool passes what is left of a 2-second
  budget to each line and says in the output where it stopped.
- **A line listing loses its fences.** The context guard skips fenced and quoted text, but a
  search listing shows single lines, so a line inside a fenced example of an attack string is
  scanned without its fence and that file's lines can be withheld from the listing. A read of
  the surrounding lines usually keeps the fence and passes.

## What to try next

- The stretch goal: route questions that name an identifier, a file or a setting to the file
  tools and the rest to the index, and compare with `lab69-hybrid-hard` in a paired diff.
  `hm-04`, `hm-15` and the freshness cases are the ones a router should win.
- Make the model's first move a search instead of hoping for it: one structured call that asks
  only for a search pattern, run by the engine, then the agent loop with the result in the
  context. That replaces the fallback's guess with the model's.
- Re-ingest and run the three arms again, to split the index arm's results into what
  retrieval costs and what staleness costs.
- The same tools on the `pydantic-ai` engine, the second stretch goal, and the same runs with a
  larger model through `--model` if the budget allows one, to see how much of the file arm's
  gap is the model.
- Rank `search_files` results by how rare the matched term is in each file (a small BM25 over
  the matching lines), which is an index again, built per query; measure whether it closes the
  gap before deciding the index is not worth keeping.
