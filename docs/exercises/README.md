# Debugging exercises

Eight bugs, each one a patch that breaks something real in a realistic way. You get the report
the way a user would write it, a way to reproduce it, and a check that fails until it is fixed.
The work is the part in between: getting from a symptom to a cause with the tools the project
already has (`slop search`, `--debug` logs, `--json` results and their traces, eval runs and
`slop eval diff`, the unit tests and their fakes), then fixing it properly.

Each exercise has a separate solution note in [solutions/](solutions/) with one diagnosis path,
the root cause and a fix. Read it after you have a fix of your own, or when you are stuck for
long enough that the next step is reading rather than thinking.

| # | Exercise | Area | Live reproduction needs |
| --- | --- | --- | --- |
| 01 | [Exact-name searches stopped finding the page](01-hybrid-search-sparse-half.md) | Hybrid retrieval | the embedding model |
| 02 | [The per-turn leak check never fires](02-canary-hook-arguments.md) | Guardrail hooks | nothing (scripted fakes) |
| 03 | [A cited quote says the opposite of the docs](03-citation-normaliser.md) | Citation checks | the chat model |
| 04 | [A new screener session opens on an old one](04-screener-thread-id.md) | LangGraph checkpointing | the chat model |
| 05 | [Scores went up and nothing changed](05-judge-rubric.md) | LLM-as-judge | the chat and judge models |
| 06 | [slop vram says it fits; the GPU says otherwise](06-vram-kv-estimate.md) | VRAM planning | Ollama |
| 07 | [After a re-ingest, every result lost its section](07-chunker-heading-metadata.md) | Chunking | the embedding model |
| 08 | [pydantic-ai stopped searching on its own](08-tool-schema.md) | Tool schemas | the chat model |

They are independent; do them in any order. 02, 03, 06 and 07 can be worked entirely offline.

For the other side of the same skill, catching defects before they land, the
[code-review exercises](review/README.md) give you six pull requests to review, each with a
contributor's description, a diff, and two or three planted problems. When the question is
not what is wrong but what you would build, the [system-design exercises](design/README.md)
give you six constrained design prompts in the style of a design interview, each grounded in
this repository, with a worked solution note.

## How to run one

Start from a clean checkout. Put the defect on a throwaway branch, so your fix is an ordinary
diff and getting back is one command:

```bash
git switch -c hunt-01
git apply scripts/exercises/01-hybrid-search-sparse-half.patch
git commit -qam "Exercise 01"
```

The patch is the answer key. Don't open it, and don't `git show` or `git diff` the commit you
just made: in a real incident `git log` and `git bisect` are fair game (the solution notes say
where they would have helped), but here they hand you the answer in one step.

When you are done, go back and drop the branch:

```bash
git switch -
git branch -D hunt-01
```

### Record a reference first

Several reports compare against "how it was before". Take that measurement on the clean
checkout, before applying the patch, with the same command you will run afterwards. A
retrieval-only eval costs only embeddings:

```bash
slop eval run --retrieval-only -d golden-hard -x hunt-ref
```

Judged runs cost model calls, so keep them small (`-n 20` or `-n 30`) and use the same `-n` on
both sides; `slop eval diff` pairs the cases and tells you whether a change is bigger than the
noise.

### Keep your real data out of it

Exercises 04 and 07 write state: screener sessions and a rebuilt index. Run them against a
copy of the data dir (`data/` in the checkout unless you set `SLOP_DATA_DIR`), so your progress
history and your index stay as they were:

```bash
cp -r data ~/slop-hunt-data
export SLOP_DATA_DIR=~/slop-hunt-data
```

### The offline check

Every exercise names a check: one or more unit tests that fail while the defect is in and pass
once it is fixed. They need no Ollama and no index. Use the check to confirm a fix, not to find
the bug: a failing test name tells you a lot, and the point is to get there from the report.

You are done when the check passes, `make test` passes, the live symptom is gone, and you can
say why the rest of the suite did not catch the defect.

## Keeping the patches honest

`scripts/exercises/exercises.toml` lists each patch with its check. `tests/test_exercises.py`
applies every patch in a temporary git worktree, confirms it applies cleanly, that its check
passes without it and fails with it, and that reverting leaves the tree clean. If a change to
the code makes a patch stop applying, that test fails and the patch needs regenerating: apply
the old one by hand where it still fits, recreate the defect, and save `git diff` over the
`.patch` file.
