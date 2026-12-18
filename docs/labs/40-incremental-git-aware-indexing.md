# Lab 40: incremental and git-aware indexing

## Goal

Make re-indexing after a change cost what the change costs. Teach ingest to take two commits,
ask git what changed between them, and touch only those files: re-embed added and modified
ones, delete the chunks of deleted ones, and handle renames without losing or duplicating
anything. Measure ingest time against today's full pass on real commit ranges of this
repository, prove that the incremental index ends up identical to a full rebuild, and
measure freshness: how stale the index is after a commit, and how long it takes to be fresh
again.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Corpus and
  chunking", "Indexing source code: the `repo` source" and "Ingest" under "Where this repo
  uses it", then "In production" on keeping an index fresh.
- [The serving layer](../field-guide/serving-layer.md): "The job lock and the VRAM budget",
  for why an ingest and a running server share one embedder.
- Reading guide: [the Qdrant client](../field-guide/reading-the-source/qdrant-client.md), for
  scrolling payloads and deleting points by filter.
- Design rationale: [the repository as its own corpus](../design-rationale.md#the-repository-as-its-own-corpus)
  and [Qdrant embedded versus server](../design-rationale.md#qdrant-embedded-versus-server).
- Related labs: [01](01-tune-chunking-and-recall.md) (what a full re-ingest costs after a
  chunking change) and [39](39-embedding-model-comparison.md) (one index per data dir).

## Background

Ingest is already idempotent. `ingest_documents()` in `src/slop_academy/store/ingest.py`
takes every loaded document, compares its content hash (`Document.hash` in
`src/slop_academy/corpus/load.py`, a SHA-256 of the normalised text) with the hash stored on
its chunks, skips the unchanged ones, replaces the chunks of changed ones, and deletes
documents that disappeared from a source that was loaded. `VectorStore.document_hashes()`
(`src/slop_academy/store/qdrant.py`) is the indexed side of that comparison:
`(source, path) -> (doc_hash, chunk ids)`.

So only changed documents are embedded, but everything else is still paid for on every run:
`run_ingest()` in `src/slop_academy/runtime.py` reads and normalises every file of every
source, and the comparison scrolls every payload in the collection. `./slop ingest --json`
reports each phase in `timings` (`load`, `compare`, `embed`, `write`), so you can see which
one a one-line change actually spends its time in.

Git already knows what changed. `git diff --name-status -M <a> <b>` lists each path as added
(`A`), modified (`M`), deleted (`D`) or renamed (`R` plus a similarity score, old and new
path). The `repo` source is this checkout (`kind: local`, `path: .` in
`src/slop_academy/corpus/sources.yaml`), so its history is right there. The `field-guide`
source is also local but its paths are relative to `docs/field-guide`, so one changed file
in git's output can belong to a different source than its path suggests, or to none. The
documentation sources are shallow clones of one pinned commit (`fetch_source()` in
`src/slop_academy/corpus/fetch.py`), so a diff between two of their refs needs both commits
fetched first.

A changed path is only a document if the source would have loaded it: it must pass the
source's `include` and `exclude` globs, and git must not ignore it (`git_listed_files()` runs
`git ls-files -co --exclude-standard`, so tracked and untracked files both count, and only when
the source root is a git checkout: the `field-guide` source is globbed without git).
`load_document()` (`src/slop_academy/corpus/load.py`) checks the globs but not the git listing,
and returns `None` for a file that is excluded, missing, or has less than 40 characters of text.
Otherwise it returns the document exactly as a full ingest would, so its chunks get the same
ids.

Chunk ids (`chunk_id()` in `src/slop_academy/corpus/chunk.py`) hash the source, path,
heading and text. A renamed file therefore gets new chunk ids even when not a byte changed.
Today that is a delete and an add, with the whole file re-embedded.

## Where to work

- A new module next to `src/slop_academy/store/ingest.py` that turns a commit range into
  documents to ingest and paths to delete. `ingest_documents(docs, ..., sources=set())`
  ingests a subset without deleting anything that was not loaded;
  `VectorStore.document_hashes()` plus `VectorStore.delete_chunks()` remove a path.
- `./slop ingest` in `src/slop_academy/cli.py`: a `--since REV` option (the other end is
  `HEAD`, or the working tree), and a `--dry-run` that prints what would change without
  touching the index.
- Somewhere to remember which commit the index was last brought up to date with, per source:
  a small file in the data dir, or the collection metadata (`VectorStore.ensure()` writes it
  once at creation; qdrant-client's `update_collection` accepts new metadata).
- `tests/test_lab_hooks_39_42.py` shows the timings, the indexed hashes and a subset ingest
  that leaves the other documents alone. A temporary git repository built in a test (a few
  `git commit`s with an add, an edit, a delete and a `git mv`) is the right fixture for the
  new code.

## Hints

- Write the correctness test first: after an incremental ingest over a range, the index must
  hold exactly what a full ingest of the end commit holds. Compare `document_hashes()` of
  the two, keys and hashes, and the set of chunk ids. Everything else is optimisation.
- Use a scratch data dir for the experiments (`SLOP_DATA_DIR=data-lab40`, with
  `data-lab40/corpus` and `data-lab40/runs` linked to the default data dir's), build it with
  one full `./slop ingest`, and note the commit. Then keep working on a branch: every commit
  after that one is a range to ingest incrementally. A throwaway branch with a few `git mv`
  commits gives you a rename-heavy range without touching anything you keep.
- Renames: `-M` reports a rename only above a similarity threshold, so a renamed and edited
  file can show up as a delete plus an add instead. Both must end in the same index. A pure
  rename can skip the embedding: copy the stored vectors to the new chunk ids
  (`QdrantClient.retrieve(..., with_vectors=True)`) instead of re-embedding the text, then
  check the result against the full rebuild.
- Things that change chunks without changing a file: `chunk_size`, `chunk_overlap` and the
  embedder. Ingest already rebuilds on those (`VectorStore.matches_build()`); an incremental
  path has to fall back to the same full rebuild, not quietly update a few files with the
  new settings.
- Things that change files without git knowing: uncommitted edits, untracked files, a
  changed `include` pattern in `sources.yaml`. Decide which of these `--since` covers and
  say so in its help text; the content-hash pass is still the fallback that catches
  everything.
- Freshness has two numbers. Staleness: after a commit, how many indexed documents differ
  from the working tree (a `--dry-run` count). Time to fresh: from the commit to the index
  matching it, which is the incremental ingest's `seconds` when it is run from a git hook
  or a watcher. Measure both for a one-file commit, a ten-file commit and a rename-heavy one
  (`git log --stat` on this repository has all three).
- A faster ingest that returns different chunks is a regression. Run the retrieval-only eval
  before and after on the same commit; the numbers should not move at all.

## Eval command

```sh
SLOP_DATA_DIR=data-lab40 ./slop ingest --json
SLOP_DATA_DIR=data-lab40 ./slop ingest --since <indexed commit> --dry-run
SLOP_DATA_DIR=data-lab40 ./slop ingest --since <indexed commit> --json
SLOP_DATA_DIR=data-lab40 ./slop eval run --retrieval-only -d golden -x lab40-incremental
./slop eval run --retrieval-only -d golden -x lab40-full
./slop eval diff <lab40-full run> <lab40-incremental run>
```

(`--since` and `--dry-run` are what you add.) Success is a table with one row per commit
range (one file, ten files, renames): files changed by kind, documents and chunks touched,
`seconds` and the `load`, `compare` and `embed` phases for the full and the incremental
ingest, staleness before and after, plus the correctness check (identical
`document_hashes()` and chunk ids) passing for every range, and a retrieval-only diff with
no change.

## Stretch goal

Keep the index fresh without anyone running a command: a `post-commit` git hook, or a file
watcher in `./slop serve` that queues an incremental ingest through the same job lock the web
app uses for model work (`src/slop_academy/web/jobs.py`), so it never embeds while an
answer is being generated. Then measure time to fresh from the commit to the first search
that sees the change, and decide what the web app should show while the index is behind.

## Checkpoint questions

1. A file is renamed without a byte changing. What does today's ingest do with its chunks,
   and why do their ids change?
2. A changed path from `git diff` is not always a document. Which three things decide
   whether the source would have loaded it?
3. How do you prove the incremental index is identical to a full rebuild, and which phase in
   `./slop ingest --json` should a one-line change spend its time in?

---

Solution notes: [solutions/40-incremental-git-aware-indexing.md](solutions/40-incremental-git-aware-indexing.md). Open them only after attempting the lab.
