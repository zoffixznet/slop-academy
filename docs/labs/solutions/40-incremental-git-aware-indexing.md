# Lab 40 solution notes: incremental and git-aware indexing

Open this only after attempting [the lab](../40-incremental-git-aware-indexing.md).

## Approach

The content-hash pass is already correct, so the incremental path is built as a way to hand it
a smaller problem, never as a second source of truth. For each source:

1. Remember, per source, the commit the index was last brought up to date with. It lives in
   the collection metadata next to the embedder and chunking settings (`update_collection`
   merges it in), so dropping or rebuilding the collection forgets it automatically.
2. Ask git what differs between that commit and the working tree: `git diff --name-status -M
   -z <base> --` (committed, staged and unstaged changes, renames detected) plus `git ls-files
   -o --exclude-standard` (untracked files git would not ignore). Map each path onto the
   source's root, which matters for `field-guide` (rooted at `docs/field-guide`) and for a
   rename that crosses from one source into another.
3. Read only those paths, through the same filters a full load applies (globs, `git ls-files`,
   `load_document`'s 40-character floor), and compare them only with the indexed documents
   at the same keys. A path that no longer loads is removed; a path that loads is added or
   updated by hash, exactly as before.
4. Fall back to the full content-hash pass for a source whenever git cannot vouch for the
   answer: no git checkout, no recorded commit, a base that is not a commit in the checkout
   (rebased away, a shallow clone without it), or a manifest entry (`include`, `exclude`,
   `path`, `format`) that changed since the commit was recorded. A change of embedder or
   chunking still rebuilds the whole index, as `./slop ingest` does.

One more piece makes renames and small edits cheap: before embedding, the chunks about to be
deleted are fetched with their vectors, and every new chunk whose embedded text (title,
heading and text) matches one of them takes those vectors instead of being embedded. A pure
rename of a markdown page re-embeds nothing; an edit re-embeds only the sections whose text
changed. This lives in `ingest_documents()`, so the plain full pass gets it too.

What `--since` covers, stated in its help text: commits in the range, uncommitted edits to
tracked files and untracked files. Paths that were indexed from uncommitted edits are
recorded as `dirty`, so reverting one (which takes it out of every diff) is still noticed on
the next run. A changed `include` pattern is caught by the manifest fingerprint, not by git.

## The code

`src/slop_academy/store/incremental.py` (new) turns git's view into paths per source. The
diff parser, with `-z` so paths with spaces or non-ASCII survive:

```python
def git_changes(top: Path, base: str) -> list[Change]:
    out = _git(["diff", "--name-status", "-M", "-z", base, "--"], top)
    if out is None:
        raise ConfigError(f"git diff from {base} failed in {top}")
    changes: list[Change] = []
    fields = out.split("\0")
    i = 0
    while i < len(fields) and fields[i]:
        status = fields[i]
        if status[0] in "RC":                      # R100\0old\0new
            old, new = fields[i + 1], fields[i + 2]
            changes.append(Change(status[0], new, old if status[0] == "R" else None))
            i += 3
        else:
            changes.append(Change(status[0], fields[i + 1]))
            i += 2
    untracked = _git(["ls-files", "-o", "--exclude-standard", "-z"], top) or ""
    changes.extend(Change("?", p) for p in untracked.split("\0") if p)
    return changes
```

Mapping onto a source root (`prefix` is the root relative to the git top level, `""` for the
`repo` source). A rename whose old side is outside the source is an add; one whose new side is
outside is a delete:

```python
def map_changes(changes: list[Change], prefix: str) -> list[Change]:
    def inside(path):
        if path is None:
            return None
        if not prefix:
            return path
        return path[len(prefix) + 1 :] if path.startswith(prefix + "/") else None

    out = []
    for c in changes:
        new, old = inside(c.path), inside(c.old_path)
        if new is not None and (c.old_path is None or old is not None):
            out.append(Change(c.status, new, old))
        elif new is not None:
            out.append(Change("A", new))
        elif old is not None:
            out.append(Change("D", old))
    return out
```

The per-source decision. The state recorded afterwards is always the current `HEAD`, the
manifest fingerprint and the dirty paths, whichever mode ran:

```python
def fingerprint(source: Source) -> str:
    keys = {"kind", "format", "path", "paths", "include", "exclude"}
    raw = json.dumps(source.model_dump(include=keys), sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def plan_source(manifest, source, corpus_dir, recorded, since=None, full=False) -> SourcePlan:
    root = source_root(manifest, source, corpus_dir)
    if root is None:
        return SourcePlan(source.name, "missing")
    fp = fingerprint(source)
    top = git_toplevel(root)
    if top is None:
        return SourcePlan(source.name, "full", "not a git checkout", state={"fingerprint": fp})
    head = resolve_commit(top, "HEAD")
    prefix = root.resolve().relative_to(top.resolve()).as_posix()
    prefix = "" if prefix == "." else prefix
    at_head = map_changes(git_changes(top, head), prefix) if head else []
    state = {"commit": head, "fingerprint": fp, "dirty": sorted(_paths(at_head))}
    plan = SourcePlan(source.name, "full", head=head, state=state)
    base = since if since and source.kind == "local" else recorded.get("commit")
    if full:
        return plan
    if not base:
        plan.reason = "no indexed commit recorded"
    elif recorded.get("fingerprint") not in (None, fp):
        plan.reason = "the source's manifest entry changed"
    elif (commit := resolve_commit(top, base)) is None:
        plan.reason = f"{base} is not a commit in this checkout"
    else:
        plan.mode, plan.since = "incremental", commit
        plan.changes = at_head if commit == head else map_changes(git_changes(top, commit), prefix)
        plan.paths = _paths(plan.changes) | set(recorded.get("dirty") or [])
    return plan
```

`_paths()` takes both sides of every change: the old path of a rename has to be looked up so
its chunks can be deleted (and their vectors offered for reuse).

`run_incremental_ingest(rt, only, since, dry_run, full)` builds a plan per source, loads full
sources with `load_source()` and incremental ones with a new `load_paths()`, then calls
`ingest_documents()` twice: once for the full sources (`sources=`) and once for the
incremental keys (`scope=`). It also checks `store.matches_build()` first and forces `full`
when the embedder or chunking changed, so the incremental path never updates a few files with
new settings. `load_paths()` in `src/slop_academy/corpus/load.py` is `load_source()` for a
given set of paths:

```python
def load_paths(manifest, source, corpus_dir, paths: set[str]) -> list[Document]:
    root = source_root(manifest, source, corpus_dir)
    if root is None or not paths:
        return []
    listed = git_listed_files(root)
    allowed = set(listed) if listed is not None else None
    docs = []
    for rel in sorted(paths):
        if allowed is not None and rel not in allowed:
            continue
        if not _matches(rel, source.include) or _matches(rel, source.exclude):
            continue
        path = root / rel
        if path.is_file():
            doc = _read_document(source, path, rel)
            if doc is not None:
                docs.append(doc)
    return docs
```

`src/slop_academy/store/ingest.py`: the comparison loop moves into `plan_changes()` (so the
dry run and the real ingest share it) and learns `scope`, the set of keys an incremental run
is responsible for. An indexed key in scope that did not load is removed; anything outside
scope is not even read:

```python
def plan_changes(docs, existing, sources, scope=None) -> ChangePlan:
    plan = ChangePlan()
    existing = dict(existing)
    for d in docs:
        key = (d.source, d.path)
        plan.per_source[d.source] = plan.per_source.get(d.source, 0) + 1
        prev = existing.pop(key, None)
        if prev and prev[0] == d.hash:
            plan.unchanged += 1
        elif prev:
            plan.updated.append(d)
            plan.chunk_ids_to_delete.extend(prev[1])
        else:
            plan.added.append(d)
    for key, (_h, ids) in existing.items():
        if key[0] in sources or (scope is not None and key in scope):
            plan.removed.append(key)
            plan.chunk_ids_to_delete.extend(ids)
    return plan
```

In `ingest_documents(..., scope=None)`, `sources` defaults to the empty set when `scope` is
given, `existing = store.document_hashes(scope)`, and a scoped call refuses to rebuild (a
rebuild from a subset would empty the rest of the index):

```python
if scope is not None:
    raise ConfigError(
        "the embedder or chunking settings changed since the index was built, so it "
        "has to be rebuilt as a whole, not updated file by file",
        hint="run `./slop ingest` without --since",
    )
```

Vector reuse, between chunking and embedding:

```python
chunks = [c for d in todo for c in chunk_document(d, chunk_size, chunk_overlap)]
reusable = {}
if chunks and to_delete:
    reusable = {_embed_text(c): (dv, sv) for c, dv, sv in store.chunk_vectors(to_delete)}
fresh = [c for c in chunks if _embed_text(c) not in reusable]
if fresh:
    new_dense = dense.embed_documents([_embed_text(c) for c in fresh])
    new_sparse = sparse.encode_documents([_embed_text(c) for c in fresh])
    for c, dv, sv in zip(fresh, new_dense, new_sparse, strict=True):
        reusable.setdefault(_embed_text(c), (dv, sv))
dense_vecs = [reusable[_embed_text(c)][0] for c in chunks]
sparse_vecs = [reusable[_embed_text(c)][1] for c in chunks]
report.chunks_reused = len(chunks) - len(fresh)
```

Keying the reuse on the embedded text, not on the chunk id, is what makes it safe: the vector
is a function of exactly that string, so a reused vector is the vector a re-embed would
produce (up to the embedder's own nondeterminism). The payload written is always the new
chunk's, so the path, URL and line range are current.

`src/slop_academy/store/qdrant.py` gains three methods:

```python
def document_hashes(self, keys=None):
    # ... as before, plus: with keys, filter the scroll on the paths and keep only those keys
    flt = None
    if keys is not None:
        flt = models.Filter(must=[models.FieldCondition(
            key="path", match=models.MatchAny(any=sorted({p for _s, p in keys})))])
    for p in self.iter_payloads(["id", "source", "path", "doc_hash"], flt):
        key = (p["source"], p["path"])
        if keys is not None and key not in keys:
            continue
        ...

def chunk_vectors(self, chunk_ids):
    # client.retrieve(collection, ids=[point_id(c) ...], with_payload=True, with_vectors=True)
    # in batches of 256, returning (Chunk, dense list, SparseVec) per stored point

def index_state(self) -> dict[str, dict]:
    state = self.meta().get("indexed") if self.exists() else None
    return dict(state) if isinstance(state, dict) else {}

def record_state(self, state: dict[str, dict]) -> None:
    if self.exists() and state:
        merged = {**self.index_state(), **state}
        self.client.update_collection(self.collection, metadata={"indexed": merged})
```

`run_ingest()` in `src/slop_academy/runtime.py` records the same state after a plain full
ingest (the `plan_source(..., full=True)` call runs before loading and is kept out of the
`load` timing), so the first `--incremental` after any `./slop ingest` already has a base.

`./slop ingest` in `src/slop_academy/cli.py` gets three flags:

- `--since REV`: local sources diff from `REV`; git sources (the shallow documentation clones)
  still start from their recorded commit, since `REV` means nothing in their history.
- `--incremental`: every source starts from its recorded commit.
- `--dry-run`: alone, the full comparison; with either flag above, the incremental one.
  Prints each source's mode and reason, the added, updated and removed keys, and the
  staleness count (`stale` in `--json`). It never creates the store and skips the VRAM
  preflight, since it embeds nothing.

Tests (`tests/test_incremental_ingest.py`) build a temporary git repository with a top-level
source and a second source in a subdirectory, then check, each time against a fresh full
ingest of the end state (`document_hashes()` keys and hashes, and the set of chunk ids):

- one range with an edit, a delete, a pure rename, a rename plus edit, an add, and an edit in
  the subdirectory source;
- the recorded commit as the default base, and a second run that does nothing;
- a pure markdown rename embeds nothing (`chunks_written == chunks_reused`), a renamed Python
  file is re-embedded, and an edit embeds only the changed sections;
- uncommitted and untracked files are synced, an ignored file is not, and reverting both is
  noticed through the recorded dirty paths;
- the dry run's staleness count and that it leaves the index alone;
- a changed manifest entry, an unknown base, and changed chunking fall back to the full pass
  or the rebuild; a scoped ingest refuses to rebuild;
- `map_changes()` on renames that cross a source boundary, and the CLI end to end.

The comparison helper is the correctness check the lab asks for:

```python
def snapshot(rt):
    hashes = rt.store.document_hashes()
    return {k: h for k, (h, _ids) in hashes.items()}, {i for _h, ids in hashes.values() for i in ids}

assert snapshot(rt) == full_snapshot(tmp_path)
```

## Measurement

Setup: a scratch data dir with a copy of the fetched corpus, and a separate clone of this
repository as the `repo` and `field-guide` sources, through a manifest of its own (selected
from the environment, as the [CLI reference](../../cli.md) describes for `./slop corpus`), so
the checkout under test can be moved from commit to commit without touching the working copy.
One full build at a base commit (463 documents, 8,290 chunks, 71 s: `embed` 48 s, `write`
22 s), then the qdrant directory copied into a second data dir. From there the two indexes
were walked through the same five ranges: index I with `./slop ingest --incremental`, index F
with today's plain `./slop ingest` from an unmodified checkout (no vector reuse, full load and
compare). Ranges 3 and 4 are commits on a throwaway branch; range 5 goes back to the tip of
the main branch, so it undoes both.

| range | files changed (git) | documents touched | chunks written | chunks embedded, full / incremental |
|---|---|---|---|---|
| 1. one commit, one file (`cli.py`) | 1 M | 1 updated | 67 | 67 / 6 |
| 2. 28 commits | 26 (8 A, 18 M); 7 indexed, 2 sources | 7 updated | 229 | 229 / 80 |
| 3. ten pages edited (a line appended) | 10 M | 10 updated | 232 | 232 / 10 |
| 4. renames: 9 pure, 1 with an edit, 1 Python module, 1 page moved across sources | 12 R | 12 added, 12 removed | 208 | 208 / 12 |
| 5. back to the main branch | 21 (12 R, 9 M) | 12 added, 9 updated, 12 removed | 396 | 396 / 21 |

Seconds as `./slop ingest --json` reports them (`load` / `compare` / `embed` / `write`), and
staleness as the `--incremental --dry-run` count of documents that differ from the working
tree:

| range | full pass | incremental | stale before | stale after | identical to F |
|---|---|---|---|---|---|
| 1 | 1.48 (0.51 / 0.23 / 0.45 / 0.28) | 0.69 (0.06 / 0.12 / 0.23 / 0.28) | 1 | 0 | yes |
| 2 | 3.11 (0.51 / 0.24 / 1.49 / 0.87) | 1.62 (0.08 / 0.10 / 0.57 / 0.86) | 7 | 0 | yes |
| 3 | 3.09 (0.51 / 0.24 / 1.42 / 0.92) | 1.14 (0.05 / 0.11 / 0.07 / 0.91) | 10 | 0 | yes |
| 4 | 2.84 (0.51 / 0.24 / 1.26 / 0.83) | 1.11 (0.06 / 0.12 / 0.09 / 0.85) | 24 | 0 | yes |
| 5 | 4.70 (0.51 / 0.24 / 2.42 / 1.52) | 1.83 (0.06 / 0.13 / 0.13 / 1.52) | 33 | 0 | yes |

"Identical" means the same `document_hashes()` keys and hashes and the same set of chunk ids
in I and F after every range (462 documents, 8,290 to 8,307 chunks). With nothing changed, the
full pass costs 0.83 s (`load` 0.56, `compare` 0.28) and the incremental one 0.08 s. A dry run
costs 0.10 to 0.15 s incrementally against 0.75 to 0.79 s in full.

What moved: `load` drops from 0.5 s to under 0.1 s (git answers in milliseconds; reading and
normalising 463 files does not), and `embed` drops by 93 to 95 percent on ranges 3 to 5 thanks
to vector reuse (by half on ranges 1 and 2, where the edits touched more sections and a
single embedding call has a fixed cost of its own). `compare` barely changes; the scoped read is cheaper, but fetching the old
vectors costs about as much as it saves. `write` does not change at all, and is now the
largest phase: every chunk of a touched document is deleted and upserted again, reused
vectors included.

Wall-clock time to fresh, from an uncommitted one-line edit to `./slop ingest` returning, three
runs each: the full pass 2.55 to 2.77 s (reported `seconds` 1.0 to 1.18), the incremental one
1.74 to 1.80 s (reported 0.21). About 1.5 s of every run is starting the process and opening
the embedded Qdrant store, which no amount of incremental logic removes; a watcher that keeps
the store open (the stretch goal) is what gets time to fresh near the 0.2 s.

Retrieval-only eval, golden set, 254 cases, top-k 5, both indexes at the main branch's tip
after range 5 (experiments `lab40-full` and `lab40-incremental`), `./slop eval diff` B minus A:

| metric | full pass | incremental | difference |
|---|---|---|---|
| hit@5 | 0.87 [0.83, 0.91] | 0.87 [0.83, 0.91] | 0.00 [0.00, 0.00], no detectable difference |
| recall@5 | 0.86 [0.82, 0.90] | 0.86 [0.82, 0.90] | 0.00 [0.00, 0.00], no detectable difference |
| MRR | 0.73 [0.69, 0.78] | 0.73 [0.69, 0.78] | 0.00 [0.00, 0.00], no detectable difference |

Beyond the metrics, the ranked top 5 of every one of the 254 cases is identical between the
two runs, so the reused vectors rank exactly as re-embedded ones would. The matching baseline
for this diff is the `lab40-full` run itself: earlier retrieval-only runs in `./slop eval list`
were taken on other corpus commits, so a diff against them would measure the corpus change.

Scale matters for reading these numbers: this corpus is 463 documents, so a full `load` is
half a second. The incremental `load` and `compare` grow with the size of the change; the full
ones grow with the size of the corpus.

## Gotchas

- A document can load and still produce no chunks. On this corpus a 41-character
  `__init__.py` passes the 40-character floor and the Python chunker returns nothing for it,
  so the full pass reports it as `added` on every run and the full `--dry-run` never reaches
  zero (always 1). The incremental dry run only sees it when the file changes. Count
  staleness with the incremental dry run, or chunk the added documents before counting.
- `git diff --name-status` without `-z` quotes paths with unusual characters and the parser
  silently gets them wrong. Use `-z`, where a rename is three NUL-separated fields (status,
  old, new) and everything else two.
- `git diff <base>` with one revision compares against the working tree, which is what you
  want here (uncommitted edits count). `git diff <base> HEAD` misses them.
- The per-source change counts in the `sources` summary count raw git lines per source, so a
  `docs/field-guide` file shows up in both `repo` (whose `exclude` then drops it) and
  `field-guide`. Report documents touched from the ingest report, not those counts.
- A renamed Python file is always re-embedded, even with vector reuse: code chunks are titled
  by their path, and the title is part of the embedded text. Markdown pages are titled by their
  first heading, so they move for free.
- Reuse has to key on the embedded text, not the chunk id. Chunk ids include the path, so a
  rename changes every id; the text does not change.
- An index built before the state was recorded has no base, so `--incremental` compares
  every source in full once. `--since REV` works on it right away, since you supply the base.
- `--since REV` only makes sense for local sources. The documentation sources are shallow
  clones of one pinned commit; their recorded commit is what they diff from, and a bumped
  `ref` that was fetched shallowly does not contain the old commit, which is the "not a commit
  in this checkout" fallback.
- The recorded state lives in the collection metadata, so a rebuild (new embedder or
  chunking) wipes it and the next run is full, which is the correct outcome for free.
- Process start and opening the embedded store are a fixed second and a half per command.
  Measure time to fresh as wall-clock, not just the reported `seconds`.

## What to try next

- Make `write` proportional too. Chunks of an edited document whose ids did not change are
  deleted and written back with identical vectors. Keeping them needs care: their payload
  still carries the old `doc_hash` (which `document_hashes()` reads) and, for code, a line
  range that shifts when lines are added above, so they need a payload update even when the
  vector stays. `set_payload` per document plus upserting only new ids would cut range 3's
  0.9 s write to a fraction.
- The stretch goal: a `post-commit` hook is two lines (`#!/bin/sh` and `./slop ingest
  --incremental >/dev/null 2>&1 &`), but it fails while `./slop
  serve` holds the embedded store. A watcher inside `./slop serve` that queues the same call
  through the web job lock avoids both the lock conflict and the 1.5 s startup.
- A larger corpus (all of LangChain's docs rather than three folders) to see the `load` and
  `compare` gap open up; at 463 documents it is half a second.
- Use `git diff --name-status` between the old and new `ref` for the documentation sources
  after a deepened fetch (`git fetch --depth` with both commits), so a `ref` bump becomes
  incremental too instead of falling back.
