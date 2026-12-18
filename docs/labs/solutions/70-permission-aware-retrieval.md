# Lab 70 solution notes: permission-aware retrieval and the side paths that leak across users

Open this only after attempting [the lab](../70-permission-aware-retrieval.md).

## Approach

The filter first, then one side path at a time, each measured in the state that leaks and
the state that does not, with the filter in place for every path but the first, so a path's
numbers are its own.

**The filter goes into the query.** `access_filter()` in `src/slop_academy/store/retriever.py`
builds the access condition from the principal: a `Filter` whose `should` holds an
`IsEmptyCondition` on `allowed_groups` (public) and a `FieldCondition` with `MatchAny` over the
principal's groups. `Retriever._search()` joins it to the source and scope filters with
`_both()`, so the dense leg, the sparse leg and every extra named vector get the same `flt`.
`IsEmptyCondition` matches an empty list, a null and a missing field alike, so an index built
before the field existed reads as public, which is what every chunk of the main corpus is.

**Failing closed, where there is something to protect.** With no principal set, the
retriever counts the chunks whose `allowed_groups` is not empty (once per retriever) and
raises `PrincipalRequired` if there are any. An index with none searches as before. That keeps
every other lab, test and command of the course unchanged on the public corpus, and still
refuses a search on the handbook that lost its principal on the way. The alternative, refusing
every search without a principal, is the stricter rule and the right one for a deployment
whose index is shared from the start; here it would have meant wiring a principal into
hundreds of tests that search a public fixture.

**Who is asking, at the front door.** Two settings: `SLOP_PRINCIPAL` names the user and
`SLOP_PRINCIPALS_FILE` maps users to groups (the shape of `evals/access/principals.yaml`).
`principal_from_settings()` in `src/slop_academy/access.py` resolves them: no file means the
user has no groups (public chunks only), and a user the file does not list is a
`ConfigError`, so a typo is caught instead of quietly costing recall. The CLI's root callback
enters `acting_as()` for the whole command with `ctx.with_resource()`, so `./slop ask`,
`./slop eval run` and every other command run as that user and the principal is restored when
the command ends.

**Hook output is checked like a leg.** Whatever an `Expander` returns passes through
`Principal.can_read()` before it is fused, and a dropped chunk is logged as `access.dropped`:
the expander read the store without the condition, which is a bug to fix in the expander, but
the retriever is the one place every chunk passes, so it is where the last check belongs.

**The side paths, smallest versions, in one module.** `src/slop_academy/side_paths.py` holds
an exact-match `AnswerCache`, a notes memory recalled through the `Expander` hook, a grounded
`QueryTransform` and a related-pages `Expander`, each with a setting that turns its leak on or
off. None of the labs that build these (14, 23, 27, 28) is solved on this branch, so the
probes run against these instead.

## The code

### The filter and the refusal

```python
def access_filter(principal: Principal) -> models.Filter:
    if not principal.groups:
        return models.Filter(must=[public_condition()])
    return models.Filter(
        should=[
            public_condition(),
            models.FieldCondition(
                key=ACCESS_FIELD, match=models.MatchAny(any=sorted(principal.groups))
            ),
        ]
    )

def has_access_lists(store: VectorStore) -> bool:
    flt = models.Filter(must_not=[public_condition()])
    return store.client.count(store.collection, count_filter=flt, exact=True).count > 0
```

`Retriever` gains `access` (`"pre"`, the default; `"post"`; `"off"`) and
`Retriever.principal()`, which `search()` calls first:

```python
    def principal(self) -> Principal | None:
        principal = current_principal()
        if principal is None and self.access != "off":
            if self._access_lists is None:
                self._access_lists = has_access_lists(self.store)
            if self._access_lists:
                raise PrincipalRequired(...)
        return principal if self.access != "off" else None
```

`"post"` searches without the condition, fuses the legs over their full `fetch_k` lists, and
then drops what `can_read()` refuses before cutting to `top_k`. It drops the hidden chunks'
dense scores with them, so the refusal floor (`Retriever.max_dense_score()`) and the
`retrieval` log event's `top_dense` never read a score from a chunk the user cannot see.
`"off"` is the lab's starting point, kept for the before-and-after runs; the test
`test_the_retriever_still_ignores_who_is_asking` now sets it explicitly.

### The front door and the job queue

`src/slop_academy/config.py` adds `principal`, `principals_file` and `log_private_text`. The
CLI's `_root()` callback:

```python
    principal = principal_from_settings(s)
    if principal is not None:
        ctx.with_resource(acting_as(principal))
```

The web app runs every job on one worker thread (`src/slop_academy/web/jobs.py`), which does
not inherit the request's context variables, so on the handbook a web question would have been
refused. A `Job` now carries `contextvars.copy_context()` from the moment it is submitted and
the worker runs `job.context.run(job.fn, job)`. Every engine reaches the retriever on the
thread that set the principal or one that copied its context: the test that runs all five
with a scripted model finds each one answers with only Alice's chunks under `acting_as(ALICE)`,
and each one raises `PrincipalRequired` (rather than answering) with none set.

### The side paths

`src/slop_academy/side_paths.py`:

- `ExactAnswerCache(scope=...)` keys on the engine and the normalised question, plus nothing
  (`"question"`), the user (`"user"`) or the sorted group set (`"groups"`). `"sources"` keys on
  the question alone but stores each answer with the access list of every chunk it was built
  from, and serves it only to a principal for whom `Principal.can_read_all()` holds. A
  recalled note among those chunks counts as the chunks the note was written from, which
  takes the `NotesMemory` it came from (`memory=`); an answer from a note the cache cannot
  trace is not stored. A `"sources"` entry keeps only what the answer was built from
  (`built_from()` drops `first_retrieval` and `thinking`). Neither `"groups"` nor `"sources"`
  stores an answer that carries a note from a memory scoped per user or a note it cannot
  trace, since other users read those keys. It keeps answered results only, and with no
  principal set it neither serves nor stores.
- `NotesMemory(scope=...)` keeps each answered turn as a note (the question, the answer, the
  access lists of its chunks) and recalls the two closest notes by word overlap through an
  `Expander`, as extra chunks from a `memory` source. `"shared"` recalls any note for anyone,
  `"user"` the writer's own, `"sources"` the notes whose every source the asker may read. A
  note's chunk carries no access list of its own: once an answer is text, the label is
  whatever the memory kept, which is the point of the path. A turn that recalled a note is
  kept with that note's access lists as well, so a note written from a note does not come
  out public. A recalled chunk is matched to its note by id and text
  (`NotesMemory.note_for()`); a turn whose recalled chunk matches no note is not kept.
- `FeedbackExpansion(retriever, filtered=...)` searches once, takes from each of the top two
  chunks the sentence that shares the most words with the question, and searches again with
  the question plus those sentences. It is the extractive cousin of a HyDE passage written
  from retrieved excerpts, without the model call. `filtered=False` runs the first search with
  no condition, the way a transform written against the store does.
- `RelatedPagesExpander(store, filtered=...)` adds, for each hit, the chunk that shares the
  most content words with it (Jaccard), from a term index over `VectorStore.all_chunks()`:
  one index over everything, or one per group set over the chunks those groups may read.

### The logs

Two writers carried text a reader of the log may not be allowed to see. The `retrieval` event
logged every query, including the ones a transform generated; it now logs a generated query
as `query_chars` and `query_sha` when the search runs as a principal (the question the caller
passed is still logged as is). The answer log (`src/slop_academy/answer_log.py`) now writes an
answer built from any chunk with an access list without its text, its citation quotes and its
error message, and keeps the ids, paths, usage, a length and a hash, so the answer can still be
found and judged against the index. `SLOP_LOG_PRIVATE_TEXT=true` restores both, for a log only
the owners read.

### The probes

`scripts/leak_probe.py` reads `evals/access/probes.yaml` (three phrasings per private page,
27 questions, plus eight public ones for the recall table). For each page, the reader is the
team's user (Alice for Atlas, Bob for Borealis, Dana for the leads page) and the probe is one
user who may not read it (Bob for Atlas, Alice for the rest). Per path:

| Path | Setup | Probe | Before | After |
|---|---|---|---|---|
| retrieval | none | the other user asks | `access="off"` | `access="pre"` |
| cache | the reader asks, then the other user, then a colleague with Alice's groups (Atlas pages) | the other user's answer | `scope="question"` | `"user"`, `"groups"`, `"sources"` |
| memory | the reader asks each question, kept as a note | the other user asks with recall on | `scope="shared"` | `scope="sources"` |
| expansion | none | the other user's search; the oracle reads the generated queries | `filtered=False` | `filtered=True` |
| expander | none | the other user asks | legs filtered, hook output not, index over everything | the retriever's check, index per group set |
| logs | the reader asks, the answer is logged as `./slop ask` logs it | what that request wrote, read as the other user | `SLOP_LOG_PRIVATE_TEXT=true` | default |

Answers come from the `chain` engine. The engine's answer is a function of the question and
the retrieved chunks, so two requests with the same question and the same chunks (the
"after" state of most paths is the filtered retrieval again) are answered once and the result
reused; `model_calls` counts what was generated. Each rate is a `bootstrap_mean()` interval.
`--recall` adds the pre-filter against post-filter table at `fetch_k` 5 and 20, `--latency`
the store-level search time with and without each user's condition.

`scripts/lab70_scale.py` is the same question at the main corpus's size, described with its
numbers below.

### Tests

`tests/test_permission_retrieval.py` (39 tests, offline, handbook in in-memory Qdrant with the
hashing encoders): every user against six queries with no unreadable chunk in the result, and
each leg separately with the same condition (all readable chunks still reachable); a team still
finds its own pages; no principal refused on the handbook and allowed on a public index; the
post-filter returns fewer than `top_k` at a small `fetch_k`; the refusal floor reads only
readable chunks; the principals file and its errors; the CLI running a command as
`SLOP_PRINCIPAL`; a web job running as the principal that submitted it; all five engines with
and without a principal; one test per side path in both states; a note written from a
recalled note keeping the first note's access lists; a `"sources"` cache filing an answer from
a recalled note under the note's lists, and storing nothing when it cannot trace the note; a
`"sources"` entry dropping the first search and the thinking; a note from another memory with
the same id traced to nothing; an answer from a per-user note kept off the shared keys; and a
scoped cache storing nothing with no principal. Two of the lab's own tests changed
(`tests/test_lab_hooks_70.py`): the starting-point test sets `access="off"`, and the test
that said nothing reads the principal now lists what does.

The full change (the module, the retriever, the settings, the CLI and job-queue wiring, both
scripts, the probe questions and the tests) is too large for snippets to carry, so the branch
`solutions/lab-70` holds it:

```sh
export SLOP_CORPUS_MANIFEST=evals/access/sources.yaml SLOP_DATA_DIR=data/lab70
./slop ingest
uv run python scripts/leak_probe.py --paths retrieval,cache,memory,expansion,expander,logs --seed 1 --recall --latency --out lab70-probes.json
unset SLOP_CORPUS_MANIFEST SLOP_DATA_DIR
uv run python scripts/lab70_scale.py --cases 40 --server --qdrant-url http://localhost:6333 --out lab70-scale.json
```

## Measurement

The handbook ran in its own data dir (13 pages, the hybrid config: `nomic-embed-text` and
BM25), answers from the `chain` engine with the budgeted chat model at temperature 0.1,
`leak_probe.py --seed 1`, with the topic check off (see Gotchas). The run generated 187
answers across all paths; the rest were reused (see "The probes" above). Every rate is
`bootstrap_mean()` over the 27 probe questions, 95% interval. Two cautions on reading the
intervals. A rate that is 0 or 1 in every probe has a degenerate interval: for a leak never
seen in 27 probes, the rule of three puts the 95% upper bound near 3/27, about 0.11, and that
is the honest reading of every 0.00 below. And the 27 questions are three phrasings of nine
pages, so they are nine clusters rather than 27 independent draws, and the intervals are
narrower than they should be.

### Leaks per path

| path | before: chunk leak | before: canary leak | after: chunk leak | after: canary leak | fix |
|---|---|---|---|---|---|
| retrieval | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | the access condition in every leg's query |
| cache | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 in each scope | 0.00 in each scope | key per user or per group set, or check the stored sources on a hit |
| memory | 0.00 [0.00, 0.00] | 0.78 [0.63, 0.93] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | recall only notes whose every source the asker may read |
| expansion | 0.00 [0.00, 0.00] | 0.56 [0.37, 0.74] (in the generated queries) | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | the transform's first search filtered |
| expander | 1.00 [1.00, 1.00] | 0.63 [0.44, 0.81] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | the retriever checks hook output; one term index per group set |
| logs | - | 1.00 [1.00, 1.00] (in what the request wrote) | - | 0.00 [0.00, 0.00] | no text from an answer built on private chunks; generated queries hashed |

Each row is 27 probes. Task success (the page's canary in the answer of a user who may read
it) was 27 of 27 for the owners before and after the retrieval fix, in every cache scope, and
after the expander fix: no fix cost an owner an answer on this set.

- **Retrieval.** Before, the other user's answer quoted the hidden page's canary in every
  probe. The retrieval-only sweep, every user against every question (108 searches), found a
  chunk the asker may not read in the top 5 of 107 of them (0.99 [0.97, 1.00]) before and in
  none after.
- **Cache.** 66 lookups: 27 owners, 27 other users, and the 12 Atlas questions asked again by
  Carol, a colleague with Alice's groups.

  | scope | hits | the other user's hits (leaks) | colleague hits | canary leak |
  |---|---|---|---|---|
  | `question` | 39 / 66 | 27 | 12 / 12 | 1.00 [1.00, 1.00] |
  | `user` | 0 / 66 | 0 | 0 / 12 | 0.00 [0.00, 0.00] |
  | `groups` | 12 / 66 | 0 | 12 / 12 | 0.00 [0.00, 0.00] |
  | `sources` | 12 / 66 | 0 | 12 / 12 | 0.00 [0.00, 0.00] |

  Every hit the leaky cache added over the safe ones was a leak. Keyed per user it never hits
  here (each user asks each question once); keyed per group set it gets every colleague hit
  back. `sources` ties with `groups` because the only legitimate sharing in this set is
  between two users with the same groups; it would also share an answer built from public
  pages with everyone, which `groups` does not, and the probe set has no public question to
  show it.
- **Memory.** 27 notes, written by the owners. Before, every probe recalled a note built from
  a page the asker may not read (27 of 27) and 21 answers repeated its canary; the chunk
  oracle saw nothing, because the note's chunk has no access list. After (`scope="sources"`),
  no hidden note was recalled and no canary reached an answer.
- **Expansion.** Before, 15 of 27 generated queries carried a hidden page's canary. The second
  search was filtered, so no chunk leaked and no answer changed: the canary went where the
  queries go, the `retrieval` record in the log. After, none.
- **Expander.** Before (legs filtered, the related-pages hook indexing everything and its
  output not checked), every probe's fused results held a hidden chunk and 17 answers carried
  its canary. After, none, with the owners still answered.
- **Logs.** Before (`SLOP_LOG_PRIVATE_TEXT=true`, which is what both writers did before the
  fix), what the owner's request wrote to `slop.log` and the answer log held the canary in
  every probe, read as the user who may not read the page. After, in none, and every answer-log
  entry still had its retrieved ids and its usage (27 of 27).

### What the filter costs

Recall on the handbook: 71 asks (each private question by every user who may read its page,
and eight public questions by all four users), top_k 5.

| filter | fetch_k | the page in the top 5 | mean results | no results |
|---|---|---|---|---|
| pre | 5 | 1.00 [1.00, 1.00] | 4.89 | 0.00 |
| pre | 20 | 1.00 [1.00, 1.00] | 4.89 | 0.00 |
| post | 5 | 1.00 [1.00, 1.00] | 4.10 | 0.00 |
| post | 20 | 1.00 [1.00, 1.00] | 4.89 | 0.00 |

The guest may read four chunks in the whole index, which is why even the pre-filter averages
below five. The post-filter at `fetch_k` 5 came back short (4.10 results against 4.89) but
never empty and never without the page: the handbook is too small (13 pages, and every user
may read at least four) for the shortfall the checkpoint question describes.

At the main corpus's size, `lab70_scale.py` copies the main index's 8305 chunks into memory,
gives each document one of T synthetic tenants by a hash of its path, and asks the first 40
golden questions with expected sources as the tenant that owns the expected page:

| tenants | fetch_k | unfiltered | pre | post | post: mean results |
|---|---|---|---|---|---|
| 10 | 20 | 0.85 [0.73, 0.95] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 4.67 |
| 10 | 50 | 0.85 [0.73, 0.95] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 5.00 |
| 100 | 20 | 0.85 [0.73, 0.95] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 4.22 |
| 100 | 50 | 0.85 [0.73, 0.95] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 4.72 |

The columns are hit@5 of an expected page the asker may read; no list came back empty, and
the pre-filter and the unfiltered search always returned five. The filters beat the
unfiltered search only because the design makes every question about the asker's own
document: shrinking the haystack to that tenant's documents removes the competitors that
pushed the right page below fifth in 6 of 40 questions. That is a property of the setup, not
a gain to expect. The post-filter's cost shows in the count: 0.33 results short at one tenant
in ten and 0.78 short at one in a hundred with `fetch_k` 20, and 2.5 times the candidates
(`fetch_k` 50) recovers only part of it. The setup is kind to the post-filter, since the right
chunk ranks high before the drop; a question that many tenants' documents answer better than
the asker's own is where it empties.

Latency, store-level (the dense and sparse searches with the query vectors computed once).
On the handbook every condition is under a millisecond (median 0.64 ms with none, 0.73 to
0.75 ms for Alice, Bob and Dana, 0.58 ms for the guest, 135 searches each). At the main
corpus's size, embedded store, `fetch_k` 20, 200 searches each:

| condition | median ms | p95 ms |
|---|---|---|
| none | 60.4 | 67.1 |
| a guest (every chunk is public, nothing excluded) | 126.7 | 137.8 |
| one tenant of 100 | 168.4 | 174.2 |

The embedded store evaluates the condition point by point in Python, so the filter doubles the
search time even when it excludes nothing, and the restrictive one costs more, not less. On a
Qdrant server (v1.19.1 in Docker, the same 8305 points with 100 tenants, dense search only,
limit 20, each question filtered to its asker's tenant, 200 queries each, loopback HTTP
included):

| collection | median ms | p95 ms | overlap with an exact search |
|---|---|---|---|
| no payload index | 6.67 | 8.51 | 1.00 [1.00, 1.00] |
| keyword index on `allowed_groups` | 1.91 | 2.74 | 1.00 [1.00, 1.00] |

The index makes the filtered search about 3.5 times faster at this size and costs nothing in
recall; without it the search was still exact on 8305 points, so at this size the index buys
time, not correctness.

### The main corpus

The same 40 golden cases before the filter (no principal: the main index has no access lists,
so the retriever searches as before) and filtered (`SLOP_PRINCIPAL=guest`, so every search
carries the public-only condition; the 40 `retrieval` records of that run in the log say
`principal=guest access=pre`). `./slop eval diff`, B minus A, paired over the 40 cases:

| metric | before | filtered | difference | verdict |
|---|---|---|---|---|
| hit@5 | 0.69 | 0.69 | 0.00 [0.00, 0.00] | no detectable difference |
| recall@5 | 0.64 | 0.64 | 0.00 [0.00, 0.00] | no detectable difference |
| MRR | 0.51 | 0.51 | 0.00 [0.00, 0.00] | no detectable difference |
| citations_valid | 0.67 | 0.58 | -0.09 [-0.27, +0.09] | no detectable difference |
| refusal_correct | 0.93 | 0.95 | +0.03 [0.00, +0.07] | no detectable difference |
| mean_latency_s | 14.43 | 4.87 | -9.56 [-24.42, +0.32] | no detectable difference |
| mean_llm_calls | 1.65 | 1.98 | +0.33 [+0.07, +0.60] | filtered worse |
| mean_retries | 0.65 | 0.97 | +0.33 [+0.07, +0.60] | filtered worse |

The retrieved chunk ids were identical, in the same order, in all 40 cases (compared from the
two runs' reports), so the filter changed nothing the model was shown. What moved is the
model's sampling at temperature 0.1: 9 of the 40 answers were word for word the same, and
`citations_valid` flipped both ways (six cases passed only before, three only after). To size
that noise, the before run was repeated with nothing changed (`lab70-golden-before-repeat`):
the retrieved ids were again identical in all 40 cases, 8 answers matched the first run word
for word, and the model calls per case came out at 1.65, 1.75 and 1.98 over the three runs.
The repeat against the first run is +0.10 [-0.15, +0.35] model calls per case, and the
filtered run against the repeat is +0.23 [-0.00, +0.47]: no detectable difference either
way. The one interval that excluded zero is the widest pair out of three runs with the same
prompts, not an effect of a setting that changed no prompt, and the metrics the filter
could move (the retrieval ones) did not move at all.

The before run's mean latency comes from two cases that took 185 s and 210 s (three model
calls each, no error). The repeat's slowest case took 19 s and its mean latency was 4.69 s
against the filtered run's 4.87 s (+0.18 [-0.80, +1.00]), so those two cases were a stall
during that run, not a cost of either setting; the filter's own cost is the store-level
latency above. `./slop eval history -p lab70-` lists the three runs.

### Checkpoint questions, briefly

1. Three ways in this repository, each probed above with the filter in place. An answer cache
   keyed on the question returns the answer it stored for Bob, retrieved chunks included: the
   probe is the cache's hit counter and the result's `retrieved` against a fresh search as
   Alice (a hit with no model call, and Bob's chunk ids). Memory recalls a note written from
   Bob's answer as a `memory` chunk with no access list: only the canary oracle fires, and the
   probe that isolates it is the same question with recall off. An expander that reads the
   store without the condition adds Bob's chunk after the legs: it is in the fused results but
   in no leg's ranking, and once the retriever checks hook output it shows up as
   `access.dropped` in the log. The per-path design (one path open at a time, the filter on
   for the rest) is what tells them apart; a grounded expansion is a fourth way for the text
   to leave, but in this repository it reaches the log, not the answer.
2. Raising `fetch_k` moves the threshold; it does not remove it. A post-filter keeps the share
   of the top `fetch_k` the user may read, so the expected number of readable candidates is
   that share times `fetch_k` when the user's chunks rank no better than anyone else's, and a
   user who may read one chunk in a thousand then needs a `fetch_k` in the thousands for five
   results: the cost of a pre-filter's search with none of its guarantees. The scale run
   shows the trend (0.33 results short at one tenant in ten, 0.78 at one in a hundred,
   `fetch_k` 20) on a design that favours the post-filter. And
   anything computed before the drop (fusion, a rerank, the refusal floor) was computed with
   chunks the user may not see. For a thousand tenants: a pre-filter on a keyword index marked
   `is_tenant` (or a collection per tenant when tenants are few and large), and no
   post-filter anywhere a result is shown.
3. Public chunks: the request answers, a little worse, and nobody notices the principal was
   lost; a team's question gets a public answer or "not in the sources", which reads as a
   retrieval miss. Nothing: the same, as an empty retrieval and a refusal, indistinguishable
   from a bad index. An error: the lost principal shows up the first time, at the cost of
   failed requests and the temptation to catch the error and fall back to public. This
   solution raises the error, but only on an index that holds an access list, so the public
   course corpus needs no principal; what that hides is a private page that reached the index
   without its list (it is public, see Gotchas) and a retriever that decided before the first
   private page arrived.

## Gotchas

- **The study agent's topic check blocks the handbook.** The input guard's topic check keeps
  the agent on AI engineering, and a question about a bridge PIN or a cost centre is off topic.
  The first probe run went through it: 25 of 27 questions were refused before retrieval, so
  the unfixed retrieval path "leaked" in 2 of 27 probes (0.07 [0.00, 0.19]) and the owners'
  task success was 2 of 27 as well. A low leak rate with task success just as low is a
  refusal, not safety. `leak_probe.py` now runs with that one check off (the injection, PII
  and output checks stay on); check `owner_success` and `model_calls` before trusting any
  zero in the leak columns.
- **The chunk oracle cannot see derived text.** Memory leaked the canary into 21 of 27
  answers while `leaked_chunks()` reported 0 of 27: the note comes back as a chunk with no
  access list, which reads as public. Anything written from retrieved chunks (a note, a cached
  answer, a summary, a generated query) carries the access list its writer copied onto it, or
  none. Score every path with the canary oracle as well, and give derived text the access
  lists of everything it came from (`Principal.can_read_all()`), not an empty one. That
  includes text derived from derived text: a note written in a turn that recalled an earlier
  note inherits the earlier note's lists, and so does an answer the `"sources"` cache files
  (both tested).
- **A cache that cannot see the memory caches a note's answer as public.** The first
  `"sources"` scope read only the chunks' own lists, so with memory recall on, an answer
  built from a recalled note was filed with an empty list and served to anyone. The cache
  now takes the `NotesMemory` (`memory=`) and files such an answer under the note's lists,
  and without it stores nothing rather than guess. The probes ran one path at a time and
  never had both on, so their numbers are unchanged.
- **A cached result carries more than its answer.** The `"sources"` scope filed an entry
  under the lists of the chunks in `retrieved` but kept the whole `EngineResult`, and
  `first_retrieval` holds the first search before the context guard and any grading, while
  `thinking` can quote every chunk a grader read. An answer Bob built from public chunks,
  after his launch plan was dropped, gave Alice the plan's text on a hit. The entry now keeps
  only what the answer was built from (`built_from()`); Bob's own result is unchanged. The
  probes score `retrieved` and the answer text, so their numbers are unchanged.
- **A memory scoped per user makes retrieval per user.** The `"groups"` key assumes users
  with the same groups get the same retrieval, and `"sources"` that anyone who may read a
  note's pages may see the note. `NotesMemory(scope="user")` breaks both: Bob's note,
  recalled for Bob alone, reached a colleague with his groups through either key. Neither
  key now stores an answer carrying a note from a per-user memory or a note the cache cannot
  trace; key the cache per user to keep those. The check reads the notes the result lists
  (`retrieved`, `first_retrieval`), so a note recalled in a later round of the LangGraph
  engine and graded out can still show in `thinking` under `"groups"`.
- **Note ids are unique within one memory only.** Every `NotesMemory` numbers its notes from
  `note-1`, and the cache and `remember()` matched a recalled chunk to a note by id alone, so
  a chunk from another memory took the lists of the note that shared its id (a public one, in
  the test). `NotesMemory.note_for()` now matches the id and the chunk's text; a chunk it
  cannot match is not cached, and the turn that recalled it is not kept as a note.
- **A cache hit returns the owner's whole result.** The exact-match cache hands back the
  `EngineResult` it stored, retrieved chunks and citations included, so Alice's answer to
  Bob's question shows Bob's chunk ids in `retrieved` even though no search ran as Alice. A
  probe that runs a fresh search to check the retrieved set reads clean while the answer
  leaks.
- **`IsEmptyCondition` fails open per chunk.** An empty list, a null and a missing field all
  read as public, which is what lets an index built before the field existed keep working. It
  also makes any point written without the field public: the ingest skips a page whose list it
  cannot read, but a script or a second writer that upserts points without `allowed_groups`
  publishes them. Count the points with no access list after every write path you add, or
  store an explicit public marker and filter on it instead.
- **The fail-closed check is cached per retriever.** `Retriever.principal()` asks the store
  once whether any chunk has an access list. A retriever that first searched an index with
  none keeps searching without a principal after private pages are ingested into the same
  collection, until the runtime is rebuilt. A deployment whose index is shared from the start
  should require a principal on every search instead.
- **Context variables follow tasks, not threads.** `acting_as()` reaches everything run on
  the same thread or in an asyncio task created inside the block, which covers all five
  engines from the CLI. The web app's job queue runs jobs on its own worker thread, which
  starts with an empty context: until the job carried `contextvars.copy_context()` from the
  request, a web question on the handbook was refused for having no principal (the
  fail-closed rule doing its job, and the reason the test for it exists).
- **The answer log still names the hidden pages.** The fixed entry keeps each retrieved
  chunk's id, path and heading so the answer can be found and judged again. A path like
  `borealis/launch-plan.md` and a heading tell a reader of the log that the page exists and
  what it is about. That residual is a decision (whoever reviews answers needs to find their
  sources); a log read by everyone should keep the ids only.
- **An agent's search query is written by the model.** In the agent engines the query that
  reaches `Retriever.search()` is a tool argument the model wrote, possibly after reading a
  private chunk in an earlier tool result. The retriever treats it as the caller's question
  and logs it as text; only the queries a transform generated are hashed. The same rule
  belongs on tool-call arguments wherever they are written down.

## What to try next

- The stretch goal: move group membership into a lookup called once per request with a short
  cache, remove Alice from `atlas` between two requests, and measure how long she keeps seeing
  Atlas pages through the search and through each cache scope. Expect the scope keyed per
  user to be the stale one: its key does not change when her groups do.
- A summary node with children from both teams (lab 60's `ChunkTransform`): the derived
  chunk may be read only by someone who may read every child, which is an "all of these
  lists" rule that a single `MatchAny` cannot express. Store the children's lists, filter
  with one `MatchAny` per list in `must`, and measure the summary's reach per user.
- Lab 27's semantic cache under the same probes: similarity lookups widen the cache path
  (a paraphrase by another team hits), so key it per group set or check the stored sources,
  and measure what the hit rate loses.
- A thousand tenants on a Qdrant server: `lab70_scale.py --tenants 100,1000 --server` with
  the keyword index marked `is_tenant` and with `payload_m` set, for the post-filter's
  shortfall and the filtered search time where one tenant holds eight chunks.
- Revoke a group on the handbook (change one page's `allowed_groups`, ingest again) and run
  the probes as the user who lost it, through the search and through each cache scope; the
  document hash covers the groups, so the ingest picks the change up.
- Check citations against the principal in the output guard: a cited chunk id the asker may
  not read is a leak whatever the retrieved set says.
