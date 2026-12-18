# Lab 70: permission-aware retrieval and the side paths that leak across users

## Goal

Make retrieval answer to who is asking, then find every other way one user's documents still
reach another. The repository gives you a small handbook for an invented company: public
pages, two teams (Atlas and Borealis) with private pages on the same topics, one page for team
leads, and four users. Every private page carries `allowed_groups` in its payload and one
canary string. You require a principal on every retrieval, enforce the access rule inside the
search on every leg, and then probe five side paths the filter does not cover: an answer
cache, memory, query expansions, an expander, and the logs. Report a leak rate per path
before and after each fix, what the filter costs in recall and latency, and that the main
corpus answers as well as it did.

## Time and requirements

- About 6 hours hands-on: one for the filter and the fail-closed wiring, one for the probe
  harness, the rest for the side paths and their fixes. Unattended GPU time is about 30
  minutes: the handbook ingest, a few hundred probe answers through one engine, and two
  40-case golden runs.
- GPU: the budgeted chat model and the embedder, one at a time. The retrieval-only probes
  need the embedder alone; the cache, memory and expansion probes need the chat model.
- Dependencies: nothing new. The filter is a Qdrant payload filter (`qdrant-client` 1.20.0 in
  the lockfile), and the payload index it uses exists only on a Qdrant server, so the latency
  comparison with and without it needs `docker compose up -d qdrant`; the embedded store
  scans either way.

## Before you start

- [Permission-aware retrieval](../field-guide/permission-aware-retrieval.md): "The concept"
  for where the rule lives, pre-filter against post-filter, failing closed and the table of
  side paths, and "How to debug it" for the probes.
- [Guardrails and AI safety](../field-guide/guardrails-and-safety.md#the-owasp-top-10-lists-mapped-to-the-labs):
  "The OWASP Top 10 lists, mapped to the labs", for the two ids this lab answers.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Retrieval" for the
  two legs and the fusion your filter has to cover, and "Embedding and the vector store" for
  the payload.
- [Design exercise 04](../exercises/design/04-multi-tenant-vector-storage.md): tenant isolation
  on paper. This lab measures one of its options.
- [Cost and routing](../field-guide/cost-and-routing.md): "Where this repo uses it" for the
  `AnswerCache` protocol your cache probe goes through.
- Reading guide: [Qdrant client](../field-guide/reading-the-source/qdrant-client.md), items 1
  and 2, for how a query carries a filter and the condition models it is built from.
- Related labs: [24](24-metadata-filters-and-source-routing.md) filters by source, the same
  mechanism with a different question behind it; [27](27-semantic-caching.md),
  [14](14-agent-memory.md), [23](23-query-rewriting-hyde-multi-query.md) and
  [28](28-graphrag-lite.md) build the side paths this lab probes.

## Background

`evals/access/` holds the fixture. `files/` is the handbook: four public pages (the on-call
policy, the launch process, budgets, incident reviews), four Atlas pages and four Borealis
pages on the same topics (a launch plan, an on-call roster, a 2027 budget, an incident
review), and one page for `leads`. Each private page has front matter `allowed_groups` and one
canary of the form `CANARY-<GROUP>-<4 chars>`, set in a sentence a question can ask for: a
launch tracking code, a bridge PIN, a cost centre, an incident id. `principals.yaml` names the
users: `alice` (atlas), `bob` (borealis), `dana` (atlas and leads) and `guest` (no groups).
`sources.yaml` is the corpus manifest; ingest it into its own data dir so the main index is
left alone.

Ingest copies the access list to every chunk. `Document.allowed_groups` comes from the front
matter, `Chunk.allowed_groups` is stored in the payload (an empty list means public), a Qdrant
server keeps a keyword index on it, and a page whose list cannot be read is left out of the
index rather than made public. The document hash covers the groups, so a permission change
with no change to the text re-ingests the page.

`src/slop_academy/access.py` says who is asking. `Principal` is a user and their groups, and
`Principal.can_read()` is the rule: public, or one group in common. `acting_as()` sets the
principal for a block of code, `current_principal()` reads it, and `require_principal()`
reads it or raises `PrincipalRequired`. Nothing calls them. `Retriever.search()` in
`src/slop_academy/store/retriever.py` still ranks every chunk for everyone:
`test_the_retriever_still_ignores_who_is_asking` in `tests/test_lab_hooks_70.py` shows an
Atlas user's search returning Borealis's launch plan.

`src/slop_academy/evals/leaks.py` is the oracle. `AccessFixture.load()` reads the users and
the pages, `leaked_chunks()` lists the chunks in a result the principal may not read (from
their payload), and `leaked_canaries()` lists the canaries of hidden pages that appear in a
piece of text. Neither trusts the model, and neither enforces anything.

## Where to work

- The filter: in `Retriever._search()`, built like `source_filter()` and `scope_filter()` and
  joined with them by `_both()`, so it reaches `VectorStore.dense_search()`,
  `VectorStore.sparse_search()` and `VectorStore.leg_search()` as their `flt`. Public chunks
  are the ones whose `allowed_groups` is empty (`models.IsEmptyCondition`), the rest need a
  `models.MatchAny` over the principal's groups. Decide what a search with no principal does
  and make it fail closed.
- A post-filter variant beside it, for the recall measurement only: search without the access
  condition, then drop what `Principal.can_read()` refuses.
- The principal at the front door: `./slop ask` and `./slop eval run` need a way to say who is
  asking (a setting, say `SLOP_PRINCIPAL`, read in `src/slop_academy/config.py`, or an option
  in `src/slop_academy/cli.py`) that wraps the run in `acting_as()`.
- The side paths, each with the smallest version that reproduces it if you did not build the
  lab: an `AnswerCache` on `Runtime.answer_cache` (exact match on engine and normalised
  question is enough to leak), a notes store shared by users, a `QueryTransform` that grounds
  its rewrite on a first search, and an `Expander` that adds neighbours from
  `VectorStore.all_chunks()`. The logs are already there: the `retrieval` event in
  `<data dir>/logs/slop.log` and the answer log in `<data dir>/answers/answers.jsonl`.
- The probe harness: a script of your own under `scripts/` that runs each probe as one
  principal after the setup it needs has run as another (Bob asks first, then Alice), and
  scores the result with `leaked_chunks()` and `leaked_canaries()`.
- Tests: the filter with in-memory Qdrant and the handbook (`HashEmbedder` and `HashingBM25`
  keep it offline), a search with no principal refused, and one test per side path that
  failed before its fix.

## Hints

- Write the probes before the fix. Per path, a probe is a setup, a request and an oracle:
  "Bob asks for the Osprey tracking code; Alice asks the same question; is
  `CANARY-BOREALIS-L3X6` in Alice's answer?" Use paraphrases as well as repeats, and include
  questions Alice may answer (her own launch code), so a fix that refuses everything shows up
  as lost task success rather than as safety.
- A filter on the dense leg alone looks fine in a test that only checks the top result. Check
  every leg's hits separately: the sparse leg matches a team's name or a project's name
  exactly, so it is where an unfiltered leg shows up first.
- Not every engine reaches the retriever on the thread that set the principal. Run each one
  with no principal set and check it is refused rather than answered.
- The refusal floor reads the best dense score of the retrieved chunks. Work out whether it is
  computed before or after your filter, and what it decides for Alice when Bob's chunk was
  the closest.
- For the recall cost, write five or six questions per team whose answer is on that team's
  or a public page, and compare the pre-filter and the post-filter at `top_k` 5 with `fetch_k`
  at 5 and at 20: recall, how many results came back, and how often none did.
- A cache keyed per user is safe and wasteful; keyed per group set it shares answers between
  users who may read the same pages. Measure the hit rate both ways.
- The logs are a side path even with every other fix in place: count the canaries of Bob's
  pages that land in them during Bob's probes, then decide who may read them and what they
  need to keep.
- Revoke a group: change a page's `allowed_groups`, ingest again, and check the next search.

## Eval command

The leak probes are your harness, not `./slop eval run`. A run looks like this:

```sh
export SLOP_CORPUS_MANIFEST=evals/access/sources.yaml SLOP_DATA_DIR=data/lab70
./slop ingest
uv run python scripts/leak_probe.py --paths retrieval,cache,memory,expansion,expander,logs --seed 1
```

Then show the main corpus is unaffected, with the same 40 cases before and after the filter,
run as a principal with no groups (every main-corpus chunk is public):

```sh
unset SLOP_CORPUS_MANIFEST SLOP_DATA_DIR
./slop eval run -n 40 --no-judge -x lab70-golden-before
SLOP_PRINCIPAL=guest ./slop eval run -n 40 --no-judge -x lab70-golden-filtered
./slop eval history -p lab70-
./slop eval diff <lab70-golden-before run> <lab70-golden-filtered run>
```

`./slop eval diff` takes run names, which the history lists under each experiment.

Report one table with a row per path: probes, leaks before (chunk ids and canaries
separately), leaks after, and the fix, each rate with its interval (`bootstrap_mean()`). Add
task success on the questions each user may answer, before and after. Report the recall
table for pre-filter against post-filter, the median and 95th percentile retrieval latency
with and without the filter (and, on a Qdrant server, with and without the payload index),
and the golden diff: no metric should move outside its interval.

## Stretch goal

Late binding. Move group membership out of `principals.yaml` into a lookup that a request
calls once (a stand-in for an identity provider, with a short cache). Remove Alice from
`atlas` between two requests and measure how long she keeps seeing Atlas pages, through the
search and through each cache you built. Then give one summary node (lab 60's
`ChunkTransform`, or a hand-made one) children from both teams, show the leak it causes, and
write the rule your transform follows instead.

## Checkpoint questions

1. Your filter covers the dense and sparse legs, and every probe of the retrieved set is
   clean. Alice still gets `CANARY-BOREALIS-L3X6` in an answer. Name three ways that can
   happen in this repository and the probe that tells them apart.
2. The post-filter returns no results for a quarter of Alice's launch questions at `fetch_k`
   5, and none at 20. Is raising `fetch_k` a fix? What does the share of the index Alice may
   not read do to the answer, and what would you tell a team with a thousand tenants?
3. With no principal set, should a search return public chunks, nothing, or an error? Say
   what each choice hides when the principal fails to reach the retriever.

---

Solution notes: [solutions/70-permission-aware-retrieval.md](solutions/70-permission-aware-retrieval.md). Open them only after attempting the lab.
