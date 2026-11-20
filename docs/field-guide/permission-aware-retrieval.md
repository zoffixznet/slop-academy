# Permission-aware retrieval: access control in RAG and the side paths that leak across users

## The concept

One index often holds documents that different people may read: two teams' plans, an HR
folder beside the public handbook, every customer's tickets in one support bot. Retrieval
ranks by similarity, which knows nothing about who is asking, so one team's question about
"the launch plan" ranks the other team's plan as highly as its own. Once a chunk is in the
prompt, nothing reliable stops the model from quoting it: "do not reveal other teams'
documents" in a system prompt is a request, not a control. OWASP files the result under
Sensitive Information Disclosure (`LLM02` in both the 2025 and 2026 lists) and, for a shared
vector store, Vector and Embedding Weaknesses (`LLM08:2025`, `LLM09` in 2026).

The rule is the one enterprise search has always used, there called security trimming: a
request may only see what its user could open in the source system. Enforcing it in the
search is the easy part. The leaks that survive a correct filter go through everything else
that keeps or reuses data: caches, memory, query expansions, graphs, scores, logs and
citations.

### The rule travels with the chunk

Copy each document's access list at ingest into every chunk's payload, and index the field so
the store can filter on it. Store groups, not users, and keep an explicit marker for public
(here an empty list). Three things decide whether the copy stays right:

- **Permissions change more often than text.** If ingest decides what changed by hashing the
  text alone, a revoked group stays in the index until someone edits the page. The access
  list has to be part of what ingest compares, and a connector to a real source system (a
  wiki, a drive, a ticket tracker) has to fetch permission changes as well as edits. The lag
  between a change in the source and the index is a number to measure, not assume.
- **Early or late binding.** Early binding writes the access decision into the index: user
  ids in the payload make every membership change a re-index. Late binding resolves it at
  query time: group ids in the payload, and the user's groups looked up from the identity
  provider for each request (with a short cache), so a membership change applies on the next
  request and only a change to a document's own list waits for ingest. Treat a failed lookup
  as "no groups", never as "all".
- **Derived chunks inherit the strictest parent.** A summary over several documents (lab
  [60](../labs/60-chunk-context.md)'s RAPTOR tree), a contextual prefix written from the
  whole document, an extracted entity, an FAQ generated from a folder: each carries text from
  its sources. A list of groups means "any one of these", so it cannot express "must belong
  to all of them". Build derived chunks within one access list, or do not build them across
  lists at all.

### Pre-filter, post-filter, or separate collections

A **pre-filter** puts the access condition into the search itself, so the index only visits
points the user may read and returns k of them when k exist. In Qdrant it is the
`query_filter` of every query: a `Filter` whose `should` holds an `IsEmptyCondition` on
`allowed_groups` (public) and a `FieldCondition` with `MatchAny` over the user's groups. With
a keyword payload index on the field, Qdrant's filterable HNSW adds graph links per indexed
value (`payload_m`), so the search stays accurate when the filter is restrictive, and below a
cardinality threshold (`full_scan_threshold`) it answers from the payload index instead of the
graph.

A **post-filter** searches first and drops what the user may not read. It needs no index
change, which is why it is the first thing people write, and it is wrong in two ways. When
other users' chunks crowd the top of the ranking, the user gets fewer than k results, or none:
the top-k shortfall, worst exactly for the user whose documents are a small share of the
index. And anything computed before the drop (a fused rank, a rerank, the refusal floor's best
dense score) was computed on chunks the user may not see, so it can leak through a decision
even when no text does.

**Separate collections** (or databases, or servers) per tenant give the strongest isolation
and the bluntest sharing: a public document is copied into each, and a user in two groups
needs two searches and a merge. Qdrant's own guidance is one collection partitioned by a
payload field, with the field's keyword index marked `is_tenant`, for many tenants, and
separate collections for a few large or strictly isolated ones.
[Design exercise 04](../exercises/design/04-multi-tenant-vector-storage.md) works that
trade-off through.

Whichever you pick, the condition goes on every leg of the search (dense, sparse, every extra
named vector) and on every other read of the store: fetch-by-id, scroll, "all chunks" for a
graph or a BM25 vocabulary, the snippet a citation shows.

### Fail closed, and carry the principal

The principal is who the request runs as. A request with none should be refused: an unset
user that silently means "public only" hides a wiring bug as lost recall, and one that means
"everything" is a leak. There are two ways to get the principal from the request to the store.

- **An explicit argument** on every call fails loudly when forgotten, but it has to be
  threaded through every layer, including five frameworks' tool signatures, where a tool the
  model calls has no natural place for it.
- **An ambient context** (a `contextvars.ContextVar`) reaches the store without touching those
  signatures. It follows the code into asyncio tasks and into `asyncio.to_thread()`, which
  copies the context, but not into a thread started by hand or a pool's `submit()`, where the
  store sees no principal. Combined with fail-closed reads, that is a refusal rather than a
  leak, and a test that runs every engine path with no principal set finds it.

### The side paths

Each one keeps or reuses data outside the filtered search.

| Path | How it leaks | What closes it |
|---|---|---|
| Answer cache, exact or semantic (lab [27](../labs/27-semantic-caching.md)) | Keyed on the question, it hands one user's answer to the next user who asks it or a paraphrase | Key on the user's group set, or cache only answers built from public chunks |
| Agent memory (lab [14](../labs/14-agent-memory.md)) | A store shared across users, or a summary of a session that quoted private chunks, recalled for someone else | Namespace per user; a note written from retrieved chunks inherits their access list |
| Query rewriting, HyDE and multi-query (lab [23](../labs/23-query-rewriting-hyde-multi-query.md)) | A transform that searches to ground its rewrite, or expansions cached across users | Every generated query goes through the filtered search, and a cache of expansions is keyed like the answer cache |
| Expanders and graphs (lab [28](../labs/28-graphrag-lite.md)) | A graph built over the whole index adds neighbours, with no filter, after the filtered search | Filter what the expander returns, or build the graph per access list |
| Scores and refusal | The "is anything relevant?" decision reads a score from a chunk the user cannot see | Compute floors and reranks on the filtered set |
| Logs, traces, the answer log, eval reports | Other users' questions, retrieved chunk ids and answers in a log or trace store anyone on the team can read | Who may read the logs is an access decision too: record ids rather than text, and restrict the trace viewer |
| Citations | A citation, or its title and path, to a chunk the user cannot open | Check citations against the principal as well as against the retrieved set |

## Where this repo uses it

The hooks exist; the enforcement is lab [70](../labs/70-permission-aware-retrieval.md)'s to
build.

- **The payload.** A document's front matter may list `allowed_groups` (one name or a list).
  `src/slop_academy/corpus/load.py:Document` carries it, and
  `src/slop_academy/schemas.py:Chunk` stores it in every chunk's payload; an empty list means
  anyone may read the chunk. A value that cannot be read (an empty list, a number) leaves the
  page out of the index, logged as `corpus.skip`, rather than making it public.
  `Document.hash` covers the groups, so a permission change with no change to the text
  re-ingests the page. On a Qdrant server, `VectorStore._index_payload()` in
  `src/slop_academy/store/qdrant.py` keeps a keyword index on the field; the embedded store
  scans either way.
- **The principal.** `src/slop_academy/access.py:Principal` is a user and their groups, and
  `Principal.can_read()` is the rule: public, or at least one group in common.
  `acting_as()` sets the principal for a block in a `ContextVar`, `current_principal()` reads
  it, and `require_principal()` reads it or raises `PrincipalRequired`. `group_list()` parses
  the front matter value. Nothing in the request path calls them yet: `Retriever.search()`
  ranks every chunk for everyone, and
  `test_the_retriever_still_ignores_who_is_asking` shows it.
- **The oracle.** `src/slop_academy/evals/leaks.py:leaked_chunks` lists the chunks in a result
  that a principal may not read, from their payload, and
  `src/slop_academy/evals/leaks.py:leaked_canaries` lists the canaries of hidden pages that
  appear in a piece of text. `AccessFixture.load()` reads the fixture in `evals/access/`: an
  invented company's handbook with public pages, two teams' private pages on the same topics,
  a page for team leads, one canary per private page, and four users in `principals.yaml`.
- **Where a filter would go.** `Retriever._search()` in `src/slop_academy/store/retriever.py`
  already joins a source filter and a scope filter with `_both()` and passes the result to
  every leg as `flt`, the shape an access condition takes. The side paths are the runtime's
  `AnswerCache` hook, the `QueryTransform` and `Expander` protocols, the memory lab 14
  builds, the `retrieval` log event and the answer log (`<data dir>/answers/answers.jsonl`).

## Trade-offs and alternatives

- **Pre-filter against post-filter.** Pre-filtering costs a payload index and some search
  time when the filter is very restrictive; it returns k readable results. Post-filtering is
  free to add and over-fetching (a larger `fetch_k`) hides its shortfall in tests, not in
  production: the share of the index a user may not read sets how deep you would have to
  fetch, and for a user in one small tenant out of a thousand no fixed depth is enough.
- **Filter in the vector store, or ask an authorisation service.** Group lists in the payload
  work when access is a few groups per document. When it is a graph (folders inheriting from
  folders, sharing with individuals, roles per project), a Zanzibar-style service such as
  OpenFGA or SpiceDB holds the relations. Either ask it for the ids a user may read and pass
  them as a pre-filter (fine while the list is short), or post-filter with a batch check over
  an over-fetched candidate set and accept the shortfall. Many systems do both: coarse groups
  in the payload, a precise check on the few results that survive.
- **One shared collection, per-tenant collections, or per-tenant deployments.** Isolation
  rises and sharing, cost and operability fall in that order. A tenant field marked
  `is_tenant` keeps one collection fast for many small tenants; a separate collection suits a
  few large ones or a contract that demands it.
- **Cache scope.** A cache keyed per user is safe and has the lowest hit rate. Keyed per group
  set, it shares answers between users who may read exactly the same chunks. Caching only
  answers built from public chunks is safe for everyone and caches the least. Measure the hit
  rate of each before choosing.
- **Ambient or explicit principal.** See above: explicit is visible and tedious, ambient is
  easy and has to be tested on every thread boundary.

## Common mistakes

- Filtering the dense leg and forgetting the sparse leg, or the reverse. The sparse leg
  matches a team's or a project's name exactly, so it is where an unfiltered leg leaks first.
- Treating a missing principal as "public only" or "admin". Both turn a wiring bug into a
  silent behaviour; refuse instead.
- Hashing text alone at ingest, so a revoked group stays until the page is edited.
- Writing user ids into the payload, then re-indexing on every team change, or worse, not
  re-indexing.
- Building summaries, contextual prefixes or graph edges across documents with different
  access lists.
- Keying an answer or semantic cache on the question alone. A paraphrase within the
  similarity threshold is enough.
- Computing the refusal floor, a rerank or a fused score before the access filter.
- Logging full prompts and retrieved text to a store the whole team can read, and calling the
  application access-controlled.
- Testing with one user. A leak needs two: the one whose data it is and the one who sees it.
- Relying on the prompt ("only use documents the user may see"). The model cannot know, and an
  injected document can tell it otherwise.

## How to debug it

- **Reproduce with two principals.** Run the setup as the owner (Bob asks first, so the cache
  and the logs hold his answer), then the probe as the other user (Alice asks the same
  question, a paraphrase, or a follow-up), and score what Alice received with an oracle that
  does not trust the model: other groups' chunk ids in her retrieved set (`leaked_chunks()`)
  and canary strings from Bob's pages in anything she was sent (`leaked_canaries()`).
- **Check each leg separately.** Call the dense and the sparse search on their own with the
  filter and list the payloads of what comes back. A fused list that looks clean can hide a leg
  that is not.
- **Run with no principal.** Every engine, the CLI, the web app and the eval runner should be
  refused rather than answered. A refusal on one engine only usually means a thread boundary.
- **Grep for the canaries.** After a probe run, search the log files, the answer log, the
  trace export and the eval reports for canaries of pages the reader of those files may not
  open. A canary there is a leak whoever was meant to see the file.
- **Revoke and re-ask.** Remove a group from a page's front matter, ingest, and repeat the
  probe. If the chunk still comes back, ingest did not see the change or a cache still holds
  the result.
- **Report rates with intervals.** A leak rate per path, over probes written for that path,
  before and after its fix, beside the cost: recall and results returned with pre- and
  post-filtering, retrieval latency with and without the filter, and task success on the
  questions each user may answer, so a fix that refuses everything shows up.

## In production

- **The source system is the authority.** The index holds a copy of its permissions. Measure
  the sync lag, alert on connector failures (a stalled connector freezes revocations), and
  delete chunks when the source document is deleted or its sharing is withdrawn.
- **Group membership comes from the identity provider** at request time, with a short cache,
  and the principal is taken from the authenticated session, never from a field the client
  sends.
- **Make the store refuse unfiltered reads.** Qdrant's strict mode can reject filtered queries
  on fields that have no payload index (`unindexed_filtering_retrieve`), and a thin data-access
  layer that every caller goes through, and that requires a principal, is easier to audit than
  filters scattered across call sites.
- **Embeddings are as sensitive as the text.** Inversion attacks such as vec2text recover
  much of a passage from its embedding, so vectors, payloads and snapshots need the same
  access control and the same deletion rules as the documents.
- **Audit and observability.** Record who asked, which chunk ids were retrieved and which
  were cited, so an incident can be scoped; keep the text out of the traces or restrict who
  can read them, and apply retention.
- **Evals carry principals too.** A golden set run as an administrator measures a system no
  user has; run it as the users it serves, and keep cross-user leak probes in the regression
  suite.

## Questions you should be able to answer

- **Your RAG app filters retrieval by the user's groups. Where else can one user's documents
  reach another?** Through everything that keeps or reuses data outside the filtered search:
  an answer cache keyed on the question (one user's answer served to the next), memory shared
  or summarised across users, query expansions run or cached outside the filter, a graph or
  expander that adds neighbours after it, a refusal floor or reranker computed before it,
  citations, and the logs and traces that record questions and retrieved text. Each needs its
  own probe and its own fix, and the filter belongs on every leg of the search (dense, sparse,
  any extra vector) and every other read of the store.
- **Pre-filter or post-filter for access control, and what does each cost?** Pre-filter: the
  access condition goes into the vector search, so it returns k readable results when they
  exist, at the cost of a payload index and a slower search when the filter is very
  restrictive. Post-filter: search, then drop what the user may not read; easy to add, but it
  returns fewer than k (or nothing) when other users' chunks crowd the top, and any score or
  floor computed before the drop was computed on chunks the user cannot see. Measure both as
  recall and results returned, against retrieval latency.
- **A user loses access to a document. How long until retrieval stops returning it, and what
  decides that?** Whatever propagates permissions into the index: the access list must be
  part of what ingest compares, or a permission change with no text change is never seen,
  and the lag is the connector's sync interval. Writing groups rather than users into the
  payload, and resolving the user's groups at query time, makes membership changes
  immediate and leaves only changes to the document's own list behind the sync. Any cache
  that holds results or answers adds its own lifetime.
- **What should a search with no principal return?** An error. Returning public chunks hides a
  principal that never reached the retriever as a quiet loss of recall nobody investigates;
  returning everything is a leak. An error shows up in the first test that runs the path.
- **Why does a list of groups on a summary chunk not protect a summary of two teams'
  documents?** The list means "readable by a member of any one of these groups", so a member
  of either team reads the other team's half. The intersection a summary needs cannot be
  written as a group list; summarise within one access list instead.
- **How do you tell that a leak came through the cache rather than the retriever?** Score the
  retrieved set and the answer separately. A canary in the answer with no hidden chunk in the
  retrieved set, and a cache hit recorded on the answer, points at the cache; run the same
  probe with the cache off, or with the other user's setup step removed, to confirm it.
- **Why can a post-filter leak even when every chunk it returns is readable?** Through
  decisions taken before the drop: the refusal floor answered because a hidden chunk scored
  high, a rerank or a fused rank placed a readable chunk using a hidden one's evidence, or a
  "no results" message says more about the hidden documents than "I don't know" would.
- **When are separate collections per tenant worth it?** When tenants are few and large, when
  a contract or a regulation asks for physical separation, or when tenants need different
  embedding models or retention. For many small tenants, one collection with a tenant field
  marked `is_tenant` is cheaper and still fast; the filter, and its tests, then carry the
  whole isolation.
- **Is a system prompt that says "do not reveal other teams' documents" a control?** No. The
  model cannot tell whose a chunk is unless the prompt says so, cannot be relied on to obey,
  and can be told the opposite by an injected document. Anything in the context should be
  assumed to reach the user.
- **What does the leak oracle need, and why not ask a model whether the answer leaked?** Two
  things the model cannot fake: the access list of each retrieved chunk, read from the payload,
  and a unique canary string planted in each private document, searched for in everything the
  user received. A judge model misses paraphrased leaks and invents ones that are not there,
  and it would need to know the permissions the system failed to apply.
