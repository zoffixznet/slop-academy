# Design 01 solution: A RAG service for a 50-person team

Exercise: [A RAG service for a 50-person team](../01-rag-service-for-a-team.md).

The constraint that decides this design is the compliance rule: no document content and no
question text leaves the network, so the chat model, the embedding model and the judge all
run on the company's GPU. Everything else follows from one GPU serving 30 questions a minute
at the peak.

## One worked design

### The arithmetic first

- Peak: 30 questions a minute, one every 2 s, for 30 minutes (about 900 questions).
- Per question on an 8B-class instruct model at 4-bit, single stream: a 3,000-token prompt
  prefills in well under a second; 250 output tokens at 40 to 60 tokens a second is 4 to 6 s;
  plus retries. On this repository's 4B model the recorded median was 3.3 s with cases that
  retried twice at 6.8 s; an 8B is slower per token and retries less. Call it 5 s of
  generation per question on average, retries included.
- One generation at a time serves 12 a minute. The peak is 30. A single-stream server falls
  behind by 18 a minute and the queue reaches 500 by the end of the half hour, so the 15 s
  95th percentile is impossible without concurrency.
- Continuous batching changes the arithmetic: four sequences in flight on an 8B model at
  4-bit roughly triples aggregate throughput on a 24 GB card (each request's generation
  slows by a third or so). That is 36 a minute at four slots, above the peak with a little
  headroom, at the cost of four KV caches.
- VRAM plan on 24 GB: 8B weights at 4-bit about 5 GB; KV cache for an 8B model with
  grouped-query attention is roughly 1.2 GB per 8K-token sequence in 16-bit, so four slots
  are about 4.8 GB (2.4 GB with an 8-bit cache); compute buffers about 0.5 GB; the embedding
  model about 0.3 GB; an optional small cross-encoder reranker about 0.3 GB. Total about
  11 GB, leaving half the card for a bigger model later or for the nightly judge.

The cloud alternative the compliance rule forbids: 1,500 questions a day at about 3,500
tokens in and 300 out is 5 million tokens a day; at hosted small-model prices that is a few
dollars a day, well under 300 USD a month. The constraint, not the cost, decides, and saying
so is part of the answer.

### Ingestion

- One connector per source (wiki export, git repository, runbooks) produces documents of one
  shape: source, path, title, body, access groups, updated-at, and a content hash.
- Chunking by heading with the heading path kept on every chunk; code files by definition
  with line ranges; chunk size tuned on the golden set (this repository's default of 1,200
  characters with 150 overlap is a starting point, and lab 01 is the tuning procedure).
- The hourly job keys documents by (source, path): unchanged hashes are skipped, changed
  documents have their old chunks replaced, documents that disappeared are deleted. A
  documentation merge triggers the same job for the git source only, within the ten-minute
  rule. Access groups are refreshed with the page on every run, and a page whose list could
  not be read is indexed as "no one may see it" rather than "everyone".
- Embedder and chunking settings are recorded in the collection's metadata. Changing either
  forces a full rebuild into a new collection and a cutover, never an in-place mix.

### Index and retrieval

- A vector database server (the embedded mode is one process at a time and the service has
  an ingest job plus several API workers), one collection, dense and sparse vectors, payload
  indexes on source, path, document hash and access group.
- Every query runs a dense leg and a BM25-style leg with the same mandatory filter on both,
  20 candidates each, fused by reciprocal rank, top 5 to the prompt. A reranker is added
  only if the golden set shows a recall gain that justifies its 100 to 200 ms; the failure
  modes page shows the semantic kind of unfounded citation (a valid quote from the wrong
  chunk) is what a reranker reduces.
- The access filter is built in the API layer from the groups that single sign-on returns,
  passed to the store method as a required argument, and there is no store method that
  searches without one. A unit test over the in-memory store asserts that a user with groups
  {sales} never receives a chunk tagged {hr}, and an integration test searches for a canary
  chunk planted in an HR page from a sales session nightly.

### Answering

- A structured answer: text, citations with chunk id and verbatim quote, a refusal flag.
  The citation check runs inside the engine (problems fed back to the model, at most one
  retry in the interactive path, two in batch) and again in the output guard (unknown id
  blocks, bad quote removed with a warning).
- A support floor: if the best candidate's score is below a threshold calibrated on the
  golden set's unanswerable questions, refuse without calling the model. This repository's
  dense-score floor never fired in any recorded run, so the threshold has to be calibrated
  against a reranker score or not promised at all.
- Streaming in two phases: the text streams as it is generated (first token within 2 s
  because prefill is fast and the queue is short), then a final event carries the checked
  citations and any warnings. The UI shows "checking sources" between the two.
- Input checks before the model: length, injection patterns, PII redaction of the question
  (the wiki is internal, but questions get pasted from customer emails).

### Serving

- A stateless API (several workers) in front of one model server with four slots. The API
  holds a queue with a visible position and a maximum wait (refuse with a retry-after past
  30 s of expected wait), per-user concurrency of one, a per-call timeout of 60 s, transport
  retries with backoff on 5xx and dropped connections (without them, a server failing a
  quarter of calls crashed 9 of 20 cases in this repository's lab run), and an output cap of
  400 tokens.
- An exact-match cache keyed by (normalised question, groups, index version), then a
  semantic cache behind a threshold measured on a paraphrase set; refusals and blocked
  inputs are not cached.
- Authentication at the edge (single sign-on), the model server and the vector database on
  a private network with credentials, traces and logs in the same network.

### Quality loop

- A golden set of 150 real questions (from support tickets and chat history, with expected
  sources and key points, 20 that must be refused) and a red-team set with benign look-alikes.
- Retrieval metrics (`hit@5`, recall, MRR) on every change to chunking, embedding or
  retrieval; they cost only query embeddings. Judged faithfulness and coverage nightly, with
  a judge model that is not the chat model (the night window has the VRAM for a bigger one).
- A baseline with per-case values and a paired bootstrap before anything ships; refusal
  correctness scored in both directions, since the quickest way to "fewer wrong answers" is
  "more refusals".
- A feedback button on every answer; a weekly review turns the flagged ones into cases.

### Observability

- A trace per question: retrieval (query, filter, chunk ids, top score), each guard stage
  with its verdicts, each model call with tokens and latency, cache lookups. Traces hold
  prompts, so they live in-network with a 30-day retention and access limited to the team.
- A record per answer: user (hashed), chunk ids, verdicts, retries, tokens, latency, cache
  hit. Dashboards on p50 and p95 latency, queue wait, retry rate, refusal rate, block rate on
  benign inputs, and the share of answers that ended with a quote removed (22% on this
  repository's small model; it should fall with the bigger one).

### What is cut

No multi-query rewriting, no graph expansion, no long-term memory, no per-user
personalisation. Each is a measured addition later, and each one costs latency the peak
cannot afford yet.

## Alternatives

**A hosted model with a vendor agreement.** If the compliance rule allowed a provider in a
contracted region, the cloud design is cheaper, better and simpler: no VRAM plan, fan-out
instead of a queue, a stronger judge. The answer should say that the rule, not the technology,
forbids it, and what evidence would reopen the question.

**Postgres with pgvector.** The team runs Postgres already; row-level security gives the
access filter as a database policy instead of application code, which is a stronger
guarantee. The sparse leg has to be built from full-text search and fused by hand, and the
index tuning is on you. Lab 03 does this swap behind the store interface.

**Whole pages in a long context instead of chunks.** A 40,000-page wiki does not fit in any
context, so retrieval still has to pick the pages; stuffing one or two whole pages instead of
five chunks is a real option within an 8K window (lab 25 measures it) and costs prompt tokens
per question.

**Per-group collections instead of a filter.** Strong isolation by construction, duplicated
pages for every group that may read them, and a user in three groups searches three
collections and fuses the results. Right for a handful of groups with disjoint content; wrong
for a wiki.

**No citation checking, judge only.** Simpler, slower, and the judge is optimistic (in this
repository's hand-labelled sample it credited 7 of 49 key points the answer never stated).
Mechanical checks are the cheap half of trust.

**A single-stream server with an honest queue.** Simplest to operate and the right design
at 2 questions a minute; it fails the Monday peak, and the arithmetic says so before anything
is built.

## Interviewer follow-ups

**Monday 9:05, the queue is at 200 and the 95th percentile is a minute. What do you look at
first, and what do you change?** Queue depth against service time, not CPU on the API. The
fix is throughput at the model server (slots, batching, output cap, retry count), and the
arithmetic says whether four slots cover 30 a minute. Adding API workers adds nothing; the
queue just forms somewhere else. If slots are at the VRAM limit, the next lever is demand:
the cache hit rate on repeated Monday questions, and a shorter prompt.

**A sales person shows you an answer that quotes an HR page. Walk me through how it happened
and what proves it cannot recur.** Either the filter was not applied (a code path that
searches without a scope, or a leg that skipped it), the page's groups were stale (an ACL
change not yet re-synced), or the page was indexed with the wrong groups (the connector
defaulted to "everyone"). The record per answer has the chunk ids, so the leak is
reconstructible. The proof is structural: the store API cannot be called without a scope,
both legs share the filter in one place, the connector denies by default, the nightly canary
search runs from a low-privilege session, and the ACL sync lag is a stated number.

**You switch the embedding model. How do you know the assistant did not get worse?**
Retrieval-only eval on the golden set before and after, paired by case, with the interval;
the collection metadata refuses to mix vectors so the switch is a rebuild into a new
collection and a cutover; the experiment record names the embedder on both runs. Judged
metrics follow nightly.

**Every citation is verbatim and checked. What can still be wrong?** The quote can be real
and about something else (on the full golden run here, 14 of 189 citation-clean answers had
none of the expected sources in the top 5), or support a narrower claim than the sentence it
is attached to. That is the judge's job, or an entailment check, and neither is free.

**The wiki team wants answers in 2 seconds flat. What do you give up?** Streaming makes the
first token fast but not the whole answer. For a 2 s complete answer: a smaller model, no
reranker, an output cap near 100 tokens, no retries, and a cache. Quality drops, measurably;
the eval shows by how much, and the team decides.

**Why not just put every page into a long-context model and skip retrieval?** 40,000 pages
is tens of millions of tokens. Even per question, stuffing a dozen pages costs more prompt
tokens than five chunks and buys little within an 8K window; the lab that measures it shows
whole-document context helps when the right document is already known, which is retrieval's
job.

**What do you log, and what must you never log?** Log chunk ids, verdicts, latencies,
tokens, cache hits and a hashed user id. Redact PII from the question before it reaches the
log or the trace. Never log the raw question with the user id together, and treat traces
(which hold prompts and answers) as data with the same retention and access rules as the
wiki itself.
