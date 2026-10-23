# RAG and vector databases

## The concept

Retrieval-augmented generation answers a question by first finding relevant text and then
asking a model to write an answer grounded in that text, instead of asking the model to
answer from its training data alone. The pieces are: a corpus of documents, a chunker that
splits those documents into retrievable units, an embedding model that turns text into
vectors, a vector database that stores those vectors and returns the closest ones to a
query, and a generation step that turns retrieved chunks plus a question into an answer.
Two failure modes drive most of the design work: retrieval failure (the right chunk never
comes back) and generation failure (the model ignores the chunks it was given and answers
from memory anyway, or cites something that isn't there).

## Where this repo uses it

### Corpus and chunking

`src/slop_academy/corpus/manifest.py` declares documentation sources in
`src/slop_academy/corpus/sources.yaml`: each `Source` pins a git repo to a commit `ref`, a
set of `paths` for a sparse checkout, and an `include`/`exclude` glob list. Pinning to a
commit means the golden eval cases (which point at a source, a path and a heading prefix)
stay valid across rebuilds. `src/slop_academy/corpus/fetch.py` does the actual sparse,
shallow `git` checkout (`fetch_source`), one source at a time, so one failing source
doesn't stop the others (`fetch_all`). `src/slop_academy/corpus/load.py` normalises each
docs toolchain's markup back to plain markdown: `clean_mintlify` keeps `:::python` tabs and
drops `:::js` ones, `clean_mkdocs` keeps Python code tabs (`=== "Python"`) and unwraps
admonitions (`!!! note`). The repo's own field guide is itself a corpus source (the
`field-guide` entry in `sources.yaml`, a `kind: local` source), so the study agent can
answer questions about its own documentation.

`src/slop_academy/corpus/chunk.py` chunks header-first, then by size:
`MarkdownHeaderTextSplitter` splits on `#`/`##`/`###` and keeps the heading path as
metadata, then `RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, ...)`
splits each section further with overlap (`chunk_size`/`chunk_overlap` from
`Settings`, default 1200/150 characters). `chunk_id()` hashes source, path, heading and
text into a stable id, so the same content always gets the same id across re-ingests, and
identical boilerplate chunks inside one document collapse into one (the `unique` dict in
`chunk_document`).

### Indexing source code: the `repo` source

The last entry in `sources.yaml`, `repo`, is a `kind: local` source with `path: .` and
`format: auto`: the checkout itself. Its `include` list is `src/**/*.py`, `README.md`,
`Makefile`, `docs/**/*.md` and `evals/*.md` (the judge rubric); `exclude` drops
`docs/field-guide/**`, which is already its own source, `docs/assets/**`, and the lab and
exercise solution notes (`docs/labs/solutions/**`, `docs/exercises/solutions/**`,
`docs/exercises/review/solutions/**`, `docs/exercises/design/solutions/**`), so `slop ask`
and the screener cannot hand out a
solution before the lab or exercise is attempted. The eval
datasets (`evals/datasets/*.yaml`) are not included on purpose: indexing the golden set would
put every case's expected sources and key points into retrieval, and the engines would answer
eval questions by retrieving the answer key. `src/slop_academy/corpus/load.py` lists a local
source's files with `git ls-files -co --exclude-standard` (`git_listed_files()`): tracked
files plus untracked ones that are not ignored, so `data/`, `.venv/`, caches and a local
`.env` or `slop.toml` are never read; outside a git checkout `iter_source_files()` falls back
to globbing the `include` patterns. `file_format()` resolves `auto` by extension: markdown
files go through the usual normalisation, everything else is `text` and is kept exactly as
written with the path as its title, so recorded line numbers match the file on disk.

`chunk_document()` in `src/slop_academy/corpus/chunk.py` dispatches on the suffix. A `.py`
file goes to `chunk_python()`: `ast.parse` the module, then `_segments()` walks the body and
yields one piece per top-level `def`, `async def` or `class` (decorators included, via
`_first_line`), with the statements between definitions (module docstring, imports,
constants) grouped into a chunk headed `module`. A class whose text is longer than
`chunk_size` is split again on its own body: a `Class` chunk for the header (docstring, class
attributes) and one `Class.method` chunk per method. The heading is the qualified name and
every chunk carries `line_start`/`line_end`, 1-based and inclusive. A piece longer than
`2 * chunk_size` is cut by `_line_windows()` into windows of at most `chunk_size` characters
that prefer to break after a blank line, each window keeping its own line range under the
same heading. A file that fails to parse, and every non-markdown, non-Python file (the
Makefile), goes through `chunk_text()`: the same line windows, no overlap, so every line
belongs to exactly one chunk. `MIN_CHUNK_CHARS` (60) drops stubs in all three paths, and
`chunk_id()` still hashes source, path, heading and text, so a method that does not change
keeps its id across re-ingests even when the file around it does.

`Chunk.locator` (`src/slop_academy/schemas.py`) renders `path:L12-L40` when a line range is
set (`path:L12` for a single line) and the bare path for markdown.
`src/slop_academy/evals/runner.py` records `source:locator` for every retrieved chunk and as
the `where` of every citation on the case row, and the web inspector shows the same, so an
answer about the code cites `src/slop_academy/store/retriever.py:L68-L80` rather than a file.
A golden case about the code points at the qualified name as its heading prefix
(`heading: Retriever.search`), which survives edits to the surrounding file the same way a
markdown heading does.

One observation from using it: prose outranks code for "how does X work" questions. A
question like "how does the retriever combine the two searches" lands on the RAG field-guide
page or a LangChain concepts page rather than on `rrf_fuse`, because the dense embedder
scores an explanatory sentence closer to a natural-language question than it scores a
function body, and the sparse side finds the question's words in prose far more often than in
identifiers. Questions about the repository do better phrased in code terms: name the
function, class or file (`rrf_fuse`, `Retriever.search`, `store/retriever.py`), which the
sparse search matches exactly and which also appears in the chunk's heading.
`slop search -s repo "<query>"` restricts a search to this source and shows what the code
chunks look like against a given phrasing.

### Embedding and the vector store

`src/slop_academy/store/embeddings.py` defines `DenseEncoder`/`SparseEncoder` protocols so
tests can swap in fakes (`HashEmbedder`, `HashingBM25`). `OllamaEncoder` embeds through
Ollama's `/api/embed` in batches of 32, adding a task prefix from `PREFIXES` before every
call: for example `nomic-embed-text` gets `"search_document: "` on the document side and
`"search_query: "` on the query side (see Gotchas). `prefixes_for()` matches the family name
anywhere in the tag, so the default derived tag `slop-nomic-embed-text` gets the same prefixes
as the base model, and the encoder's `name` (`ollama:<tag>`, with any `-cpu` suffix stripped)
is what the collection records as its embedder. Sparse (BM25-style) vectors come from
`FastEmbedBM25`, which wraps `fastembed`'s `SparseTextEmbedding("Qdrant/bm25")` and keeps the
model under `FASTEMBED_CACHE_PATH` (default `~/.cache/fastembed`) rather than fastembed's
temp-dir default, which a reboot clears.

`src/slop_academy/store/qdrant.py` wraps `qdrant_client.QdrantClient`. `open_client()`
either opens an embedded, on-disk store (`QdrantClient(path=settings.qdrant_dir)`) or, when
`SLOP_QDRANT_URL` is set, a real Qdrant server (`QdrantClient(url=..., api_key=...)`) behind
the exact same `VectorStore` class, so the store can move from a laptop to a server without
touching any other code. `VectorStore.ensure()` creates one collection with both a `dense`
vector (cosine distance) and a `sparse` vector (`Modifier.IDF`, so Qdrant applies IDF
weighting at query time). The collection's `metadata` records which embedding model and
dimension it was built with, plus the chunking settings; `check_embedder()` raises
`StoreMismatch` if the configured embedder no longer matches, so switching `SLOP_EMBED_MODEL`
after ingesting can't silently mix incompatible vectors, and `check_dim()` does the same for
the vector size, measured on the first query vector a `Retriever` produces (a derived tag
re-pointed at another model keeps its name and changes its dimension). Points are keyed by a
UUID5 of the chunk id (`point_id`) and written 128 at a time with `wait=True`.

### Retrieval

`src/slop_academy/store/retriever.py` is what every engine calls, built once per `Runtime`
(`src/slop_academy/runtime.py:build_runtime`) with `top_k` and `fetch_k` from `Settings`
(defaults 5 and 20). `Retriever.search()` runs a dense query and a sparse query against
Qdrant (`fetch_k` candidates each), optionally under a payload filter on `source`
(`source_filter`: one name or a list), then fuses the two rankings with reciprocal rank
fusion:

```python
def rrf_fuse(rankings: dict[str, list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank(d)), rank from 1."""
```

`RRF_K` is 60, the constant from the original RRF paper. The `Reranker` protocol
(`rerank(query, candidates) -> candidates`) is a deliberate extension point: `Retriever`
accepts an optional `reranker` and, when one is set, fetches `fetch_k` candidates instead of
`top_k` before handing them to it (lab 02 fills this in with a cross-encoder). Two more hooks
sit in front of the search: a `SourceRouter` (`route(query)`) picks the sources to filter on
when the caller did not name one, and a `QueryTransform` (`transform(query)`) turns the
question into the queries actually run, several of them fused again with RRF. Neither is set
by default; labs 23 and 24 fill them in. One hook sits after it: an `Expander`
(`expand(query, hits, k)`) returns one more ranked list, for example the chunks in a
knowledge graph's neighbourhood of the hits, which is fused with the hybrid results by RRF
(lab 28). Fusing several lists goes through `fuse_results`, which keeps each chunk's best
dense score across the lists, since the refusal floor reads it; a chunk an expander adds
without a dense score keeps `None` and never lifts the floor on its own. Every engine
retrieves through this one `Retriever`, so differences between engines in `slop compare` come
from orchestration and guardrails, not from different data access, and the eval scores
retrieval on the first call's ranking (`RunState.first_retrieval`) before any agent
re-searches or the `langgraph` grader filters.

`slop search "<query>"` (`src/slop_academy/cli.py`) prints the ranked chunks with their RRF
score, dense score and rank, dense rank and sparse rank side by side. It's the fastest way
to debug a bad retrieval result: `slop search "how does interrupt work in langgraph"`.

### Ingest

`src/slop_academy/store/ingest.py` makes `slop ingest` idempotent. Documents are keyed by
`(source, path)`; a document whose content hash (`Document.hash`, sha256 of the normalised
text) matches what's already indexed is skipped entirely, a changed document has its old
chunks deleted and replaced, and a document that disappeared from a source that was loaded
this run is removed. If the embedding model, its vector size (ingest runs a one-string
"dimension probe" through the encoder) or the chunking settings changed since the last
ingest, the whole collection is dropped and rebuilt (`ingest_documents` checks
`store.matches_build`) rather than mixing vector spaces or chunk ids; a rebuild refuses to run
unless every source already in the index is being reloaded, because a rebuild drops every
source and the ones not loaded this time would otherwise vanish from retrieval. What gets
embedded is not the bare chunk text: `_embed_text()` puts the document title and heading path
(`title > heading`) above it, so a short chunk carries its section into the vector.

## Design trade-offs and alternatives

**Qdrant, embedded vs. server.** `QdrantClient(path=...)` gives a real vector database with
no server process to run, which is right for a single-user local tool, but it takes an
exclusive file lock: a second process trying to open the same directory gets a `StoreLocked`
error instead of a traceback (`open_client`'s `RuntimeError` handling). That's deliberate:
running `slop search` while `slop ingest` is writing should fail clearly, not hang or
corrupt data. `make qdrant-up` starts a real server in Docker and `SLOP_QDRANT_URL` points
the same `VectorStore` at it, which removes the single-process limitation and is the shape
production deployments would actually use.

**Chroma** is the closest embedded alternative to Qdrant's local mode: simpler API, weaker
hybrid search story (no built-in sparse vectors with IDF; you'd fuse yourself or use its
newer full-text search). **pgvector** turns "the database" into Postgres you likely already
run, trading a purpose-built vector engine (HNSW tuning, payload indexes, built-in sparse
vectors) for one less moving part in a stack that already has a relational database; lab 03
is exactly this swap, done mostly behind the `VectorStore` interface (the source filter and
the runtime's client type are the Qdrant-specific pieces it has to move first). **Pinecone**
and similar hosted services remove the "run a database" problem entirely at the cost of a
network hop per query and a bill; not a fit for a local-first tool, but worth naming in an
interview as the managed-service point on the same spectrum.

**Hybrid retrieval vs. dense-only.** Dense embeddings are good at paraphrase and semantic
similarity, weak at exact identifiers (`OLLAMA_KV_CACHE_TYPE`, `before_tool_callback`,
specific error class names). Sparse BM25-style search is the reverse. Fusing both with RRF
is cheap (no learned weighting, no extra model) and covers both failure modes; the
alternative is a learned hybrid scorer or just picking one method and living with its blind
spot.

## Gotchas actually hit in this codebase

- **Embedding task prefixes are silent.** `store/embeddings.py`: "Getting these wrong does
  not fail loudly, it just quietly lowers retrieval quality." `nomic-embed-text` needs
  `search_document: ` / `search_query: ` prefixes; `qwen3-embedding` wants an instruction
  string on the query side; skipping them doesn't error, it just returns worse neighbors.
- **`min_dense_score` is a floor, not a relevance classifier.** `config.py`'s comment on
  `min_dense_score`: with `nomic-embed-text`, unrelated questions still score 0.6-0.7 and
  relevant ones score 0.57-0.85, so the threshold (default 0.5) only catches clearly empty
  retrieval. The rest of grounding is enforced by the model's own refusal and the topic
  guard, not by a similarity cutoff. Re-check with `slop search` after switching embedders.
- **Payload indexes only matter on a server.** `VectorStore._index_payload` creates keyword
  indexes on `source`/`path`/`doc_hash`, but only when the client isn't `QdrantLocal`
  (embedded mode scans instead), so a purely local setup never needs them.
- **Two processes, one embedded store.** Opening the same on-disk Qdrant directory twice
  (an eval run started while `slop study` is still open) raises `StoreLocked` rather than
  corrupting the collection or hanging silently.
- **Mixing embedding models is refused, not silently degraded.** `StoreMismatch`
  (`store/qdrant.py`'s `check_embedder`) fires the moment a query runs against a collection
  built with a different embedder than the one configured now.

## Common mistakes

Each of these was made, planted or measured in this repository; the pointer is where to see it.

- **Swallowing one leg of hybrid search.** Exercise 01 plants a positional-argument slip in
  the sparse call and wraps it in `except Exception: return []`. Every hit then prints
  `sparse#-`, exact-name queries (`interrupt_before`) drift to loosely related prose, and
  nothing warns: the record is a DEBUG line in the log and the retrieval span shows no sign
  that half the search did not run. A missing leg is a failure, not resilience
  (`docs/exercises/01-hybrid-search-sparse-half.md`).
- **Changing the chunker and losing the heading.** Exercise 07 turns `HEADERS` from a list of
  pairs into a dict; the join iterates keys (`#`, `##`), every markdown heading becomes `""`,
  and three things follow: every chunk id changes (it hashes the heading), so incremental
  ingest re-embeds the whole corpus; eval cases that match on a heading prefix
  (`src/slop_academy/evals/datasets.py:ExpectedSource.matches`) stop matching, so `hit@5`
  drops; and `format_context()` falls back to the page title, so the model loses the section
  too. Nothing fails, because an empty heading is a valid heading
  (`docs/exercises/07-chunker-heading-metadata.md`).
- **Caching embeddings under the wrong key.** Review 02 adds a module-level cache keyed by the
  text alone. `nomic-embed-text` and `slop-nomic-embed-text` share a prefix and therefore
  entries; the cache outlives a re-pointed tag in a long-running `slop serve`; and a warm
  cache answers the first query of a job with an old-size vector, so `check_dim()` passes and
  the mismatch moves to a later query. The same diff turned ingest into one request per chunk
  (`docs/exercises/review/02-query-embedding-cache.md`).
- **Treating a source filter as monotone under fusion.** Lab 24's solution notes: a correct
  filter still lost cases, because each leg fetches `fetch_k` (20) candidates before RRF and
  a filter removes competitors from both legs, so a chunk that sat at sparse rank 25 unfiltered
  enters the top 20, gains a second RRF term and overtakes the right chunk. An LLM router used
  as a hard filter was a measurable regression (recall@5 down 0.06) caused entirely by missed
  routes; routing soft (fusing the filtered and unfiltered searches) was the only detectable
  gain (`docs/labs/solutions/24-metadata-filters-and-source-routing.md`).
- **Reranking inside the pool you already had.** Lab 02: with `fetch_k=20` a reranker can only
  promote something RRF already put in the top 20; `fetch_k` becomes the real knob and its cost
  grows linearly with the cross-encoder. And `first_retrieval` is taken after the reranker, so
  `hit@5` and `MRR` stop being the retriever's own numbers: keep a run without it next to one
  with it (`docs/labs/solutions/02-cross-encoder-reranker.md`).
- **Expecting the dense floor to refuse.** `check_support` never fired in any recorded run:
  hybrid retrieval always returns something above 0.5, on-topic or not. On the full golden
  set 24 of 243 answers were built on retrieval that missed every expected source (mean
  coverage 0.37); every refusal that did happen was the model's own
  ([failure mode 4](failure-modes.md#4-answering-when-it-should-refuse)).
- **Asking a one-shot retriever a two-chunk question.** On `golden-hard`, both sources were in
  the top 5 for 3 of 15 multi-hop and 6 of 20 cross-framework questions; `recall@5` 0.45
  against `hit@5` 0.67. `chain` refused 7 of 20 cross-framework questions because retrieval
  returned only one framework's pages, and the `langgraph` rewrite loop did not recover them
  ([failure mode 11](failure-modes.md#11-retrieval-misses-on-multi-hop-questions)). Nothing
  decomposes the question; labs 23 and 13 do.
- **Caching only answers with every verdict `pass`.** Lab 27's first storage rule skipped a
  third of cacheable answers, because the citation check returns `warn` whenever it blanks a
  quote (18 of 58 answers in that run). A cache hit also replays the seed's retrieval, so
  `hit@5` on a hit row says nothing about the retriever; read retrieval numbers from a run
  without the cache (`docs/labs/solutions/27-semantic-caching.md`).
- **Holding the store's lock across a generator.** Lab 03's first `iter_payloads` yielded rows
  from an open cursor under a non-reentrant lock; any store call from the consumer's loop body
  deadlocked. Fetch the rows first (`docs/labs/solutions/03-pgvector-store.md`).

## How to debug it

- **Start with the ranks, not the answer.** `slop search "<the question>"` prints, per hit,
  the RRF score, the dense score and `(dense#N sparse#M)`. `sparse#-` on an identifier query
  means the sparse leg returned nothing; a hit with `dense#2 sparse#18` is a paraphrase match
  the keywords did not support; the expected page absent from both legs' top 20 (`-k 20`) is
  a chunking or embedding problem, not a fusion problem. `-s <source>` isolates one source,
  `--full` prints whole chunks, `--json | jq '.[0].chunk.path'` scripts it.
- **The log record.** Every search writes a `retrieval` event (`query`, `k`, `source`, `hits`,
  `top` ids, `top_dense`, `ms`) through
  `src/slop_academy/store/retriever.py:Retriever._search`; `slop ingest` writes `ingest`
  (added, updated, unchanged, removed, `chunks_written` and the `seconds` spent comparing,
  embedding and writing) and one `embed.documents` (`count`, the chunks embedded) for the run's
  new and changed chunks. They go to `logs/slop.log` under the data dir and to the terminal
  with `slop --debug`. `slop ingest --json` prints the whole report, including `timings`:
  seconds per phase (`load`, `compare`, `embed`, `write`), which says whether a slow ingest is
  the embedder or the store.
- **The span.** `Retriever.search` opens a `retrieval` span with `k`, `source`, `queries`,
  `expanded`, `hits`, `chunk_ids` and `top_dense`; it sits under `engine.answer` next to
  `guard.context`, not under the engine's own retrieve node (the walkthroughs explain why).
  `scripts/capture_trace.py` prints the tree without a collector; `SLOP_TRACING=phoenix` sends
  it to Phoenix.
- **The eval columns.** `slop eval run --retrieval-only -d golden-hard -x <name>` scores only
  the first retriever call (`hit@5`, `MRR`, `recall@5`) without a chat model, and every engine
  shares that call, so a retrieval win transfers to all five; `slop eval diff <a> <b>` pairs
  the numbers with intervals. On a report, `.cases[] | select(.scores["hit@5"]==0) | .id`
  lists the misses and each row's `retrieved` holds the `source:locator` list the engine saw.
- **The store itself.** `slop doctor` (`src/slop_academy/doctor.py:_store_check`) reports
  whether the collection exists and how many chunks it holds, and its `index embedder` check
  (`src/slop_academy/doctor.py:_index_embedder_check`) names the embedder and vector size the
  index was built with and fails when `SLOP_EMBED_MODEL` no longer matches; the full build
  record is `VectorStore.meta()` (`embed_model`, `dim`, `chunk_size` and `chunk_overlap`). The
  three store errors each carry their fix: `StoreNotBuilt` (run `slop ingest`), `StoreLocked`
  (close the other process or use a server), `StoreMismatch` (`rebuild_hint()`: keep the old
  index and build one per model in its own data dir, rebuild in place with `slop ingest`, or
  set `SLOP_EMBED_MODEL` back).
- **A chunk boundary.** Run `chunk_document()` on one document from a Python one-liner
  (exercise 07 shows the shape) to see how a page splits and what each piece's heading is;
  `tests/test_property_chunker.py` records the two known losses (section tails and
  all-short-method classes under `MIN_CHUNK_CHARS`) as expected failures.
- **What an answer actually cited.** `slop ask --json` carries `retrieved` and
  `answer.citations`; an eval row's `quotes[].where` and `retrieved_ids` do the same, and
  `retrieved_ids` is what `VectorStore.get_chunks` needs to re-judge a stored run against the
  exact context the model saw.

## In production

- **A server, not a file.** `SLOP_QDRANT_URL` (and `SLOP_QDRANT_API_KEY`) switches to
  `QdrantClient(url=...)` with a 30 s timeout; `make qdrant-up` runs one locally and
  `docker-compose.yml` runs the whole stack. The exclusive lock disappears, the `source`,
  `path` and `doc_hash` keyword indexes that `ensure()` creates start to matter, and the web
  app's habit of opening a runtime per job and closing it after (`src/slop_academy/web/app.py`)
  becomes unnecessary; it exists only so the CLI can use the embedded store while the server
  is idle.
- **Pin the embedder to the index.** The collection metadata check is the only thing standing
  between a model swap and silently wrong rankings; keep `SLOP_EMBED_MODEL` in the deployment
  config next to the index, and treat a change as a rebuild (a full re-embed of every source,
  which lab 01 budgets per chunk-size experiment). The sparse model downloads once from
  Hugging Face; do it in the image build or before the first request.
- **Pin the corpus too.** Each git source is pinned to a commit `ref` so the golden cases keep
  pointing at the same pages; a bump is a deliberate step (`slop corpus fetch`, `slop ingest`,
  `slop eval run`, compare) rather than a nightly pull. Ingest is idempotent per document hash,
  so a re-run after a small docs change re-embeds only what changed.
- **Cost per search.** Hybrid retrieval is one embedding call and two Qdrant queries. Each hook
  adds to that on every search, including every `search_docs` call an agentic engine makes,
  not once per question: a reranker adds a cross-encoder pass over `fetch_k` candidates (lab
  02), a query transform adds a model call and one search per query (lab 23), an LLM source
  router adds a chat call per tool call (lab 24), and a semantic cache adds an embedding call
  on every miss (lab 27 measured 33 ms locally, which a hosted embedding API turns into a
  network round trip).
- **Concurrency.** The embedded store serves one process; an eval run beside `slop serve`
  needs the server. The web app's job queue runs one piece of model work at a time by design,
  so the index is never the bottleneck locally; on a server, filtered searches are cheap only
  with the payload index, and a store that scans (pgvector's filtered HNSW walk, lab 03) can
  return fewer than `fetch_k` rows for a small source.
- **Tenancy and filters.** `source` is the only filter the retriever knows; a multi-tenant
  index would add a tenant key to the payload, index it, and apply it in `source_filter`'s
  `must` clause on both legs. Qdrant applies IDF over the whole collection, so a per-tenant
  filter changes which documents compete, not how terms are weighted.
- **What not to index.** The `repo` source excludes the eval datasets and the solution notes
  on purpose, and lists files through `git ls-files` so `data/`, `.venv/` and local config are
  never read. The same discipline applies to any corpus that mixes public docs with internal
  material: decide at the manifest, not in the prompt.
- **Watch the ranks, not the mean.** The `retrieval` span's `top_dense` is the only signal
  behind the refusal floor, and `hits=0` or a rising share of `sparse#-` results are the two
  cheap alerts. Retrieval metrics come from `slop eval run --retrieval-only`, which needs no
  chat model and can run in CI against a fixture corpus.

## Questions you should be able to answer

- **Tell me about something you built with RAG.** A CLI study tool that answers questions
  about LangChain, LangGraph, PydanticAI and Google ADK from their real docs, retrieved with
  hybrid dense+sparse search over Qdrant and fused with reciprocal rank fusion, then
  generated with a structured, citation-checked answer.
- **How do you combine dense and sparse retrieval?** Run both searches independently
  (`fetch_k` candidates each), then fuse the two rankings with RRF: each document's score is
  the sum, over the rankings it appears in, of `1 / (k + rank)`. No learned weights, cheap,
  and it covers both semantic paraphrase (dense) and exact-term matches (sparse).
- **Why RRF rather than a weighted sum of scores?** A cosine similarity and a BM25 score are
  on different scales, and normalising them needs per-corpus tuning that breaks when either
  model changes. RRF uses ranks only, so it needs no tuning and the same function fuses
  multi-query and graph-expansion lists later. The cost is that it ignores how confident each
  leg was: a weak third-place dense match counts the same as a near-perfect one.
- **What does `fetch_k` control, and when does it become the real knob?** How many candidates
  each leg returns before fusion (20). With a reranker, the retriever hands it the fused
  `fetch_k` list instead of `top_k`, so a chunk outside that pool can never be promoted; with a
  source filter, the cut is what makes filtering non-monotone (a competitor removed from one
  leg lets another chunk into the pool).
- **How do you keep re-ingesting cheap?** Content-hash every document; skip unchanged ones,
  replace only the chunks of ones that changed, and remove chunks for documents that
  disappeared from a source that was actually loaded this run.
- **What happens if you point this at a real vector database server instead of an embedded
  one?** Nothing in the retriever or ingest code changes; `SLOP_QDRANT_URL` switches
  `QdrantClient(path=...)` for `QdrantClient(url=...)` behind the same `VectorStore` class.
  Payload indexes are created, the file lock goes away, and several processes can share it.
- **What happens when two processes open the embedded store?** The second gets `StoreLocked`
  with a hint (close the other process, or run a server) instead of a hang or a corrupted
  collection; `open_client` turns Qdrant's "already accessed" `RuntimeError` into it.
- **How would you add a reranker?** Implement the `Reranker` protocol in
  `store/retriever.py` (`rerank(query, candidates) -> candidates`) and pass it to
  `Retriever(..., reranker=...)`; the retriever already fetches `fetch_k` candidates instead
  of `top_k` whenever a reranker is set, specifically so it has a wider pool to re-order.
- **How would you restrict a search to one source, or route by question?** Pass `source=` to
  `search()` (one name or a list, applied as a Qdrant payload `must` filter on both legs), or
  set a `SourceRouter` whose `route(query)` picks the sources when the caller did not. Route
  soft if a model does the routing: fuse the filtered and unfiltered searches rather than
  trusting a hard filter.
- **Why chunk on markdown headers before splitting by size?** Splitting purely by character
  count can cut a chunk in the middle of an unrelated section; header-first splitting keeps
  each chunk inside one logical section and records the heading path as metadata, which is
  also what eval cases and citations display to say where an answer came from, and what the
  embedding sees above the text.
- **What is a chunk id, and why does it include the heading?** The first 12 hex characters of
  a SHA-256 over source, path, heading and text. The same content gets the same id across
  re-ingests, so unchanged chunks are never re-embedded; including the heading is why a
  chunker change that blanks headings re-embeds the whole corpus.
- **How do you tell a retrieval failure from a generation failure in a report?** Retrieval
  metrics (`hit@5`, `MRR`, `recall@5`) are scored on the first retriever call and need no
  judge; `--retrieval-only` runs them alone. A case with `hit@5` of 0 and a confident answer
  is a generation problem on top of a retrieval one; a case with the right page at rank 1 and
  a refusal is the model's.
- **Why is `min_dense_score` not a relevance threshold?** With the default embedder,
  unrelated questions still score 0.6 to 0.7 and relevant ones 0.57 to 0.85, so a cutoff that
  catches the unrelated ones also refuses answerable questions. It catches only clearly empty
  retrieval; grounding is the model's refusal and the topic guard.
- **What stops the vector store from silently returning garbage after you change the
  embedding model?** The collection's metadata records the embedding model name and
  dimension it was built with; a name mismatch raises `StoreMismatch` with a hint to
  re-ingest, a dimension mismatch is caught on the first query vector, and ingest itself
  drops and rebuilds the collection when it detects either.
- **How does the index stay valid when the documentation changes upstream?** Every git source
  is pinned to a commit, so the pages the golden cases point at do not move under them; a
  bump is deliberate and followed by a fetch, an ingest and an eval run to see what moved.
