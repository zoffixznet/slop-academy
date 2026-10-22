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
`docs/exercises/review/solutions/**`), so `slop ask` and the screener cannot hand out a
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
set (`path:L12` for a single line) and the bare path for markdown. `src/slop_academy/evals/runner.py` records
`source:locator` for every retrieved chunk and as the `where` of every citation on the case
row, and the web inspector shows the same, so an answer about the code cites
`src/slop_academy/store/retriever.py:L68-L80` rather than a file. A golden case about the
code points at the qualified name as its heading prefix (`heading: Retriever.search`), which
survives edits to the surrounding file the same way a markdown heading does.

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
Ollama's `/api/embed`, adding a task prefix from `PREFIXES` before every call: for example
`nomic-embed-text` gets `"search_document: "` on the document side and `"search_query: "`
on the query side (see Gotchas). Sparse (BM25-style) vectors come from `FastEmbedBM25`,
which wraps `fastembed`'s `SparseTextEmbedding("Qdrant/bm25")`.

`src/slop_academy/store/qdrant.py` wraps `qdrant_client.QdrantClient`. `open_client()`
either opens an embedded, on-disk store (`QdrantClient(path=settings.qdrant_dir)`) or, when
`SLOP_QDRANT_URL` is set, a real Qdrant server (`QdrantClient(url=..., api_key=...)`) behind
the exact same `VectorStore` class, so the store can move from a laptop to a server without
touching any other code. `VectorStore.ensure()` creates one collection with both a `dense`
vector (cosine distance) and a `sparse` vector (`Modifier.IDF`, so Qdrant applies IDF
weighting at query time). The collection's `metadata` records which embedding model and
dimension it was built with; `check_embedder()` raises `StoreMismatch` if the configured
embedder no longer matches, so switching `SLOP_EMBED_MODEL` after ingesting can't silently
mix incompatible vectors.

### Retrieval

`src/slop_academy/store/retriever.py` is what every engine calls. `Retriever.search()` runs
a dense query and a sparse query against Qdrant (`fetch_k` candidates each, default 20),
then fuses the two rankings with reciprocal rank fusion:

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
(lab 28). Every engine retrieves through this one `Retriever`,
so differences between engines in `slop compare` come from orchestration and guardrails, not
from different data access.

`slop search "<query>"` (`src/slop_academy/cli.py`) prints the ranked chunks with their RRF
score, dense score and rank, dense rank and sparse rank side by side. It's the fastest way
to debug a bad retrieval result: `slop search "how does interrupt work in langgraph"`.

### Ingest

`src/slop_academy/store/ingest.py` makes `slop ingest` idempotent. Documents are keyed by
`(source, path)`; a document whose content hash (`Document.hash`, sha256 of the normalised
text) matches what's already indexed is skipped entirely, a changed document has its old
chunks deleted and replaced, and a document that disappeared from a source that was loaded
this run is removed. If the embedding model or the chunking settings changed since the last
ingest, the whole collection is dropped and rebuilt (`ingest_documents` checks
`store.matches_build`) rather than mixing vector spaces or chunk ids; a rebuild refuses to run
unless every source already in the index is being reloaded.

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
the runtime's client type are the Qdrant-specific pieces it has to move first). **Pinecone** and similar hosted services remove the "run a database"
problem entirely at the cost of a network hop per query and a bill; not a fit for a
local-first tool, but worth naming in an interview as the managed-service point on the same
spectrum.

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

## Questions you should be able to answer

- **Tell me about something you built with RAG.** A CLI study tool that answers questions
  about LangChain, LangGraph, PydanticAI and Google ADK from their real docs, retrieved with
  hybrid dense+sparse search over Qdrant and fused with reciprocal rank fusion, then
  generated with a structured, citation-checked answer.
- **How do you combine dense and sparse retrieval?** Run both searches independently
  (`fetch_k` candidates each), then fuse the two rankings with RRF: each document's score is
  the sum, over the rankings it appears in, of `1 / (k + rank)`. No learned weights, cheap,
  and it covers both semantic paraphrase (dense) and exact-term matches (sparse).
- **How do you keep re-ingesting cheap?** Content-hash every document; skip unchanged ones,
  replace only the chunks of ones that changed, and remove chunks for documents that
  disappeared from a source that was actually loaded this run.
- **What happens if you point this at a real vector database server instead of an embedded
  one?** Nothing in the retriever or ingest code changes; `SLOP_QDRANT_URL` switches
  `QdrantClient(path=...)` for `QdrantClient(url=...)` behind the same `VectorStore` class.
- **How would you add a reranker?** Implement the `Reranker` protocol in
  `store/retriever.py` (`rerank(query, candidates) -> candidates`) and pass it to
  `Retriever(..., reranker=...)`; the retriever already fetches `fetch_k` candidates instead
  of `top_k` whenever a reranker is set, specifically so it has a wider pool to re-order.
- **Why chunk on markdown headers before splitting by size?** Splitting purely by character
  count can cut a chunk in the middle of an unrelated section; header-first splitting keeps
  each chunk inside one logical section and records the heading path as metadata, which is
  also what eval cases and citations display to say where an answer came from.
- **What stops the vector store from silently returning garbage after you change the
  embedding model?** The collection's metadata records the embedding model name and
  dimension it was built with; a mismatch raises `StoreMismatch` with a hint to re-ingest,
  and ingest itself drops and rebuilds the collection when it detects the same mismatch.
