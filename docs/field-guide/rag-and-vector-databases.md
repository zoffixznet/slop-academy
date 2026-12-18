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
`docs/field-guide/**` (its own source), `docs/assets/**`, `docs/first-hour.md` (its sample
answers would outrank the docs) and the solution notes (`docs/labs/solutions/**`,
`docs/exercises/solutions/**`, `docs/exercises/review/solutions/**`,
`docs/exercises/design/solutions/**`), so `./slop ask` and the screener cannot hand out a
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
`./slop search -s repo "<query>"` restricts a search to this source and shows what the code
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
retrieves through this one `Retriever`, so differences between engines in `./slop compare` come
from orchestration and guardrails, not from different data access, and the eval scores
retrieval on the first call's ranking (`RunState.first_retrieval`) before any agent
re-searches or the `langgraph` grader filters.

`./slop search "<query>"` (`src/slop_academy/cli.py`) prints the ranked chunks with their RRF
score, dense score and rank, dense rank and sparse rank side by side. It's the fastest way
to debug a bad retrieval result: `./slop search "how does interrupt work in langgraph"`.

### Ingest

`src/slop_academy/store/ingest.py` makes `./slop ingest` idempotent. Documents are keyed by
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
(`title > heading`) above it, so a short chunk carries its section into the vector. Between
chunking and embedding sits one more stage, off by default: a chunk transform
(`SLOP_CHUNK_TRANSFORM`, the "Chunk context" section below), which can rewrite what the
embedder sees, add nodes beside the chunks or supply the vectors itself.

## Vector index tuning

**The knobs.** An exact nearest-neighbour search compares the query with every vector: perfect
recall, cost linear in the size of the collection. HNSW (hierarchical navigable small world)
builds a layered proximity graph and walks it greedily from the sparse top layer down, so a
query is compared with a few hundred vectors instead of all of them. Three parameters decide
the trade: `m`, the links each node keeps (more links, better recall, more memory, a slower
build); `ef_construct`, the candidate list kept while building (a better graph and a slower
build, no query-time cost); and `hnsw_ef`, the candidate list kept while searching (better
recall, slower queries). In Qdrant the first two are `HnswConfigDiff` on the collection
(`qdrant_client/http/models/models.py:HnswConfigDiff`) and the third is
`SearchParams(hnsw_ef=...)` per query (`qdrant_client/http/models/models.py:SearchParams`,
which also has `exact=True`); the server's defaults are `m=16` and `ef_construct=100`.
`full_scan_threshold` lets the planner skip the graph and scan when a filter leaves few enough
points, and the optimizer's `indexing_threshold`
(`qdrant_client/http/models/models.py:OptimizersConfigDiff`, 20,000 KB by default, about 6,700
vectors of 768 floats) is the size below which a segment gets no index at all and every search
of it is a scan.

Quantization stores a compressed copy of each vector so more of them fit in RAM and each
comparison is cheaper: scalar (`ScalarQuantization`, `int8`, a quarter of float32), product
(`ProductQuantization`, compression from `x4` to `x64`) and binary (`BinaryQuantization`, one
bit per dimension, or one and a half or two, 32 times smaller at one bit). The compressed
vectors pick the candidates; `QuantizationSearchParams`
(`qdrant_client/http/models/models.py:QuantizationSearchParams`) decides whether the original
vectors re-score them (`rescore`) and how many extra candidates to pull first (`oversampling`:
2.0 with a limit of 20 pre-selects 40). Rescoring with oversampling buys back most of the lost
recall at the price of reading the originals, which is cheap only while they are in RAM.
Truncating the embedding itself, which lab 39 measured at 512 and 256 dimensions, is a third
way to shrink the vectors; it changes the model's output rather than the index.

**Why none of it does anything here by default.** The embedded store is exact. `QdrantLocal`
compares the query with every vector in NumPy
(`qdrant_client/local/local_collection.py:LocalCollection.search`), accepts `hnsw_config` and
`quantization_config` when a collection is created and ignores both (the collection info still
reports `m=16`, `ef_construct=100`, no quantization and zero indexed vectors), and warns once
that `search_params` has no effect except `idf`
(`qdrant_client/local/qdrant_local.py:_has_ignored_search_params`). It also warns when a
collection grows past 20,000 points
(`qdrant_client/local/qdrant_local.py:QdrantLocal.LARGE_DATA_THRESHOLD`). Tuning therefore
starts with `make qdrant-up` and `SLOP_QDRANT_URL`: the same `VectorStore` against a server.
`src/slop_academy/store/qdrant.py:IndexParams` carries the settings:
`SLOP_QDRANT_HNSW_M`, `SLOP_QDRANT_HNSW_EF_CONSTRUCT` and `SLOP_QDRANT_QUANTIZATION` become
`hnsw_config` and `quantization_config` in `src/slop_academy/store/qdrant.py:VectorStore.ensure`
when a collection is created, and `SLOP_QDRANT_HNSW_EF` and `SLOP_QDRANT_EXACT` become the
`search_params=` of every query in `src/slop_academy/store/qdrant.py:VectorStore.dense_search`
(left out on the embedded store, which would only warn). `client.update_collection(...)`
changes the creation-time settings on an existing collection (the server's optimizer rebuilds
in the background). [Lab 54](../labs/54-vector-index-tuning.md) measures recall, latency and
memory across them on the real index. Only the dense leg has a graph: the sparse leg is an inverted index, and quantization does
not apply to it.

**The scale question.** The default corpus is about 9,000 chunks (lab 54's index held 8731;
lab 39 counted 8311 before the later pages and labs were added). At 768 float32 values each
that is 27 MB of vectors; `int8` would make it about 7 MB, one-bit binary under 1 MB, and an HNSW graph at
`m=16` adds roughly another megabyte of links. A brute-force pass over 27 MB is a few
milliseconds of a retrieval lab 39 timed at around 120 ms per query. At
this size an approximate index is a solution looking for a problem, and a server may not even
build one: depending on how it splits the points into segments, each segment can sit under
`indexing_threshold` and be scanned. Read `indexed_vectors_count` from
`client.get_collection(...)` before measuring anything. The knobs start to matter at hundreds
of thousands to millions of vectors, or when RAM is the constraint; to practise on them, index
a larger corpus or add synthetic vectors.

**Measuring a configuration.** Three numbers, on the same query vectors (the golden questions,
embedded once):

- **Recall against exact search.** Run each query with `SearchParams(exact=True)`, which is
  the ground truth and needs no labels, and again with the configuration under test, and score
  the overlap at the depth the retriever uses. That depth is `fetch_k` (20), not `top_k`: each
  leg's top 20 goes into fusion, so an index that swaps ranks 4 and 5 costs nothing and one that
  drops rank 3 out of the 20 can cost the answer.
- **Latency.** Warm, many repetitions, p50 and p95, timed at the client against the server.
  The embedding call is the same for every configuration and would swamp the difference in an
  end-to-end timing.
- **Memory.** The collection's resident memory on the server (the container's, or Qdrant's
  telemetry), with the originals, the compressed vectors and the graph placed in RAM or on
  disk as configured (the `memory` field on `HnswConfigDiff` and on each quantization config).

Then the end-to-end check: `./slop eval run --retrieval-only -d golden -x <name>` per
configuration and `./slop eval diff` against the exact run. At this size the expected reading is
"no detectable difference" in `hit@5`, and that is a finding: the index's recall loss is real
in the vector-level numbers and disappears behind fusion and the 20-candidate pool.

**What goes wrong.** Recall measured against the golden labels instead of against exact search
mixes the index's error with the embedder's; the exact run separates them. A rebuild with a
larger `m` is tried before raising `hnsw_ef`, which is free to change per query. Quantization
is kept without checking recall with and without `rescore`; binary quantization is the most
aggressive and depends most on the embedding model. Numbers are taken while the optimizer is
still indexing (`indexed_vectors_count` still rising), which measures a scan. And a restrictive
filter (one small source) cuts the graph's paths: Qdrant's planner falls back to scanning the
matching points when a payload index says they are few, and `payload_m` adds links inside each
payload value, which is the other reason `ensure()` creates the `source` index on a server.
pgvector, which lab 03 swaps in, offers the same trade under other names: `m`,
`ef_construction` and `hnsw.ef_search` for HNSW, or IVFFlat's `lists` and `probes`.

## Multimodal retrieval

**The concept.** Some answers live in pictures: an architecture diagram, a screenshot of a
screen, a chart, a scanned page. Multimodal retrieval makes them findable from a text question,
and three designs cover most systems:

- **Caption, then embed as text.** A vision-language model describes each image at ingest
  time; the description, with the image's alt text and the heading it sits under, is embedded
  by the text embedder into the same index as everything else. One model call per image, once,
  and nothing changes at query time. It retrieves only what the caption says, and a caption
  can be wrong.
- **A shared image-text embedding space.** CLIP- and SigLIP-style models have an image encoder
  and a text encoder trained to place an image near its description, so a text query retrieves
  images directly. Their vectors have their own size and similarity scale, so they go in their
  own named vector and are fused by rank, not by score (the reason RRF fuses dense and sparse
  here). They are strong on what a picture depicts and weak on text inside it: screenshots,
  code, the labels on a diagram.
- **Late interaction over page images.** ColPali-style models embed a page image as many patch
  vectors and score a query by summing each query token's best match (MaxSim), which reads
  layout and the text in the image without OCR. Qdrant stores them as a multivector
  (`qdrant_client/http/models/models.py:MultiVectorConfig` with the comparator
  `qdrant_client/http/models/models.py:MultiVectorComparator.MAX_SIM`). The price is
  storage: hundreds to about a thousand vectors per page instead of one.

OCR is the fourth and narrower option: for a screenshot or a scan the text in the image is the
content, and an OCR engine, or a vision model asked to transcribe, turns it into an ordinary
chunk.

**Where the images are here, and why retrieval cannot see them.** The ingest path is text
only. The manifest's `include` globs pick markdown and code
(`src/slop_academy/corpus/sources.yaml`), `src/slop_academy/corpus/load.py:_read_document`
reads each file as text, and `src/slop_academy/store/embeddings.py:OllamaEncoder` embeds
strings. An image reaches the index only through its markdown reference, so a diagram
contributes its alt text ("Grounding with Search Data Flow" for one of ADK's grounding
diagrams) and nothing else. The ADK docs' sparse checkout brings about 250 image files along
with its pages, and none is indexed. The repository's own screenshots of the web app
(`docs/assets/`, regenerated by `make screenshots`) and the diagrams in the upstream docs are
the natural corpus for a first experiment.

**Fitting it into this pipeline.** The caption design needs no change to the retriever. An
image becomes a `Chunk` whose `path` is the image's path and whose text is the caption plus the
alt text and the heading path of the page that shows it. `ExpectedSource`
(`src/slop_academy/evals/datasets.py:ExpectedSource`) then matches it by path like any page,
and the content hash makes re-captioning incremental, because a regenerated screenshot has new
bytes. The context guard scans captions like any other chunk, which matters: text drawn into an
image is an injection channel, and the caption carries it into the prompt as text. The citation
check verifies a quote against the caption
(`src/slop_academy/guardrails/checks.py:check_citations`), so a cited image proves the caption,
not the pixels. A shared-space or late-interaction design needs more: a second embedder and a
third named vector beside `dense` and `sparse`, searched and fused as one more ranking, which
is what a vector config adds (the next section).

**The VRAM budget.** A 2B to 4B vision-language model in a 4-bit quantization fits the
[5 GB budget](vram-budget.md) on its own, not next to the chat model. Caption at ingest time
with `keep_alive: 0` (the pattern `SafetyClassifier` uses for the guard model), one model at a
time, never per question. An image also costs context: hundreds to thousands of tokens
depending on the vision encoder and the resolution, which is another reason to caption once
rather than hand images to the answering model.

**Measuring it.** Write a question set whose answers exist only in images (which columns the
Compare screen shows, which nodes a diagram connects), each case's expected source the image's
path. The text-only index should miss them; that is the baseline. Run the retrieval-only
comparison on the golden set as well: images now compete for the same 20 candidates, and a
caption that names every word on a busy screenshot can push a text chunk out. Read the captions
before trusting the numbers. A vision model invents labels it cannot read, and a wrong caption
that matches the question retrieves well and answers wrongly. `evals/datasets/multimodal.yaml`
is that question set for the web app's screenshots, and
[lab 56](../labs/56-multimodal-retrieval.md) builds the caption path and measures it.

## Multi-vector and learned sparse retrieval

**The concept.** The hybrid pair represents a chunk twice: a single dense vector, which averages
the whole chunk into one point, and a bag of BM25 term weights, which knows only the exact
tokens. Two families of model keep more. *Late interaction* (ColBERT and its descendants) keeps
one vector per token on both sides and scores a query against a chunk with MaxSim: for each
query token, the largest cosine similarity among the chunk's token vectors, summed over the
query tokens. The chunk is never averaged, so a passage that answers the question in one
sentence and discusses something else in five is scored on the sentence; a question that
hinges on one phrase is scored on the phrase. *Learned sparse retrieval* (SPLADE and its
relatives) keeps the sparse shape and lets a model choose the weights: a BERT-sized encoder
reads the text and emits, over its whole word-piece vocabulary, how much each piece should
count for retrieval, including pieces the text never contains (expansion, which is how
"pausing a graph" can match a chunk about `interrupt`). Both are "learned" where BM25 is
counted, and both are still a vector per chunk in Qdrant, which is what lets them sit beside
the pair as more legs of the same fusion.

**The models that fit a small machine.** `fastembed==0.9.1` ships both families as ONNX
models with no PyTorch. `fastembed/late_interaction/late_interaction_text_embedding.py:LateInteractionTextEmbedding`
offers `answerdotai/answerai-colbert-small-v1` (33M parameters, 96-dimensional token vectors,
about 130 MB) and `colbert-ir/colbertv2.0` (110M, 128 dimensions, about 440 MB); both are
English and truncate at 512 tokens. `fastembed/sparse/sparse_text_embedding.py:SparseTextEmbedding`
offers `prithivida/Splade_PP_en_v1` (BERT-base sized, about 530 MB, English, 512 tokens)
beside the `Qdrant/bm25` the pair already uses. The ColBERT implementation
(`fastembed/late_interaction/colbert.py:Colbert`) inserts a query or document marker token
after `[CLS]`, drops punctuation tokens from documents, L2-normalises every token vector
(`fastembed/late_interaction/colbert.py:Colbert._post_process_onnx_output`) and pads every
query to 32 tokens with `[MASK]`, the query augmentation from the ColBERT paper, so a short
query is not a cheap one; longer queries are kept up to the document limit. The SPLADE
implementation (`fastembed/sparse/splade_pp.py:SpladePP._post_process_onnx_output`) takes
`log(1 + relu(logit))` per vocabulary entry, masks padding and keeps the maximum over the
token positions, so a chunk's vector is one weight per word piece over a 30,522-entry
vocabulary, stored sparse. Everything runs on the CPU by default; the `fastembed-gpu`
distribution swaps in the CUDA build of ONNX Runtime and `cuda=True` on the model puts it on
the card, where its weights plus a workspace count against the [VRAM budget](vram-budget.md)
and `./slop vram` does not see them (measure with `nvidia-smi`).

**How Qdrant stores them.** A multivector is a named dense vector whose `VectorParams` carries
a `qdrant_client/http/models/models.py:MultiVectorConfig` with the comparator
`qdrant_client/http/models/models.py:MultiVectorComparator.MAX_SIM`; a point then holds a list
of vectors under that name and a query is a list of vectors. A learned sparse vector is a
`qdrant_client/http/models/models.py:SparseVectorParams` like BM25's, with one difference that
matters: `qdrant_client/http/models/models.py:Modifier.IDF` must stay off it. BM25 weights are
term frequencies and Qdrant applies IDF at query time; SPLADE's weights already encode how
much a piece matters, and IDF on top counts rarity twice. The embedded store supports both:
`qdrant_client/local/local_collection.py:LocalCollection` keeps each point's token vectors as
NumPy arrays in memory and scores MaxSim with
`qdrant_client/local/multi_distances.py:calculate_multi_distance`, one matrix product per
candidate, and it rejects an empty multivector or an empty sub-vector at write time
(`qdrant_client/local/local_collection.py:validate_multivector`). A server also builds its HNSW
over the token vectors and can keep the originals on disk and quantize them; the embedded
store does none of that and scans.

**What they cost on this corpus.** Measured on a sample of the default corpus (about 9,000
chunks of 1,200 characters with their heading path) on one CPU, one process, so take the
times as rough: the small ColBERT produces about 160 token vectors per chunk (the longest
about 320), 60 KB in float32 against 3 KB for the 768-dimensional dense vector, and encodes a
chunk in about 65 ms, so the whole corpus takes around ten minutes and its multivectors come to
roughly half a gigabyte where the dense vectors are 27 MB. SPLADE++ produces about 140 nonzero
weights per chunk (BM25 about 50) and takes about 280 ms per chunk, around 40 minutes for the
corpus. Queries are cheap on either: 15 to 20 ms to encode, then a scan of the embedded
collection for MaxSim. The embedded store loads every vector into memory when the collection
opens and pickles the points into its `storage.sqlite`, so a half-gigabyte leg is half a
gigabyte of resident memory in every `slop` process that opens the index, and seconds of
start-up. At this scale the question is not whether late interaction can be afforded but
whether it buys anything the pair does not; past a few hundred thousand chunks it is a server,
on-disk multivectors and quantized token vectors, or late interaction as a reranker over a
cheap first stage, which is the common production shape.

**Where the pieces go here.** A *vector config* (`src/slop_academy/store/vectors.py:VectorConfig`)
names the legs a collection stores beyond the pair and which legs a search fuses. Each
`src/slop_academy/store/vectors.py:VectorLeg` is a named vector with its Qdrant parameters
(`params()` returns a `VectorParams`, with a multivector config for a late-interaction leg, or
a `SparseVectorParams`) and an encoder for documents and queries. Configs are registered by
name in `src/slop_academy/store/vectors.py:VECTOR_CONFIGS` and `SLOP_VECTOR_CONFIG` selects one
(`src/slop_academy/store/vectors.py:vector_config`); only `hybrid`, which adds nothing, ships.
The store creates every leg's named vector when the collection is made
(`src/slop_academy/store/qdrant.py:VectorStore.ensure`), writes them with the pair
(`src/slop_academy/store/qdrant.py:VectorStore.upsert`), queries one at a time
(`src/slop_academy/store/qdrant.py:VectorStore.leg_search`) and records the config in the
collection's metadata with its legs, so a search whose config needs a leg the collection
lacks raises `StoreMismatch` (`src/slop_academy/store/qdrant.py:VectorStore.check_vector_config`)
and an ingest under a config with other legs rebuilds, the same rule as a changed embedder; a
collection with more legs than a config queries serves it, so one index built with every leg
serves the configs that fuse subsets of them. `src/slop_academy/store/ingest.py:ingest_documents`
encodes each leg from the same `title > heading` text the embedder sees and times it
separately (`timings["embed:<leg>"]`), since a leg can cost more than the embedder.
`src/slop_academy/store/retriever.py:Retriever._search` queries every leg with `fetch_k`
candidates, fuses the rankings the config names with the same `rrf_fuse`, and records each
leg's rank on `src/slop_academy/schemas.py:RetrievedChunk` (`leg_ranks`), which `./slop search`
prints beside the dense and sparse ranks and the `retrieval` log record times per leg
(`leg_ms`). The dense leg always runs, fused or not, because the refusal floor reads its best
score. `fuse` is what makes "the leg alone" and "the leg instead of BM25" measurable on one
index. [Lab 59](../labs/59-multi-vector-and-learned-sparse-retrieval.md) adds the ColBERT and
SPLADE legs and measures the configurations.

**What goes wrong with small models.** The three ColBERT and SPLADE models above are English
models trained on web passages. Code identifiers become word pieces (`OLLAMA_KV_CACHE_TYPE` is
six or seven of them), which is soft matching where BM25 was exact; SPLADE's expansion adds
pieces the text never had, good for paraphrase and bad for an identifier that must match
exactly. RRF weights every leg the same, so four legs outvote the pair two to one; a leg that
is better alone can still make the fusion worse, and `leg_ranks` on the cases that flipped in
`./slop eval diff` shows which leg put the right chunk outside the `fetch_k` pool. The ONNX
runtime takes every core by default (`threads=` on the model limits it) and fastembed's
`parallel=` starts worker processes that each load the model, so memory grows with the worker
count. A leg that is loaded eagerly loads on every `./slop search`, including ones under a
config that never queries it; load lazily. And the numbers that matter are paired differences
on `golden` and `golden-hard` at the depth the retriever consumes, not a model card's
benchmark: on a corpus this size and this specific, "no measurable gain for twenty times the
index" is a common and legitimate finding.
## Chunk context: contextual retrieval, late chunking and RAPTOR

**The problem.** A chunk is embedded on its own. `src/slop_academy/store/ingest.py:_embed_text`
puts `title > heading` above the text, and that is the whole context the dense and the sparse
vector get: not the page's opening paragraph, not the definitions two sections up, not which
of two frameworks a comparison chunk is about when the heading is "Resuming". Pronouns and bare
references ("the second argument", "this callback") embed as nothing in particular. A count
made when lab 60 was written makes the size of it concrete: 462 documents, about 8,300 chunks
of around 720 characters, the median page about 9,500 characters and 72 pages longer than the
chat model's 8K window (it has grown since). Three published methods restore the context, and
the ingest pipeline has one hook for all three.

**The hook.** `src/slop_academy/store/transform.py:ChunkTransform` is a stage between
chunking and embedding. `src/slop_academy/store/ingest.py:ingest_documents` hands it each new
or changed document with the chunks `chunk_document` cut from it, and indexes what comes
back. Two methods, both no-ops in the base class: `transform(doc, chunks)` returns the chunks
to index (rewritten, with extra nodes, or both), and `embed(doc, chunks, texts)` may return
their dense vectors, or `None` to let the encoder embed `texts` as usual. Three fields on
`src/slop_academy/schemas.py:Chunk` carry the results: `context`, a line `_embed_text` places
between the heading path and the text, so both vectors see it and the citation check never
does; `kind`, `"chunk"` for a piece of the document and anything else for a node the
transform added; and `children`, the ids a node stands for. The transform's `name` is written
into the collection's metadata beside the chunk size (`src/slop_academy/store/qdrant.py:BUILD_DEFAULTS`
says what a collection built before the setting existed is taken to have), so a different
name rebuilds the index and the same name does not: chunk ids come from the text, a context
line is not part of it, and a new prompt under an old name leaves every unchanged document
with its old lines. `SLOP_CHUNK_TRANSFORM` names a factory in `CHUNK_TRANSFORMS` (empty on a
fresh checkout), `src/slop_academy/evals/experiments.py:SETTING_KEYS` records it with every
run so `./slop eval diff` lists it when two runs differ, and the ingest report carries the
transform's name, its model calls and the seconds the stage took.
`tests/test_lab_hooks_60.py:test_synthetic_nodes_are_indexed_beside_the_leaves_and_follow_their_document`
shows the part people get wrong: a node keeps its document's `source`, `path` and
`doc_hash`, so the next ingest deletes and rebuilds it with the document, and a document that
disappears takes its nodes along.

**Contextual retrieval** (Anthropic, 2024). For every chunk, a model is shown the whole
document and the chunk and asked for one or two sentences that situate it; the line is
prepended before embedding and before BM25. Their report puts the top-20 retrieval failure
rate 35% lower with contextual embeddings, 49% lower with contextual BM25 as well, and 67%
lower with a reranker on top, on their benchmarks and with a frontier model writing the lines.
Here the line goes into `Chunk.context`, the transform is `transform()` alone, and the cost is
one chat-model call per chunk with the document in the prompt. The economy their numbers
assume is prompt caching: the document's tokens are paid once per document, not once per
chunk. Ollama gives the same economy for free as long as the requests cooperate: it keeps the
KV cache of the last prompt on each parallel slot and reuses the longest shared prefix, so the
document goes first in the prompt, the instructions and the chunk last, a document's chunks go
through back to back, and nothing else (a `./slop study` session, an eval) talks to the model
in between. The response (`ChatResponse` in the `ollama` package's `_types.py`) reports
`prompt_eval_count` and `prompt_eval_duration`, which
`langchain_ollama/chat_models.py:ChatOllama` passes through in `response_metadata`. The
duration is the evidence of reuse: on a document's second chunk it should be clearly shorter
than on the first. Recent Ollama (0.32.x) reports the full prompt in `prompt_eval_count` even
when the prefix came from the KV cache, so the count is the prompt's size, not the tokens
evaluated. Pages longer than the window get a
window, the first part of the page plus the chunk's own section, and the notes say what was
dropped; a per-request `num_ctx` above the Modelfile's is not the answer, because the KV cache
grows with it and the budget does not.

What a 4B model gets wrong is specific. It restates the chunk instead of situating it, which
adds nothing to the vector and doubles the sparse terms. It names the wrong framework for a
chunk that compares two, and the line then retrieves for the wrong questions with a confident
dense score. It writes "this code" or "the repository" for a chunk of the project's own source
with no clue which module. And it drifts long: a context line longer than its chunk moves the
vector towards the line. A line is a model's claim about a document, text the injection
scanner never saw; the first measurement is thirty lines read against their chunks, before any
metric. With `fastembed==0.9.1`'s BM25 and Qdrant's IDF modifier, a term the line shares with
hundreds of other lines ("LangGraph") weighs little; the sparse gain is in the identifiers a
good line adds (the option name, the class the section is about).

**Late chunking** (Jina AI, 2024) leaves the text alone and changes the vector. The embedder
reads the whole document once and produces one vector per token; each chunk's vector is the
mean over its token span, and those tokens attended to the rest of the document before they
were pooled. No model writes anything, one forward pass per document, and what gets cited is
still the chunk. The requirements are what make it a lab rather than a setting. It needs
token-level output, which Ollama's `/api/embed` does not return, so the encoder runs in
process (`sentence-transformers` returns it with `output_value="token_embeddings"`; in a
dependency group of its own with `"sentence-transformers<6"` and `"transformers<5"`, since
nomic's model code does not load on `transformers` 5). It needs a
window that holds the document: `nomic-embed-text-v1.5` and `jina-embeddings-v2-small-en` take
8,192 tokens, and longer pages are embedded in overlapping windows. Read the trained length
from the config, though: nomic's has `max_trained_positions: 2048` and
`rotary_scaling_factor: null`, so keep windows at or under 2,048 tokens or load it with
`model_kwargs={"rotary_scaling_factor": 2}`. It needs the span map to
be right, and a markdown chunk is not a verbatim slice of the page:
`langchain_text_splitters/markdown.py:MarkdownHeaderTextSplitter` strips every line, drops the
heading and blank lines and joins paragraphs with `"  \n"`, so `str.find` misses any chunk
that crosses a paragraph break, and the span has to be found with the whitespace collapsed
and mapped back. The first check is that a chunk's pooled vector and the same chunk embedded
alone are close (cosine well above 0.8); near zero means an off-by-one, or the
`search_document: ` prefix pooled in. And it needs the same model on the query side: the Ollama
tag and the Hugging Face checkpoint are the same weights in different runtimes (fp16 GGUF
against the checkpoint's precision), and whether the two embed a string to the same place is
measured, not assumed. If they do not, the query encoder is the in-process one too
(`SLOP_EMBED_PROVIDER` with a provider registered in `DENSE_PROVIDERS`), and the collection's
`embed_model` metadata is what refuses the mix. In the hook this is `embed()` alone:
`transform()` returns the chunks unchanged and `embed()` returns the pooled vectors.

**RAPTOR** (Sarthi et al., 2024) adds nodes. Cluster the chunks, summarize each cluster with a
model, embed the summaries, cluster and summarize again until one root remains, and search
all levels at once (the paper's "collapsed tree", which beat walking down from the root). A
question whose answer is spread across a section finds the section's summary. In the hook a
summary is a `Chunk` with `kind` `"summary"`, its `children` set, and the document's `source`,
`path` and `doc_hash`, which is what makes it a synthetic node the ingest keeps in step with
the document. Per document the tree is cheap: the chunks under one heading become a section
summary and the sections a page summary, about 4,600 sections and 488 pages here, minus the
sections that are one chunk long and have nothing to summarize. Across documents it is the
paper's design and the lab's stretch: a Gaussian mixture over a UMAP projection of the leaf
vectors, or k-means, then summaries of clusters that mix pages. Two consequences are easy to
miss. A summary has the page's path but no heading an eval case expects, so a summary at rank
1 scores nothing for `hit@5` until an `src/slop_academy/store/retriever.py:Expander` (lab 28's
hook) swaps its children in or adds them beside it. And an answer that cites a summary quotes a
sentence the documentation never contained: the citation check passes, because the quote is in
the chunk, and a reader following the citation finds nothing. A summary a small model writes
is also generic, and a generic node retrieves for everything, including the questions the
corpus cannot answer; the `hn-` cases of `golden-hard` are where to look for that.

**Measuring it.** All three are index changes, so the comparison is one collection per method
(`SLOP_COLLECTION`) in one data dir and retrieval-only runs on `golden-hard` diffed pairwise,
which need no chat model; then the answers themselves for the method that won, since a better
`recall@5` has to show up as `coverage` to matter. With 63 cases the intervals are wide, and a
method whose interval straddles zero is not promoted. The cost row sits next to the metric row:
model calls, prompt tokens, output tokens and minutes for the `transform` and `embed` phases
from `./slop ingest --json`, and the collection's size. Lab 60 builds all three and reports both
rows.

## Agentic search: file tools instead of an index

**The idea.** One-shot RAG decides what the model sees before the model does anything: embed
the question, take the top chunks, answer. Agentic search turns that around. The model gets
tools to find files by name pattern (glob), search their lines with a regular expression
(grep) and read a range of lines (read), and calls them in a loop until it has enough. Coding
agents work this way: Claude Code ships no embedding index and searches with Glob, Grep and
Read tools, and agent teams that tried both on code benchmarks have reported plain grep
holding its own against embeddings. The case for it is freshness (the files are the truth,
so nothing goes stale), exact matches on identifiers, error strings and setting names that
embed poorly, and no index to build, store and keep in step. The case against is cost and
skill: every step is a model call, every read fills the window, and a vague question gives
the model nothing to grep for. Production systems mostly end up hybrid. The index answers
the vague question cheaply, exact search finds the named thing, and the index has to earn its
upkeep on the first kind.

**What changes in the pipeline.** Retrieval stops being a function call and becomes the
model's own plan, so its quality depends on the model. A 4B model with an 8K window, the
default here, does multi-step search badly: it greps for the question's words, reads the
first hit, and repeats calls it has already made. A larger model plans better and holds more
reads at once. Any comparison you run here is a comparison for this model, and its result
moves with the model. The other change is the unit of evidence. The index hands back chunks
cut at headings; a read hands back whatever line range the model asked for, so citations need
a locator (`path:L12-L40`) rather than a section name. Code chunks already carry one:
`src/slop_academy/schemas.py:Chunk` has `line_start`, `line_end` and a `locator` property.

**The boundary.** A file tool takes a path the model wrote, which makes it an injection and
exfiltration surface like any tool argument. `src/slop_academy/corpus/files.py:CorpusFiles`
is the allow-list. It lists exactly the files ingest reads, using the same manifest, the same
include and exclude globs (`src/slop_academy/corpus/load.py:iter_source_files`) and, in a git
checkout, only files git lists. It addresses them as `<source>/<path>` and refuses absolute
paths, `..`, excluded files and links out of a source, with a message written for the model.
That matches the index file for file, which keeps a comparison fair and the eval honest: the
manifest leaves the eval datasets and the solution notes out on purpose, and a tool rooted at
the checkout would serve the golden set's reference answers to a grep.
`langchain/agents/middleware/file_search.py:FilesystemFileSearchMiddleware`, the file search
LangChain 1.5.2 ships, roots its `glob_search` and `grep_search` at one directory and caps
nothing but file size. Wrap your own tools around the list instead, in plain Python, without
a subprocess that walks the disk.

**Wiring it into an engine.** `src/slop_academy/engines/lc_agent.py:LCAgentEngine` has the
hooks: `extra_tools()` adds tools, `extra_middleware()` adds middleware, and a subclass that
sets `search_index = False` loses `search_docs`, its call limit and the fallback search, and
names its own tools in `src/slop_academy/engines/lc_agent.py:LCAgentEngine.final_step_hint`.
A read becomes citable through `src/slop_academy/corpus/files.py:CorpusFiles.excerpt`, a
`Chunk` with the line range, added to the run with
`src/slop_academy/engines/common.py:RunState.set_retrieved`, which also runs it through the
indirect-injection context guard the search results pass. Two things do not carry over on
their own. The output guard's grounding floor,
`src/slop_academy/guardrails/checks.py:check_support`, refuses an answer when the best dense
score is under `min_dense_score`, and an excerpt has no dense score, so you have to decide
what a file opened by name counts as. And `first_retrieval`, which the report's hit@5 and MRR
score, is the first read in a file-only run, not a ranking.

**Context is the budget.** Every tool result stays in the conversation until the run ends.
Cap each tool's output (matches, characters, lines per read) and say in the output when it was
cut, or the model takes a partial listing for the whole. Number the lines a read returns so the
next read can ask for the right range. Give each file tool its own
`langchain/agents/middleware/tool_call_limit.py:ToolCallLimitMiddleware`, because the agent's
limit of six covers `search_docs` only. When reads pile up, older ones can be cleared out with
`langchain/agents/middleware/context_editing.py:ClearToolUsesEdit` before the window fills,
at the cost of the model forgetting what it already read.

**Measuring it.** Hold the questions and the model fixed and vary the tools: index only,
files only, both. Golden-hard's `hr-` cases are answered only by the repository's code, which
is where exact search should win; the vague, conceptual golden cases are where the index
should. Report coverage and citation validity with paired intervals, plus the cost side:
tool calls, files read, peak input tokens per call, latency, and runs stopped by the
model-call limit. Score recall at the file level: did the run read the expected file?
Expected sources name chunker headings, which an excerpt does not have. Then edit a few files
without re-ingesting and ask about what changed. The share of answers that state the old
value is the index's staleness, measured, and the hybrid arm shows which source the model
trusts when the two disagree. Lab 69 runs all of it.

## Graded relevance, nDCG and choosing a reranker

**Binary against graded.** `hit@k`, `recall@k` and `mrr` (`RetrievalMetrics`) treat a chunk as
relevant or not: it matches an expected source or it does not. Real candidates come in
degrees. One chunk answers the question, another is about the right API but not the asked
part, a third shares the identifiers and nothing else. Graded relevance records that, usually
on a small scale: 0 not relevant, 1 partly relevant (on the topic, or half the answer), 2
answers it (TREC adds a 3 for "key"). Write the rubric down with one example per grade before
labelling, and label blind to which system ranked the chunk. A golden case carries the grades
in `relevance` (`RelevanceLabel` in `src/slop_academy/evals/datasets.py`), matched like
expected sources, and `GoldenCase.grade_of()` looks a chunk up: the most specific label wins,
and `None` means nobody judged it.

**DCG and nDCG.** Discounted cumulative gain (Järvelin and Kekäläinen, 2002) adds up each
result's gain, discounted by its position:

```text
DCG@k  = sum over ranks i = 1..k of  gain(rel_i) / log2(i + 1)
IDCG@k = DCG@k of the ideal order: every judged item for the query, best grade first
nDCG@k = DCG@k / IDCG@k        (0 to 1; define it for IDCG = 0: score 0, or drop the query)
```

`gain(rel) = rel` is the linear form (`trec_eval`'s); `gain(rel) = 2^rel - 1` is the
exponential form from web search (Burges et al., 2005), which weighs a 2 three times a 1
instead of twice. Both are standard, they give different numbers, and a report names the one
it used. The rank 1 discount is `log2(2) = 1`, so the top result counts in full. Worked
example with linear gains: a query with four judged relevant chunks (2, 2, 2, 1) whose top 5
comes back graded `[0, 2, 1, 0, 2]`:

- DCG@5 = 0 + 2/1.585 + 1/2 + 0 + 2/2.585 = 2.536
- IDCG@5 = 2/1 + 2/1.585 + 2/2 + 1/2.322 = 4.693 (the third 2 was never retrieved)
- nDCG@5 = 0.54

Computing IDCG from the retrieved list instead (`[2, 2, 1, 0, 0]`, 3.762) gives 0.674, and a
run that returns only partly relevant chunks in a good order would score 1.0. The ideal comes
from the labels, never from the run.

**What it sees that MRR does not.** MRR scores the first relevant result and nothing after it;
recall@k counts what is in the top k and ignores the order; nDCG scores the whole top k by
grade and position. Take "relevant" for MRR as grade 2 and the example above (MRR 0.5,
nDCG@5 0.54). A reranker that returns `[1, 2, 2, 0, 0]` leaves MRR at 0.5 and lifts nDCG@5 to
0.695: both answering chunks are now in the top 3. One that returns `[2, 0, 0, 1, 0]` doubles
MRR to 1.0 and lowers nDCG@5 to 0.518: it found one answer first and lost the other. The
cases where the two metrics move in opposite directions are the ones to read, because they
say what the change does. For a RAG prompt that holds the top 5, nDCG@5 is closer to "how good
is the context the model gets"; MRR is closer to "how soon is there something usable".

**Units, duplicates and the ideal.** The retriever returns chunks; labels name files or
sections, so three chunks of one grade 2 section all match. Decide whether each counts.
Counting every chunk rewards a ranking that fills the top 5 with one section, which wastes the
prompt; counting a label once (its first chunk earns the gain, later ones earn 0) matches what
the model gains. The ideal has to use the same unit: one entry per label if each counts once,
one per chunk if each chunk does. Mixing them gives nDCG above 1 or a ceiling below it.

**Unjudged results and pooling.** nDCG scores an unjudged chunk as 0. Label only the
baseline's top 10 and a new reranker that brings up a relevant chunk nobody saw is penalised
for it. TREC's answer is pooling: label the union of the top k from every system being
compared, then score each system against that pool. Report the judged fraction of each run's
top k next to its nDCG. A run with unjudged results in its top k usually scores too low, but
not always: judging one of them relevant adds its gain to the run but can also raise the ideal, so
the score is not a strict lower bound. Scoring condensed lists (drop the unjudged results,
then score) is the alternative, biased the other way. Adding a system after labelling means
labelling its new candidates too.

**Intervals.** nDCG is per query, bounded between 0 and 1, and usually skewed, so bootstrap
it over queries and pair two systems on the same queries (`./slop eval diff` does both for any
score a run records). At 30 labelled questions, expect paired intervals several hundredths
wide: a difference of 0.02 on that set is noise, and a single bad label moves a query's score
by more than that.

**Choosing a small reranker.** Three families, by cost:

| family | examples (licence) | cost to run |
| --- | --- | --- |
| small BERT cross-encoders | `ms-marco-MiniLM-L-6-v2` and `-L-12-v2` (Apache 2.0) | about 23M to 33M parameters, milliseconds per pair on a CPU |
| base and multilingual cross-encoders | `bge-reranker-base` (MIT), `bge-reranker-v2-m3` (Apache 2.0), `jina-reranker-v2-base-multilingual` (CC BY-NC 4.0) | 0.3B to 0.6B, tens of milliseconds per pair on a CPU |
| rerankers built on a small decoder LM | `Qwen3-Reranker-0.6B` (Apache 2.0), `mxbai-rerank-base-v2` (Apache 2.0), `jina-reranker-v3` (CC BY-NC 4.0) | 0.5B to 0.6B and up, a GPU in practice: about 1.2 GB of fp16 weights plus activations that grow with candidates times length |

The decoder-based ones score a pair from the model's "yes" against "no" logits after a fixed
prompt that can include an instruction ("judge whether this passage answers a question about
a Python framework"); that instruction is a tuning knob the cross-encoders do not have.
fastembed (`fastembed.rerank.cross_encoder.TextCrossEncoder`) runs the first two families as
ONNX on the CPU with no torch; the decoder rerankers need the model card's loading code
(transformers or sentence-transformers) in an environment of their own, or a server that
offers a rerank endpoint. Measure rerank latency per query, not per pair, with the candidate
count you will use (`fetch_k`), and peak memory: `nvidia-smi` while it runs or
`torch.cuda.max_memory_allocated()` for the GPU, the process's peak RSS for the CPU. A
retrieval-only run records each search's time as `latency_s`, the rerank included; warm the
model first, because the first query pays for loading it.

**The licence check.** "Open weights" says the weights can be downloaded, not what you may do
with them. Several strong rerankers are licensed for non-commercial use only (CC BY-NC 4.0),
which rules them out of a product unless the vendor sells a separate licence. For every model
you might ship, record: the model id and the revision (commit) you tested, the licence and
where you read it (the model card's `license` field, the repository's LICENSE file, and any
library's model list, which can lag the card), the base model's licence (a fine-tune inherits
its terms), and the training data's terms. MS MARCO, which many rerankers are trained on, was
released for non-commercial research; whether that reaches weights published under Apache
2.0 is a question for counsel, so write it down rather than decide it. The [supply chain
page](supply-chain-and-governance.md#model-artifacts-formats-digests-and-licences) covers
licences for every model the course runs.

## Design trade-offs and alternatives

**Qdrant, embedded vs. server.** `QdrantClient(path=...)` gives a real vector database with
no server process to run, which is right for a single-user local tool, but it takes an
exclusive file lock: a second process trying to open the same directory gets a `StoreLocked`
error instead of a traceback (`open_client`'s `RuntimeError` handling). That's deliberate:
running `./slop search` while `./slop ingest` is writing should fail clearly, not hang or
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
  guard, not by a similarity cutoff. Re-check with `./slop search` after switching embedders.
- **Payload indexes only matter on a server.** `VectorStore._index_payload` creates keyword
  indexes on `source`/`path`/`doc_hash`, but only when the client isn't `QdrantLocal`
  (embedded mode scans instead), so a purely local setup never needs them.
- **Two processes, one embedded store.** Opening the same on-disk Qdrant directory twice
  (an eval run started while `./slop study` is still open) raises `StoreLocked` rather than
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
  entries; the cache outlives a re-pointed tag in a long-running `./slop serve`; and a warm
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

- **Start with the ranks, not the answer.** `./slop search "<the question>"` prints, per hit,
  the RRF score, the dense score and `(dense#N sparse#M)`. `sparse#-` on an identifier query
  means the sparse leg returned nothing; a hit with `dense#2 sparse#18` is a paraphrase match
  the keywords did not support; the expected page absent from both legs' top 20 (`-k 20`) is
  a chunking or embedding problem, not a fusion problem. `-s <source>` isolates one source,
  `--full` prints whole chunks, `--json | jq '.[0].chunk.path'` scripts it.
- **The log record.** Every search writes a `retrieval` event (`query`, `k`, `source`, `hits`,
  `top` ids, `top_dense`, `ms`) through
  `src/slop_academy/store/retriever.py:Retriever._search`; `./slop ingest` writes `ingest`
  (added, updated, unchanged, removed, `chunks_written` and the `seconds` spent comparing,
  embedding and writing) and one `embed.documents` (`count`, the chunks embedded) for the run's
  new and changed chunks. They go to `logs/slop.log` under the data dir and to the terminal
  with `./slop --debug`. `./slop ingest --json` prints the whole report, including `timings`:
  seconds per phase (`load`, `compare`, `embed`, `write`), which says whether a slow ingest is
  the embedder or the store.
- **The span.** `Retriever.search` opens a `retrieval` span with `k`, `source`, `queries`,
  `expanded`, `hits`, `chunk_ids` and `top_dense`; it sits under `engine.answer` next to
  `guard.context`, not under the engine's own retrieve node (the walkthroughs explain why).
  `scripts/capture_trace.py` prints the tree without a collector; `SLOP_TRACING=phoenix` sends
  it to Phoenix.
- **The eval columns.** `./slop eval run --retrieval-only -d golden-hard -x <name>` scores only
  the first retriever call (`hit@5`, `MRR`, `recall@5`) without a chat model, and every engine
  shares that call, so a retrieval win transfers to all five; `./slop eval diff <a> <b>` pairs
  the numbers with intervals. On a report, `.cases[] | select(.scores["hit@5"]==0) | .id`
  lists the misses and each row's `retrieved` holds the `source:locator` list the engine saw.
- **The store itself.** `./slop doctor` (`src/slop_academy/doctor.py:_store_check`) reports
  whether the collection exists and how many chunks it holds, and its `index embedder` check
  (`src/slop_academy/doctor.py:_index_embedder_check`) names the embedder and vector size the
  index was built with and fails when `SLOP_EMBED_MODEL` no longer matches; the full build
  record is `VectorStore.meta()` (`embed_model`, `dim`, `chunk_size` and `chunk_overlap`). The
  three store errors each carry their fix: `StoreNotBuilt` (run `./slop ingest`), `StoreLocked`
  (close the other process or use a server), `StoreMismatch` (`rebuild_hint()`: keep the old
  index and build one per model in its own data dir, rebuild in place with `./slop ingest`, or
  set `SLOP_EMBED_MODEL` back).
- **A chunk boundary.** Run `chunk_document()` on one document from a Python one-liner
  (exercise 07 shows the shape) to see how a page splits and what each piece's heading is;
  `tests/test_property_chunker.py` records the two known losses (section tails and
  all-short-method classes under `MIN_CHUNK_CHARS`) as expected failures.
- **What an answer actually cited.** `./slop ask --json` carries `retrieved` and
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
  pointing at the same pages; a bump is a deliberate step (`./slop corpus fetch`, `./slop ingest`,
  `./slop eval run`, compare) rather than a nightly pull. Ingest is idempotent per document hash,
  so a re-run after a small docs change re-embeds only what changed.
- **Cost per search.** Hybrid retrieval is one embedding call and two Qdrant queries. Each hook
  adds to that on every search, including every `search_docs` call an agentic engine makes,
  not once per question: a reranker adds a cross-encoder pass over `fetch_k` candidates (lab
  02), a query transform adds a model call and one search per query (lab 23), an LLM source
  router adds a chat call per tool call (lab 24), and a semantic cache adds an embedding call
  on every miss (lab 27 measured 33 ms locally, which a hosted embedding API turns into a
  network round trip).
- **Concurrency.** The embedded store serves one process; an eval run beside `./slop serve`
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
  cheap alerts. Retrieval metrics come from `./slop eval run --retrieval-only`, which needs no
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
- **What is nDCG@k, and where does its denominator come from?** The discounted cumulative
  gain of the top k (each result's gain, `rel` or `2^rel - 1`, divided by `log2(rank + 1)`),
  divided by the same sum for the ideal order of every judged item for the query. The ideal
  comes from the labels, not from the run: computed from the retrieved list, a run that
  missed the best chunk can still score 1.0.
- **When do nDCG and MRR disagree, and which do you trust?** MRR scores only the first
  relevant result; nDCG scores the grades and positions of the whole top k. A reranker that
  puts one answering chunk first and pushes a second one out raises MRR and can lower nDCG.
  Trust neither alone: read the cases where they move apart, and pick the metric that matches
  how the results are used (a prompt that holds five chunks is closer to nDCG@5).
- **You labelled the baseline's top 10 and a new reranker scores worse on nDCG. What do you
  check first?** How much of its top 10 is unjudged. nDCG counts an unjudged chunk as 0, so a
  system that surfaces chunks nobody labelled is penalised; label the pooled top k of every
  system compared, and report the judged fraction next to each score.
- **A reranker on the Hugging Face hub is "open". Can you ship it?** Not until you have read
  its licence: several strong rerankers are CC BY-NC 4.0, non-commercial only. Record the
  revision, the licence from the card and the LICENSE file, the base model's terms and the
  training data's terms.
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
- **How do HNSW's parameters trade recall, latency and memory?** `m` is the links per node
  (recall and memory, paid at build time), `ef_construct` the candidate list while building
  (graph quality and build time) and `hnsw_ef` the candidate list while searching (recall and
  query latency, changeable per query). Raise `hnsw_ef` first, because a larger `m` means a
  rebuild.
- **Why does tuning HNSW change nothing on the embedded store?** Qdrant's local mode is a
  brute-force NumPy search: it accepts `hnsw_config` and `quantization_config` and ignores
  them, warns that `search_params` has no effect, and is exact by construction. The knobs only
  exist against a server, which `SLOP_QDRANT_URL` switches to without other code changes.
- **How do you measure an approximate index's recall without labelled data?** Use exact search
  as the ground truth: run each query with `SearchParams(exact=True)` and with the
  configuration under test, and score the overlap at the depth the retriever actually consumes,
  here `fetch_k` (20) per leg, then confirm end to end with a retrieval-only eval diff.
- **What does vector quantization trade, and how do you get the recall back?** Memory and
  comparison cost against precision: `int8` is four times smaller, one-bit binary 32 times.
  Oversampling pulls extra candidates with the compressed vectors and rescoring re-ranks them
  with the originals, which recovers most of the loss as long as the originals are in RAM.
- **At what scale does index tuning matter for this project?** Not at the default corpus: about
  9,000 vectors of 768 floats are 27 MB, a scan of them takes milliseconds, and a server may
  not even build an index below its `indexing_threshold`. It matters at hundreds of thousands
  to millions of vectors, or when RAM rather than latency is the limit.
- **How would you make diagrams and screenshots retrievable from a text question?** Caption
  each image with a vision model at ingest time and index the caption as a chunk whose path is
  the image (cheapest, fits the existing retriever); or add a CLIP-style image vector fused by
  rank; or embed page images with a late-interaction model stored as a multivector; or OCR the
  text out of screenshots.
- **What does a cited image prove when it was retrieved through its caption?** That the caption
  says what the quote says, nothing more: the citation check compares the quote with the
  caption's text, so a vision model's invented label passes every check. Captions need reading
  before the numbers are trusted, and text inside images needs the same injection scan as any
  chunk.
- **What does late interaction keep that a single embedding loses, and what does it cost?**
  One vector per token instead of one per chunk, scored by MaxSim (each query token's best
  match among the chunk's tokens, summed), so a chunk is scored on the sentence that answers
  rather than on its average. The index grows with the token count: about 160 vectors of 96
  floats per chunk with the small ColBERT here, 60 KB against 3 KB, half a gigabyte for the
  corpus, all of it resident in the embedded store, and a scan of it per query.
- **Why must the IDF modifier stay off a SPLADE vector?** BM25's weights are term frequencies
  and Qdrant's `Modifier.IDF` supplies the rarity term at query time. SPLADE's weights come
  out of the model with the importance of each word piece already in them (and pieces the
  text never had, from expansion); IDF on top counts rarity twice and skews the ranking toward
  rare pieces.
- **How do you add a new kind of vector to the collection here?** Implement `VectorLeg`
  (`params()` with the Qdrant vector or sparse parameters, `encode_documents()` and
  `encode_query()`), put it in a `VectorConfig` registered in `VECTOR_CONFIGS` with the legs
  `fuse` should take, and select it with `SLOP_VECTOR_CONFIG`. The store creates and writes
  the named vector, ingest encodes and times it, the retriever queries it and fuses its rank,
  and the collection records the config so a mismatch is refused.
- **A ColBERT leg scores better alone and worse fused with the pair. What happened?** RRF
  weights every leg equally and only sees each leg's top `fetch_k`. A leg whose top few are
  right but whose next fifteen are noise lifts wrong chunks that the other legs then
  outvote the right one with, or the pair's agreement on a near miss outweighs the leg's
  lone first place. `leg_ranks` on the flipped cases shows which; the fixes are a smaller
  `fuse` set, a larger pool, or the leg as a reranker over the pair's candidates instead.
- **A chunk says "the second argument is the value the model returned" and nothing else. Name
  three ways to give it its document back, and what each costs at ingest and at query time.**
  Contextual retrieval: a model writes a line of context per chunk, embedded above the text in
  both vectors; one model call per chunk at ingest (with the document prefix reused), nothing at
  query time. Late chunking: a long-context embedder reads the whole document and each chunk's
  vector is pooled from its token span; one forward pass per document at ingest, and the same
  in-process model on the query side. RAPTOR: summaries of sections, pages or clusters indexed
  beside the chunks; one model call per node at ingest, and at query time something to turn a
  summary hit into the chunks it stands for.
- **Why is the chunk transform's name part of the collection's build settings, and what would
  go wrong without it?** Chunk ids are hashed from the text, and a context line is not part of
  the text, so a new prompt under the old name leaves every unchanged document with its old
  lines; the name in the metadata is what makes a changed prompt rebuild the index, and a
  collection built before the setting existed counts as `none`.
- **Where does the context line go, and what does the citation check see?** Into
  `Chunk.context`, which `_embed_text` places between the heading path and the text before
  either encoder runs; the stored `text` is unchanged, so a citation still quotes the document
  and the line, a model's claim the injection scanner never saw, can never be quoted.
- **What makes late chunking work with a local setup, and what is the first thing to check?**
  Token-level embeddings, which Ollama's `/api/embed` does not return, so the embedder runs in
  process and the same model serves the query side; the first check is that a chunk's pooled
  vector and the same chunk embedded alone are close, and the second that the in-process model
  and the Ollama tag embed one string to the same place before their vectors are mixed.
- **A RAPTOR summary is at rank 1 for a question whose answer is in two of its children. What
  do the retrieval metrics say, and what does a user see?** Nothing for `hit@5` or `recall@5`,
  because the node has the page's path but no heading the case expects, until an expander
  swaps the children in; and if the answer cites the summary, the citation check passes while
  the reader finds a sentence the documentation never contained.
- **When does agentic search beat an index, and when does the index earn its upkeep?** File
  tools (glob, grep, read in a loop) win on exact strings an embedding blurs (identifiers,
  setting names, error messages) and on freshness, because they read the files as they are
  now. The index wins on vague or conceptual questions that give the model nothing to grep for,
  and it costs one search instead of several model calls and reads. The answer depends on the
  model as much as on the corpus: a small model with an 8K window plans searches badly and fills
  its context fast, so measure the three arms (index, files, both) on the same questions,
  including the cost per question, before choosing.
- **What has to be true of a file tool before you give it to an agent?** It reads only an
  allow-list (here the files ingest indexes, so the eval datasets and solution notes stay out),
  refuses `..`, absolute paths and links out of the root with a reason the model can act on,
  caps what it returns and says when it cut, numbers lines so a read can be cited as
  `path:Lstart-Lend`, passes what it read through the same injection guard as search results,
  and has its own call limit.
