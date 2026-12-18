# Document processing: from PDFs and web pages to chunks that retrieve

## The concept

Retrieval can only find what extraction kept. Before a chunker or an embedder sees a document,
something has to turn the file into text with its structure intact: where the sections start,
which lines are a table and what its header row is, which text is navigation or a page footer,
what order a person would read the page in. Every stage of that pipeline can lose information
without raising an error, and the loss shows up much later as a retrieval miss nobody can
explain.

The stages, in order:

1. **Acquire** the file and record where it came from (source, path, URL, licence, version).
2. **Detect** the format and the text encoding.
3. **Extract** text along with the structure: headings, lists, tables, code blocks, page
   numbers, reading order.
4. **Normalise**: one markup dialect, one Unicode form, consistent whitespace, toolchain
   syntax removed.
5. **Clean**: drop boilerplate (navigation, cookie banners, running headers and footers).
6. **Deduplicate** documents and chunks.
7. **Chunk** along the structure that survived, with a fallback for when it did not.
8. **Attach metadata** for filtering and for citations (heading path, line range, page).

How hard extraction is depends on the format:

- **Markdown, reStructuredText, source code.** The structure is in the text itself. The only
  work is removing toolchain syntax (MDX components, MkDocs tabs, include directives).
- **HTML.** The structure is in the tags, mixed with everything that is not content: menus,
  sidebars, scripts, styles, hidden elements, tracking markup. Boilerplate removal (the
  readability family of algorithms, `trafilatura`) keeps the main text; converting what is
  left to Markdown keeps headings and tables as structure a chunker can use. Text in elements
  a browser never shows (`display: none`, `aria-hidden`, `alt` attributes) is still text to an
  extractor.
- **PDF.** A PDF describes where to paint glyphs on a page. It has no paragraphs, no reading
  order, no tables and no headings, only positioned characters and lines. Text extraction
  libraries (`pypdf`, `pdfminer.six`, PyMuPDF) rebuild lines and words from coordinates, which
  goes wrong on multi-column layouts (columns interleaved line by line), running headers and
  footers (repeated on every page, in the middle of a sentence that crosses a page break),
  hyphenated line ends ("retrie-" and "val"), ligature glyphs ("ﬁ" for "fi"), and fonts
  without a Unicode map (the text layer decodes to symbols). Layout-aware parsers (`pdfplumber`
  for tables, Docling, Marker, Unstructured, GROBID for papers) detect regions such as title,
  paragraph, table, figure and caption, and the order to read them in, often with a small
  vision model trained on page layouts.
- **Scanned pages and images.** There is no text layer at all, so the text has to come from
  OCR (Tesseract, PaddleOCR, docTR) or a vision-language model that transcribes a page image
  to Markdown. OCR quality depends on resolution (around 300 dpi is the usual target), skew
  and contrast. Its errors are systematic: "rn" read as "m", "l" as "1", "O" as "0". Plain OCR
  returns lines of text without structure unless a layout step runs first.
- **Tables** are hard in every format. A table row means something only together with its
  header row; split the two apart and the row becomes a list of numbers. The usual
  representations are a Markdown table kept whole in one chunk, each row serialised with its
  headers ("Model: X; Context: 8K; Licence: MIT"), the table stored whole with a short
  generated description that gets embedded in its place, or the table loaded into a database
  and answered with SQL.

**Deduplication** works at three levels. Exact duplicates share a hash of their normalised
text. Near duplicates (a page mirrored with one paragraph changed, the same boilerplate with a
different date) need a similarity measure: MinHash with locality-sensitive hashing over word
shingles, or SimHash, both cheap enough for millions of documents. Semantic duplicates (the
same fact in different words) need embeddings and are usually left alone at ingest and handled
at retrieval time, by preferring diverse results (maximal marginal relevance). It also matters
where duplicates are removed. Before chunking, a document either stays or goes. After chunking,
a one-word difference early in a page moves every later chunk boundary, so two nearly identical
pages can share almost no identical chunks.

**Chunking that survives bad extraction** means preferring structure when the parse can be
trusted and falling back to something safe when it cannot. Split on headings when there are
headings, on definitions when the code parses, and on blank lines and size when nothing else
holds. Put the document title and heading path into the text that gets embedded, so a short or
badly extracted chunk still carries its context. Drop fragments too short to mean anything,
keep provenance (path, line range, page) so a citation can be checked, and never let a chunk
depend on whitespace an extractor may have rewritten.

## Where this repo uses it

The corpus is text-first on purpose: upstream framework documentation in Markdown, MDX and
MkDocs flavours, plus this repository's own docs and Python source. No PDF, HTML or OCR path
ships, so everything above about those formats is what an extension has to add. The pipeline
that does exist is a small, complete example of the stages.

**Acquire.** `src/slop_academy/corpus/sources.yaml` lists each source with its repository, a
pinned commit, a licence, the paths to fetch and include and exclude globs;
`src/slop_academy/corpus/manifest.py:Source` validates an entry and
`src/slop_academy/corpus/manifest.py:Source.url_for` derives the public URL a citation links
to. `src/slop_academy/corpus/fetch.py:fetch_source` makes a sparse, shallow checkout at the
pinned commit, so a page changes only when someone bumps the ref. `SLOP_CORPUS_MANIFEST` points
at a different manifest. A local source that is a git checkout is listed through git
(`src/slop_academy/corpus/load.py:git_listed_files`), so data directories, virtualenvs and
caches never become documents.

**Detect and normalise.** `src/slop_academy/corpus/manifest.py:Source` has a `format` field
(`markdown`, `mkdocs`, `mintlify` or `auto`), and
`src/slop_academy/corpus/load.py:file_format` resolves `auto` by file extension.
`src/slop_academy/corpus/load.py:normalise` splits YAML front matter
(`src/slop_academy/corpus/load.py:split_frontmatter`), runs the toolchain cleaner, and collapses
runs of blank lines. The two cleaners are this repository's version of HTML boilerplate removal:
`src/slop_academy/corpus/load.py:clean_mintlify` keeps the Python half of a Mintlify page, drops
the JavaScript half and strips JSX component lines and import lines, and
`src/slop_academy/corpus/load.py:clean_mkdocs` keeps Python tabs, drops other language tabs,
unwraps admonitions into a labelled paragraph and removes snippet includes.
`src/slop_academy/corpus/load.py:_read_document` reads each file without a registered
extractor as UTF-8 with `errors="replace"` and drops any document whose body is under 40 characters. Python and other
`text` files skip normalisation entirely, so their line numbers stay those of the file.

**Chunk.** `src/slop_academy/corpus/chunk.py:chunk_document` picks a chunker by file type:

- `src/slop_academy/corpus/chunk.py:chunk_markdown` splits on `#`, `##` and `###` headings
  first (LangChain's `MarkdownHeaderTextSplitter`), records the heading path as
  `H1 > H2 > H3`, then cuts each section to `SLOP_CHUNK_SIZE` (1200 characters) with
  `SLOP_CHUNK_OVERLAP` (150) using the Markdown separators of `RecursiveCharacterTextSplitter`.
  Pieces under `src/slop_academy/corpus/chunk.py:MIN_CHUNK_CHARS` (60 characters) are dropped.
- `src/slop_academy/corpus/chunk.py:chunk_python` parses the file with `ast` and makes one
  chunk per top-level definition, a header plus one chunk per method for a long class, and
  line windows for anything still oversized. Each chunk carries its line range.
- `src/slop_academy/corpus/chunk.py:chunk_text` cuts whole lines into windows of at most the
  chunk size, preferring to break after a blank line
  (`src/slop_academy/corpus/chunk.py:_line_windows`), with no overlap and with line ranges.

The fallback is the pattern to copy for bad extraction: when `ast.parse` raises
`SyntaxError`, `chunk_python` hands the file to `chunk_text`, so a file that does not parse
still lands in the index as line windows rather than disappearing.
`src/slop_academy/corpus/chunk.py:source_lines` numbers lines the way Python and editors do
(`str.splitlines` would also break at form feeds and Unicode line separators and shift every
range after one).

**Provenance.** `src/slop_academy/corpus/chunk.py:chunk_id` hashes source, path, heading and
text, so the same content always gets the same id. `src/slop_academy/schemas.py:Chunk` carries
`line_start` and `line_end` for code and text, and `src/slop_academy/schemas.py:Chunk.locator`
renders them as `path:L12-L40`; Markdown chunks carry the heading path instead.
`src/slop_academy/corpus/load.py:Document.hash` is the content hash ingest compares to decide
what to re-embed.

**What gets embedded.** `src/slop_academy/store/ingest.py:_embed_text` puts
`title > heading` in front of the chunk text before the dense and sparse encoders see it, which
is what lets a short chunk from an "Installation" section match a question that names the
framework, though the chunk itself never does.

**Ingest.** `src/slop_academy/store/ingest.py:ingest_documents` skips documents whose hash has
not changed, replaces the chunks of changed ones, and removes those that disappeared. Chunk ids
depend on the chunking settings, so a change of `SLOP_CHUNK_SIZE` or `SLOP_CHUNK_OVERLAP`
rebuilds the whole collection (`src/slop_academy/store/qdrant.py:VectorStore.matches_build`)
instead of leaving a mix of old and new chunks behind.

**Deduplication.** Inside one document, `chunk_document` collapses chunks with the same id
(repeated boilerplate becomes one chunk). Across documents there is none: the same text at two
paths gives two chunks with different ids. At query time
`src/slop_academy/store/retriever.py:fuse_results` and
`src/slop_academy/engines/lc_agent.py:_merge_retrieved` merge hits by chunk id only, so two
copies of one paragraph can take two of the five slots.

**Untrusted text.** Whatever extraction produced is what the model reads, so
`src/slop_academy/guardrails/checks.py:check_context_injection` scans every retrieved chunk
before generation, and `src/slop_academy/text.py:strip_controls` removes terminal control
characters before a chunk is printed. A new extractor that keeps hidden HTML text or a PDF's
invisible text layer feeds this guard text that no human reader of the page ever saw.

**What it looks like on the real corpus.** On the three upstream sources at the commits pinned
when this page was written (`./slop corpus list`), default settings turn 251 pages into 4,928
chunks. 72 of those pages contain Markdown tables; 237 chunks carry table rows, and 48 of those
continue a table without its header row, because the size splitter cut a long table between
rows. 11 chunk texts appear in more than one document (setup steps repeated across pages,
pages mirrored between the LangChain and LangGraph sections). Exact chunk matching undercounts
mirrors: 94% of the five-word shingles of the
shorter `deploy.mdx` also appear in the longer one, yet only 2 of its 4 chunks match a chunk of
the other page exactly.

**Tests.** `tests/test_corpus.py:test_mintlify_keeps_python_drops_js_and_jsx` and
`tests/test_corpus.py:test_mkdocs_tabs_and_admonitions` pin the cleaners;
`tests/test_corpus.py:test_unparseable_python_and_plain_text_fall_back_to_line_windows` pins
the fallback; the property tests in `tests/test_property_chunker.py`
(`tests/test_property_chunker.py:test_line_windows_partition_the_lines`,
`tests/test_property_chunker.py:test_markdown_chunks_carry_the_heading_of_their_words`,
`tests/test_property_chunker.py:test_chunk_ids_are_stable_unique_and_content_derived`) state
what must hold for any input, not just the fixtures.

### What the labs add

[Lab 01](../labs/01-tune-chunking-and-recall.md) measures chunk size and overlap against
retrieval recall, and is the template for measuring any extraction change: change one thing,
re-ingest into its own data directory, compare named runs.
[Lab 25](../labs/25-long-context-versus-rag.md) uses
`src/slop_academy/corpus/load.py:load_document` to put whole documents in the prompt, which
sidesteps chunking and shows what it costs. [Lab 40](../labs/40-incremental-git-aware-indexing.md)
works on the ingest side (what changed, renames, deletes, staleness), and
[lab 42](../labs/42-span-level-citations.md) on provenance: citing a span inside a chunk rather
than the chunk. [Lab 24](../labs/24-metadata-filters-and-source-routing.md) uses the metadata
chunks carry, and [lab 06](../labs/06-indirect-injection-defense.md) treats ingested text as
hostile. Exercise 07 (a chunker change that lost every heading) and exercise 16 (decorators cut
off their functions) are bugs in this pipeline to find from the symptoms.
[Lab 49](../labs/49-documents-beyond-markdown.md) is the one that adds formats: PDFs with
columns and tables, HTML tables, a scanned page and duplicated pages, ingested from a bundled
sample set and measured on its own question set (`evals/datasets/documents.yaml`).

Adding a format means four small changes: a new value for the `format` field of
`src/slop_academy/corpus/manifest.py:Source`, a branch in
`src/slop_academy/corpus/load.py:file_format`, a reader that produces Markdown text from the
file, and nothing in the chunker if the reader emits headings and pipe tables, which
`chunk_markdown` already handles. The reader goes in `src/slop_academy/corpus/load.py:EXTRACTORS`,
a registry keyed by file suffix that ships empty: an extractor gets the file's path and returns
Markdown text, so PDFs and images never go through the UTF-8 read, and a document it produced is
chunked by heading like Markdown.
Without one, files with a suffix in `src/slop_academy/corpus/load.py:BINARY_SUFFIXES` are
skipped with a `corpus.skip` log record.
Converting every format to Markdown first is what keeps one chunker and one set of tests.

## Trade-offs and alternatives

- **Text-layer extraction, layout models or a vision model.** Text extraction is fast and runs
  anywhere, and fails on columns, tables and scans. Layout-aware parsers recover structure at
  seconds per page on a CPU. Transcribing page images with a vision-language model handles
  almost anything a person can read, costs a model call per page, and needs a vision model
  inside the [VRAM budget](vram-budget.md) next to the chat and embedding models. A common
  compromise: extract the text layer, score it, and send only the pages that fail the score to
  the expensive path.
- **One chunker after conversion, or one per format.** Converting HTML, PDF and DOCX to
  Markdown first keeps a single chunker and lets heading-aware splitting work everywhere, at
  the cost of a converter whose mistakes become yours. Format-specific chunkers can use
  information Markdown cannot hold (page numbers, bounding boxes, cell coordinates).
- **How to keep tables.** A whole table in one chunk keeps its meaning and may exceed the chunk
  size; per-row serialisation with headers retrieves single facts well and loses comparisons
  across rows; a generated description embeds well and adds a model call per table at ingest;
  SQL over extracted tables answers aggregate questions retrieval cannot (the
  text-to-SQL lab, [lab 44](../labs/44-text-to-sql-analytics.md), builds that path for eval
  data).
- **Structure-aware, fixed-size or semantic splitting.** Heading and definition splits follow
  the author's units and depend on a correct parse. Fixed-size windows never fail and cut
  through sentences and tables. Semantic splitting (break where the embedding of consecutive
  sentences changes most) adapts to content and costs an embedding pass at ingest, and on badly
  extracted text the "sentences" it compares are themselves wrong.
- **Overlap.** The Markdown chunker overlaps 150 characters so a fact on a boundary appears
  whole somewhere; code and text windows do not overlap because line ranges must partition the
  file for citations. Overlap costs index size and repeats text inside one prompt.
- **When to deduplicate.** At ingest, before chunking, removes whole mirrored pages but has to
  keep a list of every place the kept copy came from, or a citation points at only one of
  them. At retrieval, a diversity step keeps both copies indexed and stops them from taking
  two slots. Doing neither is a choice too: duplicates cost top-k slots and inflate sparse
  term frequencies.
- **Contextual headers or generated context.** Prefixing `title > heading` is free and
  deterministic. Having a model write a sentence of context for each chunk before embedding it
  (contextual retrieval) helps chunks whose meaning depends on the rest of the document, at one
  model call per chunk and a re-ingest whenever the prompt changes.
- **Small chunks, large answers.** Embedding small chunks and returning their parent section
  (parent-document retrieval) gets precise matching and enough context, at the cost of a second
  lookup and a context window that fills faster.

## Common mistakes

- **Trusting the extractor because it did not raise.** `_read_document` decodes with
  `errors="replace"`, and a PDF reader with no text layer returns empty strings. Neither is an
  error, and a document under 40 characters is dropped without a warning. Count documents in
  and documents out per source, and count replacement characters (U+FFFD) per document.
- **Indexing running headers and footers.** A footer repeated on every page becomes the most
  common text in the corpus, matches every query a little, and changes the sparse encoder's
  term statistics. Detect lines that repeat at the same position across pages and drop them
  before chunking.
- **Reading a two-column page left to right.** The text is all there and every sentence is
  wrong. Spot-check extracted text against the rendered page for each new document layout.
- **Separating a table from its header row.** Measured above: a fifth of the table chunks in
  the pinned corpus start mid-table. Keep tables whole, or repeat the header in every piece.
- **Losing identifiers to hyphenation and ligatures.** "retrie-\nval" and "ﬁle" do not match
  "retrieval" and "file" in the sparse index, and identifiers are what keyword search exists
  for. Join hyphenated line ends and apply Unicode compatibility normalisation (NFKC) at ingest,
  and the same normalisation to queries.
- **Deduplicating chunks by exact hash and calling it done.** Mirrored pages share most of
  their text and almost none of their chunks. Deduplicate documents by near-duplicate
  similarity before chunking.
- **Stripping whitespace inside code.** An HTML-to-text step that collapses whitespace in
  `<pre>` blocks destroys Python, whose indentation is syntax, and makes `chunk_python`'s parse
  fail on extracted code.
- **Dropping provenance.** A chunk without a page or line range cannot be cited in a way anyone
  can check; the citation guard here relies on the quote being in the chunk, and a person
  checking the answer relies on the locator.
- **Indexing text no reader sees.** Hidden HTML elements, white-on-white PDF text and `alt`
  attributes are classic carriers for indirect prompt injection. Decide per format what counts
  as visible content.
- **Changing extraction without re-ingesting everything.** Here a change of chunk settings
  forces a rebuild; a change of extractor does not, because the source file's hash did not
  change. Version the extractor and include that version in what decides whether a document is
  re-processed.

## How to debug it

- **What was loaded.** `./slop corpus list` shows each source, its pinned ref and how many
  documents it yields. `./slop ingest --json` reports documents per source, chunks written and
  deleted, whether the collection was rebuilt, and seconds per phase. In
  `<data dir>/logs/slop.log`, a `corpus.load` record per source carries `status` and the
  document count; `status="missing"` means the source directory was never fetched.
- **What a document became.** Chunk one file without touching the index, and look at the
  heading paths, sizes and where the cuts fall:

  ```bash
  uv run python - <<'EOF'
  from slop_academy.config import Settings
  from slop_academy.corpus.chunk import chunk_document
  from slop_academy.corpus.load import load_document
  from slop_academy.corpus.manifest import load_manifest

  doc = load_document(load_manifest(), "langchain", "src/oss/concepts/memory.mdx", Settings().corpus_dir)
  for c in chunk_document(doc):
      print(len(c.text), c.heading, repr(c.text[:60]))
  EOF
  ```

- **What retrieval returns.** `./slop search -k 10 --full "the question"` prints whole chunks
  with their headings, so a table fragment without its header, a duplicate pair or a chunk of
  JSX debris is visible; `-s langchain` narrows to one source.
- **Whether a change helped.** Re-ingest into a separate data directory, then score retrieval
  without a chat model: `./slop eval run --retrieval-only -d golden -x chunk-tables` and compare
  `hit@5`, `recall@5` and `mrr` with `./slop eval diff` against the run before the change.
  `golden-hard` has multi-hop cases that need two chunks at once, which is where chunk
  boundaries matter most.
- **Health numbers per document.** Characters per page, the share of alphabetic characters,
  mean word length, replacement characters, OCR confidence where the engine reports it, and the
  share of chunks under 200 characters. A document far from its source's median on any of
  these is the one to open.
- **Tests.** A new cleaner or reader belongs next to the cleaner tests in `tests/test_corpus.py`
  with a small fixture of the exact markup it handles, and a property test in
  `tests/test_property_chunker.py` style for what must hold for any input (every line in
  exactly one chunk, no chunk over the size, ids stable).

## In production

- **Ingestion is a pipeline with stored stages.** Keep the raw file, the extracted text and the
  chunks separately, each with the version of the step that produced it, so a chunking change
  re-runs from extracted text instead of re-running OCR on every page.
- **Parsers are attack surface.** PDF and office parsers have a long history of memory-safety
  bugs, and archives can be decompression bombs. Parse untrusted uploads in a sandbox with
  memory, time and file-size limits and no network (the
  [agent tools and sandboxing page](agent-tools-and-sandboxing.md) covers the mechanics), and
  cap pages per document.
- **Quality gates and a quarantine.** Score every document after extraction, index the ones
  that pass, and hold the rest for review instead of indexing garbage that will be retrieved
  forever.
- **Access control travels with the chunk.** In a multi-user system each chunk carries the
  permissions of its source document, and retrieval filters on them; extraction is where that
  metadata is easiest to lose.
- **Updates and deletions.** A document removed upstream must leave the index, and a re-OCR
  must replace, not add. The content-hash comparison in `ingest_documents` is the small version.
- **Licences and provenance.** Each source here records a licence in the manifest; a corpus of
  uploads needs the same, plus who uploaded what and when.
- **Figures and charts.** Text extraction drops them. Captions, a generated description, or a
  multimodal embedding of the figure image are the options, each with its own evaluation.

## Questions you should be able to answer

- **Why can retrieval quality never exceed extraction quality?** The chunker, the embedder and
  the retriever only see the text extraction produced; a table split from its header, a
  column read in the wrong order or a scanned page with no text layer cannot be found by any
  query, however good the search.
- **What does a PDF contain, and why is extracting text from it hard?** Positioned glyphs and
  drawing instructions, not paragraphs or reading order. Extractors rebuild words and lines
  from coordinates, which breaks on multiple columns, running headers and footers, hyphenation,
  ligatures and fonts without a Unicode map.
- **When do you need OCR, and what errors should you expect from it?** When a page has no text
  layer, as with scans and images. OCR confuses similar shapes ("rn" and "m", "l" and "1"),
  degrades with low resolution and skew, and returns lines without structure unless a layout
  step runs first.
- **What does a layout-aware parser add over plain text extraction?** It detects regions such
  as titles, paragraphs, tables, figures and captions, and their reading order, usually with a
  model trained on page layouts, so the output has headings and tables a structure-aware chunker
  can use.
- **How does this repository handle MDX and MkDocs markup, and why is that the same problem as
  HTML boilerplate?** `clean_mintlify` and `clean_mkdocs` keep the Python content and remove
  component lines, other-language tabs and include directives. Like HTML cleaning, it separates
  the text a reader needs from toolchain markup that would otherwise be embedded and retrieved.
- **What happens to a Python file that does not parse?** `chunk_python` catches the
  `SyntaxError` and falls back to `chunk_text`, which cuts line windows with line ranges, so the
  file is still indexed and citable instead of silently disappearing.
- **Why did 48 table chunks in the pinned corpus lose their header row, and what are the
  fixes?** The size splitter cut long tables between rows, so continuation chunks start
  mid-table. Keep each table in one chunk, repeat the header row in every piece, or serialise
  each row together with its column names.
- **Why does exact chunk deduplication miss mirrored pages?** A small difference early in a
  page shifts every later chunk boundary, so pages that share most of their text share few
  identical chunks. Near-duplicate detection over the whole document, with MinHash or SimHash on
  shingles, catches them before chunking.
- **Why does `_embed_text` prefix the title and heading path?** A short or context-free chunk
  ("Install it with pip") says nothing about which framework it belongs to; the prefix puts that
  context into both the dense and sparse representations at no extra cost.
- **Why does changing `SLOP_CHUNK_SIZE` rebuild the whole index?** Chunk ids depend on the
  chunk text, and ingest skips documents whose content hash did not change, so without a rebuild
  the index would keep old chunks for unchanged documents and new ones for changed documents.
- **How is extracted text a security risk?** It becomes model context. Hidden HTML elements,
  invisible PDF text and image `alt` attributes can carry instructions no human reviewer saw,
  so the context guard has to scan chunks and the extractor has to decide what counts as
  visible content.
- **How would you measure whether a new PDF extractor is better?** Ingest the same documents
  with each extractor into separate data directories, run a retrieval-only eval with questions
  whose answers sit in tables, columns and scanned pages, and compare `hit@5`, `recall@5` and
  `mrr` with a paired diff, alongside per-document health numbers.
