# Lab 49: documents beyond markdown: PDFs, HTML tables, scans and duplicates

## Goal

Teach the ingest pipeline to read the documents real collections are made of. Every source
in this repository is markdown or Python; a company's knowledge lives in PDFs, exported web
pages, scanned paper and three copies of the same price list. Using the bundled sample set
(eight files in `evals/documents/files/`), write extractors that turn HTML and PDF into
markdown with layout-aware parsing (columns in reading order, tables as tables, running
headers and footers dropped, headings recovered from font size), add OCR for a page that has
no text layer, deduplicate exact and near-duplicate documents, and measure each step on the
lab's question set, `evals/datasets/documents.yaml`.

Time: about 4 to 6 hours hands-on. The GPU is only needed for embedding and the eval runs: a
retrieval-only run over the question set takes under a minute, a full run with answers a
few minutes. OCR with Tesseract runs on the CPU in seconds per page.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Corpus and chunking"
  and "Ingest" under "Where this repo uses it", then "Common mistakes". Everything this lab
  adds sits in front of the chunker those sections describe.
- [LLM evals](../field-guide/evals.md): "Datasets" for how expected sources are matched, and
  "Paired differences" for reading the diff between two steps.
- Failure mode [3, refusal when an answer existed](../field-guide/failure-modes.md#3-refusal-when-an-answer-existed):
  what a table cell lost in extraction looks like from the outside.
- [Guardrails and safety](../field-guide/guardrails-and-safety.md): "Checks (framework-agnostic)".
  Documents from outside are untrusted text that ends up in the prompt; the injection and PII
  checks see it only after retrieval.
- Reading guide: [the Qdrant client](../field-guide/reading-the-source/qdrant-client.md), for
  what deleting and re-upserting a document's chunks costs when you change an extractor.
- Design rationale: [the repository as its own corpus](../design-rationale.md#the-repository-as-its-own-corpus),
  for how local sources and per-file chunking already work.
- [Document processing](../field-guide/document-processing.md): the whole page, especially
  "Where this repo uses it" (what a new format needs) and "How to debug it".
- Related labs: [01](01-tune-chunking-and-recall.md) for the retrieval-only loop,
  [06](06-indirect-injection-defense.md) for documents as an attack surface, and
  [40](40-incremental-git-aware-indexing.md) for content hashes and re-indexing only what
  changed.
- Dependencies: pinned, as an optional extra so the base install does not change:
  `uv add --optional documents pdfplumber==0.11.10 pytesseract==0.3.13`, then
  `uv sync --extra documents`. pdfplumber (MIT) brings pdfminer.six and gives word
  coordinates, font sizes and a ruled-table finder; pypdf (`pypdf==6.21.4`, BSD) is the
  stream-order baseline. For HTML the standard library's `html.parser` is enough;
  `beautifulsoup4==4.15.0` is easier. pytesseract needs the Tesseract binary from your system
  packages (`tesseract-ocr` on Debian and Ubuntu); `ocrmypdf==17.13.0` adds a text layer to a
  whole PDF instead. PyMuPDF is fast and good at layout but AGPL-licensed: check that before
  you depend on it.

## Background

A PDF is a page description, not a document. Its content stream says "draw these glyphs at
this position in this font"; there are no paragraphs, no reading order and no tables, only
strings and lines placed on a page. Extraction has to rebuild the structure. A parser that
follows the stream (pypdf's default `extract_text`, `pdftotext -raw`) returns text in the order
it was drawn, which for a two-column page generated line by line is left, right, left, right.
A layout-aware parser (pdfminer.six's layout analysis, pdfplumber's word coordinates and
ruled-table finder, `pdftotext -layout`) groups glyphs by position first. Tables are the worst
case: a ruled table comes out as a run of numbers that has lost which column each one was in,
and a two-line header cell becomes two unrelated words. The same table as markdown, one row
per line with the header above it, survives chunking and is something a model can read.

HTML has the opposite problem: the structure is all there, buried in navigation, cookie
banners and footers that repeat on every page and match every query a little. Tables use
`rowspan` and `colspan`, so a row on its own does not say which model it belongs to until the
spanned cell is copied down. A scanned page has no text at all; OCR (Tesseract, or a small
vision model) reads it back with errors you have to expect: `C7` read as `C/`, `16 A` as
`16A`, a skewed line split in two.

Duplicates are the quiet failure. The same content as an HTML page, its PDF export and a
mirror takes three of the five retrieval slots for one question and pushes out the chunk that
answers the next one. Exact duplicates collapse on a hash of normalised text; near duplicates
(different navigation, a "last synced" banner) need shingling and a similarity threshold, or
MinHash once the collection is large. Then you need a rule for which copy to keep: a
`<link rel="canonical">`, the original over an export, the newest version.

The hook is `EXTRACTORS` in `src/slop_academy/corpus/load.py`: a dict from lower-case file
suffix to a function that takes the file's path and returns markdown (an empty string skips
the file). A document an extractor produced has `extracted` set, so `chunk_document()` in
`src/slop_academy/corpus/chunk.py` splits it by heading like a `.md` page instead of by size.
Nothing is registered: without an extractor, HTML is read as raw text (tags and all) and PDFs
are skipped with a `corpus.skip` log event naming the file.

The sample set, its generator (`scripts/make_sample_documents.py`) and a table of what makes
each file hard are in `evals/documents/README.md`. Everything in it is invented and generated,
so it carries this repository's licence. `evals/documents/sources.yaml` is a corpus manifest
with a single `documents` source over those files, and the question set
`evals/datasets/documents.yaml` has 20 cases, grouped by id prefix: answers in table cells
(`dt-`), in the two-column page (`dc-`), only in the scanned memo (`ds-`), in duplicated
content (`dd-`), under headings that only font size marks (`dh-`), and two the documents do not
answer (`dn-`). Expected sources name files, not headings (headings depend on your
extractor), and name the canonical copy of anything duplicated: `price-list.html`, not its PDF
export, and `release-notes.html`, not the mirror.

## Where to work

- A new module next to the loader in `src/slop_academy/corpus/` (`extract.py`, say), with
  one function per format, registered into `EXTRACTORS`. Register them where an import cannot
  fail on a base install: the parsing libraries are optional, so guard the imports and leave a
  suffix unregistered when its library is missing.
- Deduplication: either a pass over the loaded documents before they are chunked (in
  `load_source()` or in front of `ingest_documents()` in `src/slop_academy/store/ingest.py`), or
  a step inside ingest. Document level catches the export and the mirror; `chunk_document()`
  already collapses identical chunks inside one document, which is not the same thing.
- Your own data dir and the lab's manifest, so the main index is untouched: export
  `SLOP_CORPUS_MANIFEST=evals/documents/sources.yaml` and `SLOP_DATA_DIR=data/lab49` in the
  shell you run the lab from. `./slop ingest` re-embeds what changed and drops documents that
  disappeared, so each step re-ingests into the same index, and the experiment history stays
  in one place for `./slop eval diff`.
- `tests/test_lab_hooks_49_51.py` shows the registry, the skip, the heading-based chunking of
  extracted text, and that the committed files are what the generator writes.

## Hints

- Measure the raw state first: ingest with nothing registered and run the question set
  retrieval-only. The scanned-memo cases and every PDF case score zero, and the HTML cases
  score something, which is the point: raw markup is retrievable and still a bad chunk.
- Read the extraction before reading the metrics. Write each document's markdown to a file and
  look at it. `pdftotext -raw` against `pdftotext -layout` (poppler-utils) shows the column
  trap in the fleet report in a few seconds.
- Tables: one markdown row per table row with the header row above, repeated in every chunk
  that holds rows. Copy `rowspan` values down and repeat or merge `colspan` cells. Join a
  two-line header cell into one header.
- Running headers and footers repeat on every page at the same height. Drop lines that do;
  the page number in the footer is not content.
- Headings from font size: pdfplumber reports `size` and `fontname` for each character. Map the
  few largest sizes in a document to `#` and `##` and leave body text alone; bold body-size
  text is a label, not a heading.
- OCR only pages with no text layer, and detecting that is part of the job: a page with an
  image and no characters. Render at 300 DPI (pdfplumber's `page.to_image(resolution=300)` or
  `pdftoppm -r 300`), and check Tesseract's confidence. The memo's skew and specks are there on
  purpose. A vision model in Ollama can read it too, but it has to fit the VRAM budget on its
  own: unload the chat model first.
- Deduplicate on normalised text (lower case, whitespace collapsed, boilerplate removed). For
  near duplicates, word 5-shingles and a Jaccard threshold around 0.8 are enough at this size;
  `datasketch==2.0.0` has MinHash when it is not. Count what you dropped and why, and keep the
  canonical copy by a rule you can state.
- Give each step its own named experiment. Extraction, OCR and deduplication move different
  cases; a single before and after cannot say which step bought what.
- The `dn-` cases need a full run, not a retrieval-only one: they check that the model refuses
  when the documents are silent, which better extraction should not change.

## Eval command

```sh
export SLOP_CORPUS_MANIFEST=evals/documents/sources.yaml SLOP_DATA_DIR=data/lab49
./slop ingest
./slop eval run -d documents --retrieval-only -k 5 -x lab49-raw --note "no extractors"
./slop ingest
./slop eval run -d documents --retrieval-only -k 5 -x lab49-extract --note "HTML and PDF extractors"
./slop ingest
./slop eval run -d documents --retrieval-only -k 5 -x lab49-ocr --note "plus OCR"
./slop ingest
./slop eval run -d documents --retrieval-only -k 5 -x lab49-dedup --note "plus deduplication"
./slop eval run -d documents -e chain -x lab49-answers --note "answers after every step"
./slop eval diff <lab49-raw run> <lab49-dedup run>
./slop eval history -p lab49-
```

Report hit@5, recall@5 and MRR per step with intervals, the paired difference from raw to the
last step, and the per-kind picture: which prefixes each step moved. Add the documents and
chunks in the index after each step, and what deduplication dropped. With 20 cases the
intervals are wide; say which differences you would trust.

## Stretch goal

Keep the page number. A citation into a 40-page PDF that says only the file name is not much
of a citation: carry the page (and for a table, the table's caption) into the chunk's heading
or metadata, and show it in `./slop ask`'s citations. Then add a third format the sample set
does not have, such as DOCX or a spreadsheet, with a case or two of your own in a new dataset
file.

## Checkpoint questions

1. The fleet report's two columns come out interleaved from one parser and in order from
   another. What does each parser do with the content stream, and how would you detect a
   multi-column page you had not seen before?
2. Your deduplication keeps the PDF export of the price list and drops the HTML page. What
   happens to the `dd-` and `dt-` cases, and what rule would have kept the right copy without
   knowing these files?
3. OCR read `rack C7` as `rack C/`. Which cases fail, which metric shows it, and what would
   you change: the OCR settings, the chunk text, or the retrieval?

---

Solution notes: [solutions/49-documents-beyond-markdown.md](solutions/49-documents-beyond-markdown.md). Open them only after attempting the lab.
