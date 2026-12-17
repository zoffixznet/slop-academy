# Lab 49 solution notes: documents beyond markdown

Open this only after attempting [the lab](../49-documents-beyond-markdown.md).

## Approach

Three steps in front of the chunker, each measurable on its own:

1. **Extractors.** HTML with the standard library's `html.parser` (no dependency): build a
   small forgiving DOM, keep `<main>` (or `<article>`, or `<body>`), drop navigation,
   headers, footers, scripts and anything with a dialog or banner role or a cookie class, and
   render headings, lists (nested), definition lists and tables as markdown. Tables expand
   `rowspan` down and `colspan` across, so every row says which model it belongs to. PDFs
   with pdfplumber's word boxes (position, font size, font name): ruled tables are found from
   the horizontal rules and rendered first, everything else is put in reading order with a
   recursive XY-cut, running headers and footers are dropped, and the three largest font
   sizes above the body size become `#`, `##` and `###`.
2. **OCR.** A page with images and no characters is rendered at 300 DPI and read with
   Tesseract, after a 3x3 median filter that removes the scanner specks. Only such pages;
   a page with a text layer never goes near OCR.
3. **Deduplication.** A pass over the loaded documents before `ingest_documents()`, behind a
   setting. Exact duplicates share a hash of normalised text; near duplicates have a word
   5-shingle Jaccard similarity at or above a threshold. The copy kept is chosen by a rule
   that does not know these files: a document whose `<link rel="canonical">` names another
   member of its group loses to it; then the original format beats an export (markdown,
   then HTML, then other text, PDF last); then the shallower path; then the path itself.

The registry hook already existed (`EXTRACTORS` in `src/slop_academy/corpus/load.py`), as did
the heading-based chunking of extracted text, so the loader change is small: register what
is installed, and carry the canonical link from the extractor's front matter onto the
`Document`.

## The code

The branch `solutions/lab-49` holds the full change: `src/slop_academy/corpus/extract.py`,
`src/slop_academy/corpus/dedup.py`, `tests/test_documents_extract.py` and the loader, config
and CLI edits; the snippets below are the parts that matter.

Dependencies, as an optional extra so a base install is unchanged; Tesseract itself comes
from the system packages (`tesseract-ocr` on Debian and Ubuntu):

```toml
[project.optional-dependencies]
documents = [
    "pdfplumber==0.11.10",
    "pytesseract==0.3.13",
]
```

```sh
uv sync --extra documents
```

### Registration (`src/slop_academy/corpus/extract.py`, called at the end of `load.py`)

```python
def register_extractors(registry):
    """Add the extractors whose libraries are installed. HTML always; PDF with pdfplumber."""
    registry.setdefault(".html", extract_html)
    registry.setdefault(".htm", extract_html)
    try:
        import pdfplumber  # noqa: F401
    except ImportError:
        return
    registry.setdefault(".pdf", extract_pdf)


def extract_pdf(path):
    ocr = None
    if tesseract_available():  # one OCR deadline for the whole document, not per page
        ocr = partial(ocr_page, deadline=time.monotonic() + OCR_DOCUMENT_TIMEOUT)  # 300 s
    return pdf_markdown(pdf_pages(path, ocr))
```

`load.py` gains a `canonical: str | None` field on `Document` and fills it in the extractor
branch of `_read_document()`, resolving the link against the document's own path
(`mirror/release-notes.html` plus `../release-notes.html` is `release-notes.html`):

```python
try:
    markdown = extractor(path)
except Exception as exc:  # one bad file must not abort the ingest
    log_event(log, "corpus.skip", source=source.name, path=rel,
              reason=f"extractor failed: {type(exc).__name__}: {exc}"[:300])
    return None
meta, body = normalise(markdown, "markdown")   # front matter is split off here
canonical = meta.get("canonical")
return Document(..., extracted=True,
                canonical=resolve_link(rel, canonical) if isinstance(canonical, str) else None)
```

### HTML

The tree builder closes the nearest open element on an end tag and ignores stray ones, which
is all the forgiveness real pages need. It also stops opening elements past 200 levels
(`MAX_DEPTH`): a deeper start tag opens a skipped subtree, and everything inside it (text,
nested tags, end tags) is dropped until that subtree closes, so the recursive walks over the
tree stay well inside Python's stack (see Gotchas). The skipped names follow the same rules
as the real stack, and a count of the open names on each keeps every end tag cheap:

```python
def handle_starttag(self, tag, attrs):
    if self.skipping or len(self.stack) > MAX_DEPTH:
        if tag not in VOID:
            self.skipping.append(tag)           # open elements past the cap
            self.skipped_names[tag] += 1        # a Counter, like open_names
        return
    ...                                         # push onto self.stack, count in open_names

def handle_endtag(self, tag):
    if self.skipped_names[tag]:                 # closes a skipped element (and its children)
        while True:
            name = self.skipping.pop()
            self.skipped_names[name] -= 1
            if name == tag:
                return
    if self.open_names[tag]:                    # closes a real element, and any skipped
        while True:                             # subtree below it with it
            name = self.stack.pop().tag
            self.open_names[name] -= 1
            if name == tag:
                break
        self.skipping.clear()
        self.skipped_names.clear()
    # an end tag that matches no open element is dropped without a scan

def handle_data(self, data):
    if not self.skipping:
        self.stack[-1].children.append(data)
```

`handle_startendtag` returns early while `skipping` is non-empty too. Furniture is skipped
by tag, role and class:

```python
SKIP_TAGS = frozenset({"script", "style", "nav", "header", "footer", "aside", "noscript",
                       "template", "form", "button", "svg", "iframe"})
SKIP_ROLES = frozenset({"dialog", "alertdialog", "banner", "navigation", "contentinfo", "search"})
SKIP_CLASSES = ("cookie", "consent", "breadcrumb", "skip-link")
```

The table renderer keeps a `pending` map of column to (rows left, text) for row spans, and
writes a `colspan` cell once per spanned column. Both spans are clamped to HTML's own limits,
and a table that would expand past 100,000 cells, copies included, is dropped (see Gotchas):

```python
for r in table.find_all("tr"):
    cells = [c for c in r.children if isinstance(c, Node) and c.tag in ("td", "th")]
    row, col, queue = [], 0, list(cells)
    while queue or col in pending:
        if col in pending:                      # a cell spanned down from a row above
            cells_built += 1                    # copies count toward the cap too
            if cells_built > MAX_TABLE_CELLS:
                return _skip_table(cells_built)
            left, text = pending[col]
            row.append(text)
            if left <= 1:
                del pending[col]
            else:
                pending[col] = (left - 1, text)
            col += 1
            continue
        cell = queue.pop(0)
        text = _clean(_inline(cell)).replace("\n", " ").replace("|", "\\|")
        span = min(_int(cell.attrs.get("colspan")), MAX_COLSPAN)    # 1000
        down = min(_int(cell.attrs.get("rowspan")), MAX_ROWSPAN)    # 65534
        cells_built += span
        if cells_built > MAX_TABLE_CELLS:                            # 100_000
            return _skip_table(cells_built)   # logs corpus.table_skip, returns ""
        for _ in range(span):
            if down > 1:
                pending[col] = (down - 1, text)
            row.append(text)
            col += 1
    grid.append(row)
width = max(len(r) for r in grid)
if width * len(grid) > MAX_TABLE_CELLS:   # short rows are padded to the widest one
    return _skip_table(width * len(grid))
```

The header is the `<thead>` rows (or a first row of `<th>` only), and the `<caption>` goes
above the table as `Table: ...`. The price list comes out as

```markdown
Table: Price per million tokens, by model and tier

| Model | Tier | Input | Output | Context |
| --- | --- | --- | --- | --- |
| lark-chat-8b | Standard | $0.10 | $0.30 | 16K |
| lark-chat-8b | Priority | $0.18 | $0.55 | 16K |
...
| lark-guard-1b | Priority | Not offered | Not offered | Not offered |
```

A definition list becomes one block per pair, `**term**` on one line and the definition
under it, so the chunk holding an answer also holds the question it answers. `<link
rel="canonical">` goes into front matter, and `<title>` too when the page has no `<h1>`.

### PDF: reading order

`page.extract_words(extra_attrs=["size", "fontname"])` gives one box per word. Reading order
is an XY-cut over those boxes: split at a vertical empty band of at least 15 points (a
gutter) when there is one, otherwise at the widest horizontal empty band; what cannot be
split is one line. The regions wait on an explicit stack, not the call stack:

```python
COLUMN_GAP = 15.0

def reading_order(boxes):
    out, todo = [], [boxes]
    while todo:
        region = todo.pop()
        if len(region) <= 1:
            if region:
                out.append(region)
            continue
        x_gaps = [g for g in _gaps([(b.x0, b.x1) for b in region]) if g[0] >= COLUMN_GAP]
        y_gaps = [g for g in _gaps([(b.top, b.bottom) for b in region]) if g[0] > 0.5]
        if x_gaps and y_gaps:  # a line with a wide gap in it is still one line
            _, cut = max(x_gaps)
            first = [b for b in region if b.x1 <= cut]
            rest = [b for b in region if b.x1 > cut]
        elif y_gaps:
            _, cut = max(y_gaps)
            first = [b for b in region if b.bottom <= cut]
            rest = [b for b in region if b.bottom > cut]
        else:
            out.append(sorted(region, key=lambda b: b.x0))
            continue
        todo.append(rest)   # popped after everything that comes of `first`
        todo.append(first)
    return out
```

`_gaps(spans)` sorts the intervals, merges overlapping ones and returns `(size, midpoint)` for
each hole between them. Preferring the vertical cut matters: on the fleet report's first page
the two columns share every baseline, so their horizontal gaps are only the 3.5 points
between lines, while the gutter is about 40 points wide. The title above the columns crosses
the gutter, so on the whole page there is no vertical gap and the first cut is the 20-point
band under the subtitle; inside the column block the gutter wins.

### PDF: ruled tables

Before reading order, tables are lifted out. Horizontal rules (`page.lines` and `page.edges`
with zero height and over 50 points long) are grouped by their x extent; the bands between
neighbouring rules of one group are tabular when every text line inside splits into two or
more cells (words more than 6 points apart). A run of tabular bands is a table, the first band
its header. Column starts come from the header cells' `x0`; each body cell goes to the
rightmost column starting at or before it; header lines in the same column are joined, which
turns the two-line `Throughput` / `(tokens/s)` header into one. A blank first cell repeats
the one above (the PDF export's version of a row span). The table becomes a single box,
spanning its rules, holding the markdown, so the XY-cut places it in the flow like a
paragraph.

```python
def column(cell):
    return max([i for i, s in enumerate(starts) if s <= cell.x0 + 3] or [0])

for cells in body_rows:
    row = [""] * len(starts)
    for c in cells:
        i = column(c)
        row[i] = f"{row[i]} {c.text}".strip()
    if rows and not row[0]:
        row[0] = rows[-1][0]  # a blank first cell continues the group above it
    rows.append(row)
```

The single rule under the running header is never a table: the band between it and the
first table rule holds the title and a paragraph, which do not split into cells.

### PDF: furniture and headings

```python
MARGIN = 0.06

def drop_furniture(pages):
    text_pages = [p for p in pages if not p.ocr]
    seen = Counter(k for p in text_pages for k in {_furniture_key(ln) for ln in p.lines})
    repeated = {k for k, n in seen.items() if len(text_pages) >= 2 and n > len(text_pages) / 2}
    ...  # keep tables, and lines outside the margins whose key is not repeated

def _furniture_key(line):
    return round(line.top), re.sub(r"\d+", "#", line.text)   # "Page 1 of 2" == "Page 2 of 2"
```

Repetition at the same height is the general rule; the 6 percent margin band is what catches
furniture on a one-page document, where nothing can repeat. The price list export's own
footer ("Exported from price-list.html ... The web page is the current version.") sits just
above that band and is kept, which is right: it is content, and the best hint in the file
about which copy is canonical.

```python
def heading_levels(lines):
    counts = Counter()
    for ln in lines:                     # not tables, not OCR lines
        counts[ln.size] += len(ln.text)
    body = counts.most_common(1)[0][0]
    larger = sorted({s for s in counts if s >= body + 1.0}, reverse=True)[:3]
    return {size: level for level, size in enumerate(larger, 1)}
```

The quantization notes come out as `#` (18 pt title), `##` (14 pt sections) and `###` (11 pt
entries such as `GGUF Q4_K_M`); the 9 pt bold table headers and any bold body-size text stay
labels. Consecutive body lines join into one paragraph unless the gap is more than 0.8 of the
font size, the line starts a list item, or the reading order jumped up to the next column.

### OCR

```python
def ocr_page(page, deadline=None):
    import pytesseract
    from PIL import ImageFilter

    scale = OCR_RESOLUTION / 72  # 300 DPI; PDF sizes are in points, 72 to the inch
    pixels = float(page.width) * scale * float(page.height) * scale
    if pixels > OCR_MAX_PIXELS:  # 50_000_000: about 25x25 inches
        log_event(log, "corpus.skip", page=page.page_number,
                  reason=f"page too large to OCR: {pixels:.0f} pixels at {OCR_RESOLUTION} DPI")
        return ""
    timeout = float(OCR_TIMEOUT)  # 60 seconds a page
    if deadline is not None:  # and what is left of the document's 300
        left = deadline - time.monotonic()
        if left <= 0:
            raise OcrTimeout(f"OCR used its {OCR_DOCUMENT_TIMEOUT} seconds for this document")
        timeout = min(timeout, left)
    image = page.to_image(resolution=OCR_RESOLUTION).original.convert("L")
    image = image.filter(ImageFilter.MedianFilter(3))
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT,
                                     timeout=timeout)
    paragraphs, confidences = {}, []
    for i, word in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if conf < 0 or not word.strip():
            continue
        confidences.append(conf)
        paragraphs.setdefault((data["block_num"][i], data["par_num"][i]), []).append(word)
    mean = round(sum(confidences) / len(confidences), 1) if confidences else 0.0
    log_event(log, "corpus.ocr", page=page.page_number, words=len(confidences),
              confidence=mean, poor=mean < 60)
    return "\n\n".join(" ".join(words) for words in paragraphs.values())
```

`pdf_pages()` calls it only for `not words and page.images`; without Tesseract the page is
logged as `corpus.skip` with `reason="no text layer and no OCR"` and the document, having no
text, is left out as before. `pdf_pages()` reads at most `MAX_PDF_PAGES` (500) pages: it
opens the file with `pdfplumber.open(path, pages=range(1, MAX_PDF_PAGES + 1))`, so no page
object past the cap is built, and logs a `corpus.skip` record with the page count the file
declares (`/Pages /Count`) when that is over the cap.

### Deduplication (`src/slop_academy/corpus/dedup.py`)

```python
def normalised(text):
    text = re.sub(r"[#*`|>_\-]+", " ", text.lower())   # markdown punctuation is not content
    return " ".join(text.split())

def canonical_rank(doc, group):
    paths = {(d.source, d.path) for d in group}
    defers = doc.canonical is not None and (doc.source, doc.canonical) in paths
    defers = defers and doc.canonical != doc.path
    suffix = PurePosixPath(doc.path).suffix.lower()
    fmt = FORMAT_RANK.get(suffix, EXPORT_RANK.get(suffix, 2))  # md 0, html 1, other 2, pdf 3
    return (defers, fmt, doc.path.count("/"), doc.path)
```

`deduplicate(docs, threshold)` hashes the normalised texts (exact groups), compares the
5-shingle sets of every remaining pair (skipping pairs whose set sizes alone rule the
threshold out), unions the matches, keeps the lowest `canonical_rank` of each group and logs a
`corpus.duplicate` event per dropped document with the copy kept, the reason and the
similarity. Wiring, in `run_ingest()` (`src/slop_academy/runtime.py`):

```python
if rt.settings.dedup_documents:
    docs, duplicates = deduplicate(docs, rt.settings.dedup_threshold)
...
report.duplicates = [f"{d.dropped.path} (kept {d.kept.path}, {d.reason})" for d in duplicates]
```

with two settings next to the chunking ones (`dedup_documents: bool = False`,
`dedup_threshold: float = 0.6`), a `duplicates` list on `IngestReport`, and one line in
`./slop ingest`'s output. Deduplicating after loading every source means a page that two
sources both carry is caught too; the dropped document then disappears from the index on the
next ingest like any deleted file.

### Tests

`tests/test_documents_extract.py`: HTML furniture, inline code and line breaks, nested and
definition lists, rowspan and colspan expansion, the title fallback and canonical link
resolution; reading order on synthetic boxes (interleaved columns, a full-width title above
two columns); furniture and heading levels on synthetic lines; then, on the sample files when
pdfplumber is installed, the fleet report's column order and intact sentences, both tables,
the quantization headings down to the chunk headings, the memo being skipped without OCR and
sent to a fake OCR function otherwise (and pages with text never sent), and a real Tesseract
read when it is installed; the page cap (no page object past it), an oversized page skipped
before it is rendered, the timeout Tesseract is given, and the per-document OCR deadline
(spent, the next page is not rendered and the loader skips the file). Deduplication: canonical link, original over export and mirror,
the threshold, the rank order, the sample set (mirror and export dropped) and `run_ingest`
with the setting on and off. Two tests in `tests/test_lab_hooks_49_51.py` described the empty
registry; one now empties it with `monkeypatch` first, the other checks what is registered.
A third there registers an extractor that raises for two of the PDFs and checks that the rest
of the source still loads, with a `corpus.skip` record for each.

## Measurement

Setup as the lab describes: the lab's manifest (`evals/documents/sources.yaml`) and a data
dir of its own, each step re-ingested into the same index, then the question set retrieval-only at top-k 5
(18 cases with expected sources; the two `dn-` cases have none). The raw step ran from an
unmodified checkout of the same commit. Tesseract 5.3.4 with the English model. Deduplication
ran twice, at the 0.8 threshold the lab suggests and at 0.6.

| step (experiment) | documents | chunks | hit@5 | recall@5 | MRR |
|---|---|---|---|---|---|
| no extractors (`lab49-raw`) | 4 | 9 | 0.44 [0.22, 0.67] | 0.44 [0.22, 0.67] | 0.39 [0.17, 0.61] |
| HTML and PDF (`lab49-extract`) | 7 | 25 | 0.83 [0.61, 1.00] | 0.83 [0.61, 1.00] | 0.78 [0.58, 0.94] |
| plus OCR (`lab49-ocr`) | 8 | 26 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.92 [0.83, 1.00] |
| plus dedup at 0.8 (`lab49-dedup-08`) | 7 | 23 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.94 [0.86, 1.00] |
| plus dedup at 0.6 (`lab49-dedup`) | 6 | 21 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |

Deduplication at 0.8 dropped `mirror/release-notes.html` (exact, once the navigation and
banner are gone). At 0.6 it also dropped `price-list-export.pdf` (near, 0.67), keeping
`price-list.html` both times by the rule above, not by name. Every ingest took under a second;
OCR of the memo at 300 DPI takes about 0.9 s on the CPU.

Per kind (hits out of cases, and the sum of reciprocal ranks):

| prefix | raw | extract | OCR | dedup 0.8 | dedup 0.6 |
|---|---|---|---|---|---|
| `dt-` (6) | 4, 4.0 | 6, 5.0 | 6, 5.0 | 6, 5.0 | 6, 6.0 |
| `dc-` (3) | 0, 0 | 3, 3.0 | 3, 3.0 | 3, 3.0 | 3, 3.0 |
| `ds-` (3) | 0, 0 | 0, 0 | 3, 3.0 | 3, 3.0 | 3, 3.0 |
| `dd-` (3) | 3, 2.0 | 3, 3.0 | 3, 2.5 | 3, 3.0 | 3, 3.0 |
| `dh-` (3) | 1, 1.0 | 3, 3.0 | 3, 3.0 | 3, 3.0 | 3, 3.0 |

Paired differences, `./slop eval diff` B minus A:

| from, to | hit@5 | MRR |
|---|---|---|
| raw, extract | +0.39 [+0.17, +0.61], better | +0.39 [+0.14, +0.64], better |
| extract, OCR | +0.17 [0.00, +0.39], no detectable difference | +0.14 [-0.03, +0.33], no detectable difference |
| OCR, dedup 0.8 | 0.00 | +0.03 [0.00, +0.08], no detectable difference |
| dedup 0.8, dedup 0.6 | 0.00 | +0.06 [0.00, +0.14], no detectable difference |
| raw, dedup 0.6 | +0.56 [+0.33, +0.78], better | +0.61 [+0.39, +0.83], better |

Which step bought what:

- **Extraction** moved every PDF case (`dt-01`, `dt-02`, `dc-`, `dh-01`, `dh-02`) from
  missed to rank 1. Raw HTML was retrievable (four of the six `dt-` hits in the raw run are the price list and
  the FAQ as markup, and so is `dh-03`, the nested FAQ list), which is why raw is not zero. Two cases went the other way: `dt-04` and
  `dt-05` fell from rank 1 to rank 2, because the extracted PDF export of the price list now
  competes with the HTML page and wins.
- **OCR** is the only thing that can answer `ds-`, and did, three of three at rank 1. With
  three cases out of 18 its interval touches zero; the effect is not in doubt (without a text
  layer nothing in the index can match), the sample is just too small to show it.
- **Deduplication** moved only ranks, never hits: with six to eight documents, every
  expected document is in the top 5 regardless. At 0.8 it restored `dd-02` (the mirror had
  taken rank 1); at 0.6 it restored `dt-04` and `dt-05` (the export had). Its benefit on a
  real collection is the slots duplicates take from the next question's answer, which a
  corpus this small cannot show.

The intervals I would trust: raw to extract, and raw to the end. The OCR step is a certain
effect measured on three cases. The deduplication steps are three rank changes on 18 cases;
believe the mechanism, not the size.

### Answers

`chain` on all 20 cases before (`lab49-raw-answers`, raw index) and after every step
(`lab49-answers`, deduplicated at 0.6), paired:

| metric | raw | all steps | difference |
|---|---|---|---|
| hit@5 | 0.22 | 0.72 | +0.50 [+0.28, +0.72], better |
| MRR | 0.19 | 0.72 | +0.53 [+0.31, +0.75], better |
| refusal correct | 0.40 | 0.70 | +0.30 [+0.05, +0.55], better |
| citations valid | 0.60 | 1.00 | +0.40 [0.00, +0.80], no detectable difference |
| coverage | 0.60 | 0.80 | +0.20 [-0.40, +0.80], no detectable difference |
| faithfulness | 0.80 | 0.85 | +0.05 [-0.35, +0.40], no detectable difference |
| not blocked | 0.70 | 0.70 | 0.00 |

Seven refusals turned into answers (`dt-01`, `dt-02`, `dc-01`, `dc-03` and the three `ds-`),
which is failure mode 3 going away: the answer existed all along, in a table cell, a column
or a scan. One went the other way: `dd-03` was answered from the raw HTML and refused after,
with the release notes chunk at rank 1, so that is the model's call, not retrieval's. Both
`dn-` cases still refuse (`dn-01` refused, `dn-02` blocked), as they should.

Six of the 20 questions are blocked before retrieval in both runs, by the input topic check
("question is outside AI engineering"): `dt-04`, `dt-06`, `dc-02`, `dd-02`, `dh-03` and
`dn-02`. Price tiers, team aliases and an incident are not AI-engineering questions to that
check, and extraction cannot change that. The full run's ceiling on this set is therefore 14
answerable questions, and the judged metrics are means over fewer still, which is why their
intervals are so wide.

## Gotchas

- **Stream order is the trap the lab says it is.** `pdftotext -raw` on the fleet report reads
  "The fleet served 412 million requests in the The A-pool grew from 24 to 40 cards. Each
  card second quarter, up 38 percent on the first. holds one 8B model...": every line of the
  page alternates columns. Word positions fix it completely; nothing about the content stream
  has to be understood.
- **Exact duplicates tie, and the tie is broken arbitrarily.** The mirror's chunks are
  identical to the original's, so they score identically and which one ranks first is down to
  the store. `dd-02` was rank 1 after extraction and rank 2 after OCR, with nothing about the
  release notes changed in between. Any MRR change on duplicated content before
  deduplication is noise of this kind.
- **The input topic check blocks six of the 20 questions** in a full run, before
  retrieval (see Answers). For a document collection outside AI engineering, that check
  needs its topics widened or turning off; `Guardrails.check_input(question,
  topic_scope=False)` is the existing switch.
- **The 0.8 Jaccard threshold misses the export.** The mirror is an exact duplicate once
  the navigation is stripped (similarity 1.0), but the HTML price list and its PDF export
  score 0.67 on word 5-shingles (0.77 on 3-shingles): the colspan cell is three cells in one
  and one cell plus two blanks in the other, the caption sits above one table and below the
  other, and the export has a footer. Unrelated documents in the set score at most 0.003, so
  0.6 has a wide margin here. On a real collection, check the distribution of pair
  similarities before picking the number; two versions of the same release notes will sit
  in between.
- **Specks become characters.** Tesseract on the rendered page as it is read "falling over"
  for "failing over", "circult", "Adda power budget" and garbled the subject line, with a
  mean word confidence of 81.5, which looks fine. A 3x3 median filter fixed all of those.
  What is left is the lab's own warning: `16 A` came back as `16 Acarried` and `20 A` as
  `20A`. Mean confidence does not flag either kind of error.
- **Binarising alone made OCR worse** (five of seven checked phrases wrong instead of one),
  because the threshold kept the specks. Denoise first.
- **A single line split by a wide gap stays one line.** The XY-cut only cuts a region
  vertically when it also has more than one line, otherwise a header like `Report ...
  Internal - do not forward` would be cut into two lines, but it also means a two-column
  block that is exactly one line tall comes out as one line. Rare in practice; worth knowing
  when a short final line of a column looks merged.
- **Digits in the furniture key.** Normalising digits makes `Page 1 of 2` repeat, but it
  would also make two genuinely different lines at the same height on different pages
  (`Body 1`, `Body 2`) look like furniture. The repetition rule needs both the same height
  and more than half the pages.
- **The existing hook tests assumed an empty registry.** Registering at import time changes
  what every `load_source()` call sees; any test that wants the old behaviour has to empty
  `EXTRACTORS` itself.
- **Untrusted markup can exhaust memory or the stack.** The first version used `colspan` and
  `rowspan` as written, so one `<td colspan="1000000000">` made the row loop append a billion
  strings, and padding 200 one-cell rows to a single 1,000-column row built 201,000 cells
  from a few kilobytes of HTML. The tree walks (`find`, `_inline`, `_blocks`) and the XY-cut
  recursed once per level, so a page nested 10,000 elements deep, or a PDF page of a few
  thousand thin lines whose equal gaps peel one line per cut, raised `RecursionError` and
  stopped the whole ingest. The fix: spans clamped to HTML's limits (1000 and 65534), a
  100,000-cell cap per table that leaves the table out with a `corpus.table_skip` record,
  nesting past 200 levels skipped in the tree builder, and the XY-cut on an explicit stack.
  The loader also catches an extractor's exception and skips that one file with a
  `corpus.skip` record, so a failure nobody anticipated costs a document, not the ingest.
  Tests in `tests/test_documents_extract.py` cover each case and fail on the first version.
- **The cell cap first counted only the cells a row contains.** Copies made by `rowspan`
  were not counted, so one `<td rowspan="65534" colspan="1000">` followed by 65,533 empty
  `<tr></tr>` (about half a megabyte of HTML) counted 1,000 cells while the loop built 65
  million. The padding check after the loop would have rejected the result, but only once it
  was in memory. Each copy now counts as it is made, so that table stops at 100,001 cells
  (`test_rowspan_copies_alone_push_a_table_past_the_cap`).
- **Past the depth cap, the text still got through.** The first depth cap only stopped
  opening elements: their end tags were dropped, but `handle_data` kept appending their
  text to the deepest open element, so whatever was nested 10,000 deep still reached the
  chunks, run together with the text at level 200. The builder now keeps a stack of the
  skipped tag names and drops data, nested tags and end tags until the subtree closes; an
  end tag that matches an element above the subtree closes the subtree with it, and a stray
  one inside it is ignored, as on the real stack
  (`test_text_past_the_depth_cap_is_dropped_until_the_subtree_closes`).
- **A cap can hide a quadratic loop.** The first version of that skip scanned the list of
  skipped names backwards on every end tag. 50,000 unclosed `<i>` past the cap, then 50,000
  `</b>` that match none of them, took over a minute to parse. Counting the open names per
  list makes an unmatched end tag a dictionary lookup, and a matching one walks only the
  elements it closes, each of which was pushed once: the same page parses in about 0.2
  seconds (`test_many_unclosed_skipped_tags_and_stray_end_tags_parse_in_linear_time`).
- **One hostile PDF stopped the whole ingest.** The loader called the extractor with no
  `try`, so anything it raised (pdfminer's `PDFSyntaxError` on a malformed file, a
  `RecursionError`, Pillow's `DecompressionBombError`) ended `./slop ingest` for every source.
  The PDF path had no bounds either: every page was read, an image-only page was rendered at
  300 DPI whatever its size (a 200-inch MediaBox is a 60000x60000 render), and Tesseract ran
  with no time limit, so a noisy page could hang the ingest. The loader now catches the
  exception and logs `corpus.skip` with `reason="extractor failed: ..."`; `pdf_pages()` stops
  at 500 pages; `ocr_page()` skips a page whose render would pass 50 million pixels before
  drawing it; and Tesseract gets 60 seconds, after which its `RuntimeError` skips the file
  under the same `try`
  (`test_an_extractor_that_raises_skips_that_file_and_the_ingest_goes_on`,
  `test_a_page_too_large_to_render_is_skipped_before_it_is_drawn`).
- **A timeout per page is not a bound per file.** With 60 seconds per page and 500 pages, one
  PDF of noisy image pages could hold the ingest for over eight hours. Every page of a
  document now shares one 300-second OCR deadline: each Tesseract call gets the smaller of
  60 seconds and the time left, and once nothing is left `ocr_page()` raises `OcrTimeout`
  before rendering the next page, so the loader skips the file
  (`test_a_document_that_uses_up_its_ocr_time_is_skipped`).
- **A page cap checked in the loop comes too late.** The first cap broke out of
  `for page in pdf.pages` at page 501, but pdfplumber builds that list in full on first use,
  one page object for every page of the file. Opening the file with `pages=range(1, 501)`
  builds objects for the first 500 only (`test_pages_past_the_cap_are_not_read`).
- **Review exercises apply diffs against `config.py` with context.** Adding settings in the
  middle of the file broke `git apply --check` for one of them; new settings went next to
  `chunk_size` instead, outside every exercise's hunk.

## What to try next

- Keep the page number (the stretch goal): `pdf_pages()` already knows it per line; carry it
  into the heading path (`... > p. 2`) or a chunk metadata field and print it in citations.
- Repeat a table's header in every chunk that holds its rows. The tables here fit in one
  chunk, so it never mattered; a 200-row table would be split by size and lose its header
  after the first chunk.
- A pairwise similarity histogram over a real collection, and MinHash with LSH
  (`datasketch==2.0.0`) once comparing every pair is too slow.
- Tables without vertical or horizontal rules (whitespace-aligned columns): pdfplumber's
  `text` strategy, or cluster word `x0` values across consecutive lines.
- A small vision model on the scanned memo (unload the chat model first), to see whether it
  keeps `16 A` and `20 A` apart from the next word where Tesseract did not, and at what cost
  per page.

## Changelog

- 2026-10-29: bounded the extractors against hostile input (span clamps, a per-table cell
  cap, a nesting-depth cap, an iterative XY-cut) and described the hazard under Gotchas;
  the code and snippets above show the bounded versions.
- 2026-10-29: row-span copies now count toward the table cell cap, and elements past the
  depth cap are dropped with their text instead of flattened into their ancestor, with end
  tags matched through per-name counts so the skip stays linear; all three are described
  under Gotchas.
- 2026-10-29: an extractor that raises now skips its file instead of ending the ingest, and
  the PDF extractor caps pages when it opens the file, OCR render size, and Tesseract time
  per page and per document; the loader, registration and OCR snippets show the new code
  and Gotchas describes each hazard.
