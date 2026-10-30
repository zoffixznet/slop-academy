"""Document extractors and deduplication: HTML to markdown, layout-aware PDF parsing (reading
order, ruled tables, running headers, headings from font size), OCR of pages without a text
layer, and dropping duplicate documents with a canonical-copy rule."""

from __future__ import annotations

import logging
import sys
import time
import types
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from slop_academy.config import Settings
from slop_academy.corpus import extract
from slop_academy.corpus import load as corpus_load
from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.dedup import canonical_rank, deduplicate
from slop_academy.corpus.extract import (
    Box,
    Line,
    PdfPage,
    drop_furniture,
    heading_levels,
    html_to_markdown,
    reading_order,
    register_extractors,
    resolve_link,
)
from slop_academy.corpus.load import Document, load_source
from slop_academy.corpus.manifest import load_manifest
from slop_academy.runtime import build_runtime, run_ingest
from slop_academy.store.embeddings import HashEmbedder, HashingBM25

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "evals" / "documents"
FILES = DOCUMENTS / "files"

# --- HTML ------------------------------------------------------------------------------------

PAGE = """<!DOCTYPE html><html><head><title>Prices - Example</title>
<link rel="canonical" href="../prices.html"></head><body>
<nav><a href="/">Home</a></nav>
<div class="cookie-banner" role="dialog"><p>We use cookies.</p></div>
<main>
<h1>Prices</h1>
<p>Per million <code>tokens</code>.<br>Effective today.</p>
<table><caption>By model</caption>
<thead><tr><th>Model</th><th>Tier</th><th>In</th><th>Out</th></tr></thead>
<tr><th rowspan="2">small</th><td>Standard</td><td>$1</td><td>$2</td></tr>
<tr><td>Priority</td><td colspan="2">Not offered</td></tr>
</table>
<ol><li>One<ul><li>nested</li></ul></li><li>Two</li></ol>
<dl><dt>Question?</dt><dd>The answer.</dd></dl>
</main>
<footer><p>Footer on every page.</p></footer>
</body></html>"""


def test_html_keeps_the_content_and_drops_the_site_furniture():
    md = html_to_markdown(PAGE)
    assert md.startswith("---\ncanonical: '../prices.html'\n---\n# Prices\n")
    for gone in ("Home", "cookies", "Footer", "Prices - Example"):
        assert gone not in md
    assert "Per million `tokens`.\nEffective today." in md
    assert "1. One\n   - nested\n2. Two" in md
    assert "**Question?**\nThe answer." in md


def test_html_tables_copy_rowspans_down_and_repeat_colspans():
    md = html_to_markdown(PAGE)
    assert "Table: By model\n\n| Model | Tier | In | Out |\n| --- | --- | --- | --- |" in md
    assert "| small | Standard | $1 | $2 |" in md
    assert "| small | Priority | Not offered | Not offered |" in md


def _table_skips(caplog) -> list[dict]:
    return [
        r.slop for r in caplog.records if getattr(r, "slop", {}).get("event") == "corpus.table_skip"
    ]


def test_a_huge_colspan_is_clamped_to_html_s_limit():
    # Unclamped, this one cell would make the row loop append a billion strings.
    md = html_to_markdown(
        '<table><tr><th colspan="1000000000">Wide</th></tr><tr><td>x</td></tr></table>'
    )
    head = md.splitlines()[0]
    assert head.count("Wide") == extract.MAX_COLSPAN == 1000


def test_a_huge_rowspan_is_clamped_and_its_copies_count_against_the_cap(caplog):
    rows = "".join("<tr><td>r</td></tr>" for _ in range(150))
    html = f'<table><tr><td rowspan="1000000000" colspan="1000">big</td></tr>{rows}</table>'
    with caplog.at_level(logging.INFO, logger=extract.log.name):
        md = html_to_markdown(html)
    assert "big" not in md  # 151 rows of 1,000 copies each is past the cap: the table is out
    assert [s["cells"] > extract.MAX_TABLE_CELLS for s in _table_skips(caplog)] == [True]
    small = html_to_markdown(
        '<table><tr><th>h</th><th>k</th></tr><tr><td rowspan="70000">a</td><td>1</td></tr>'
        "<tr><td>2</td></tr></table>"
    )
    assert "| a | 1 |" in small and "| a | 2 |" in small  # copied into the rows that exist


def test_an_over_wide_table_is_left_out_with_a_log_record(caplog):
    # Every row is cheap on its own; padding 200 short rows to the one wide row is not.
    rows = "".join("<tr><td>r</td></tr>" for _ in range(200))
    html = (
        '<main><p>Before the table.</p><table><tr><td colspan="1000">w</td></tr>'
        f"{rows}</table><p>After the table.</p></main>"
    )
    with caplog.at_level(logging.INFO, logger=extract.log.name):
        md = html_to_markdown(html)
    assert "Before the table." in md and "After the table." in md
    assert "| w |" not in md and "| r |" not in md
    assert [s["cells"] for s in _table_skips(caplog)] == [1000 * 201]


def test_rowspan_copies_alone_push_a_table_past_the_cap(caplog):
    # One literal cell, 1,000 columns wide and spanning down; the rows below hold no cells at
    # all, so every cell past the first row is a copy. The count stops at the cap.
    rows = "<tr></tr>" * 200
    html = f'<table><tr><td rowspan="65534" colspan="1000">copy</td></tr>{rows}</table>'
    with caplog.at_level(logging.INFO, logger=extract.log.name):
        md = html_to_markdown(html)
    assert "copy" not in md
    assert [s["cells"] for s in _table_skips(caplog)] == [extract.MAX_TABLE_CELLS + 1]


def test_ten_thousand_nested_elements_are_skipped_not_a_recursion_error():
    depth = 10_000
    html = (
        "<html><body><main>"
        + "<div><ul><li><span>" * (depth // 4)
        + "deep <b>text</b> is dropped"
        + "</span></li></ul></div>" * (depth // 4)
        + "<p>Sibling after the nesting.</p></main></body></html>"
    )
    md = html_to_markdown(html)
    assert "dropped" not in md
    assert "Sibling after the nesting." in md
    root = extract.parse_html(html)
    deepest, levels = root, 0
    while any(isinstance(c, extract.Node) for c in deepest.children):
        deepest = next(c for c in deepest.children if isinstance(c, extract.Node))
        levels += 1
    assert levels <= extract.MAX_DEPTH + 1


def test_text_past_the_depth_cap_is_dropped_until_the_subtree_closes():
    half = 150  # two halves of 150: the inner half starts below MAX_DEPTH and crosses it
    html = (
        "<main>"
        + "<div>" * half
        + "<p>Shallow text.</p>"
        + "<div>" * half
        # an unclosed tag, a stray end tag and a self-closing tag inside the skipped subtree
        + "Deep text <i>unclosed </span> <br/> more deep text"
        + "</div>" * half
        + "<p>After the subtree.</p>"
        + "</div>" * half
        + "<p>After the nesting.</p></main>"
    )
    md = html_to_markdown(html)
    assert "Deep text" not in md and "more deep text" not in md
    assert "Shallow text." in md
    assert "After the subtree." in md and "After the nesting." in md
    assert (
        md.index("Shallow text.") < md.index("After the subtree.") < md.index("After the nesting.")
    )


def test_many_unclosed_skipped_tags_and_stray_end_tags_parse_in_linear_time():
    # Past the depth cap, 50,000 tags left open, 50,000 end tags that match none of them and
    # 50,000 that close them one at a time: a scan per end tag would be quadratic.
    n = 50_000
    html = (
        "<main>"
        + "<div>" * (extract.MAX_DEPTH + 1)
        + "<i>" * n
        + "hidden"
        + "</b>" * n
        + "</i>" * n
        + "</div>" * (extract.MAX_DEPTH + 1)
        + "<p>After the nesting.</p></main>"
    )
    start = time.perf_counter()
    md = html_to_markdown(html)
    assert time.perf_counter() - start < 1.0
    assert "hidden" not in md and "After the nesting." in md


def test_html_without_a_heading_takes_its_title_from_the_title_element():
    md = html_to_markdown("<html><head><title>Only a title</title></head><body><p>Text.</p></body>")
    assert md.startswith("---\ntitle: 'Only a title'\n---\nText.")


def test_canonical_links_resolve_against_the_document_path():
    assert (
        resolve_link("mirror/release-notes.html", "../release-notes.html") == "release-notes.html"
    )
    assert resolve_link("a/b.html", "c.html#top") == "a/c.html"
    assert resolve_link("b.html", "../../outside.html") is None
    assert resolve_link("b.html", "https://example.com/b.html") is None


# --- PDF layout (no PDF library needed) ------------------------------------------------------


def _word(x0: float, top: float, text: str, size: float = 10, bold: bool = False) -> Box:
    return Box(x0, top, x0 + 6 * len(text), top + size, text, size, bold)


def test_reading_order_reads_one_column_before_the_next():
    # Lines drawn left, right, left, right: the order a stream-order parser returns them in.
    words = [
        _word(50, 100, "left-one"),
        _word(320, 100, "right-one"),
        _word(50, 113, "left-two"),
        _word(320, 113, "right-two"),
    ]
    lines = [" ".join(w.text for w in line) for line in reading_order(words)]
    assert lines == ["left-one", "left-two", "right-one", "right-two"]


def test_reading_order_handles_thousands_of_lines_without_recursing():
    # Equal gaps make every cut peel one line off the bottom: a recursive XY-cut goes one
    # call deeper per line and fails long before 3,000.
    words = [_word(50, 100 + 12 * i, f"line-{i}") for i in range(3000)]
    lines = [" ".join(w.text for w in line) for line in reading_order(words)]
    assert lines == [f"line-{i}" for i in range(3000)]


def test_a_full_width_line_above_two_columns_comes_first():
    words = [
        _word(50, 60, "a title that runs across the whole page width ok"),
        _word(50, 100, "left"),
        _word(320, 100, "right"),
        _word(50, 113, "left2"),
        _word(320, 113, "right2"),
    ]
    order = [line[0].text for line in reading_order(words)]
    assert order == [words[0].text, "left", "left2", "right", "right2"]


def _line(top: float, text: str, size: float = 10, bold: bool = False) -> Line:
    return Line(top, top + size, 50, text, size, bold)


def test_running_headers_footers_and_page_numbers_are_dropped():
    pages = [
        PdfPage(
            n, 792, [_line(25, "Report - internal"), _line(300, body), _line(748, f"Page {n} of 2")]
        )
        for n, body in ((1, "Alpha"), (2, "Beta"))
    ]
    kept = drop_furniture(pages)
    assert [[ln.text for ln in p.lines] for p in kept] == [["Alpha"], ["Beta"]]
    # Repetition at the same height is furniture on a multi-page document even off the margin.
    pages = [PdfPage(n, 792, [_line(100, "Draft"), _line(300 + n, f"Body {n}")]) for n in (1, 2)]
    assert [ln.text for p in drop_furniture(pages) for ln in p.lines] == ["Body 1", "Body 2"]


def test_heading_levels_come_from_the_largest_sizes_above_the_body():
    lines = [_line(0, "Title", 18), _line(0, "Section", 14), _line(0, "Entry", 11, bold=True)]
    lines += [_line(0, "body text " * 20, 9.5), _line(0, "Label", 9.5, bold=True)]
    assert heading_levels(lines) == {18: 1, 14: 2, 11: 3}


# --- PDF files (pdfplumber) ------------------------------------------------------------------

pdf = pytest.mark.skipif(".pdf" not in corpus_load.EXTRACTORS, reason="needs the documents extra")


@pytest.fixture
def no_ocr(monkeypatch):
    monkeypatch.setattr(extract, "tesseract_available", lambda: False)


@pdf
def test_the_two_column_page_comes_out_one_column_at_a_time(no_ocr):
    md = extract.extract_pdf(FILES / "fleet-report-2026q2.pdf")
    order = [
        md.index(h) for h in ("## 1. Summary", "## 3. Costs", "## 2. Capacity", "## 4. Incidents")
    ]
    assert order == sorted(order)
    assert "Prefix caching was switched on on 12 June: the shared system prompt" in md
    for furniture in ("Internal - do not forward", "Page 1 of 2", "Larkspur Labs - Platform"):
        assert furniture not in md


@pdf
def test_a_ruled_table_becomes_a_markdown_table_with_joined_header_cells(no_ocr):
    md = extract.extract_pdf(FILES / "fleet-report-2026q2.pdf")
    assert (
        "| Configuration | Weights | Max batch | Throughput (tokens/s) | p95 latency (ms) |" in md
    )
    assert "| vLLM, AWQ, prefix cache | awq-int4 | 64 | 4,610 | 1,240 |" in md
    export = extract.extract_pdf(FILES / "price-list-export.pdf")
    assert "| lark-chat-70b | Priority | $1.05 | $3.10 | 32K |" in export  # blank cell filled


@pdf
def test_headings_marked_only_by_font_size_are_recovered(no_ocr):
    md = extract.extract_pdf(FILES / "quantization-notes.pdf")
    assert md.startswith("# Quantization notes for serving\n\n## Weight formats\n\n### AWQ\n")
    doc = Document("documents", "q.pdf", "Quantization notes", None, md, extracted=True)
    headings = [c.heading for c in chunk_document(doc)]
    assert "Quantization notes for serving > Weight formats > GGUF Q4_K_M" in headings


@pdf
def test_a_page_without_a_text_layer_needs_ocr(no_ocr, caplog):
    with caplog.at_level(logging.INFO, logger=extract.log.name):
        assert extract.extract_pdf(FILES / "scanned-incident-memo.pdf").strip() == ""
    events = [getattr(r, "slop", {}) for r in caplog.records]
    assert any(
        e.get("event") == "corpus.skip" and e.get("reason") == "no text layer and no OCR"
        for e in events
    )
    pages = extract.pdf_pages(FILES / "scanned-incident-memo.pdf", ocr=lambda page: "Read\n\nback")
    assert pages[0].ocr and [ln.text for ln in pages[0].lines] == ["Read", "back"]
    # Pages with text are never sent to OCR.
    calls = []
    extract.pdf_pages(FILES / "quantization-notes.pdf", ocr=lambda page: calls.append(page) or "")
    assert calls == []


@pdf
@pytest.mark.skipif(not extract.tesseract_available(), reason="needs pytesseract and Tesseract")
def test_tesseract_reads_the_scanned_memo():
    md = extract.extract_pdf(FILES / "scanned-incident-memo.pdf")
    for phrase in ("lost power for 47 minutes", "failing over to rack C7", "Due 28 March"):
        assert phrase in md


@pdf
def test_pages_past_the_cap_are_not_read(no_ocr, monkeypatch, caplog):
    import pdfplumber

    opened = []
    real_open = pdfplumber.open

    def recording_open(*args, **kwargs):
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(pdfplumber, "open", recording_open)
    monkeypatch.setattr(extract, "MAX_PDF_PAGES", 1)
    with caplog.at_level(logging.INFO, logger=extract.log.name):
        pages = extract.pdf_pages(FILES / "fleet-report-2026q2.pdf")
    assert [p.number for p in pages] == [1]
    assert [len(pdf.pages) for pdf in opened] == [1]  # no page object past the cap was built
    skips = [r.slop for r in caplog.records if getattr(r, "slop", {}).get("event") == "corpus.skip"]
    assert skips == [
        {
            "event": "corpus.skip",
            "path": "fleet-report-2026q2.pdf",
            "pages": 2,
            "reason": "pages past 1 are not read",
        }
    ]


class _FakeTesseract(types.ModuleType):
    """Stands in for pytesseract: records each call's keyword arguments, reads one word."""

    def __init__(self):
        super().__init__("pytesseract")
        self.Output = types.SimpleNamespace(DICT="dict")
        self.calls: list[dict] = []

    def image_to_data(self, image, **kwargs):
        self.calls.append(kwargs)
        return {"text": ["Read"], "conf": ["91"], "block_num": [1], "par_num": [1]}


def _page(width: float, height: float):
    from PIL import Image

    def to_image(resolution):
        return types.SimpleNamespace(original=Image.new("L", (8, 8), 255))

    return types.SimpleNamespace(width=width, height=height, page_number=1, to_image=to_image)


def test_a_page_too_large_to_render_is_skipped_before_it_is_drawn(monkeypatch, caplog):
    tesseract = _FakeTesseract()
    monkeypatch.setitem(sys.modules, "pytesseract", tesseract)
    page = _page(14_400, 14_400)  # a 200-inch square: 60000x60000 pixels at 300 DPI
    page.to_image = lambda resolution: pytest.fail("the page was rendered")
    with caplog.at_level(logging.INFO, logger=extract.log.name):
        assert extract.ocr_page(page) == ""
    assert tesseract.calls == []
    reasons = [r.slop["reason"] for r in caplog.records if getattr(r, "slop", {}).get("page")]
    assert reasons == ["page too large to OCR: 3600000000 pixels at 300 DPI"]


def test_tesseract_gets_a_timeout(monkeypatch):
    tesseract = _FakeTesseract()
    monkeypatch.setitem(sys.modules, "pytesseract", tesseract)
    assert extract.ocr_page(_page(612, 792)) == "Read"  # a US Letter page is read as usual
    assert tesseract.calls[0]["timeout"] == extract.OCR_TIMEOUT == 60
    # With a document deadline, the page gets what is left of it when that is less.
    extract.ocr_page(_page(612, 792), deadline=time.monotonic() + 5)
    assert 0 < tesseract.calls[1]["timeout"] <= 5


def test_a_used_up_ocr_deadline_stops_before_the_page_is_rendered(monkeypatch):
    tesseract = _FakeTesseract()
    monkeypatch.setitem(sys.modules, "pytesseract", tesseract)
    page = _page(612, 792)
    page.to_image = lambda resolution: pytest.fail("the page was rendered")
    with pytest.raises(extract.OcrTimeout):
        extract.ocr_page(page, deadline=time.monotonic() - 1)
    assert tesseract.calls == []


@pdf
def test_a_document_that_uses_up_its_ocr_time_is_skipped(monkeypatch, caplog):
    """The OCR deadline is per document: every image page of one file shares it, and the
    loader skips the file once it is spent."""
    tesseract = _FakeTesseract()
    monkeypatch.setitem(sys.modules, "pytesseract", tesseract)
    monkeypatch.setattr(extract, "tesseract_available", lambda: True)
    monkeypatch.setattr(extract, "OCR_DOCUMENT_TIMEOUT", 0)
    manifest = load_manifest(DOCUMENTS / "sources.yaml")
    with caplog.at_level(logging.INFO, logger=corpus_load.log.name):
        docs = {d.path for d in load_source(manifest, manifest.get("documents"), Path("unused"))}
    assert "scanned-incident-memo.pdf" not in docs and "fleet-report-2026q2.pdf" in docs
    assert tesseract.calls == []
    skips = {
        r.slop["path"]: r.slop["reason"]
        for r in caplog.records
        if getattr(r, "slop", {}).get("event") == "corpus.skip"
    }
    assert skips["scanned-incident-memo.pdf"] == (
        "extractor failed: OcrTimeout: OCR used its 0 seconds for this document"
    )


def test_registration_needs_only_the_standard_library_for_html(monkeypatch):
    registry: dict = {}
    monkeypatch.setitem(__import__("sys").modules, "pdfplumber", None)  # import fails
    register_extractors(registry)
    assert sorted(registry) == [".htm", ".html"]


# --- deduplication ---------------------------------------------------------------------------

BODY = " ".join(f"word{i}" for i in range(200))


def _doc(path: str, text: str = BODY, canonical: str | None = None) -> Document:
    return Document("docs", path, path, None, text, extracted=True, canonical=canonical)


def test_exact_duplicates_collapse_to_the_copy_the_others_name_as_canonical():
    docs = [
        _doc("a.html", canonical="b.html"),
        _doc("b.html"),
        _doc("other.html", "unrelated " * 50),
    ]
    kept, dropped = deduplicate(docs)
    assert [d.path for d in kept] == ["b.html", "other.html"]
    assert [(d.dropped.path, d.kept.path, d.reason) for d in dropped] == [
        ("a.html", "b.html", "exact")
    ]


def test_near_duplicates_keep_the_original_over_an_export_and_a_mirror():
    export = _doc("prices-export.pdf", BODY + " exported from prices.html on 30 June")
    mirror = _doc("mirror/prices.html", "read only mirror " + BODY)
    kept, dropped = deduplicate([export, mirror, _doc("prices.html")])
    assert [d.path for d in kept] == ["prices.html"]
    assert {d.dropped.path: d.reason for d in dropped} == {
        "prices-export.pdf": "near",
        "mirror/prices.html": "near",
    }
    assert all(0.6 <= d.similarity < 1 for d in dropped)


def test_documents_below_the_threshold_are_both_kept():
    half = " ".join(BODY.split()[:100]) + " " + " ".join(f"other{i}" for i in range(100))
    kept, dropped = deduplicate([_doc("a.md"), _doc("b.md", half)])
    assert len(kept) == 2 and dropped == []
    kept, _ = deduplicate([_doc("a.md"), _doc("b.md", half)], threshold=0.3)
    assert [d.path for d in kept] == ["a.md"]


def test_the_canonical_rank_prefers_markdown_then_html_then_pdf():
    group = [_doc("x.pdf"), _doc("x.html"), _doc("x.md"), _doc("deep/x.md")]
    assert [d.path for d in sorted(group, key=lambda d: canonical_rank(d, group))] == [
        "x.md",
        "deep/x.md",
        "x.html",
        "x.pdf",
    ]


def test_the_sample_set_drops_the_mirror_and_the_export(no_ocr):
    if ".pdf" not in corpus_load.EXTRACTORS:
        pytest.skip("needs the documents extra")
    manifest = load_manifest(DOCUMENTS / "sources.yaml")
    docs = load_source(manifest, manifest.get("documents"), Path("unused"))
    kept, dropped = deduplicate(docs)
    assert {d.dropped.path: d.kept.path for d in dropped} == {
        "mirror/release-notes.html": "release-notes.html",
        "price-list-export.pdf": "price-list.html",
    }
    assert len(kept) == len(docs) - 2


def _ingest(tmp_path: Path, dedup: bool):
    s = Settings(data_dir=tmp_path / str(dedup), dedup_documents=dedup)
    client = QdrantClient(":memory:")
    with build_runtime(s, client=client, dense=HashEmbedder(), sparse=HashingBM25()) as rt:
        return run_ingest(rt)[0]


def test_run_ingest_deduplicates_when_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("SLOP_CORPUS_MANIFEST", str(DOCUMENTS / "sources.yaml"))
    monkeypatch.setattr(extract, "tesseract_available", lambda: False)
    plain = _ingest(tmp_path, dedup=False)
    deduped = _ingest(tmp_path, dedup=True)
    assert plain.duplicates == []
    assert "mirror/release-notes.html (kept release-notes.html, exact)" in deduped.duplicates
    assert deduped.documents == plain.documents - len(deduped.duplicates)
