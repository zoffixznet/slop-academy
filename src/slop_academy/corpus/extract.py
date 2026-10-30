"""Extractors for documents that are not markdown: HTML pages and PDFs (with OCR for pages that
have no text layer). Each one takes a file's path and returns markdown the chunker splits by
heading. `register_extractors()` adds the ones whose libraries are installed to the loader's
registry: HTML needs only the standard library, PDFs need the `documents` extra (pdfplumber),
and OCR also needs pytesseract and the Tesseract binary."""

from __future__ import annotations

import re
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import partial
from html.parser import HTMLParser
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Any

from ..logs import get_logger, log_event

log = get_logger("corpus")

# --- HTML ------------------------------------------------------------------------------------

VOID = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
# Site furniture and things that are not text: navigation, banners, footers, scripts, forms.
SKIP_TAGS = frozenset(
    {
        "script",
        "style",
        "nav",
        "header",
        "footer",
        "aside",
        "noscript",
        "template",
        "form",
        "button",
        "svg",
        "iframe",
    }
)
# Limits for hostile or broken markup. HTML caps colspan at 1000 and rowspan at 65534; a table
# that would still expand past MAX_TABLE_CELLS (row-span copies included) is left out rather
# than built in memory; and elements nested deeper than MAX_DEPTH are skipped with their whole
# subtree, text included, so the recursive walks below never run out of stack.
MAX_COLSPAN = 1000
MAX_ROWSPAN = 65534
MAX_TABLE_CELLS = 100_000
MAX_DEPTH = 200
SKIP_ROLES = frozenset({"dialog", "alertdialog", "banner", "navigation", "contentinfo", "search"})
SKIP_CLASSES = ("cookie", "consent", "breadcrumb", "skip-link")
BLOCKS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "main",
        "ul",
        "ol",
        "dl",
        "dt",
        "dd",
        "li",
        "table",
        "pre",
        "blockquote",
        "figure",
        "figcaption",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
    }
)


@dataclass
class Node:
    tag: str
    attrs: dict[str, str] = field(default_factory=dict)
    children: list[Node | str] = field(default_factory=list)

    def find(self, tag: str) -> Node | None:
        for child in self.children:
            if isinstance(child, Node):
                if child.tag == tag:
                    return child
                found = child.find(tag)
                if found is not None:
                    return found
        return None

    def find_all(self, tag: str) -> Iterable[Node]:
        for child in self.children:
            if isinstance(child, Node):
                if child.tag == tag:
                    yield child
                yield from child.find_all(tag)


class _TreeBuilder(HTMLParser):
    """A forgiving DOM: an end tag closes the nearest open element of that name, stray end
    tags are ignored, and void elements never open. Past MAX_DEPTH open elements, a start tag
    opens a skipped subtree: its text, nested tags and end tags are dropped until it closes."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("#root")
        self.stack = [self.root]
        self.skipping: list[str] = []  # open elements past MAX_DEPTH, outermost first
        # How many elements of each name are open on each list, so an end tag that matches
        # nothing is dropped without a scan and a matching one only walks what it closes:
        # every end tag costs amortised O(1), however many tags a page leaves unclosed.
        self.open_names: Counter[str] = Counter()
        self.skipped_names: Counter[str] = Counter()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.skipping or len(self.stack) > MAX_DEPTH:
            if tag not in VOID:
                self.skipping.append(tag)
                self.skipped_names[tag] += 1
            return
        node = Node(tag, {k: v or "" for k, v in attrs})
        self.stack[-1].children.append(node)
        if tag not in VOID:
            self.stack.append(node)
            self.open_names[tag] += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.skipping:
            return
        self.stack[-1].children.append(Node(tag, {k: v or "" for k, v in attrs}))

    def handle_endtag(self, tag: str) -> None:
        # Inside a skipped subtree the same rules apply to the skipped names; an end tag that
        # only an open element above the subtree matches closes the subtree as well.
        if self.skipped_names[tag]:
            while True:
                name = self.skipping.pop()
                self.skipped_names[name] -= 1
                if name == tag:
                    return
        if self.open_names[tag]:
            while True:
                name = self.stack.pop().tag
                self.open_names[name] -= 1
                if name == tag:
                    break
            self.skipping.clear()
            self.skipped_names.clear()

    def handle_data(self, data: str) -> None:
        if not self.skipping:
            self.stack[-1].children.append(data)


def parse_html(html: str) -> Node:
    builder = _TreeBuilder()
    builder.feed(html)
    builder.close()
    return builder.root


def _skipped(node: Node) -> bool:
    if node.tag in SKIP_TAGS or node.attrs.get("role", "").lower() in SKIP_ROLES:
        return True
    if "hidden" in node.attrs or node.attrs.get("aria-hidden") == "true":
        return True
    classes = node.attrs.get("class", "").lower()
    return any(c in classes for c in SKIP_CLASSES)


def _inline(node: Node | str) -> str:
    """Inline text with code, emphasis and line breaks kept as markdown; whitespace collapsed."""
    if isinstance(node, str):
        return re.sub(r"\s+", " ", node)
    if _skipped(node):
        return ""
    if node.tag == "br":
        return "\n"
    inner = "".join(_inline(c) for c in node.children)
    if node.tag == "code" and inner.strip():
        return f"`{inner.strip()}`"
    if node.tag in ("strong", "b") and inner.strip():
        return f"**{inner.strip()}**"
    if node.tag in ("em", "i") and inner.strip():
        return f"*{inner.strip()}*"
    return inner


def _clean(text: str) -> str:
    return "\n".join(" ".join(line.split()) for line in text.split("\n")).strip()


def _blocks(node: Node, depth: int = 0) -> list[str]:
    """Markdown blocks for a node's children: runs of inline content become paragraphs."""
    out: list[str] = []
    inline: list[str] = []

    def flush() -> None:
        text = _clean("".join(inline))
        if text:
            out.append(text)
        inline.clear()

    for child in node.children:
        if isinstance(child, str) or child.tag not in BLOCKS:
            inline.append(_inline(child))
            continue
        flush()
        if not _skipped(child):
            out.extend(_block(child, depth))
    flush()
    return out


def _block(node: Node, depth: int) -> list[str]:
    tag = node.tag
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        text = _clean(_inline(node)).replace("\n", " ")
        return [f"{'#' * int(tag[1])} {text}"] if text else []
    if tag in ("ul", "ol"):
        return [_list(node, depth)]
    if tag == "dl":
        return _definition_list(node, depth)
    if tag == "table":
        return [html_table(node)]
    if tag == "pre":
        text = "".join(c if isinstance(c, str) else _text(c) for c in node.children)
        return [f"```\n{text.strip(chr(10))}\n```"]
    if tag == "hr":
        return []
    return _blocks(node, depth)


def _text(node: Node | str) -> str:
    if isinstance(node, str):
        return node
    return "".join(_text(c) for c in node.children)


def _list(node: Node, depth: int) -> str:
    lines: list[str] = []
    indent = "   " * depth
    for n, item in enumerate(
        (c for c in node.children if isinstance(c, Node) and c.tag == "li"), 1
    ):
        marker = f"{n}." if node.tag == "ol" else "-"
        parts = _blocks(item, depth + 1)
        if not parts:
            continue
        first, *rest = parts
        lines.append(f"{indent}{marker} {first}")
        lines.extend(rest)  # nested lists come back already indented one level deeper
    return "\n".join(lines)


def _definition_list(node: Node, depth: int) -> list[str]:
    """A term in bold with its definition under it, one block per pair, so a chunk that holds
    the answer also holds the question it answers."""
    out: list[str] = []
    term = ""
    for child in node.children:
        if not isinstance(child, Node):
            continue
        if child.tag == "dt":
            term = _clean(_inline(child))
        elif child.tag == "dd":
            body = "\n\n".join(_blocks(child, depth))
            out.append(f"**{term}**\n{body}" if term else body)
            term = ""
    return out


def html_table(table: Node) -> str:
    """A markdown table: rowspan cells copied down, colspan cells repeated, the header row (from
    `<thead>` or a first row of `<th>`) above a separator, and the caption above the table.
    Spans are clamped to HTML's own limits, and a table that would expand past
    MAX_TABLE_CELLS (row-span copies counted like any other cell) comes back empty, with a
    `corpus.table_skip` log record."""
    grid: list[list[str]] = []
    cells_built = 0
    header_rows = 0
    pending: dict[int, tuple[int, str]] = {}  # column -> (rows still to fill, text)
    rows = [r for r in table.find_all("tr")]
    thead = table.find("thead")
    head_ids = {id(r) for r in thead.find_all("tr")} if thead else set()
    for r in rows:
        cells = [c for c in r.children if isinstance(c, Node) and c.tag in ("td", "th")]
        row: list[str] = []
        col = 0
        queue = list(cells)
        while queue or col in pending:
            if col in pending:
                cells_built += 1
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
            span = min(_int(cell.attrs.get("colspan")), MAX_COLSPAN)
            down = min(_int(cell.attrs.get("rowspan")), MAX_ROWSPAN)
            cells_built += span
            if cells_built > MAX_TABLE_CELLS:
                return _skip_table(cells_built)
            for _ in range(span):
                if down > 1:
                    pending[col] = (down - 1, text)
                row.append(text)
                col += 1
        if id(r) in head_ids or (not head_ids and not grid and all(c.tag == "th" for c in cells)):
            header_rows += 1
        grid.append(row)
    if not grid:
        return ""
    width = max(len(r) for r in grid)
    if width * len(grid) > MAX_TABLE_CELLS:  # short rows are padded to the widest one
        return _skip_table(width * len(grid))
    grid = [r + [""] * (width - len(r)) for r in grid]
    if header_rows:
        head = [" ".join(filter(None, col)) for col in zip(*grid[:header_rows], strict=True)]
        body = grid[header_rows:]
    else:
        head, body = grid[0], grid[1:]
    caption = table.find("caption")
    lines = [f"Table: {_clean(_inline(caption))}", ""] if caption else []
    lines.append(_md_row(head))
    lines.append(_md_row(["---"] * width))
    lines.extend(_md_row(r) for r in body)
    return "\n".join(lines)


def _skip_table(cells: int) -> str:
    log_event(
        log,
        "corpus.table_skip",
        reason=f"table expands past {MAX_TABLE_CELLS} cells",
        cells=cells,
    )
    return ""


def _int(value: str | None) -> int:
    try:
        return max(1, int(value or 1))
    except ValueError:
        return 1


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def html_to_markdown(html: str) -> str:
    """The page's own content as markdown, with front matter for its title (when it has no
    `<h1>`) and its canonical URL."""
    root = parse_html(html)
    body = root.find("main") or root.find("article") or root.find("body") or root
    text = "\n\n".join(b for b in _blocks(body) if b.strip())
    meta = []
    canonical = next(
        (
            n.attrs.get("href", "")
            for n in root.find_all("link")
            if "canonical" in n.attrs.get("rel", "").split()
        ),
        "",
    )
    if canonical:
        meta.append(f"canonical: {canonical!r}")
    title = root.find("title")
    if title is not None and not re.search(r"^# ", text, re.MULTILINE):
        meta.append(f"title: {_clean(_text(title))!r}")
    front = "---\n" + "\n".join(meta) + "\n---\n" if meta else ""
    return front + text + "\n"


def extract_html(path: Path) -> str:
    return html_to_markdown(path.read_text(encoding="utf-8", errors="replace"))


# --- PDF -------------------------------------------------------------------------------------

MARGIN = 0.06  # the top and bottom bands of a page where running headers and footers sit
COLUMN_GAP = 15.0  # points of empty vertical band that separate two columns
CELL_GAP = 6.0  # points between words that separate two table cells on one line
HEADING_STEP = 1.0  # a size at least this much over the body size is a heading


@dataclass
class Box:
    x0: float
    top: float
    x1: float
    bottom: float
    text: str
    size: float = 0.0
    bold: bool = False
    table: bool = False  # a whole table already rendered as markdown


@dataclass
class Line:
    top: float
    bottom: float
    x0: float
    text: str
    size: float
    bold: bool
    table: bool = False


def _boxes(words: list[dict[str, Any]]) -> list[Box]:
    return [
        Box(
            w["x0"],
            w["top"],
            w["x1"],
            w["bottom"],
            w["text"],
            round(float(w.get("size", 0.0)) * 2) / 2,
            "bold" in str(w.get("fontname", "")).lower(),
        )
        for w in words
    ]


def _gaps(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """(gap size, cut position) between the merged intervals of `spans`."""
    out = []
    spans = sorted(spans)
    end = spans[0][1]
    for start, stop in spans[1:]:
        if start > end:
            out.append((start - end, (start + end) / 2))
        end = max(end, stop)
    return out


def reading_order(boxes: list[Box]) -> list[list[Box]]:
    """Recursive XY-cut: split a region at an empty vertical band wide enough to be a gutter
    (left part first), otherwise at its widest empty horizontal band (top part first). What
    cannot be split is one line. Following positions rather than the content stream is what
    keeps two columns apart. The regions wait on an explicit stack rather than the call stack,
    so a page of a few thousand thin lines cannot exhaust the recursion limit."""
    out: list[list[Box]] = []
    todo = [boxes]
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
        todo.append(rest)  # popped after everything that comes of `first`
        todo.append(first)
    return out


def _cells(words: list[Box]) -> list[Box]:
    """Words of one line grouped into cells at gaps wider than a space."""
    cells: list[Box] = []
    for w in sorted(words, key=lambda b: b.x0):
        if cells and w.x0 - cells[-1].x1 < CELL_GAP:
            last = cells[-1]
            cells[-1] = Box(
                last.x0,
                min(last.top, w.top),
                w.x1,
                max(last.bottom, w.bottom),
                f"{last.text} {w.text}",
                last.size,
                last.bold,
            )
        else:
            cells.append(w)
    return cells


def _rows(words: list[Box]) -> list[list[Box]]:
    rows: list[list[Box]] = []
    for w in sorted(words, key=lambda b: (b.top, b.x0)):
        if rows and abs(rows[-1][0].top - w.top) < 2:
            rows[-1].append(w)
        else:
            rows.append([w])
    return rows


def find_tables(
    words: list[Box], rules: list[tuple[float, float, float]]
) -> list[tuple[Box, set[int]]]:
    """Ruled tables: runs of horizontal rules of one width where every text line between two
    neighbouring rules splits into two or more cells. The first band is the header when the
    table has more than one. Returns each table as a markdown box with the ids of the words it
    used."""
    tables = []
    by_width: dict[tuple[int, int], list[float]] = {}
    for x0, x1, top in rules:
        by_width.setdefault((round(x0), round(x1)), []).append(top)
    for (x0, x1), tops in by_width.items():
        tops = sorted(set(round(t, 1) for t in tops))
        bands = []
        for upper, lower in pairwise(tops):
            inside = [
                w for w in words if upper < w.top and w.bottom < lower and x0 - 2 <= w.x0 < x1
            ]
            rows = _rows(inside)
            bands.append(
                (upper, lower, inside, bool(rows) and all(len(_cells(r)) >= 2 for r in rows))
            )
        run: list[tuple[float, float, list[Box], bool]] = []
        for band in [*bands, (0.0, 0.0, [], False)]:
            if band[3]:
                run.append(band)
                continue
            if run:
                tables.append(_table_box(run, x0, x1))
            run = []
    return tables


def _table_box(
    bands: list[tuple[float, float, list[Box], bool]], x0: float, x1: float
) -> tuple[Box, set[int]]:
    header_words = bands[0][2] if len(bands) > 1 else []
    body_words = [w for b in (bands[1:] if header_words else bands) for w in b[2]]
    header_cells = [c for r in _rows(header_words) for c in _cells(r)]
    body_rows = [_cells(r) for r in _rows(body_words)]
    starts: list[float] = []
    for c in sorted(header_cells or [c for r in body_rows for c in r], key=lambda c: c.x0):
        if not starts or c.x0 - starts[-1] > 3:
            starts.append(c.x0)

    def column(cell: Box) -> int:
        return max([i for i, s in enumerate(starts) if s <= cell.x0 + 3] or [0])

    head = [""] * len(starts)
    for c in header_cells:
        i = column(c)
        head[i] = f"{head[i]} {c.text}".strip()  # a two-line header cell becomes one header
    rows = []
    for cells in body_rows:
        row = [""] * len(starts)
        for c in cells:
            i = column(c)
            row[i] = f"{row[i]} {c.text}".strip()
        if rows and not row[0]:
            row[0] = rows[-1][0]  # a blank first cell continues the group above it
        rows.append(row)
    lines = [_md_row(head if header_cells else rows.pop(0)), _md_row(["---"] * len(starts))]
    lines.extend(_md_row(r) for r in rows)
    used = {id(w) for b in bands for w in b[2]}
    top, bottom = bands[0][0], bands[-1][1]
    return Box(x0, top, x1, bottom, "\n".join(lines), table=True), used


def _furniture_key(line: Line) -> tuple[int, str]:
    return round(line.top), re.sub(r"\d+", "#", line.text)


def _lines(region: list[Box]) -> Line:
    region = sorted(region, key=lambda b: b.x0)
    sizes = Counter()
    for b in region:
        sizes[b.size] += len(b.text)
    return Line(
        top=min(b.top for b in region),
        bottom=max(b.bottom for b in region),
        x0=region[0].x0,
        text=" ".join(b.text for b in region),
        size=sizes.most_common(1)[0][0],
        bold=all(b.bold for b in region),
        table=any(b.table for b in region),
    )


@dataclass
class PdfPage:
    number: int
    height: float
    lines: list[Line]
    ocr: bool = False


OcrFunction = Callable[[Any], str]
MAX_PDF_PAGES = 500  # pages past this are left out of the document, with a log record


def _page_count(pdf: Any) -> int | None:
    """The page count the file's page tree declares (`/Pages /Count`), or None without one."""
    from pdfminer.pdftypes import resolve1

    try:
        count = resolve1(resolve1(pdf.doc.catalog["Pages"]).get("Count"))
    except Exception:  # a malformed tree: the page cap at open time still holds
        return None
    return count if isinstance(count, int) else None


def pdf_pages(path: Path, ocr: OcrFunction | None = None) -> list[PdfPage]:
    """Each page's lines in reading order, tables already rendered as markdown. A page with
    images and no characters is read with `ocr` (given the pdfplumber page) when there is one."""
    import pdfplumber

    pages = []
    # Only the first MAX_PDF_PAGES pages become page objects; pdfplumber would otherwise build
    # one for every page of the file before the first is read.
    with pdfplumber.open(path, pages=range(1, MAX_PDF_PAGES + 1)) as pdf:
        declared = _page_count(pdf)
        if declared is not None and declared > MAX_PDF_PAGES:
            log_event(
                log,
                "corpus.skip",
                path=path.name,
                pages=declared,
                reason=f"pages past {MAX_PDF_PAGES} are not read",
            )
        for page in pdf.pages:
            words = _boxes(page.extract_words(extra_attrs=["size", "fontname"]))
            if not words:
                if page.images and ocr is not None:
                    text = ocr(page)
                    lines = [Line(0, 0, 0, t, 0, False) for t in text.split("\n\n") if t.strip()]
                    pages.append(PdfPage(page.page_number, float(page.height), lines, ocr=True))
                elif page.images:
                    log_event(
                        log,
                        "corpus.skip",
                        path=path.name,
                        page=page.page_number,
                        reason="no text layer and no OCR",
                    )
                continue
            rules = [
                (ln["x0"], ln["x1"], ln["top"])
                for ln in [*page.lines, *page.edges]
                if abs(ln["top"] - ln["bottom"]) < 1 and ln["x1"] - ln["x0"] > 50
            ]
            tables = find_tables(words, rules)
            used = set().union(*(ids for _, ids in tables)) if tables else set()
            boxes = [w for w in words if id(w) not in used] + [t for t, _ in tables]
            lines = [_lines(region) for region in reading_order(boxes)]
            pages.append(PdfPage(page.page_number, float(page.height), lines))
    return pages


def drop_furniture(pages: list[PdfPage]) -> list[PdfPage]:
    """Drop running headers and footers: lines in the page margins, and lines that repeat at
    the same height on most pages (digits ignored, so 'Page 1 of 2' matches 'Page 2 of 2')."""
    text_pages = [p for p in pages if not p.ocr]
    seen = Counter(k for p in text_pages for k in {_furniture_key(ln) for ln in p.lines})
    repeated = {k for k, n in seen.items() if len(text_pages) >= 2 and n > len(text_pages) / 2}
    out = []
    for p in pages:
        if p.ocr:
            out.append(p)
            continue
        keep = [
            ln
            for ln in p.lines
            if ln.table
            or (
                ln.bottom > p.height * MARGIN
                and ln.top < p.height * (1 - MARGIN)
                and _furniture_key(ln) not in repeated
            )
        ]
        out.append(PdfPage(p.number, p.height, keep, p.ocr))
    return out


def heading_levels(lines: Iterable[Line]) -> dict[float, int]:
    """Font size to heading level: the body size is the size most characters are set in, and
    the three largest sizes above it become `#`, `##` and `###`. Bold body text is a label."""
    lines = [ln for ln in lines if not ln.table and ln.size]
    counts: Counter[float] = Counter()
    for ln in lines:
        counts[ln.size] += len(ln.text)
    if not counts:
        return {}
    body = counts.most_common(1)[0][0]
    larger = sorted({s for s in counts if s >= body + HEADING_STEP}, reverse=True)[:3]
    return {size: level for level, size in enumerate(larger, 1)}


_LIST_ITEM = re.compile(r"^(?:[-*•]|\d+[.)])\s")


def pdf_markdown(pages: list[PdfPage]) -> str:
    pages = drop_furniture(pages)
    levels = heading_levels(ln for p in pages for ln in p.lines)
    blocks: list[str] = []
    paragraph: list[str] = []
    prev: Line | None = None

    def flush() -> None:
        if paragraph:
            blocks.append(" ".join(paragraph))
            paragraph.clear()

    for page in pages:
        prev = None
        for ln in page.lines:
            if page.ocr or ln.table:
                flush()
                blocks.append(ln.text)
                continue
            if ln.size in levels:
                flush()
                blocks.append(f"{'#' * levels[ln.size]} {ln.text}")
                prev = None
                continue
            new_block = (
                prev is None
                or ln.top < prev.top  # next column
                or ln.top - prev.bottom > 0.8 * ln.size
                or prev.bold != ln.bold
                or bool(_LIST_ITEM.match(ln.text))
            )
            if new_block:
                flush()
            text = f"**{ln.text}**" if ln.bold else ln.text
            paragraph.append(text)
            prev = ln
        flush()
    return "\n\n".join(blocks) + "\n"


# --- OCR -------------------------------------------------------------------------------------

OCR_RESOLUTION = 300
OCR_MIN_CONFIDENCE = 60.0  # mean word confidence under this is logged as a poor read
OCR_MAX_PIXELS = 50_000_000  # a render bigger than this (about 25x25 inches at 300 DPI) is skipped
OCR_TIMEOUT = 60  # seconds per page before Tesseract is killed; the RuntimeError skips the file
OCR_DOCUMENT_TIMEOUT = 300  # seconds of OCR per document; once used up the file is skipped


class OcrTimeout(RuntimeError):
    """A document used up its OCR time. Raised out of the extractor, so the loader skips the
    file with a `corpus.skip` record."""


def tesseract_available() -> bool:
    try:
        import pytesseract
    except ImportError:
        return False
    return shutil.which(pytesseract.pytesseract.tesseract_cmd) is not None


def ocr_page(page: Any, deadline: float | None = None) -> str:
    """Render a pdfplumber page at 300 DPI, clean it up and read it with Tesseract. A 3x3
    median filter removes the specks a scanner adds (each one otherwise turns into a stray
    character or splits a word). Paragraphs come back separated by blank lines; the mean word
    confidence is logged. A page whose render would pass `OCR_MAX_PIXELS` is skipped before
    anything is drawn, and Tesseract gets `OCR_TIMEOUT` seconds or what is left before
    `deadline` (a `time.monotonic()` value shared by every page of one document), whichever is
    less; with nothing left, `OcrTimeout` is raised before the page is rendered."""
    import pytesseract
    from PIL import ImageFilter

    scale = OCR_RESOLUTION / 72  # PDF sizes are in points, 72 to the inch
    pixels = float(page.width) * scale * float(page.height) * scale
    if pixels > OCR_MAX_PIXELS:
        log_event(
            log,
            "corpus.skip",
            page=page.page_number,
            reason=f"page too large to OCR: {pixels:.0f} pixels at {OCR_RESOLUTION} DPI",
        )
        return ""
    timeout = float(OCR_TIMEOUT)
    if deadline is not None:
        left = deadline - time.monotonic()
        if left <= 0:
            raise OcrTimeout(f"OCR used its {OCR_DOCUMENT_TIMEOUT} seconds for this document")
        timeout = min(timeout, left)
    image = page.to_image(resolution=OCR_RESOLUTION).original.convert("L")
    image = image.filter(ImageFilter.MedianFilter(3))
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT, timeout=timeout)
    paragraphs: dict[tuple[int, int], list[str]] = {}
    confidences = []
    for i, word in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if conf < 0 or not word.strip():
            continue
        confidences.append(conf)
        paragraphs.setdefault((data["block_num"][i], data["par_num"][i]), []).append(word)
    mean = round(sum(confidences) / len(confidences), 1) if confidences else 0.0
    log_event(
        log,
        "corpus.ocr",
        page=page.page_number,
        words=len(confidences),
        confidence=mean,
        poor=mean < OCR_MIN_CONFIDENCE,
    )
    return "\n\n".join(" ".join(words) for words in paragraphs.values())


def extract_pdf(path: Path) -> str:
    ocr = None
    if tesseract_available():  # one OCR deadline for the whole document, not per page
        ocr = partial(ocr_page, deadline=time.monotonic() + OCR_DOCUMENT_TIMEOUT)
    return pdf_markdown(pdf_pages(path, ocr))


# --- registry --------------------------------------------------------------------------------


def register_extractors(registry: dict[str, Callable[[Path], str]]) -> None:
    """Add the extractors whose libraries are installed. HTML always; PDF with pdfplumber."""
    registry.setdefault(".html", extract_html)
    registry.setdefault(".htm", extract_html)
    try:
        import pdfplumber  # noqa: F401
    except ImportError:
        return
    registry.setdefault(".pdf", extract_pdf)


def resolve_link(rel: str, href: str) -> str | None:
    """A relative link from the document at `rel` as a path relative to the source root."""
    if not href or re.match(r"^[a-z][a-z0-9+.-]*:", href, re.IGNORECASE) or href.startswith("/"):
        return None
    parts: list[str] = []
    for part in (PurePosixPath(rel).parent / href.split("#")[0]).parts:
        if part == "..":
            if not parts:
                return None
            parts.pop()
        elif part != ".":
            parts.append(part)
    return "/".join(parts) or None
