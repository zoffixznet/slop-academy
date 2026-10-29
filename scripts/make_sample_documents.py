"""Write the sample document set for lab 49: PDFs and HTML pages with tables, a two-column
page, a scanned page with no text layer, and duplicates.

Everything is generated from the text in this file, so the set carries this repository's
licence and can be rebuilt at any time. The company, people and numbers are invented.

    uv run python scripts/make_sample_documents.py               # writes evals/documents/files
    uv run python scripts/make_sample_documents.py --out build/documents

The PDFs are written by hand (PDF 1.4, the standard Helvetica fonts, uncompressed content
streams), so their bytes depend only on this file. The two-column page writes its lines in
the order left, right, left, right: a parser that follows the content stream interleaves the
columns, one that reads positions does not. The scanned page is a grey image drawn with
Pillow (installed with fastembed), slightly rotated and speckled; its bytes can change with
the Pillow and FreeType versions, its text does not.
"""

from __future__ import annotations

import argparse
import random
import textwrap
import zlib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "evals" / "documents" / "files"
PAGE_W, PAGE_H = 612, 792  # US Letter in points

# --- a minimal PDF writer --------------------------------------------------------------------


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


@dataclass
class Page:
    ops: list[str] = field(default_factory=list)
    image: tuple[int, int, bytes] | None = None  # width, height, 8-bit grey pixels

    def text(self, x: float, y: float, s: str, size: float = 10, bold: bool = False) -> None:
        font = "F2" if bold else "F1"
        self.ops.append(f"BT /{font} {size:g} Tf {x:g} {y:g} Td ({_escape(s)}) Tj ET")

    def rule(self, x1: float, y1: float, x2: float, y2: float, width: float = 0.6) -> None:
        self.ops.append(f"{width:g} w {x1:g} {y1:g} m {x2:g} {y2:g} l S")


def write_pdf(path: Path, pages: list[Page], title: str) -> None:
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")  # filled in once the page tree number is known
    pages_obj = add(b"")
    helv = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    bold = add(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
    )
    kids = []
    for page in pages:
        xobjects = ""
        ops = list(page.ops)
        if page.image is not None:
            w, h, pixels = page.image
            data = zlib.compress(pixels, 9)
            img = add(
                f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace "
                f"/DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length {len(data)} >>\n"
                "stream\n".encode()
                + data
                + b"\nendstream"
            )
            xobjects = f" /XObject << /Im1 {img} 0 R >>"
            ops.insert(0, f"q {PAGE_W} 0 0 {PAGE_H} 0 0 cm /Im1 Do Q")
        stream = "\n".join(ops).encode("latin-1")
        content = add(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
        kids.append(
            add(
                f"<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
                f"/Resources << /Font << /F1 {helv} 0 R /F2 {bold} 0 R >>{xobjects} >> "
                f"/Contents {content} 0 R >>".encode()
            )
        )
    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_obj} 0 R >>".encode()
    objects[pages_obj - 1] = (
        f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>"
    ).encode()
    info = add(f"<< /Title ({_escape(title)}) /Producer (make_sample_documents.py) >>".encode())

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog} 0 R /Info {info} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(out))


def wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(" ".join(text.split()), width)


def page_furniture(page: Page, number: int, total: int, left: str) -> None:
    """The running header and footer every page of a report repeats: boilerplate to strip."""
    page.text(54, 760, left, 8)
    page.text(470, 760, "Internal - do not forward", 8)
    page.rule(54, 752, 558, 752, 0.4)
    page.text(286, 36, f"Page {number} of {total}", 8)


def table(page: Page, top: float, columns: list[tuple[str, float]], rows: list[list[str]]) -> float:
    """Draw a ruled table: header cells may hold two lines split on '|'. Returns the y below it."""
    x0 = columns[0][1]
    x_end = 558
    y = top
    page.rule(x0 - 4, y + 12, x_end, y + 12, 0.8)
    for title, x in columns:
        first, _, second = title.partition("|")
        page.text(x, y, first, 9, bold=True)
        if second:
            page.text(x, y - 11, second, 9, bold=True)
    y -= 26
    page.rule(x0 - 4, y + 12, x_end, y + 12, 0.6)
    for row in rows:
        for (_, x), cell in zip(columns, row, strict=True):
            page.text(x, y, cell, 9)
        y -= 16
    page.rule(x0 - 4, y + 12, x_end, y + 12, 0.8)
    return y


# --- the documents ---------------------------------------------------------------------------

FLEET_TITLE = "Inference Fleet Report, Q2 2026"
FLEET_HEADER = "Larkspur Labs - Platform team - Inference Fleet Report Q2 2026"

FLEET_LEFT = [
    ("1. Summary", True),
    (
        "The fleet served 412 million requests in the second quarter, up 38 percent on the "
        "first. Median time to first token fell from 610 ms to 340 ms after the move to "
        "continuous batching on the shared A-pool. The B-pool still runs one request per "
        "model instance and is scheduled for migration in the third quarter. Two incidents "
        "breached the latency objective; both are covered in section 4.",
        False,
    ),
    ("3. Costs", True),
    (
        "Cost per million output tokens on the A-pool was 0.19 dollars, against 0.52 dollars "
        "on the B-pool. Power is now the largest cost line, ahead of depreciation, and the "
        "A-pool's share of it fell as utilisation rose from 41 to 73 percent.",
        False,
    ),
]
FLEET_RIGHT = [
    ("2. Capacity", True),
    (
        "The A-pool grew from 24 to 40 cards. Each card holds one 8B model with 4-bit weights "
        "and a 16K context, and keeps about 30 percent of its memory for the KV cache. Prefix "
        "caching was switched on on 12 June: the shared system prompt of the support "
        "assistant now hits the cache on 91 percent of requests, which cut prompt processing "
        "time by roughly two thirds.",
        False,
    ),
    ("4. Incidents", True),
    (
        "On 3 May a configuration push set the maximum batch size to 512 on the A-pool, which "
        "pushed p95 latency to 9.8 seconds for 41 minutes before it was rolled back. On 22 "
        "June an expired certificate on the internal gateway rejected 6 percent of requests "
        "for 18 minutes.",
        False,
    ),
]

FLEET_TABLE_COLUMNS = [
    ("Configuration", 58.0),
    ("Weights", 222.0),
    ("Max|batch", 318.0),
    ("Throughput|(tokens/s)", 376.0),
    ("p95 latency|(ms)", 470.0),
]
FLEET_TABLE_ROWS = [
    ["vLLM, FP16", "fp16", "32", "2,150", "2,480"],
    ["vLLM, AWQ", "awq-int4", "64", "3,920", "1,910"],
    ["vLLM, AWQ, prefix cache", "awq-int4", "64", "4,610", "1,240"],
    ["llama-server, Q4_K_M", "gguf-q4_k_m", "16", "1,380", "3,050"],
    ["llama-server, Q8_0", "gguf-q8_0", "16", "1,020", "3,720"],
    ["Single stream (no batching)", "gguf-q4_k_m", "1", "145", "14,900"],
]


def column_lines(blocks: list[tuple[str, bool]], width: int) -> list[tuple[str, bool]]:
    lines: list[tuple[str, bool]] = []
    for text, heading in blocks:
        if heading:
            if lines:
                lines.append(("", False))
            lines.append((text, True))
        else:
            lines.extend((line, False) for line in wrap(text, width))
    return lines


def fleet_report() -> list[Page]:
    first = Page()
    page_furniture(first, 1, 2, FLEET_HEADER)
    first.text(54, 712, FLEET_TITLE, 18, bold=True)
    first.text(54, 692, "Prepared by the platform team for the infrastructure review.", 10)
    left = column_lines(FLEET_LEFT, 46)
    right = column_lines(FLEET_RIGHT, 46)
    y = 660
    # Interleaved on purpose: the stream alternates between the columns line by line.
    for i in range(max(len(left), len(right))):
        for x, lines in ((54, left), (318, right)):
            if i < len(lines) and lines[i][0]:
                text, heading = lines[i]
                first.text(x, y, text, 11 if heading else 9.5, bold=heading)
        y -= 13

    second = Page()
    page_furniture(second, 2, 2, FLEET_HEADER)
    second.text(54, 712, "5. Serving configurations measured", 11, bold=True)
    intro = (
        "Table 2 lists the configurations benchmarked on one A-pool card with 64 concurrent "
        "clients, 1,000-token prompts and 200-token answers. Throughput counts generated "
        "tokens across all clients; latency is the time to the last token of one request."
    )
    y = 692
    for line in wrap(intro, 100):
        second.text(54, y, line, 9.5)
        y -= 13
    y = table(second, y - 20, FLEET_TABLE_COLUMNS, FLEET_TABLE_ROWS)
    second.text(
        54,
        y - 4,
        "Table 2: throughput and tail latency per configuration (one card, 64 clients).",
        8,
    )
    y -= 40
    second.text(54, y, "6. Next quarter", 11, bold=True)
    y -= 18
    plan = (
        "Move the B-pool to continuous batching, evaluate an FP8 KV cache on the A-pool, and "
        "repeat Table 2 with 128 clients once the new gateway is in place."
    )
    for line in wrap(plan, 100):
        second.text(54, y, line, 9.5)
        y -= 13
    return [first, second]


PRICE_ROWS = [
    # model, tier, input, output, context
    ("lark-chat-8b", "Standard", "$0.10", "$0.30", "16K"),
    ("", "Priority", "$0.18", "$0.55", "16K"),
    ("lark-chat-70b", "Standard", "$0.60", "$1.80", "32K"),
    ("", "Priority", "$1.05", "$3.10", "32K"),
    ("lark-guard-1b", "Standard", "$0.02", "$0.04", "4K"),
    ("", "Priority", "Not offered", "", ""),
    ("lark-embed-v2", "Standard", "$0.01", "n/a", "8K"),
]
PRICE_NOTES = [
    "Prices are in US dollars per million tokens.",
    "Jobs submitted through the batch API are billed at 50 percent of the Standard tier and "
    "finish within 24 hours.",
    "Priority requests are served first under load and carry a 99.9 percent monthly "
    "availability commitment; Standard requests carry 99.5 percent.",
]

SITE_NAV = """<nav class="site-nav">
  <ul>
    <li><a href="index.html">Home</a></li>
    <li><a href="price-list.html">Pricing</a></li>
    <li><a href="release-notes.html">Release notes</a></li>
    <li><a href="onboarding-faq.html">Onboarding</a></li>
    <li><a href="status.html">Status</a></li>
  </ul>
</nav>
<div class="cookie-banner" role="dialog">
  <p>We use cookies to remember your preferences. <button>Accept</button> <button>Reject</button></p>
</div>"""
SITE_FOOTER = """<footer>
  <p>Larkspur Labs platform documentation. Questions: platform-docs@example.com</p>
  <p><a href="privacy.html">Privacy</a> | <a href="terms.html">Terms</a> | <a href="status.html">Status</a></p>
</footer>"""


def html_page(title: str, body: str, head_extra: str = "", nav: str = SITE_NAV) -> str:
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{title}</title>\n{head_extra}"
        "<style>body { font-family: sans-serif; } .cookie-banner { position: fixed; }</style>\n"
        f"</head>\n<body>\n{nav}\n<main>\n{body}\n</main>\n{SITE_FOOTER}\n</body>\n</html>\n"
    )


def price_list_html() -> str:
    rows = []
    i = 0
    while i < len(PRICE_ROWS):
        model, tier, inp, out, ctx = PRICE_ROWS[i]
        span = 2 if i + 1 < len(PRICE_ROWS) and not PRICE_ROWS[i + 1][0] else 1
        rows.append(
            f'    <tr><th scope="row" rowspan="{span}">{model}</th><td>{tier}</td>'
            f"<td>{inp}</td><td>{out}</td><td>{ctx}</td></tr>"
        )
        if span == 2:
            _, tier2, inp2, out2, ctx2 = PRICE_ROWS[i + 1]
            if inp2 == "Not offered":
                rows.append(f'    <tr><td>{tier2}</td><td colspan="3">Not offered</td></tr>')
            else:
                rows.append(
                    f"    <tr><td>{tier2}</td><td>{inp2}</td><td>{out2}</td><td>{ctx2}</td></tr>"
                )
        i += span
    notes = "\n".join(f"  <li>{n}</li>" for n in PRICE_NOTES)
    body = f"""<h1>Hosted model price list</h1>
<p class="updated">Effective 1 July 2026.</p>
<table>
  <caption>Price per million tokens, by model and tier</caption>
  <thead>
    <tr><th>Model</th><th>Tier</th><th>Input</th><th>Output</th><th>Context</th></tr>
  </thead>
  <tbody>
{chr(10).join(rows)}
  </tbody>
</table>
<h2>Billing notes</h2>
<ul>
{notes}
</ul>"""
    return html_page("Hosted model price list - Larkspur Labs", body)


def price_list_pdf() -> list[Page]:
    page = Page()
    page_furniture(page, 1, 1, "Larkspur Labs - Hosted model price list")
    page.text(54, 712, "Hosted model price list", 18, bold=True)
    page.text(54, 692, "Effective 1 July 2026.", 10)
    columns = [
        ("Model", 58.0),
        ("Tier", 180.0),
        ("Input", 270.0),
        ("Output", 360.0),
        ("Context", 450.0),
    ]
    rows = [list(r) for r in PRICE_ROWS]
    y = table(page, 650, columns, rows)
    page.text(54, y - 4, "Price per million tokens, by model and tier.", 8)
    y -= 36
    page.text(54, y, "Billing notes", 11, bold=True)
    y -= 18
    for note in PRICE_NOTES:
        for n, line in enumerate(wrap(note, 96)):
            page.text(54 if n == 0 else 64, y, ("- " if n == 0 else "") + line, 9.5)
            y -= 13
    page.text(
        54,
        60,
        "Exported from price-list.html on 30 June 2026. The web page is the current version.",
        8,
    )
    return [page]


RELEASE_BODY = """<h1>Release notes: lark-serve 3.4</h1>
<p>Released 1 July 2026.</p>
<h2>Changes</h2>
<ul>
  <li>Speculative decoding is now on by default for lark-chat-8b, with lark-chat-1b as the
      draft model. Turn it off with <code>--no-speculative</code>.</li>
  <li>The default KV-cache type is now <code>fp8</code> on cards that support it, which
      halves the cache's memory against <code>fp16</code>.</li>
  <li>Request logs include the number of prompt tokens served from the prefix cache.</li>
</ul>
<h2>Removed</h2>
<ul>
  <li>The <code>/v0/generate</code> endpoint, deprecated since 3.0. Use
      <code>/v1/chat/completions</code>.</li>
</ul>
<h2>Known issues</h2>
<ul>
  <li>Prefix caching is switched off while LoRA adapters are loaded.</li>
  <li>With more than 256 concurrent streams, cancelled requests can hold their KV-cache blocks
      for up to 30 seconds.</li>
</ul>"""

MIRROR_NAV = """<header class="mirror-banner">
  <p>This is a read-only mirror of the platform documentation. Last synced 2 July 2026.</p>
</header>
<nav class="mirror-nav"><a href="../index.html">Mirror home</a></nav>"""


def release_notes_html() -> str:
    return html_page("Release notes: lark-serve 3.4", RELEASE_BODY)


def release_notes_mirror_html() -> str:
    return html_page(
        "Release notes: lark-serve 3.4 (mirror)",
        RELEASE_BODY,
        head_extra='<link rel="canonical" href="../release-notes.html">\n',
        nav=MIRROR_NAV,
    )


def onboarding_faq_html() -> str:
    body = """<h1>Onboarding FAQ for the platform</h1>
<p>Answers to what new engineers ask in their first week.</p>
<dl>
  <dt>How do I get GPU quota?</dt>
  <dd>File a request in the capacity tracker. Requests for fewer than 4 cards are approved
      automatically within one business day; larger ones go to the weekly capacity review
      on Tuesdays.</dd>
  <dt>Which model should I prototype with?</dt>
  <dd>Start with lark-chat-8b on the Standard tier. Move to lark-chat-70b only when an eval
      shows the smaller model is the bottleneck, and record that eval in the design doc.</dd>
  <dt>How do I run a model on my own workstation?</dt>
  <dd>
    <ol>
      <li>Install the serving CLI: <code>pip install lark-serve==3.4.0</code>.</li>
      <li>Pull the weights you need:
        <ul>
          <li><code>lark-serve pull lark-chat-8b --format q4_k_m</code> for an 8 GB card;</li>
          <li><code>lark-serve pull lark-chat-8b --format awq</code> for 16 GB or more.</li>
        </ul>
      </li>
      <li>Start it with <code>lark-serve run lark-chat-8b --max-batch 8</code>.</li>
    </ol>
  </dd>
  <dt>Who do I page for a serving outage?</dt>
  <dd>The platform on-call, through the paging alias in the table below. Do not page for
      slow responses below the latency objective; open a ticket instead.</dd>
</dl>
<h2>Contacts</h2>
<table>
  <tr><th>Team</th><th>Alias</th><th>Hours</th></tr>
  <tr><td>Platform on-call</td><td>oncall@example.com</td><td>24/7</td></tr>
  <tr><td>Capacity planning</td><td>capacity@example.com</td><td>Mon-Fri 09:00-17:00</td></tr>
  <tr><td>Evaluation team</td><td>evals@example.com</td><td>Mon-Fri 10:00-16:00</td></tr>
</table>"""
    return html_page("Onboarding FAQ - Larkspur Labs", body)


QUANT_SECTIONS = [
    (
        "Weight formats",
        [
            (
                "AWQ",
                "Activation-aware 4-bit weights for GPU serving engines. Expect about 3.5 times "
                "less weight memory than FP16 and a perplexity increase under 2 percent on our "
                "eval sets. Our default for vLLM on cards with 16 GB or more.",
            ),
            (
                "GGUF Q4_K_M",
                "Mixed 4- and 6-bit blocks for llama.cpp and Ollama. The format we recommend for "
                "llama-server deployments on 8 GB cards: an 8B model fits with an 8K context.",
            ),
            (
                "GGUF Q8_0",
                "8-bit blocks, close to FP16 quality at roughly half its memory. Use it when an "
                "eval shows Q4_K_M losing answers, and only if the KV cache still fits.",
            ),
        ],
    ),
    (
        "KV-cache formats",
        [
            (
                "FP16",
                "The default in most engines. The cache grows linearly with context length and "
                "with the number of concurrent sequences.",
            ),
            (
                "FP8",
                "Halves the cache's memory against FP16, so twice the concurrent sequences fit "
                "in the same space. We saw no quality change on our eval sets.",
            ),
            (
                "Q4 cache",
                "Quarter of the FP16 size, but answers on long contexts got measurably worse in "
                "our tests. Not recommended for production.",
            ),
        ],
    ),
]


def quantization_notes() -> list[Page]:
    page = Page()
    page_furniture(page, 1, 1, "Larkspur Labs - Quantization notes")
    page.text(54, 712, "Quantization notes for serving", 18, bold=True)
    y = 680
    for heading, entries in QUANT_SECTIONS:
        page.text(54, y, heading, 14, bold=True)
        y -= 20
        for name, text in entries:
            page.text(54, y, name, 11, bold=True)
            y -= 14
            for line in wrap(text, 100):
                page.text(54, y, line, 9.5)
                y -= 12.5
            y -= 8
        y -= 6
    return [page]


MEMO_LINES = [
    ("MEMO - Incident 2026-031", True),
    ("", False),
    ("To: Platform on-call", False),
    ("Date: 14 March 2026", False),
    ("Subject: Power loss in the evaluation cluster", False),
    ("", False),
    ("At 02:10 the evaluation cluster lost power for 47 minutes.", False),
    ("The on-call engineer restored service by failing over to", False),
    ("rack C7.", False),
    ("", False),
    ("Root cause: a breaker rated 16 A carried a 20 A load after", False),
    ("two new nodes were added to the same circuit.", False),
    ("", False),
    ("Action items:", True),
    ("1. Move the two nodes to circuit 4.", False),
    ("   Owner: facilities. Due 21 March.", False),
    ("2. Add a power budget check to the rack change template.", False),
    ("   Owner: platform. Due 28 March.", False),
    ("", False),
    ("Signed, J. Doe, Platform lead", False),
]


def scanned_memo() -> list[Page]:
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    dpi = 150
    w, h = PAGE_W * dpi // 72, PAGE_H * dpi // 72
    img = Image.new("L", (w, h), 245)
    draw = ImageDraw.Draw(img)
    body = ImageFont.load_default(size=30)
    y = 170
    for text, heading in MEMO_LINES:
        if text:
            font = ImageFont.load_default(size=36) if heading else body
            draw.text((150, y), text, fill=25, font=font)
        y += 48
    # What a flatbed scan of a printout looks like: a small skew, soft edges, specks of dust.
    img = img.rotate(0.9, resample=Image.Resampling.BICUBIC, fillcolor=245)
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    rng = random.Random(31)
    for _ in range(1500):
        x, yy = rng.randrange(w), rng.randrange(h)
        img.putpixel((x, yy), rng.randrange(60, 200))
    page = Page()
    page.image = (w, h, img.tobytes())
    return [page]


def build(out: Path) -> list[Path]:
    """Write every sample document under `out` and return the paths written."""
    (out / "mirror").mkdir(parents=True, exist_ok=True)
    written = []

    def save_pdf(name: str, pages: list[Page], title: str) -> None:
        write_pdf(out / name, pages, title)
        written.append(out / name)

    def save_html(name: str, html: str) -> None:
        (out / name).write_text(html, encoding="utf-8")
        written.append(out / name)

    save_pdf("fleet-report-2026q2.pdf", fleet_report(), FLEET_TITLE)
    save_html("price-list.html", price_list_html())
    save_pdf("price-list-export.pdf", price_list_pdf(), "Hosted model price list")
    save_html("release-notes.html", release_notes_html())
    save_html("mirror/release-notes.html", release_notes_mirror_html())
    save_html("onboarding-faq.html", onboarding_faq_html())
    save_pdf("quantization-notes.pdf", quantization_notes(), "Quantization notes for serving")
    save_pdf("scanned-incident-memo.pdf", scanned_memo(), "Scanned document")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    args = parser.parse_args()
    for path in build(args.out):
        print(path)


if __name__ == "__main__":
    main()
