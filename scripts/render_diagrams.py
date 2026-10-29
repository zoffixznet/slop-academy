"""Render the mermaid diagrams in docs/assets/diagrams/*.mmd to PNG next to their sources.

Loads a pinned mermaid build into headless Chromium (the browser `make screenshots` installs)
and screenshots the rendered SVG. The PNGs are what the `images` corpus source indexes.

    uv run python scripts/render_diagrams.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js"
PAGE = """<!doctype html><html><head><meta charset="utf-8"><script src="{src}"></script>
<style>body {{ margin: 0; background: white; }} #out {{ display: inline-block; padding: 24px; }}
</style></head><body><div id="out"></div></body></html>"""


def render(sources: list[Path], scale: float) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(device_scale_factor=scale)
        page.set_content(PAGE.format(src=MERMAID), wait_until="networkidle")
        page.evaluate("mermaid.initialize({startOnLoad: false, theme: 'default'})")
        for i, src in enumerate(sources):
            text = src.read_text(encoding="utf-8")
            page.evaluate(
                f"(async () => {{ const r = await mermaid.render('d{i}', {json.dumps(text)});"
                " document.getElementById('out').innerHTML = r.svg; })()"
            )
            out = src.with_suffix(".png")
            page.locator("#out").screenshot(path=str(out))
            print(out.relative_to(ROOT))
        browser.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=ROOT / "docs" / "assets" / "diagrams")
    ap.add_argument("--scale", type=float, default=1.5, help="device pixels per CSS pixel")
    args = ap.parse_args()
    render(sorted(args.dir.glob("*.mmd")), args.scale)


if __name__ == "__main__":
    main()
