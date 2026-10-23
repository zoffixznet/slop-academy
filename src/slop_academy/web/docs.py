"""Read the repository's own markdown docs inside the web app.

Labs, field-guide pages and reading guides link to each other with relative `.md` paths, so
serving them under `/docs/<same path>` keeps every link working without rewriting it. Raw
HTML in the markdown is escaped, and headings get GitHub-style ids so `page.md#heading`
anchors land where they do on GitHub.
"""

from __future__ import annotations

import re
from pathlib import Path

from markdown_it import MarkdownIt

IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
}

_md = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")


def slug(text: str) -> str:
    """GitHub's heading anchor: lowercase, punctuation dropped, spaces become hyphens."""
    text = re.sub(r"[^\w\- ]", "", text.strip().lower())
    return text.replace(" ", "-")


def render_markdown(text: str) -> str:
    tokens = _md.parse(text)
    seen: dict[str, int] = {}
    for i, tok in enumerate(tokens):
        if tok.type != "heading_open":
            continue
        inline = tokens[i + 1]
        plain = "".join(
            c.content for c in (inline.children or []) if c.type in ("text", "code_inline")
        )
        base = slug(plain)
        n = seen.get(base, 0)
        seen[base] = n + 1
        tok.attrSet("id", base if n == 0 else f"{base}-{n}")
    html = _md.renderer.render(tokens, _md.options, {})
    # A wide code block scrolls sideways; tabindex lets a keyboard user focus it and scroll.
    # Raw HTML in the markdown is escaped, so every <pre> here is a rendered code block.
    return html.replace("<pre>", '<pre tabindex="0">')


def resolve(docs: Path, rel: str) -> Path | None:
    """The file `rel` names inside `docs`, or None when it escapes the directory or is missing."""
    root = docs.resolve()
    path = (root / rel).resolve()
    if path != root and root not in path.parents:
        return None
    return path if path.is_file() else None
