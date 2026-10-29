"""Turn images into text the index can hold: alt text from the README, or a vision model.

`image_extraction(settings)` installs a `.png` extractor (corpus/load.py `EXTRACTORS`) for the
length of one ingest. Each image becomes a markdown document whose text is its description, so
chunking, embedding, citations and ingest idempotence work as for any page. With
`image_text = "alt"` no model is involved: the description is the image's alt or link text in
the README plus the README bullet about the same screen. With "vision" (or "both") a
vision-language model describes the image through Ollama's `/api/chat`. Its answers are cached
by image hash, model, context size, tiling and prompt, so a re-ingest of unchanged images
never loads the model, and the model is unloaded when the batch is done.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..logs import get_logger, log_event
from ..ollama_api import OllamaClient
from . import load

if TYPE_CHECKING:
    from ..config import Settings

log = get_logger("corpus")

# Written for the index, not for a person: the name of the screen, its parts and the exact
# words on it are what a question remembers. Never edit a prompt in place: add a new version,
# so runs stay comparable (the prompt text is part of the cache key either way).
PROMPTS = {
    # v1 asks for structure and text together; a 2B model mostly transcribes the text.
    "v1": """You are indexing a screenshot or diagram so that people can find it later by \
searching for what they remember seeing in it. Describe the image in plain text:
1. First line: "Screen:" followed by the name of the screen, page or diagram.
2. The panels, sections, tables, charts and controls (buttons, tabs, inputs, chips), top to \
bottom.
3. The visible headings, labels, button texts and column names, copied exactly as written.
4. What a user can do or learn here.
Describe only what is visible. Leave out text you cannot read. No preamble.""",
    # v2 asks for the picture first, in sentences, before any transcription.
    "v2": """You are indexing a screenshot or diagram so that people can find it later by \
searching for what they remember seeing in it.
First line: "Screen:" followed by the name of the screen, page or diagram.
Then write a paragraph of four to six sentences about what the image shows visually: its \
layout, every chart, bar, graph, arrow, highlight or colour that stands out, what is placed \
next to what, and what a user can do or learn here. For a diagram, say which box leads to \
which and what the labelled arrows mean.
Then a line "Text:" and the headings, labels, buttons and column names as written, each once.
Describe only what is visible. No preamble.""",
}
PROMPT_VERSION = "v2"
PROMPT = PROMPTS[PROMPT_VERSION]
TILE_NOTE = "This is part {i} of {n} of a tall screenshot, cut from top to bottom.\n\n"


@dataclass
class Part:
    text: str
    prompt_tokens: int
    seconds: float


def tile_png(data: bytes, tile_px: int) -> list[bytes]:
    """Cut a tall image into overlapping full-width pieces `tile_px` high, top to bottom, the
    last one aligned with the bottom edge. Images up to 1.25 times the tile height come back
    whole (a sliver of a last tile describes nothing)."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        width, height = img.size
        if tile_px <= 0 or height <= tile_px * 1.25:
            return [data]
        step = tile_px - tile_px // 8
        tops = list(range(0, height - tile_px, step))
        tops.append(height - tile_px)
        out = []
        for top in tops:
            buf = io.BytesIO()
            img.crop((0, top, width, top + tile_px)).save(buf, format="PNG")
            out.append(buf.getvalue())
        return out


class VisionDescriber:
    """Describes images with a vision model through Ollama, one request per image or tile."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        cache_dir: Path,
        num_ctx: int = 4096,
        max_tokens: int = 1024,
        tile_px: int = 0,
        prompt: str = PROMPT,
        keep_alive: str = "2m",
    ) -> None:
        self.client = client
        self.model = model
        self.cache_dir = cache_dir
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens
        self.tile_px = tile_px
        self.prompt = prompt
        self.prompt_version = next((k for k, v in PROMPTS.items() if v == prompt), "custom")
        self.keep_alive = keep_alive
        self.calls = 0
        self.cached = 0
        self.vram_mb = 0  # the most the model was seen holding, from /api/ps

    def cache_key(self, data: bytes) -> str:
        image = hashlib.sha256(data).hexdigest()
        raw = f"{image}|{self.model}|{self.num_ctx}|{self.max_tokens}|{self.tile_px}|{self.prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def describe(self, path: Path) -> list[Part]:
        data = path.read_bytes()
        cache = self.cache_dir / f"{self.cache_key(data)}.json"
        if cache.is_file():
            self.cached += 1
            return [Part(**p) for p in json.loads(cache.read_text(encoding="utf-8"))["parts"]]
        tiles = tile_png(data, self.tile_px)
        parts = []
        for i, tile in enumerate(tiles, 1):
            note = TILE_NOTE.format(i=i, n=len(tiles)) if len(tiles) > 1 else ""
            parts.append(self._ask(note + self.prompt, tile))
        log_event(
            log,
            "corpus.describe",
            path=path.name,
            model=self.model,
            tiles=len(tiles),
            prompt_tokens=sum(p.prompt_tokens for p in parts),
            seconds=round(sum(p.seconds for p in parts), 2),
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "model": self.model,
            "prompt": self.prompt_version,
            "num_ctx": self.num_ctx,
            "max_tokens": self.max_tokens,
            "tile_px": self.tile_px,
            "parts": [p.__dict__ for p in parts],
        }
        cache.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return parts

    def _ask(self, prompt: str, image: bytes) -> Part:
        started = time.perf_counter()
        reply = self.client.chat(
            self.model,
            [{"role": "user", "content": prompt, "images": [base64.b64encode(image).decode()]}],
            # A small model reading a diagram can fall into a loop that repeats the same lines
            # until the context is full; num_predict bounds the time that costs.
            options={"num_ctx": self.num_ctx, "num_predict": self.max_tokens, "temperature": 0},
            keep_alive=self.keep_alive,
        )
        seconds = round(time.perf_counter() - started, 2)
        self.calls += 1
        if self.calls == 1:
            self.vram_mb = max(self.vram_mb, self._resident_mb())
        text = str((reply.get("message") or {}).get("content") or "").strip()
        return Part(text, int(reply.get("prompt_eval_count") or 0), seconds)

    def _resident_mb(self) -> int:
        for m in self.client.loaded():
            if m.get("name") == self.model or m.get("model") == self.model:
                return int(m.get("size_vram") or 0) // 2**20
        return 0

    def close(self) -> None:
        """Unload the model if this batch loaded it, and log what is still resident."""
        if not self.calls:
            return
        self.client.unload(self.model)
        still = [m.get("name") for m in self.client.loaded()]
        log_event(
            log,
            "corpus.describe.done",
            model=self.model,
            calls=self.calls,
            cached=self.cached,
            vram_mb=self.vram_mb,
            resident_after=still,
        )


def squeeze(text: str) -> str:
    """Keep the first copy of every line. Repeated lines (a looping answer, an arrow per edge,
    the same button on every row) add nothing a search can use and push the useful lines into
    later chunks."""
    seen: set[str] = set()
    out: list[str] = []
    for line in text.splitlines():
        key = line.strip()
        if key and key in seen:
            continue
        if not key and (not out or not out[-1].strip()):
            continue  # one blank line between blocks is enough
        seen.add(key)
        out.append(line.rstrip())
    return "\n".join(out).strip()


_LINK = re.compile(r"!?\[([^\]]+)\]\(([^)\s]+)\)")
_BULLET = re.compile(r"^- \*\*([^*]+)\*\*:?\s*(.*)$")


def readme_root(path: Path) -> Path | None:
    """The nearest directory above `path` with a README.md: the root image paths in the README
    are relative to."""
    for parent in path.resolve().parents:
        if (parent / "README.md").is_file():
            return parent
    return None


def alt_text(path: Path) -> str:
    """What the README already says about an image: every alt or link text that points at it,
    and the bold-named bullet whose name is the file's stem (`- **Study**: ...` for
    `study.png`), with its continuation lines. Empty when the README says nothing."""
    root = readme_root(path)
    if root is None:
        return ""
    rel = path.resolve().relative_to(root).as_posix()
    lines = (root / "README.md").read_text(encoding="utf-8").splitlines()
    labels = [m.group(1) for m in _LINK.finditer("\n".join(lines)) if m.group(2) == rel]
    bullet: list[str] = []
    for i, line in enumerate(lines):
        m = _BULLET.match(line)
        if m and m.group(1).strip().lower() == path.stem.lower():
            bullet = [f"{m.group(1)}: {m.group(2)}"]
            for nxt in lines[i + 1 :]:
                if not nxt.startswith("  ") or not nxt.strip():
                    break
                bullet.append(nxt.strip())
            break
    out = list(dict.fromkeys(labels))  # an image linked twice with one caption counts once
    if bullet:
        out.append(" ".join(bullet))
    return "\n\n".join(out)


class ImageText:
    """The `.png` extractor: builds each image's markdown from alt text, the vision model, or
    both, depending on `mode`."""

    def __init__(self, mode: str, describer: VisionDescriber | None = None) -> None:
        if mode != "alt" and describer is None:
            raise ValueError(f"image_text={mode!r} needs a vision describer")
        self.mode = mode
        self.describer = describer

    def __call__(self, path: Path) -> str:
        root = readme_root(path)
        rel = path.resolve().relative_to(root).as_posix() if root else path.name
        sections = [f"# Image: {rel}"]
        if self.mode in ("alt", "both"):
            alt = alt_text(path)
            if alt:
                sections.append(alt)
        if self.mode in ("vision", "both"):
            assert self.describer is not None
            parts = self.describer.describe(path)
            if len(parts) == 1:
                sections.append(squeeze(parts[0].text))
            else:
                sections += [
                    f"## Part {i} of {len(parts)}\n\n{squeeze(p.text)}"
                    for i, p in enumerate(parts, 1)
                ]
        if len(sections) == 1:
            return ""  # nothing known about this image: leave it out of the index
        return "\n\n".join(sections) + "\n"


@contextmanager
def image_extraction(settings: Settings, client: OllamaClient | None = None) -> Iterator[ImageText]:
    """Register the `.png` extractor for one ingest, then unregister it and unload the vision
    model if it was used. Outside this block `.png` files stay binary and are skipped."""
    describer = None
    if settings.image_text != "alt":
        describer = VisionDescriber(
            client or OllamaClient(settings.ollama_base_url, timeout=settings.llm_timeout_s),
            settings.vision_model,
            settings.image_cache_dir,
            num_ctx=settings.vision_num_ctx,
            tile_px=settings.vision_tile_px,
            prompt=PROMPTS[settings.vision_prompt],
            keep_alive=settings.ollama_keep_alive,
        )
    extractor = ImageText(settings.image_text, describer)
    previous: Any = load.EXTRACTORS.get(".png")
    load.EXTRACTORS[".png"] = extractor
    try:
        yield extractor
    finally:
        if previous is None:
            load.EXTRACTORS.pop(".png", None)
        else:
            load.EXTRACTORS[".png"] = previous
        if describer is not None:
            describer.close()
