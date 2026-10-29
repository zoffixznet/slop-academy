"""Images as a corpus source: the vision describer against a fake Ollama, its cache, tiling,
README alt text, and the `.png` extractor through the loader and ingest."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from slop_academy.config import Settings
from slop_academy.corpus import load as corpus_load
from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.describe import (
    PROMPT,
    PROMPTS,
    ImageText,
    VisionDescriber,
    alt_text,
    image_extraction,
    squeeze,
    tile_png,
)
from slop_academy.corpus.load import EXTRACTORS, load_source
from slop_academy.corpus.manifest import Manifest, Source
from slop_academy.errors import ModelNotPulled
from slop_academy.ollama_api import OllamaClient

README = """# Demo

## Web app

- **Study**: the question box has focus when the page opens and Enter asks. Engines are chips
  (Alt+1 to Alt+5).
- **System**: the doctor checks and a live VRAM panel.

![Study screen: a cited answer with the quoted span highlighted](docs/assets/study.png)

More captures: [System](docs/assets/system.png).
"""


def png(width: int = 64, height: int = 48, color: str = "white") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "README.md").write_text(README, encoding="utf-8")
    assets = tmp_path / "docs" / "assets"
    assets.mkdir(parents=True)
    (assets / "study.png").write_bytes(png(color="white"))
    (assets / "system.png").write_bytes(png(color="black"))
    (assets / "unknown.png").write_bytes(png(color="red"))
    return tmp_path


def images_source(root: Path) -> tuple[Manifest, Source]:
    source = Source(
        name="images", kind="local", path=str(root), format="auto", include=["docs/assets/*.png"]
    )
    return Manifest(sources=[source], base_dir=root), source


@pytest.fixture
def ollama(monkeypatch):
    """`httpx.request` through a MockTransport that plays a vision model; returns (client, log)."""
    log: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        log.append(request)
        path = request.url.path
        if path == "/api/chat":
            n = sum(1 for r in log if r.url.path == "/api/chat")
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": f"Screen: Demo\nThe Ask button. {n}",
                    },
                    "prompt_eval_count": 1234,
                },
            )
        if path == "/api/ps":
            return httpx.Response(
                200, json={"models": [{"name": "vlm:2b", "size_vram": 1900 * 2**20}]}
            )
        if path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(500, json={"error": f"unexpected {path}"})

    transport = httpx.MockTransport(handler)

    def fake_request(method, url, **kwargs):
        with httpx.Client(transport=transport) as c:
            return c.request(method, url, **kwargs)

    monkeypatch.setattr(httpx, "request", fake_request)
    return OllamaClient("http://ollama.test:11434"), log


def chats(log):
    return [json.loads(r.content) for r in log if r.url.path == "/api/chat"]


def test_chat_sends_images_options_and_keep_alive(ollama):
    client, log = ollama
    reply = client.chat(
        "vlm:2b",
        [{"role": "user", "content": "hi", "images": ["AAAA"]}],
        options={"num_ctx": 4096},
        keep_alive="1m",
    )
    assert reply["message"]["content"].startswith("Screen: Demo")
    assert chats(log) == [
        {
            "model": "vlm:2b",
            "messages": [{"role": "user", "content": "hi", "images": ["AAAA"]}],
            "stream": False,
            "options": {"num_ctx": 4096},
            "keep_alive": "1m",
        }
    ]


def test_chat_on_a_missing_model_raises(monkeypatch):
    def fake_request(method, url, **kwargs):
        return httpx.Response(404, json={"error": "model not found"})

    monkeypatch.setattr(httpx, "request", fake_request)
    with pytest.raises(ModelNotPulled):
        OllamaClient("http://ollama.test").chat("nope", [])


def test_the_describer_sends_the_image_and_caches_the_answer(ollama, repo, tmp_path):
    client, log = ollama
    image = repo / "docs" / "assets" / "study.png"
    d = VisionDescriber(client, "vlm:2b", tmp_path / "cache", num_ctx=4096)
    parts = d.describe(image)
    assert [p.text for p in parts] == ["Screen: Demo\nThe Ask button. 1"]
    assert parts[0].prompt_tokens == 1234
    [sent] = chats(log)
    assert sent["options"] == {"num_ctx": 4096, "num_predict": 1024, "temperature": 0}
    assert sent["messages"][0]["content"] == PROMPT
    assert base64.b64decode(sent["messages"][0]["images"][0]) == image.read_bytes()
    assert d.vram_mb == 1900  # read from /api/ps after the first load

    again = VisionDescriber(client, "vlm:2b", tmp_path / "cache", num_ctx=4096)
    assert [p.text for p in again.describe(image)] == ["Screen: Demo\nThe Ask button. 1"]
    assert len(chats(log)) == 1 and again.cached == 1 and again.calls == 0
    again.close()  # nothing was loaded by this batch, so nothing is unloaded
    assert not [r for r in log if r.url.path == "/api/generate"]


def test_the_cache_key_follows_image_model_prompt_and_tiling(ollama, tmp_path):
    client, _ = ollama
    base = VisionDescriber(client, "vlm:2b", tmp_path)
    key = base.cache_key(png())
    assert key == VisionDescriber(client, "vlm:2b", tmp_path).cache_key(png())
    assert key != base.cache_key(png(color="black"))
    assert key != VisionDescriber(client, "other:3b", tmp_path).cache_key(png())
    assert key != VisionDescriber(client, "vlm:2b", tmp_path, prompt="v2").cache_key(png())
    assert key != VisionDescriber(client, "vlm:2b", tmp_path, tile_px=900).cache_key(png())
    assert key != VisionDescriber(client, "vlm:2b", tmp_path, num_ctx=8192).cache_key(png())
    assert key != VisionDescriber(client, "vlm:2b", tmp_path, max_tokens=256).cache_key(png())


def test_close_unloads_the_model_it_loaded(ollama, repo, tmp_path):
    client, log = ollama
    d = VisionDescriber(client, "vlm:2b", tmp_path)
    d.describe(repo / "docs" / "assets" / "study.png")
    d.close()
    unloads = [json.loads(r.content) for r in log if r.url.path == "/api/generate"]
    assert unloads == [{"model": "vlm:2b", "keep_alive": 0}]
    assert log[-1].url.path == "/api/ps"  # checked what is still resident afterwards


def test_tiles_overlap_and_the_last_one_meets_the_bottom():
    data = png(width=100, height=2500)
    tiles = [Image.open(io.BytesIO(t)) for t in tile_png(data, 800)]
    assert [t.size for t in tiles] == [(100, 800)] * 4  # tops 0, 700, 1400 and 1700
    assert tile_png(data, 0) == [data]
    assert tile_png(png(width=100, height=1000), 800) == [png(width=100, height=1000)]


def test_tall_images_are_described_piece_by_piece(ollama, tmp_path):
    client, log = ollama
    image = tmp_path / "tall.png"
    image.write_bytes(png(width=100, height=2500))
    parts = VisionDescriber(client, "vlm:2b", tmp_path / "cache", tile_px=800).describe(image)
    assert len(parts) == 4
    prompts = [c["messages"][0]["content"] for c in chats(log)]
    assert prompts[0].startswith("This is part 1 of 4 of a tall screenshot")
    assert prompts[3].startswith("This is part 4 of 4")


def test_alt_text_collects_captions_links_and_the_screen_bullet(repo):
    assets = repo / "docs" / "assets"
    study = alt_text(assets / "study.png")
    assert study.split("\n\n") == [
        "Study screen: a cited answer with the quoted span highlighted",
        "Study: the question box has focus when the page opens and Enter asks. Engines are "
        "chips (Alt+1 to Alt+5).",
    ]
    assert alt_text(assets / "system.png").split("\n\n") == [
        "System",
        "System: the doctor checks and a live VRAM panel.",
    ]
    assert alt_text(assets / "unknown.png") == ""


def test_vision_modes_need_a_describer():
    with pytest.raises(ValueError):
        ImageText("vision")


def test_images_load_as_documents_only_inside_the_extraction_block(repo, tmp_path):
    manifest, source = images_source(repo)
    assert load_source(manifest, source, Path("unused")) == []  # .png is binary by default
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", image_text="alt")
    with image_extraction(settings):
        docs = {d.path: d for d in load_source(manifest, source, Path("unused"))}
    assert ".png" not in EXTRACTORS
    assert set(docs) == {"docs/assets/study.png", "docs/assets/system.png"}  # unknown: no text
    study = docs["docs/assets/study.png"]
    assert study.source == "images" and study.extracted
    assert study.title == "Image: docs/assets/study.png"
    assert "quoted span highlighted" in study.text
    [chunk] = chunk_document(study)
    assert chunk.path == "docs/assets/study.png"


def test_both_joins_alt_text_and_the_tiled_description(ollama, repo, tmp_path):
    client, log = ollama
    (repo / "docs" / "assets" / "study.png").write_bytes(png(width=100, height=2500))
    manifest, source = images_source(repo)
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        image_text="both",
        vision_tile_px=800,
        vision_model="vlm:2b",
    )
    with image_extraction(settings, client=client):
        docs = {d.path: d for d in load_source(manifest, source, Path("unused"))}
    study = docs["docs/assets/study.png"].text
    assert study.index("quoted span highlighted") < study.index("## Part 1 of 4")
    assert "## Part 4 of 4" in study
    assert (tmp_path / "data" / "image-descriptions").is_dir()
    assert [json.loads(r.content) for r in log if r.url.path == "/api/generate"] == [
        {"model": "vlm:2b", "keep_alive": 0}
    ]
    assert corpus_load.EXTRACTORS == {}


def test_squeeze_drops_repeated_lines_and_blank_runs():
    looping = (
        "Screen: Flow\n\nstart\n  \u2193\nretrieve\n  \u2193\n\n\n\nstart\n  \u2193\nretrieve\n"
    )
    assert squeeze(looping) == "Screen: Flow\n\nstart\n  \u2193\nretrieve"
    assert squeeze("a\nb\n\nc") == "a\nb\n\nc"


def test_the_setting_picks_the_prompt(ollama, repo, tmp_path):
    client, log = ollama
    manifest, source = images_source(repo)
    settings = Settings(
        _env_file=None, data_dir=tmp_path / "data", image_text="vision", vision_prompt="v1"
    )
    with image_extraction(settings, client=client):
        load_source(manifest, source, Path("unused"))
    assert {c["messages"][0]["content"] for c in chats(log)} == {PROMPTS["v1"]}
    [cached] = list((tmp_path / "data" / "image-descriptions").glob("*.json"))[:1]
    assert json.loads(cached.read_text())["prompt"] == "v1"
