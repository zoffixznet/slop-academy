# Lab 56 solution notes: retrieving screenshots and diagrams with a small vision model

Open this only after attempting [the lab](../56-multimodal-retrieval.md).

## Approach

Describe, then embed. A picture becomes a document whose text is a description of it, under a
new `images` source whose document paths are the images' repository paths. Everything after
that (chunking, the embedder, BM25, citations, ingest's change detection) is the pipeline that
already exists. The work is in four places:

- a `.png` extractor that is registered only while `./slop ingest` runs, so a question can never
  make the vision model load next to the chat model;
- three ways to write the text (`SLOP_IMAGE_TEXT`): `alt` uses what the README already says
  about the image (its alt or link text and the bold-named bullet for that screen), `vision`
  asks `qwen3-vl:2b-instruct` through Ollama's `/api/chat`, and `both` indexes the two
  together;
- a cache of the model's answers keyed by image hash, model, context size, output cap, tiling
  and prompt text, so a re-ingest of unchanged images never loads the model;
- tiling for tall captures (`SLOP_VISION_TILE_PX`): overlapping full-width pieces, each
  described on its own and joined into one document under `## Part i of n` headings.

The diagrams are three mermaid files under `docs/assets/diagrams/` (the langgraph engine's graph
copied from the field guide, the adk Workflow and the screener graph drawn from their
walkthroughs), rendered to PNG by a small Playwright script, with six new cases in
`multimodal.yaml`.

The best measured configuration is `SLOP_IMAGE_TEXT=both` with prompt v2 and 960 px tiles: 0.75
hit@5 against the alt text's 0.25, with no detectable change on `golden`. The default stays
`alt`, so a plain `./slop ingest` never needs a vision model; the tile size (960) and the prompt
(v2) default to what measured best.

## The code

The branch `solutions/lab-56` holds the full change (about 860 lines with the rendered
diagrams and the tests); the snippets below are the parts that carry the design.

### Settings

`src/slop_academy/config.py`:

```python
image_text: Literal["alt", "vision", "both"] = "alt"
vision_model: str = "qwen3-vl:2b-instruct"
vision_num_ctx: int = Field(4096, ge=512)
vision_tile_px: int = Field(960, ge=0)  # 0 sends the whole image
vision_prompt: Literal["v1", "v2"] = "v2"

@property
def image_cache_dir(self) -> Path:
    return self.data_path / "image-descriptions"
```

Add all five to `SETTING_KEYS` in `src/slop_academy/evals/experiments.py`, so `./slop eval diff`
lists them under "Settings that differ". They are index-time settings, so set them on the
`eval run` as well as on the `ingest`, or the record says something the index does not.

### The source

`src/slop_academy/corpus/sources.yaml`, a local source rooted at the repository like `repo`:

```yaml
  - name: images
    kind: local
    path: .
    license: MIT
    format: auto
    include:
      - "docs/assets/*.png"
      - "docs/assets/diagrams/*.png"
```

### One request per image or tile

`OllamaClient.chat()` in `src/slop_academy/ollama_api.py` is a plain non-streaming
`/api/chat` call that returns Ollama's whole response (the reply and `prompt_eval_count`), with
a 404 turned into `ModelNotPulled`. The describer in `src/slop_academy/corpus/describe.py`:

```python
class VisionDescriber:
    def __init__(self, client, model, cache_dir, num_ctx=4096, max_tokens=1024,
                 tile_px=0, prompt=PROMPT, keep_alive="2m"):
        ...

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
        ...  # log corpus.describe (tiles, prompt_tokens, seconds), write the cache file
        return parts

    def _ask(self, prompt: str, image: bytes) -> Part:
        started = time.perf_counter()
        reply = self.client.chat(
            self.model,
            [{"role": "user", "content": prompt, "images": [base64.b64encode(image).decode()]}],
            options={"num_ctx": self.num_ctx, "num_predict": self.max_tokens, "temperature": 0},
            keep_alive=self.keep_alive,
        )
        self.calls += 1
        if self.calls == 1:
            self.vram_mb = max(self.vram_mb, self._resident_mb())  # size_vram from /api/ps
        text = str((reply.get("message") or {}).get("content") or "").strip()
        return Part(text, int(reply.get("prompt_eval_count") or 0),
                    round(time.perf_counter() - started, 2))

    def close(self) -> None:
        if not self.calls:
            return  # everything came from the cache: nothing was loaded
        self.client.unload(self.model)
        still = [m.get("name") for m in self.client.loaded()]
        log_event(log, "corpus.describe.done", model=self.model, calls=self.calls,
                  cached=self.cached, vram_mb=self.vram_mb, resident_after=still)
```

`TILE_NOTE` is `"This is part {i} of {n} of a tall screenshot, cut from top to bottom.\n\n"`.
Tiling, with Pillow (already installed as a dependency of fastembed):

```python
def tile_png(data: bytes, tile_px: int) -> list[bytes]:
    with Image.open(io.BytesIO(data)) as img:
        width, height = img.size
        if tile_px <= 0 or height <= tile_px * 1.25:
            return [data]  # a sliver of a last tile describes nothing
        step = tile_px - tile_px // 8
        tops = list(range(0, height - tile_px, step))
        tops.append(height - tile_px)  # the last tile meets the bottom edge
        out = []
        for top in tops:
            buf = io.BytesIO()
            img.crop((0, top, width, top + tile_px)).save(buf, format="PNG")
            out.append(buf.getvalue())
        return out
```

The prompts live in a `PROMPTS` dict keyed by version, and a prompt is never edited in place.
v1 asks for the screen's name, its panels and controls, the visible labels copied exactly, and
what a user can do there. v2, written after reading v1's output:

```text
You are indexing a screenshot or diagram so that people can find it later by searching for
what they remember seeing in it.
First line: "Screen:" followed by the name of the screen, page or diagram.
Then write a paragraph of four to six sentences about what the image shows visually: its
layout, every chart, bar, graph, arrow, highlight or colour that stands out, what is placed
next to what, and what a user can do or learn here. For a diagram, say which box leads to
which and what the labelled arrows mean.
Then a line "Text:" and the headings, labels, buttons and column names as written, each once.
Describe only what is visible. No preamble.
```

### The alt-text baseline

```python
_LINK = re.compile(r"!?\[([^\]]+)\]\(([^)\s]+)\)")
_BULLET = re.compile(r"^- \*\*([^*]+)\*\*:?\s*(.*)$")

def alt_text(path: Path) -> str:
    root = readme_root(path)  # nearest parent with a README.md
    if root is None:
        return ""
    rel = path.resolve().relative_to(root).as_posix()
    lines = (root / "README.md").read_text(encoding="utf-8").splitlines()
    labels = [m.group(1) for m in _LINK.finditer("\n".join(lines)) if m.group(2) == rel]
    bullet: list[str] = []
    for i, line in enumerate(lines):
        m = _BULLET.match(line)
        if m and m.group(1).strip().lower() == path.stem.lower():  # "- **Study**:" for study.png
            bullet = [f"{m.group(1)}: {m.group(2)}"]
            for nxt in lines[i + 1 :]:
                if not nxt.startswith("  ") or not nxt.strip():
                    break
                bullet.append(nxt.strip())
            break
    out = list(dict.fromkeys(labels))
    if bullet:
        out.append(" ".join(bullet))
    return "\n\n".join(out)
```

The README says nothing about the diagrams, so in `alt` mode they have no text and are left out
of the index: the baseline scores zero on the six diagram cases by construction.

### The extractor and where it runs

```python
class ImageText:
    def __call__(self, path: Path) -> str:
        root = readme_root(path)
        rel = path.resolve().relative_to(root).as_posix() if root else path.name
        sections = [f"# Image: {rel}"]
        if self.mode in ("alt", "both") and (alt := alt_text(path)):
            sections.append(alt)
        if self.mode in ("vision", "both"):
            parts = self.describer.describe(path)
            if len(parts) == 1:
                sections.append(squeeze(parts[0].text))
            else:
                sections += [f"## Part {i} of {len(parts)}\n\n{squeeze(p.text)}"
                             for i, p in enumerate(parts, 1)]
        if len(sections) == 1:
            return ""  # nothing known about this image: leave it out
        return "\n\n".join(sections) + "\n"

@contextmanager
def image_extraction(settings, client=None):
    describer = None
    if settings.image_text != "alt":
        describer = VisionDescriber(
            client or OllamaClient(settings.ollama_base_url, timeout=settings.llm_timeout_s),
            settings.vision_model, settings.image_cache_dir,
            num_ctx=settings.vision_num_ctx, tile_px=settings.vision_tile_px,
            prompt=PROMPTS[settings.vision_prompt], keep_alive=settings.ollama_keep_alive,
        )
    previous = load.EXTRACTORS.get(".png")
    load.EXTRACTORS[".png"] = ImageText(settings.image_text, describer)
    try:
        yield
    finally:
        if previous is None:
            load.EXTRACTORS.pop(".png", None)
        else:
            load.EXTRACTORS[".png"] = previous
        if describer is not None:
            describer.close()
```

`squeeze()` keeps the first copy of every line and collapses blank runs (see Gotchas for why).
In `run_ingest()` (`src/slop_academy/runtime.py`) the loop over the manifest's sources moves
inside `with image_extraction(rt.settings):`. The block closes, and the vision model is
unloaded, before `ingest_documents()` embeds anything. Outside an ingest `.png` stays in
`BINARY_SUFFIXES` and the extractor registry stays empty, which an existing test asserts.

### Diagrams

`docs/assets/diagrams/{langgraph-engine,adk-workflow,screener-graph}.mmd`, rendered by
`scripts/render_diagrams.py`: one headless Chromium page loads a pinned mermaid build
(`mermaid@11.4.1` from jsDelivr), renders each file with `mermaid.render()` into a div, and
screenshots the div at a device scale of 1.5. The adk Workflow source:

```text
graph TD;
	start([START])
	guard_input(guard_input)
	retrieve(retrieve)
	agent(slop_study_agent)
	validate(validate)
	refuse(refuse)
	finalize(finalize)
	start --> guard_input;
	guard_input -. &nbsp;ok&nbsp; .-> retrieve;
	guard_input -. &nbsp;blocked&nbsp; .-> refuse;
	retrieve --> agent;
	agent --> validate;
	validate -. &nbsp;retry&nbsp; .-> agent;
	validate -. &nbsp;done&nbsp; .-> finalize;
	refuse --> finalize;
```

The screener graph, from the walkthrough's drawing:

```text
graph TD;
	start([START])
	pick_topic(pick_topic)
	retrieve(retrieve)
	generate_question(generate_question)
	ask(ask: interrupt)
	grade(grade)
	follow_up_ask(follow_up_ask: interrupt)
	fold_follow_up(fold_follow_up)
	record(record)
	summarize(summarize)
	stop([END])
	start --> pick_topic;
	pick_topic --> retrieve;
	retrieve --> generate_question;
	generate_question --> ask;
	ask --> grade;
	grade -. &nbsp;follow-up&nbsp; .-> follow_up_ask;
	grade -. &nbsp;no follow-up&nbsp; .-> record;
	follow_up_ask --> fold_follow_up;
	fold_follow_up --> record;
	record -. &nbsp;more questions&nbsp; .-> pick_topic;
	record -. &nbsp;done&nbsp; .-> summarize;
	summarize --> stop;
```

The six cases ask about what the drawing shows (which box branches where, which edge loops
back), each with `expected_sources: [{source: images, path: docs/assets/diagrams/<name>.png}]`,
topic `multimodal`, and two key points (the graph's name and the detail):

| id | question |
|---|---|
| `mm-diagram-langgraph-1` | Which diagram shows grade_documents branching three ways, to generate, to refuse, or through rewrite_query back to retrieve? |
| `mm-diagram-langgraph-2` | Where is a flowchart in which validate either retries generate, fails straight to the end, or passes on to output_guard? |
| `mm-diagram-adk-1` | Which diagram puts slop_study_agent between retrieve and validate, with validate looping back to the agent to retry? |
| `mm-diagram-adk-2` | Which flowchart sends a blocked question from guard_input to refuse, and lets both refuse and validate end in finalize? |
| `mm-diagram-screener-1` | Which diagram has two interrupt nodes, ask and follow_up_ask, on the way to a record step? |
| `mm-diagram-screener-2` | Where is a graph whose record node loops back to pick_topic for more questions, or goes on to summarize when the session is done? |

Their competition is the mermaid block in `docs/field-guide/langgraph.md` and the
walkthroughs' ASCII drawings, which are in the index as text. The dataset card's counts and
the dataset test move from 22 to 28 cases.

### Tests

`tests/test_describe.py`, every request to an `httpx.MockTransport`: the chat body carries the
base64 image, `num_ctx`, `num_predict` and `keep_alive`; a second describer with the same
settings answers from the cache with no request and unloads nothing; the cache key changes
with the image, model, prompt, context, output cap and tile size; `close()` unloads with
`keep_alive: 0` and then reads `/api/ps`; tiles overlap and the last meets the bottom edge; a
tall image sends one request per tile with "part i of n" in the prompt; alt text collects the
caption, the link text and the screen's bullet; `.png` files load as documents only inside
`image_extraction()`; `both` puts the alt text before the tiled description; and the setting
picks the prompt.

## Measurement

All runs are retrieval-only (`top_k` 5, `fetch_k` 20) over the 28 `multimodal` cases (22
screens, 6 diagrams) against the full index (every other source too, so the README, the cli
reference and the field guide compete with the images). Each variant is `./slop ingest --source
images` with the settings below, then a run with the same settings. The vision model is
`qwen3-vl:2b-instruct` at `num_ctx` 4096 in every vision run.

| experiment | image text | hit@5 | MRR |
|---|---|---|---|
| `lab56-before` | no images source | 0.00 | 0.00 |
| `lab56-alt` | README alt text and bullet | 0.25 [0.11, 0.39] | 0.15 [0.05, 0.28] |
| `lab56-vlm` | vision, whole image, prompt v1 | 0.36 [0.18, 0.54] | 0.23 [0.10, 0.38] |
| `lab56-vlm-tiles` | vision, 960 px tiles, prompt v1 | 0.43 [0.25, 0.61] | 0.31 [0.16, 0.46] |
| `lab56-both` | alt plus the above | 0.54 [0.36, 0.71] | 0.34 [0.20, 0.49] |
| `lab56-vlm-tiles-capped` | tiles, prompt v1, `num_predict` 1024, repeated lines dropped | 0.39 [0.21, 0.57] | 0.30 [0.15, 0.46] |
| `lab56-vlm-tiles-v2` | the same with prompt v2 | 0.57 [0.39, 0.75] | 0.45 [0.28, 0.62] |
| `lab56-both-v2` | alt plus the above | 0.75 [0.57, 0.89] | 0.58 [0.42, 0.74] |

Recall@5 equals hit@5 throughout (one expected source per case). Paired differences from
`./slop eval diff` (B minus A):

| A | B | hit@5 | MRR |
|---|---|---|---|
| alt | vlm | +0.11 [-0.18, +0.36], no detectable difference | +0.08 [-0.13, +0.29], no detectable difference |
| alt | vlm-tiles | +0.18 [-0.11, +0.43], no detectable difference | +0.16 [-0.03, +0.35], no detectable difference |
| vlm-tiles | vlm-tiles-capped | -0.04 [-0.11, +0.00], no detectable difference | -0.01 [-0.04, +0.03], no detectable difference |
| vlm-tiles-capped | vlm-tiles-v2 | +0.18 [+0.04, +0.32], B better | +0.15 [+0.02, +0.28], B better |
| alt | vlm-tiles-v2 | +0.32 [+0.00, +0.61], no detectable difference | +0.30 [+0.06, +0.53], B better |
| alt | both-v2 | +0.50 [+0.32, +0.68], B better | +0.43 [+0.27, +0.60], B better |
| vlm-tiles-v2 | both-v2 | +0.18 [+0.04, +0.32], B better | +0.13 [+0.03, +0.25], B better |

With 28 cases a single case is 0.036 of hit@5, and the intervals are wide: the vision model
alone against the alt text is only borderline even with the better prompt. The clear result
is the combination. Case by case, the two sources find different screens:

| cases | alt | vision (v2, tiles) | both |
|---|---|---|---|
| study 1 to 3, compare-3, screener-1 | hit | miss | hit |
| experiments 1 and 2 | hit | hit | hit |
| compare-1, screener-2 and 3, progress 1 and 2, curriculum 1 and 2, evals-3, system-1 | miss | hit | hit |
| the four diagram cases on the langgraph and adk graphs, diagram-screener-1 | miss (no text) | hit | hit |
| compare-2, curriculum-3, evals 1 and 2, system 2 and 3, diagram-screener-2 | miss | miss | miss |

The alt text wins on the three screens the README captions (study, compare, screener) and loses
everywhere else, because the "More captures" line gives the other five screens one word each.
The vision text wins on what is written on the screen and on the diagrams, which have no
caption at all. Of the 21 cases the alt variant missed, 14 had a field-guide chunk and 5 a
README chunk in their top 5: the prose about a screen really is the near miss. With both, 7
misses remain. In those, the top 5 is text about the same feature: the code and docs that
handle cloud keys for the API-key question, `vram.py` and the `./slop vram` reference for the
models table, the evals and judge pages for the per-case scores, `screener/graph.py` and the
walkthrough for the screener graph's loop. A better description alone will not fix those.

Text answers are unaffected. `golden` retrieval-only (254 cases) before the images source
(`lab56-golden-before`) and after `both-v2` (`lab56-golden-after-v2`): hit@5 0.87 [0.83, 0.91]
to 0.87 [0.82, 0.91], paired -0.00 [-0.01, +0.00]; MRR 0.73 to 0.73, -0.00 [-0.01, +0.00];
no detectable difference. Three of the 254 cases have an image chunk in their top 5. One
(`fg-40`, on reciprocal rank fusion) has the screener screenshot at rank 1, because that
capture shows a code-reading question about `RRF_K`. One case (`repo-01`) lost its hit with no
image in its top 5 at all (see Gotchas).

The vision model: 1884 MB of VRAM from `/api/ps` `size_vram` at `num_ctx` 4096, with nothing
else loaded (the embedder loads after it is unloaded). A 1280 by 960 tile costs about 1,350
prompt tokens. Describing the 11 images took 34 requests with 960 px tiles (16 of them for the
curriculum page). Wall time: 198 s with prompt v1 and no output cap, 102 s with the cap (3.0 s
a request), and 129 s with prompt v2 (3.8 s a request, longer answers). The whole-image run
took 63 s for 11 requests. Re-ingesting with a warm cache makes no requests and takes about
a second. No cloud key is needed for any of this.

Read against their images, the descriptions are mostly accurate transcriptions. Prompt v1
produced almost no description of the layout: no bar, no highlight, no chart. On the System
screen the model misread `./slop doctor` as `sloop doctor` and `ollama:slop-nomic-embed-text` as
`ollamas: sloop-…` (two misreads, no invented controls). Prompt v2's paragraph added what v1
left out (a blue bar for 4002 of 5000 MB, the selected nav item highlighted in yellow) and one
invented element on the Study screen ("a list of relevant tools" for the engine chips). On the
diagrams it read every node name correctly and got edges wrong: three wrong edges across the
langgraph and adk graphs (validate leading to rewrite_query, retry pointing from the agent to
validate). The diagram cases still hit, because they name nodes, and node names are what the
model gets right.

## Gotchas

- A whole tall capture does not fit. The curriculum page (1280 by 13456) came back as 4,065
  prompt tokens at `num_ctx` 4096, and the description was 136 characters: the heading and one
  line. Ollama shrinks the image to fit its own limit, not your context. Tiling fixes the
  context and the downscaling together: each 960 px tile keeps the text legible and costs
  about 1,350 tokens.
- The 2B model loops. On the diagrams and on one screener tile it repeated the same block of
  lines until the context ran out: 12,000 characters of `__start__ / input_guard / ...` and
  12 to 13 seconds a request. A `num_predict` cap bounds the time (102 s instead of 198 s for
  the same 34 requests), and dropping repeated lines when the document is built stops one
  looping answer from turning into five chunks of the same words. The cap is part of the cache
  key; the line filter runs on cached answers, so it needs no new requests. On its own it
  changed nothing measurable (-0.04 [-0.11, +0.00] hit@5).
- "Describe the panels and controls" got a transcription. Prompt v1 listed panels in the
  instructions and the model ignored them. Asking for a paragraph in sentences first (v2) is
  what produced "a bar", "highlighted in yellow" and "an arrow back to", and that was the one
  prompt change with a clear effect (+0.18 hit@5, interval clear of zero).
- The extractor must not exist outside ingest. A `.png` extractor registered at import time
  would make `load_document()` describe images on demand, next to the chat model, inside the
  VRAM budget the chat model already fills. Registering it inside `run_ingest()` only keeps the
  vision model and the chat model apart by construction, and the existing "the extractor
  registry ships empty" test still holds.
- A failed description is a skipped file. The loader catches any extractor error and logs
  `corpus.skip`. If the vision model is not pulled, the ingest reports fewer documents rather
  than failing, and a re-ingest then removes those images' old chunks. Check `./slop ingest`'s
  document count (11 here) after changing vision settings.
- Index settings that the index does not record. `SLOP_IMAGE_TEXT`, the tile size and the
  prompt decide what the index holds, but the eval run only records what is set when the eval
  runs. Export them for the ingest and the eval together, or name them in the note.
- New documents move unrelated rankings through IDF. `repo-01` (about `_route_grade`) dropped
  out of the top 5 after the images were added, with no image anywhere in its results. Qdrant
  applies IDF to the sparse vectors at query time, over the whole collection, so 100 chunks of
  screen text shift the BM25 weights of every term they contain. The golden diff is the check
  for this.
- The alt-text variant indexes text that is already in the index. The image's chunk and the
  README's chunk say nearly the same thing, so the image wins or loses on small differences
  (the title, the chunk length). That is why `both` beats either alone: the alt text carries
  the README's words, and the description carries the words only the picture has.
- The screenshots contain retrievable text from the demo session that made them (a question
  about `RRF_K`, a run's settings line). It can answer text questions (`fg-40`). That is
  correct retrieval, but a citation to a screenshot is a poor answer to "how does RRF work".

## What to try next

- Teach `./slop vram` about the vision model (an `image` role in its table, estimated from
  `/api/show` like the others) so the budget check covers ingest as well as answering.
- One chunk per tile instead of one document per image, with the tile's pixel range as
  metadata, so a citation can point at the part of a long page that answered.
- Questions about relations (which box leads where) need edges, not node names. Give the
  diagram cases' generator the mermaid source and check the model's edges against it, or index
  the source next to the picture.
- A larger vision model (`qwen2.5vl:3b`, `granite3.2-vision:2b`) inside the budget, measured
  with the same eight runs; the cache key keeps their descriptions apart.
- The stretch: a CLIP-style joint embedding fused with the description ranking, then answering
  from the picture when the top hit is an image.
