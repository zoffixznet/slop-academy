# Lab 56: retrieve screenshots and diagrams with a small vision model

## Goal

Make pictures findable. Index the web app's screenshots (and diagrams you render from the field
guide) as a corpus source of their own, so a question like "which screen shows the budget
bar?" retrieves the image that answers it. A small vision-language model writes the
descriptions. It is swapped into the VRAM budget for the job and out again afterwards. Measure
retrieval on the committed `multimodal` question set: first with the images described only
by their existing captions, then with what the vision model wrote. Then check with `golden` that
the new source does not push text answers out of the top results.

## Time and requirements

- About 5 hours hands-on. Unattended GPU time is a few minutes: a 2B vision model describes a
  screenshot in one to three seconds, and the retrieval-only runs need only the embedder.
- GPU: a vision model that fits the budget on its own. `qwen3-vl:2b-instruct` (about 1.9 GB to
  download) is a good start. Loaded through Ollama, it measures about 1.9 GB of VRAM at
  `num_ctx` 4096 and about 2.4 GB at 8192, and about 2.2 GB next to the embedding model. It
  does not fit next to the 4B chat model, so describe images while no chat model is loaded,
  and unload the vision model before anything chats again. `granite3.2-vision:2b` and
  `qwen2.5vl:3b` are alternatives to measure, not to assume.
- Dependencies: nothing new for the core of the lab (Ollama's `/api/chat` takes images as
  base64 strings in a message's `images` list). Rendering the mermaid diagrams needs a mermaid
  renderer: `npx @mermaid-js/mermaid-cli` with Node, or the Playwright browser `make
  screenshots` already installs, loading a pinned mermaid build. Put whatever you add in an
  optional extra, not the main dependency list.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Corpus and
  chunking", "Embedding and the vector store" and "Ingest" under "Where this repo uses it".
  The image source goes through the same ingest, with the same idempotence rules.
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "Where VRAM actually
  goes", "How to measure it" and "The knobs and their trade-offs". A vision model has a second
  set of weights (the image encoder and projector), and an image costs prompt tokens.
- [LLM evals](../field-guide/evals.md): "Datasets" (expected sources by source and path),
  "Paired differences" and "How eval cases are reviewed", for the diagram cases you add.
- Reading guide: [the Ollama HTTP API](../field-guide/reading-the-source/ollama.md), for
  `/api/chat`, `keep_alive` and `/api/ps`.
- Failure mode [11, retrieval misses on multi-hop questions](../field-guide/failure-modes.md#11-retrieval-misses-on-multi-hop-questions),
  for how a near-miss chunk crowds out the right one. Here, the text that describes a screen
  is the near miss for the screen itself.
- Design rationale: [the repository as its own corpus](../design-rationale.md#the-repository-as-its-own-corpus)
  and [the VRAM budget and derived model tags](../design-rationale.md#the-vram-budget-and-derived-model-tags).
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md#multimodal-retrieval):
  "Multimodal retrieval", for the three designs, how captions fit the existing chunks and
  citations, the VRAM budget and how to measure it.
- Related labs: [12](12-vram-budget-bigger-model.md) for swapping models inside the budget,
  [39](39-embedding-model-comparison.md) for the retrieval-only comparison loop, and
  [43](43-fine-tune-the-embedder.md) if you later want an embedder that knows the captions'
  vocabulary.

## Background

There are two common ways to retrieve images with text queries. The first is to describe
then embed. A vision-language model writes a description of each image (what it shows, the
visible text, its layout), and the description is indexed like any other document. The text
embedder you already have does the rest, the description is readable and testable, and a
better description is a better index. The second is a joint embedding. A CLIP-style model maps
images and text into one vector space, and a query is compared with the image directly. That
needs no captions, but it brings a second embedder and a second vector per point. Such models
are also weak on screenshots full of small text, which is what this corpus is. This lab does
the first and leaves the second as the stretch.

The corpus is small and specific. `docs/assets/` holds the web app's screenshots, which `make
screenshots` regenerates (study, compare, screener, progress, curriculum, evals, experiments,
system). The field guide's diagrams are mermaid source inside markdown (`langgraph.md` has one,
and the walkthroughs describe the other graphs in prose), so they are already text. Rendering them to images and describing those is a fair test
of whether a description recovers what the source said. The `repo` source already indexes the
README, whose "Web app" section describes every screen in a bullet and captions three of
the screenshots. That text is the baseline to beat, and it is also the
competition. A question about a screen can be answered by the paragraph about it, but the
dataset expects the image.

`evals/datasets/multimodal.yaml` has 22 cases, two or three per screenshot. Each expects the
source `images` and the image's repository path (`docs/assets/system.png`) with no heading. Its
card explains the convention. Nothing in the index has that source yet, so every case scores
zero until you build it. `ingest_documents()` in `src/slop_academy/store/ingest.py` takes any
list of `Document`s and a `sources` set, and leaves every source not in that set alone. A
retrieval-only run (`./slop eval run --retrieval-only`) scores the cases with no chat model.

Watch three things while you work. First, a tall full-page screenshot becomes thousands of
image tokens: a 1280 by 8589 capture came to about 4,000 prompt tokens, and at `num_ctx` 4096
the description came back cut short. Second, captions vary with the prompt and the model, so
an experiment has to record both. Third, an index built from descriptions is only as current
as the descriptions: `make screenshots` changes the image bytes, and with them its hash.

## Where to work

- A source in `src/slop_academy/corpus/sources.yaml`: `images`, kind `local`, rooted at the
  repository like `repo`, including `docs/assets/*.png` (and wherever you render diagrams), so
  document paths match the dataset. Images are not text: register a `.png` extractor in
  `EXTRACTORS` in `src/slop_academy/corpus/load.py` that returns the image's description, and
  the image becomes a `Document` whose text is that description. Without one, `.png` is in
  `BINARY_SUFFIXES` and the file is skipped.
- A describer: a module of your own in `src/slop_academy/corpus/` (say `describe.py`) that
  sends one image to the vision model through `/api/chat` and returns the text. Name the model
  in a new setting, `SLOP_VISION_MODEL`, in `src/slop_academy/config.py`. Load it with an
  explicit `num_ctx`, unload it when the batch is done (`OllamaClient.unload()` in
  `src/slop_academy/ollama_api.py`), and check `/api/ps` afterwards.
- A cache of descriptions keyed by the image's hash, the model and the prompt, under the data
  dir. Re-ingesting then never calls the model for an unchanged image, and switching prompts
  is a new cache key, not a stale hit.
- The baseline variant: descriptions made without the model, from each image's alt text and
  the README bullet about its screen. Build it first.
  It is the number the vision model has to beat.
- Diagram cases: render the mermaid diagram in `docs/field-guide/langgraph.md`, plus two or
  three you write yourself from the walkthroughs (the adk Workflow, the screener graph), to
  PNG. Add cases for them to `evals/datasets/multimodal.yaml` under the `images` source,
  and update the card's counts.
- Tests: the describer against a fake HTTP transport, the `.png` extractor through the loader
  on a tiny PNG in a temporary directory, and the cache.

## Hints

- Write the description prompt for retrieval, not for a person. Ask for the screen's name, its
  panels and controls, the visible headings and labels copied exactly, and what the user can
  do there. Then look at what the embedder sees with `./slop search --source images --full`.
- Tile tall images. Split a full-page capture into overlapping viewport-sized pieces, describe
  each, and either join the descriptions into one document or index the tiles separately with
  the same path. Count image tokens with the `prompt_eval_count` Ollama returns.
- Keep the VRAM plan explicit. Describe at ingest time, when only the embedder is resident,
  and never at question time next to the chat model. Run `./slop vram` before and `ollama ps`
  after, and note that `./slop vram` does not know your vision model unless you teach it.
- Small vision models invent text. Read every description once against its image and count
  the invented labels. A description that names a button the screen does not have will
  retrieve on questions it should not.
- Run `golden` retrieval-only before and after adding the source. Twenty new documents should
  not move it, and if they do, the descriptions are too generic.
- Record the describer's model and prompt in the experiment note. They are part of the
  index's settings, though the index does not know it.

## Eval command

```sh
./slop eval run -d multimodal --retrieval-only -x lab56-before --note "no images source"
./slop ingest --source images
./slop eval run -d multimodal --retrieval-only -x lab56-alt --note "alt text and nearby prose"
./slop eval run -d multimodal --retrieval-only -x lab56-vlm --note "qwen3-vl:2b, prompt v1"
./slop eval run -d multimodal --retrieval-only -x lab56-vlm-tiles --note "tall captures tiled"
./slop eval diff <lab56-alt run> <lab56-vlm run>
./slop eval run -d golden --retrieval-only -x lab56-golden-after
./slop eval diff <a golden retrieval-only run before the images> <lab56-golden-after run>
./slop eval history -p lab56-
```

Report `hit@5` and MRR for each variant with their intervals, and the paired difference
between the alt-text baseline and the best vision variant. With 22 cases (more once you add
the diagrams), the intervals will be wide. Say so, and check where the difference comes from
case by case: which screens the captions found and the prose did not. Report the vision
model's measured VRAM and seconds per image next to the numbers.

## Stretch goal

Add the joint embedding and compare it. Embed each image with a CLIP-style model from
sentence-transformers (in an optional extra, on the CPU if it has to be, since the corpus is
tiny) into a separate collection or a named vector. Embed the query with the same model's text
side, and fuse the result with the description-based ranking. Measure all three on
`multimodal`. Then answer from the picture: when the top hit is an image, send the image and
the question to the vision model and cite the image, and score those answers with the
`multimodal` key points.

## Checkpoint questions

1. The README's caption for a screenshot and its bullet in the "Web app" section both
   describe the screen. Why does the dataset expect the image and not either text, and what
   would a user lose if the text always won?
2. Your describer and the chat model cannot be resident together inside the budget. Where in
   the pipeline does each one run, what happens if a question arrives while ingest is
   describing images, and how would you make that safe?
3. A redesign changes one screen. Walk through what happens to its description, its cached
   entry, its chunks in the index and its cases in `multimodal.yaml`, and say which of those
   you have to check by hand.

---

Solution notes: [solutions/56-multimodal-retrieval.md](solutions/56-multimodal-retrieval.md). Open them only after attempting the lab.
