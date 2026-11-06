# Lab 60 solution notes: chunk context: contextual retrieval, late chunking and RAPTOR

## STATUS

Paused before the measurements. Done: the three transforms, the `st` embedding provider, the
summary expander and the `SLOP_SUMMARY_NODES` setting, the span finder, the cache, the build
and report scripts, their tests (`tests/test_chunk_context.py`, 20 tests), and the Approach,
The code, Gotchas and What to try next sections below. The full suite is green on this branch
except the two curriculum and learning-path tests that need the lab's lines in the shared
files (the integrator applies them). The late-chunking path was checked end to end on the CPU
with the real checkpoint (pooled against alone: cosine 0.78 to 0.97 on a fixture).

Remaining: the GPU phases of `scripts/lab60_build_indexes.sh` (`plain`, `late`, `ctx` for
every source, `raptor`, `answers <best>`), which were queued on the shared GPU lock and had
not started when the budget ran out; then `scripts/lab60_report.py costs|prefix|lines|
runtimes|pooled|summaries`, the paired `slop eval diff` runs, and the Measurement section
(the four indexes' `hit@5`, `recall@5` and `mrr` with intervals, the three paired diffs, the
end-to-end pair, the cost table, where the gains come from by case kind, whether the `hn-`
cases stayed refused). Then remove this section and make the notes the last, docs-only
commit.

Open this only after attempting [the lab](../60-chunk-context.md).

## Approach

Three `ChunkTransform` subclasses, one index each, in one data dir, so every run lands in the
same `runs/` and `slop eval diff` can pair them. The plain index is the baseline the lab's
first command builds; the other three are `lab60-ctx`, `lab60-late` and `lab60-raptor`,
selected with `SLOP_COLLECTION` and `SLOP_CHUNK_TRANSFORM`. Four decisions shape the code.

The two model-writing transforms share one cache. `ContextCache` is a SQLite file under the
data dir with one row per (transform name, model, document hash, chunk or node id): the text,
whether a check rejected it, the prompt and output tokens and the seconds Ollama reported. A
row is committed as soon as the call returns, so an ingest that dies at chunk 6,000 resumes
at chunk 6,001, a rebuild with the same name and model makes no calls at all, and the cost
table at the end is a `SUM` over the rows rather than a stopwatch.

Contextual retrieval is laid out for Ollama's KV cache. The system message and the document
come first and are identical for every chunk of a document, the chunk and the instructions
come last, and a document's chunks go through back to back; the server then evaluates the
document once and each later call costs the chunk and the instructions. A document longer
than 10,000 characters does not fit beside the chunk in the 8K window, so it goes in as its
head plus a 5,000-character window around the chunk, with the cut marked; the head is still
a shared prefix. The log records the first call's `prompt_eval_count` and the largest later
one per document, which is the check the lab asks for.

Late chunking runs the embedder in process and makes the query side use the same weights.
`SentenceTransformerEncoder` is the `st` entry of `DENSE_PROVIDERS`, named `st:<checkpoint>`,
so the index records a name the Ollama tag can never match and `check_embedder()` refuses to
mix them. The transform refuses to build unless `SLOP_EMBED_PROVIDER=st`, and the provider's
encoder and the transform share one loaded model. A document is tokenized once to size the
windows; each window runs from 2,000 characters before its first chunk to the end of its last
and holds at most 8,186 document tokens; a chunk's vector is the unit-length mean of the
token vectors inside its span. Spans come from `Spans.find()`, which matches the chunk's text
against the document with all whitespace collapsed, because the markdown splitter strips
indentation and rewraps lines, so a verbatim `str.find()` only finds 28% of the chunks.

RAPTOR stays per document and makes the summary a setting at query time. A section is the
first two levels of the heading path (or the class of a `Class.method` chunk); sections with
two or more chunks get a summary node, and a page with more than one section gets a page
node over all its leaves. A node has an empty heading, the section named in its `context`
line so the embedder still sees where it is, and the leaf ids in `children`. What a search
does with a summary hit is `SLOP_SUMMARY_NODES`: `keep` (the raw tree), `expand` (a
`SummaryExpander` in the retriever's reranker slot replaces the node with its children,
ranked by their own dense similarity, before the top-k cut) or `hide` (a payload filter on
`kind`, leaves only). The expander lives in the reranker slot rather than lab 28's `Expander`
slot because it has to remove the summary, not fuse one more list beside it.

## The code

The branch `solutions/lab-60` holds the full change: five new modules under
`src/slop_academy/store/`, the settings, the retriever filter, the scripts and the tests. The
snippets below are the parts that carry the design.

### The cache and the writer (`store/context_cache.py`)

```python
@dataclass
class Written:
    text: str
    rejected: bool = False
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

class ContextCache:                     # one SQLite file: <data dir>/chunk-context.sqlite
    def get(self, transform, model, doc_hash, key) -> Written | None: ...
    def put(self, transform, model, doc_hash, key, written) -> None: ...   # commits at once
    def totals(self, transform, model) -> dict: ...  # calls, rejected, tokens, seconds

def ollama_usage(message) -> tuple[int, int, float]:
    meta = getattr(message, "response_metadata", None) or {}
    return (int(meta.get("prompt_eval_count") or 0), int(meta.get("eval_count") or 0),
            round((meta.get("total_duration") or 0) / 1e9, 3))

def ingest_writer(settings, max_tokens):
    llm = langchain_chat_model(settings.chat, settings, temperature=0.1)
    if hasattr(llm, "num_predict"):
        llm.num_predict = max_tokens          # 96 for a context line, 220 for a summary
    return llm
```

### Contextual retrieval (`store/contextual.py`)

```python
NAME = "contextual-v1"
HEAD_CHARS, WINDOW_CHARS, MAX_TOKENS = 10_000, 5_000, 96

SYSTEM = ("You annotate chunks of software documentation and source code for a search "
          "index. Answer with the annotation only, no preamble and no quotation marks.")
DOCUMENT = "<document>\n{document}\n</document>\n\n"
INSTRUCTIONS = (
    "Here is the chunk we want to situate within the whole document:\n"
    "<chunk>\n{chunk}\n</chunk>\n\n"
    "Write one or two sentences that say which product or framework and which page or file "
    "the chunk is from and which concept, class, function, option or command it is about, so "
    "that a search for those finds the chunk. Do not summarise or restate the chunk.")

def document_prefix(doc, span, head_chars, window):
    text = doc.text
    if len(text) <= head_chars:
        return text
    head = text[:head_chars]
    if span is None or span[0] < head_chars:
        return head + "\n[...]\n"
    start, end = span
    lead = max(head_chars, start - (window - (end - start)) // 2)
    piece = text[lead : lead + window]
    tail = "" if lead + window >= len(text) else "\n[...]\n"
    return f"{head}\n[...]\n{piece}{tail}"

def rejection(line, chunk_text):
    if not line:
        return "empty"
    if len(line) > len(chunk_text):
        return "longer than the chunk"
    first = ...  # the chunk's first sentence, whitespace collapsed, lower case
    if len(first) >= 30 and first in line.lower():
        return "repeats the chunk"
    return None
```

`ContextualTransform.transform()` looks each chunk up in the cache, calls the model for the
rest with `[SystemMessage(SYSTEM), HumanMessage(DOCUMENT + INSTRUCTIONS)]`, cleans the answer
(a `Context:` label, wrapping quotes and whitespace), stores it with `rejected` set when a
check fails, and returns `chunk.model_copy(update={"context": line})`. A rejected line leaves
the chunk's context empty and is logged as `context.rejected` with the reason. The per-document
`context.document` event carries `first_prompt_tokens` and `later_prompt_tokens`.

### Late chunking (`store/late.py`)

```python
class SentenceTransformerEncoder:            # DENSE_PROVIDERS["st"]
    def __init__(self, model, device="", max_seq_length=8192, batch_size=16):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if self.device.startswith("cuda") else {}
        self._model = SentenceTransformer(model, device=self.device, trust_remote_code=True, **kwargs)
        self._model.max_seq_length = max_seq_length
        self.name = f"st:{model}"
        self.doc_prefix, self.query_prefix = prefixes_for(model)   # "search_document: ", "search_query: "

    def token_embeddings(self, text):
        encoded = self._model.tokenizer(text, return_offsets_mapping=True, truncation=True,
                                        max_length=self.max_seq_length)
        vectors = self._model.encode(text, output_value="token_embeddings", convert_to_tensor=True)
        offsets = [tuple(o) for o in encoded["offset_mapping"]]   # (0, 0) for [CLS] and [SEP]
        if len(offsets) != vectors.shape[0]:
            raise RuntimeError(...)
        return offsets, vectors.float().cpu().numpy()

def pool(vectors, offsets, start, end):
    rows = [i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start]
    if not rows:
        return None
    mean = vectors[rows].astype(np.float64).mean(axis=0)
    norm = float(np.linalg.norm(mean))
    return (mean / norm).tolist() if norm else None
```

`windows(spans, offsets, max_tokens, lead_chars)` walks the found spans in document order and
groups them into `(start, end, indexes)` windows; `tokens_between()` is two bisections over the
untruncated token offsets. `LateChunkingTransform.embed()` runs one `token_embeddings()` pass
per window on `doc_prefix + doc.text[start:end]`, pools each member's span (shifted by the
window start and the prefix), embeds the chunks whose span was not found (and every synthetic
node) on their own with `embed_documents()`, and counts `calls` (forward passes),
`fallbacks` and `truncated`. The factory:

```python
def late_chunking_transform(settings):
    if settings.embed_provider != "st":
        raise ConfigError("the late-v1 chunk transform needs the in-process embedder",
                          hint="set SLOP_EMBED_PROVIDER=st and SLOP_EMBED_MODEL to the checkpoint ...")
    return LateChunkingTransform(shared_encoder(settings))
```

The dependency group, with the pins that worked (see Gotchas for why not the versions the
lab names): `uv add --group latechunk "sentence-transformers<6" "transformers<5" einops`,
which resolved to sentence-transformers 5.7.0, transformers 4.57.6, einops 0.8.2 and the
PyTorch the lock already carried (2.15.0, CUDA build). `uv sync --group latechunk` installs
it; the app's own dependencies are untouched.

### The tree and the expander (`store/raptor.py`)

```python
def section_key(chunk):
    if chunk.line_start is not None:
        return chunk.heading.split(".", 1)[0]
    return " > ".join(chunk.heading.split(" > ")[:2])

def summary_node(doc, key, text, children):
    where = f"{doc.title} > {key}" if key else doc.title
    return Chunk(id=chunk_id(doc.source, doc.path, f"summary:{key}", text), source=doc.source,
                 path=doc.path, title=doc.title, heading="", url=doc.url, text=text,
                 doc_hash=doc.hash, kind="summary", children=children,
                 context=f"A summary of {where}." if key else f"A summary of the whole page {where}.")

class SummaryExpander:                      # Retriever(reranker=...)
    def rerank(self, query, candidates):
        if not any(c.chunk.kind == "summary" for c in candidates):
            return candidates
        qvec = self.dense.embed_query(query)
        out, seen = [], set()
        for hit in candidates:
            if hit.chunk.kind != "summary":
                if hit.chunk.id not in seen:
                    seen.add(hit.chunk.id); out.append(hit)
                continue
            ranked = self.store.dense_search(qvec, len(hit.chunk.children), _children_filter(hit.chunk.children))
            for child, score in ranked:
                if child.id not in seen:
                    seen.add(child.id)
                    out.append(hit.model_copy(update={"chunk": child, "dense_score": score, "dense_rank": None}))
        return out
```

`RaptorTransform.transform()` groups the leaves by `section_key`, writes one summary per
section of two or more chunks (`SECTION_PROMPT`: three to five sentences naming the framework,
the concepts, classes, functions, options and commands, nothing the text does not say) and,
when the page has more than one section, one page summary from the section summaries and
excerpts of the single-chunk sections (`DOCUMENT_PROMPT`). Inputs are cut at 16,000
characters. An empty answer adds no node and is cached as rejected.

Settings (`config.py`): `summary_nodes: Literal["keep", "expand", "hide"] = "keep"` (in
`SETTING_KEYS`, so a diff lists it) and `embed_device: str = ""` for the `st` provider.
`build_runtime()` passes `reranker=SummaryExpander(store, dense)` for `expand` and
`exclude_kinds=("summary",)` for `hide`; `Retriever` grew that keyword and applies it as a
`must_not` filter on `kind` in `_search()`, which leaves chunks indexed before the field
existed in place. The registry in `store/transform.py` maps the three names to lazy-importing
factories, so importing the registry still costs nothing.

### Scripts and commands

`scripts/lab60_build_indexes.sh <phase>` builds one index per phase and runs its retrieval
eval (`plain`, `late`, `ctx [source...]`, `raptor` with the three `SLOP_SUMMARY_NODES` runs,
`answers <index>` for the end-to-end pair), keeping each `slop ingest --json` report under
`$LAB60_OUT`. `scripts/lab60_report.py` reads those reports, the cache and the log: `costs`
(the table below), `prefix` (was the document reused), `lines -n 30` (context lines beside
their chunks), `runtimes` (the Ollama tag against the checkpoint), `pooled` (stored vectors
against the same chunks embedded alone) and `summaries <run>` (summary nodes in the top k
per case kind). The hand-run equivalents are the lab's own commands:

```sh
export SLOP_DATA_DIR=<a data dir with corpus/ linked>
slop ingest --json; slop eval run -d golden-hard --retrieval-only -x lab60-plain --note "default index"
SLOP_COLLECTION=lab60-late SLOP_CHUNK_TRANSFORM=late-v1 SLOP_EMBED_PROVIDER=st \
  SLOP_EMBED_MODEL=nomic-ai/nomic-embed-text-v1.5 slop ingest --json
SLOP_COLLECTION=lab60-late SLOP_CHUNK_TRANSFORM=late-v1 SLOP_EMBED_PROVIDER=st \
  SLOP_EMBED_MODEL=nomic-ai/nomic-embed-text-v1.5 slop eval run -d golden-hard --retrieval-only -x lab60-late
SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 slop ingest -s field-guide --json
SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 slop ingest --json
SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 slop eval run -d golden-hard --retrieval-only -x lab60-ctx
SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 slop ingest --json
SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 slop eval run -d golden-hard --retrieval-only -x lab60-raptor
SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 SLOP_SUMMARY_NODES=expand \
  slop eval run -d golden-hard --retrieval-only -x lab60-raptor-expand
slop eval diff <lab60-plain run> <lab60-ctx run>
```

## Measurement

Not yet measured: see STATUS.

## Gotchas

- **The checkpoint's model code does not load on transformers 5.** `sentence-transformers`
  6.2.0 (the version the lab names) requires transformers 5, and nomic's remote code
  (`modeling_hf_nomic_bert.py`) calls `get_extended_attention_mask()`, which transformers 5
  removed: loading fails with an `AttributeError` after the download. The group pins
  `sentence-transformers<6` and `transformers<5` (5.7.0 and 4.57.6 resolved), which load it.
  `trust_remote_code=True` is still needed, and `einops` is imported by that code.
- **Chunks are not verbatim slices.** `str.find()` of a markdown chunk in its document found
  2,425 of 8,791 chunks: `MarkdownHeaderTextSplitter` strips every line's indentation (code
  blocks included) and joins lines with two trailing spaces, and the size splitter rewraps.
  Matching with all whitespace collapsed finds 8,785; the six left are tables whose tabs the
  splitter removed. Code chunks have line ranges, but `chunk_python()` strips leading blank
  lines from a window without moving `line_start`, so 377 of them do not match their line
  range exactly either; the collapsed match covers them too.
- **What sentence-transformers pools.** For this checkpoint `encode()` is the mean over every
  token including `[CLS]` and `[SEP]`, then normalisation: the mean of
  `output_value="token_embeddings"` over all rows reproduces `encode()` to a cosine of 1.0000,
  and over the content tokens alone to 0.9988. The span pooling skips the specials (they
  belong to the window, not the chunk); the check that matters is the stored vector against
  the chunk embedded alone, which `lab60_report.py pooled` prints.
- **A context line does not change the chunk id.** Ids hash the source, path, heading and
  text, so a new prompt under the old name leaves every unchanged document's old lines in
  the index; the name (`contextual-v1`) is part of the build settings and is the only thing
  that forces the rebuild. Change the name with the prompt, and the cache keys on it too.
- **`num_predict` is set on the model, not per call.** `ChatOllama.invoke(..., options=...)`
  replaces the whole options block (the Modelfile's context and the temperature with it), so
  the writer assigns `llm.num_predict` after `langchain_chat_model()` built the model.
- **Summary nodes and the refusal floor.** A summary carries the document's keys and an empty
  heading; `ExpectedSource.matches()` compares the heading by prefix, so a summary at rank 1
  scores nothing for a case that names a heading, and scores for a case that names only the
  page. With `expand`, the children get their own dense scores from a filtered dense search
  rather than inheriting the summary's, so the floor the output guard reads is a real
  similarity.
- **The kind filter has to be a `must_not`.** Chunks indexed before `Chunk.kind` existed have
  no `kind` in their payload; `must kind == "chunk"` would drop them all, `must_not kind in
  (summary)` keeps them.
- **Two encoders in one process.** The `st` provider's encoder and the transform both need
  the loaded model; without `shared_encoder()` an ingest loaded the checkpoint twice.

## What to try next

- Cross-document trees (the stretch): k-means over a source's leaf vectors, one summary per
  cluster, recurse, index every level; the `hx-` cases are the ones that need it.
- Context lines plus late chunking in one transform (`transform()` writes the line,
  `embed()` pools the span and the line together), with lab 02's reranker over the fused
  list, to see whether the gains add or overlap.
- A cheaper context writer: the line only needs the page title, the heading path and the
  chunk's first sentence for most chunks, and the whole document only for the ones that
  start mid-argument; a classifier that picks which is which would cut the prompt tokens by
  an order of magnitude.
- The context line through the injection scanner at ingest time, as lab 56 did for captions:
  it is model-written text that the guards never see.
- Late chunking with the window cut at section boundaries rather than at a token budget, and
  a lead of a whole previous section, measured on the `hm-` cases.
