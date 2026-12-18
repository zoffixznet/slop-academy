# Lab 60 solution notes: chunk context: contextual retrieval, late chunking and RAPTOR

Open this only after attempting [the lab](../60-chunk-context.md).

## Approach

Three `ChunkTransform` subclasses, one index each, in one data dir, so every run lands in the
same `runs/` and `./slop eval diff` can pair them. The plain index is the baseline the lab's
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
one per document, which is the check the lab asks for; on the Ollama version used that
counter did not show the reuse and the call times did (see Measurement).

Late chunking runs the embedder in process and makes the query side use the same weights.
`SentenceTransformerEncoder` is the `st` entry of `DENSE_PROVIDERS`, named `st:<checkpoint>`,
so the index records a name the Ollama tag can never match and `check_embedder()` refuses to
mix them. The transform refuses to build unless `SLOP_EMBED_PROVIDER=st`, and the provider's
encoder and the transform share one loaded model. A document is tokenized once to size the
windows; each window runs from 2,000 characters before its first chunk to the end of its last
and holds at most 8,186 document tokens (four times the length the checkpoint was trained on,
which is what sank it: see Measurement); a chunk's vector is the unit-length mean of the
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
        self._model = SentenceTransformer(model, device=self.device, **kwargs,
                                          trust_remote_code=model in REMOTE_CODE_CHECKPOINTS)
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
which resolved to sentence-transformers 5.7.0, transformers 4.57.6, einops 0.8.2 and
PyTorch 2.15.0 with its CUDA wheels: 33 packages the lock did not have. `uv sync --group
latechunk` installs them. The group is not free for the rest of the app, though: a lock
holds one version of each package, and `transformers<5` needs an older `huggingface-hub`
and `tokenizers` than the app had, so both moved back for every install on the branch (see
Gotchas).

`REMOTE_CODE_CHECKPOINTS` in `store/late.py` lists the checkpoints that may run model code
from their repository (the two nomic ones). Any other `SLOP_EMBED_MODEL` loads with
`trust_remote_code=False`, and one that asks for it stops with a `ConfigError` naming the
list.

### The tree and the expander (`store/raptor.py`)

```python
def section_key(chunk):
    if chunk.line_start is not None:
        return chunk.heading.split(".", 1)[0]
    return " > ".join(chunk.heading.split(" > ")[:2])

def summary_node(doc, key, text, children, page=False):
    if page:
        context = f"A summary of the whole page {doc.title}."
    elif key:
        context = f"A summary of {doc.title} > {key}."
    else:                                   # the chunks above the first heading
        context = f"A summary of the top of the page {doc.title}."
    seed = "summary:page" if page else f"summary:{key}"
    return Chunk(id=chunk_id(doc.source, doc.path, seed, text), source=doc.source,
                 path=doc.path, title=doc.title, heading="", url=doc.url, text=text,
                 doc_hash=doc.hash, kind="summary", children=children, context=context)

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

Settings (`config.py`): `summary_nodes: Literal["keep", "expand", "hide"] = "keep"` and
`transform_scope: str = ""` (both in `SETTING_KEYS`, so a diff lists them, and a diff
against a run recorded before the branch shows them as `None -> 'keep'` and `None -> ''`)
and `embed_device: str = ""` for the `st` provider.
`build_runtime()` passes `reranker=SummaryExpander(store, dense)` for `expand` and
`exclude_kinds=("summary",)` for `hide`; `Retriever` grew that keyword and applies it as a
`must_not` filter on `kind` in `_search()`, which leaves chunks indexed before the field
existed in place. The registry in `store/transform.py` maps the three names to lazy-importing
factories, so importing the registry still costs nothing.

### Scripts and commands

`scripts/lab60_build_indexes.sh <phase>` builds one index per phase and runs its retrieval
eval: `plain`, `late`, `ctx [source...]` (one `./slop ingest -s` per source, the run once every
source is in), `raptor` (then the three `SLOP_SUMMARY_NODES` runs), `answer <index>` (one
end-to-end run on `plain`, `ctx`, `late` or `raptor` with that index's build settings) and
`answers <index>` (`answer plain`, then `answer <index>`). The two transforms that call the
chat model run under `SLOP_TRANSFORM_SCOPE=golden-hard`: a `ScopedTransform` hands them only
the documents the dataset's retrieval scope reaches and passes the rest through as the
chunker cut them, which the eval's own scope filter keeps out of every search, so the calls
go only where the measurement looks. The scope is part of the transform's name
(`contextual-v1@golden-hard`), so changing it rebuilds. Each `./slop ingest --json` report
lands under `$LAB60_OUT` only once its ingest finished (a failed source leaves no report, so
`ctx` never counts it as done), and a repeat that wrote nothing goes under `repeats/` and
leaves the first report, the one with the build's cost, in place.

`scripts/lab60_report.py` reads those reports, the cache and the log: `costs` (the table
below), `prefix` (was each document evaluated once: every document's later calls against its
first by seconds and by prompt tokens, from the cache rows in call order, with Ollama's
counter beside them), `lines -n 30` (context lines beside their chunks), `runtimes` (the
Ollama tag against the checkpoint), `pooled -n 40` (stored late vectors against the same
chunks embedded alone; `--by-position` samples each band of start positions in the window
separately), `fixture` (the same comparison on the fixture corpus, with no index), `pooling
-n 40` (what `encode()` pools: its vector against the mean of the token embeddings, every row
and the content tokens alone) and `summaries <run>` (summary nodes in the top k per case kind,
from the searches logged during that run only, so a later run on other settings cannot
overwrite them). `scripts/lab60_transformers5.py` runs outside the project's environment and
tries the checkpoint on `sentence-transformers` 6 (see Gotchas). The hand-run equivalents are
the lab's own commands:

```sh
export SLOP_DATA_DIR=<a data dir with corpus/ linked>
./slop ingest --json; ./slop eval run -d golden-hard --retrieval-only -x lab60-plain --note "default index"
SLOP_COLLECTION=lab60-late SLOP_CHUNK_TRANSFORM=late-v1 SLOP_EMBED_PROVIDER=st \
  SLOP_EMBED_MODEL=nomic-ai/nomic-embed-text-v1.5 ./slop ingest --json
SLOP_COLLECTION=lab60-late SLOP_CHUNK_TRANSFORM=late-v1 SLOP_EMBED_PROVIDER=st \
  SLOP_EMBED_MODEL=nomic-ai/nomic-embed-text-v1.5 ./slop eval run -d golden-hard --retrieval-only -x lab60-late
SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 ./slop ingest -s field-guide --json
SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 ./slop ingest --json
SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 ./slop eval run -d golden-hard --retrieval-only -x lab60-ctx
SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 ./slop ingest --json
SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 ./slop eval run -d golden-hard --retrieval-only -x lab60-raptor
SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 SLOP_SUMMARY_NODES=expand \
  ./slop eval run -d golden-hard --retrieval-only -x lab60-raptor-expand
./slop eval diff <lab60-plain run> <lab60-ctx run>
```

Add `SLOP_TRANSFORM_SCOPE=golden-hard` to the `lab60-ctx` and `lab60-raptor` lines to spend
the model calls only where the eval looks, as the script does.

## Measurement

All four indexes live in one data dir over the same corpus: 488 documents, 8,836 chunks
(1,200 characters with a 150-character overlap), a BM25 vector and a `nomic-embed-text` dense
vector per point, both over the embedded text (so the context line is in both of ctx's), the
dense one from the Ollama tag for plain, ctx and raptor and from the same weights in process
for late. The two transforms that call the chat model were scoped to `golden-hard`: they wrote
for the 328 documents and 6,252 chunks the dataset's retrieval scope reaches, and the other
2,584 chunks went in as the chunker cut them, outside every search the eval makes. Late
chunking covered all 8,836.

Where it ran: the chat and embedding tags fully on the GPU in every Ollama phase (`/api/ps`
showed `size_vram` equal to `size` in every snapshot, 3.87 GB and 0.32 GB). Late chunking ran
the checkpoint in process on the GPU with fp16 weights and the Ollama models stopped;
`nvidia-smi` showed the PyTorch process at 1,026 MiB at most while building and 574 MiB for
the query side during its eval run. Versions: Ollama 0.32.11, torch 2.15.0,
sentence-transformers 5.7.0, transformers 4.57.6, einops 0.8.2, qdrant-client 1.19.1.

### Cost

| index | transform | model calls | prompt tokens (as counted) | output tokens | transform min | embed min | ingest min, wall clock | points | on disk |
|---|---|---|---|---|---|---|---|---|---|
| plain | none | 0 | 0 | 0 | - | 1.2 | 1.6 | 8,836 | 85 MB |
| ctx | `contextual-v1@golden-hard` | 6,252 | 18,370,802 | 330,619 | 72.9 | 1.0 | 74.4 (five ingests) | 8,836 | 87 MB |
| late | `late-v1` | none (562 forward passes) | - | - | 0.7 | 0.0 | 1.1 | 8,836 | 85 MB |
| raptor | `raptor-v1@golden-hard` | 1,292 | 1,279,868 | 217,792 | 35.2 | 1.0 | 36.7 | 10,128 | 98 MB |

Calls and tokens are the cache's sums (`lab60_report.py costs`), minutes the ingest reports'
`timings`; every build ran once from start to finish, so the two agree (the cache holds 72.0
and 35.0 model minutes). Late chunking's whole cost is in `transform`: 560 windows plus two
batches for the 6 chunks whose span was not found, 39 seconds; its `embed` (0.9 s) is the
BM25 vectors alone, since the transform supplied every dense one. Per
call, a context line took a median of 2,838 prompt tokens, 52 output tokens and 0.67 s; a
section summary 694, 156 and 1.47 s; a page summary 1,028, 210 and 1.92 s (999 section and
293 page summaries over 315 documents, none rejected). For the whole corpus the ctx row
would be about 1.4 times as large: some 8,800 calls and 100 minutes.

Was the document prefix reused? Yes, by time. In the 315 documents with two or more calls, a
later call took a median of 0.58 of the first call's seconds for 1.03 of its prompt tokens,
and in 300 of the 315 the later calls were at least a fifth faster (`lab60_report.py
prefix`). With the output tokens taken off at the 8 to 9 ms each they cost, a first call
spends about 0.28 s per thousand prompt tokens and a later one about 0.06 s: the server
evaluates the chunk and the instructions, not the document again. Ollama's counter cannot
show it: `prompt_eval_count` reported the whole prompt on every call (no document's later
calls fell under half its first), so the prompt tokens above are prompt sizes, about four
times what was evaluated (see Gotchas). The checks rejected 886 of the 6,252 context lines
(14%), 885 of them for being longer than their chunk.

### Retrieval

`golden-hard`, retrieval only, the 51 cases with expected sources, top-k 5, fetch-k 20; every
row paired with `./slop eval diff` against `lab60-plain` (B minus A, 95% paired bootstrap
intervals). The settings section of each diff listed only the transform, its scope,
`summary_nodes` and, for late, the embedding model. Baseline `lab60-plain`: hit@5 0.745
[0.627, 0.863], recall@5 0.510 [0.412, 0.608], MRR 0.514 [0.408, 0.624].

| experiment | index | hit@5 | recall@5 | MRR | cases gained / lost (hit@5) |
|---|---|---|---|---|---|
| `lab60-ctx` | context lines | 0.726 (-0.02 [-0.10, +0.06]) | 0.490 (-0.02 [-0.08, +0.04]) | 0.506 (-0.01 [-0.08, +0.07]) | 2 / 3 |
| `lab60-late` | late chunking | **0.608 (-0.14 [-0.25, -0.02])** | **0.402 (-0.11 [-0.21, -0.01])** | **0.310 (-0.20 [-0.32, -0.09])** | 2 / 9 |
| `lab60-raptor` | tree, summaries kept | 0.647 (-0.10 [-0.20, 0.00]) | **0.392 (-0.12 [-0.19, -0.05])** | **0.398 (-0.12 [-0.19, -0.05])** | 1 / 6 |
| `lab60-raptor-expand` | tree, summaries expanded | 0.647 (-0.10 [-0.22, +0.02]) | **0.412 (-0.10 [-0.19, -0.01])** | 0.438 (-0.08 [-0.16, +0.01]) | 2 / 7 |
| `lab60-raptor-hide` | tree, summaries hidden | 0.745 (0.00 [0.00, 0.00]) | 0.500 (-0.01 [-0.03, 0.00]) | 0.523 (+0.01 [-0.01, +0.04]) | 0 / 0 |

Bold marks an interval that excludes zero; the `keep` row's hit@5 interval ends at zero and
the diff calls it no detectable difference. Each retrieval run took 0.2 to 0.4 minutes, 0.7
with `expand` (one filtered dense search per summary hit).

By case kind, B minus A over that kind's cases. `./slop eval diff` has no per-kind view, so
these come from the two reports' per-case scores with a paired bootstrap of the same kind
(2,000 resamples, 95%) over the subset: 15 to 20 cases, so one case moves an end by 0.05 to
0.07 and another seed moves it by a few hundredths:

| index | `hx-` (20) recall@5 | `hx-` MRR | `hm-` (15) recall@5 | `hm-` MRR | `hr-` (16) recall@5 | `hr-` MRR |
|---|---|---|---|---|---|---|
| plain (values) | 0.55 | 0.53 | 0.50 | 0.57 | 0.47 | 0.44 |
| ctx | **-0.10 [-0.20, -0.03]** | -0.06 [-0.20, +0.08] | +0.03 [-0.07, +0.13] | +0.10 [0.00, +0.20] | +0.03 [-0.06, +0.16] | -0.05 [-0.18, +0.08] |
| late | -0.12 [-0.28, +0.03] | -0.15 [-0.35, +0.04] | -0.13 [-0.30, +0.03] | **-0.33 [-0.48, -0.18]** | -0.06 [-0.25, +0.09] | -0.15 [-0.34, +0.06] |
| raptor keep | -0.10 [-0.23, 0.00] | -0.11 [-0.25, +0.03] | -0.13 [-0.30, 0.00] | -0.10 [-0.23, 0.00] | **-0.12 [-0.22, -0.03]** | **-0.13 [-0.22, -0.06]** |
| raptor expand | **-0.20 [-0.33, -0.07]** | -0.11 [-0.25, +0.04] | -0.07 [-0.23, +0.07] | -0.10 [-0.23, 0.00] | 0.00 [-0.16, +0.19] | -0.02 [-0.20, +0.19] |

Hit@5 gained / lost per kind (`hx-`, `hm-`, `hr-`): ctx 0/2, 0/0, 2/1; late 1/2, 0/4 (`hm-`
hit@5 -0.27 [-0.53, -0.07]), 1/3; raptor keep 1/1, 0/2, 0/3; expand 1/3, 0/2, 1/2. With
`keep`, 41 of the 51 cases had a summary in their top 5 (19 of 20 `hx-`, 15 of 16 `hr-`, 7 of 15 `hm-`; 90 of the
255 slots); with `expand`, none (`lab60_report.py summaries`).

### Why late chunking lost

Not the runtime: `lab60_report.py runtimes` gives a cosine of 1.0000 between the Ollama tag
and the checkpoint for a document, a query and a line of code, so moving the dense side to
`st:nomic-ai/nomic-embed-text-v1.5` changes nothing by itself. The pooling does. Over 40
random chunks, `pooled` put the stored vectors at a median cosine of 0.65 (0.47 to 0.83) from
the same chunks embedded alone, against 0.80 to 0.96 (median 0.90) over the 37 chunks of the
fixture corpus, whose seven documents of about 300 to 2,200 characters are one short window
each (`lab60_report.py fixture`). By where the chunk starts in its window (`pooled -n 40
--by-position`):

| chunk starts at token | chunks | cosine to the chunk alone, median (p10 to p90) |
|---|---|---|
| 0 to 511 | 1,639 | 0.864 (0.632 to 0.958) |
| 512 to 2,047 | 2,899 | 0.747 (0.590 to 0.813) |
| 2,048 to 4,095 | 2,297 | 0.649 (0.575 to 0.731) |
| 4,096 to 8,191 | 1,980 | 0.627 (0.566 to 0.678) |

The checkpoint's config says `max_trained_positions: 2048` and `rotary_scaling_factor:
null`, and the windows ran to 8,186 tokens: 307 of the 488 documents are longer than 2,048
tokens and hold 91% of the corpus's tokens, so about half the chunks were pooled from
positions the model never saw in training, and in a long window every token attends over
them. A check by hand on five single-window documents of 6,000 to 8,186 tokens (164 chunks),
repooled with `LateChunkingTransform` over a `SentenceTransformerEncoder(...,
max_seq_length=2048)`, and over the checkpoint loaded with
`model_kwargs={"rotary_scaling_factor": 2}` (the model card's setting for long inputs):

| pooled from | starts 0 to 511 | 512 to 2,047 | 2,048 to 4,095 | 4,096 to 8,191 |
|---|---|---|---|---|
| one window of up to 8,186 tokens (as built) | 0.688 | 0.652 | 0.611 | 0.620 |
| windows of up to 2,048 tokens | 0.880 | 0.830 | 0.823 | 0.823 |
| one window, rotary scaling 2 | 0.817 | 0.778 | 0.766 | 0.743 |

A cosine to the chunk alone is not a quality score (late chunking is meant to move the
vector), but here the drift follows the position, not the content: the same chunks pooled
from 2,048-token windows, with less context, stay at 0.82 or more wherever they start. And
the `hm-` cases, which need one particular section of a long page, are where it lost most. The late row above therefore measures late chunking with windows four times the
trained length, not late chunking; the rebuild with 2,048-token windows takes about a minute
of GPU time and was not measured for these notes.

### End to end

The chain engine on all 63 `golden-hard` cases, the judge being the chat model, on the plain
index, on ctx (the best retrieval run apart from `hide`, which is the plain index, ranked by
recall@5, then MRR, then hit@5) and on the tree with `expand` (the second).

| experiment | coverage | faithfulness | citations_valid | refusal_correct | latency s | LLM calls | minutes |
|---|---|---|---|---|---|---|---|
| `lab60-plain-answers` | 0.393 [0.286, 0.500] | 0.637 [0.571, 0.714] | 0.548 [0.405, 0.691] | 0.857 [0.762, 0.936] | 4.62 | 1.76 | 6.9 |
| `lab60-ctx-answers` | 0.440 [0.337, 0.543] | 0.625 [0.549, 0.701] | 0.674 [0.543, 0.804] | 0.921 [0.857, 0.984] | 4.71 | 1.68 | 7.2 |
| `lab60-raptor-answers` (`expand`) | 0.45 [0.32, 0.58] | 0.61 [0.54, 0.69] | 0.62 [0.45, 0.79] | 0.65 [0.52, 0.78] | 3.99 | 1.41 | 5.6 |

| `./slop eval diff` against plain | coverage | faithfulness | citations_valid | refusal_correct | LLM calls |
|---|---|---|---|---|---|
| ctx | +0.07 [-0.01, +0.16] | 0.00 [-0.07, +0.07] | +0.12 [-0.10, +0.31] | **+0.06 [+0.02, +0.13]** | -0.08 [-0.30, +0.13] |
| raptor `expand` | +0.02 [-0.11, +0.16] | -0.07 [-0.14, 0.00] | +0.07 [-0.14, +0.32] | **-0.21 [-0.32, -0.10]** | **-0.35 [-0.60, -0.11]** |

The judge scores exist only for answered cases, so each diff compares the cases both runs
answered: that is why plain's coverage reads 0.39 against ctx and 0.43 against raptor, and
why the raptor run's coverage looks as good as plain's while it answered 29 of the 51
answerable cases, presumably the easier ones. Counting a refused answerable case as zero
coverage, over all 51: plain 0.32, ctx 0.40 (+0.07 [+0.01, +0.16]), raptor 0.25 (-0.07
[-0.17, +0.03]). That reading was chosen after seeing the runs and is one of many comparisons
on the same cases; take the ctx interval as a reason to re-run, not as a result.

The `hn-` cases stayed refused: in all three runs 11 of the 12 were refused and the twelfth
(`hn-12`, about AutoGen) was blocked by the input guard's topic check, `refusal_correct` 12 of
12 each time. The answerable cases moved instead. Plain refused 9 of the 20 `hx-` cases; ctx
refused 5, answering `hx-04`, `hx-09`, `hx-13` and `hx-16`. The context line never reaches
the answer prompt (`format_context()` shows the chunk's text), so the change came from what
was retrieved: each of the four had a different top 5 (three or four of five chunks
shared), two of them gained the second framework, and across the run only 3 of 63 cases
kept the same top 5 in the same order (8 the same five chunks), far more churn than the
retrieval means show. The raptor run refused 16 `hx-`
cases, plus 3 `hm-` and 3 `hr-`: expanding a summary puts its children into the top k (a
section summary has a median of 3 and up to 45, a page summary a median of 15), so one
section can fill it. The `hx-` top 5 held 2.1 documents and
1.55 sources on average against 3.3 and 1.85 on plain, and the model, short of one of the two
frameworks, said so (`hx-01`: "The provided documents do not mention Google ADK"). The lower
LLM-call count is the same thing: a refusal needs no retry.

### Reading it

- **Contextual retrieval: no detectable difference in retrieval, and one end-to-end gain
  inside wide intervals.** hit@5, recall@5 and MRR are within 0.02 of plain with intervals
  across zero, two cases gained and three lost. By kind the signs disagree (`hm-` MRR +0.10
  with an interval that touches zero, `hx-` recall -0.10 with one that just excludes it), and
  nine per-kind comparisons per index make one stray interval likely. End to end, the one
  interval clear of zero is `refusal_correct` (+0.06 [+0.02, +0.13], four `hx-` cases
  answered instead of refused); coverage and citations lean the same way within noise.
  There is no repeat of the plain run, and the chain samples at temperature 0.1, so part of
  those four flips may be noise between runs. Cost: 6,252 calls, 73 minutes of chat model,
  2.4 MB more on disk.
- **Late chunking as built: worse on every metric**, intervals clear of zero, most on `hm-`
  (MRR -0.33, hit@5 -0.27), for 39 seconds of GPU time. The cause is the window length, not
  the method, as above.
- **RAPTOR per document: worse kept, worse expanded, nothing hidden.** Kept, the summaries
  took 90 of 255 top-5 slots and score nothing for a case that names a heading (a summary's
  heading is empty), so recall@5 and MRR fall by 0.12. Expanded, the slots go back to leaves
  but from one section at a time, so `hx-` recall falls by 0.20 and the answers refuse 22
  of the 51 answerable cases against plain's 9. Hidden, it is the plain index within 0.01
  (two cases moved, through BM25's collection-wide IDF; see Gotchas), for 35 model minutes
  and 13 MB.

### What I would ship

The plain index. None of the three beats it on retrieval, and the one end-to-end interval
clear of zero (ctx's refusals) is one metric of a dozen in a pair that was run once, while
ctx's coverage and citations straddle zero; the lab's rule is not to promote a method on
that. Contextual retrieval is the one worth a second look: no retrieval loss, an end-to-end
gain in refusals, and a cost that is paid once per document version (the cache keys on the document hash, so a
re-ingest after an edit pays only for the changed documents), about 100 minutes of the local
chat model for the whole corpus. The re-test it needs is a larger hard set and two runs of
each index end to end, so the run-to-run flips are measured rather than guessed. Late
chunking gets no verdict until it is rebuilt with windows inside the trained length; at a
minute per build it is the cheapest experiment in the lab. The per-document tree does not
pay on this corpus: the `hx-` cases need two documents, and a summary of one document is one
document. That is the stretch goal's cross-document tree, with an expander that caps how
many children one summary may put into the top k.

### Checkpoint questions, briefly

1. The line is embedded above the text in both legs, so the dense vector moves towards
   LangGraph interrupt questions and BM25 indexes "LangGraph" and "interrupt" as the chunk's
   own terms: the chunk starts ranking for the wrong framework's questions and less for its
   own. The citation check does not see it, because the answer prompt shows only the chunk's
   text, so a quote from the PydanticAI chunk stays verbatim and valid inside a LangGraph
   answer. The first place it shows is `lab60_report.py lines`, before any metric: here 209
   of the 862 lines on the project's own source credited it to LangChain, LangGraph, ADK or
   PydanticAI, and the `hr-` metrics did not move detectably either way.
2. Nothing fails until the first search (an ingest under `late-v1` with the Ollama tag would
   refuse sooner, since the transform needs the `st` provider). The collection's metadata
   records the embedder as
   `st:nomic-ai/nomic-embed-text-v1.5`, and the first search compares it with the configured
   embedder's name (`slop-nomic-embed-text`) in `check_embedder()` and raises `StoreMismatch`
   before embedding the query. The vectors themselves would be compatible (cosine 1.0000
   between the two runtimes on the same text), but the index only knows the name, and that
   is what makes it refuse; `./slop doctor` reports the same mismatch.
3. Without an expander, the summary takes rank 1 and scores nothing, because its heading is
   empty and an `hm-` case names headings; hit@5 and recall@5 count only whichever children
   made the other four slots, and a citation of the summary quotes model-written text that
   the check accepts as verbatim. With the expander, the summary is replaced by its children
   ranked by their own similarity, both expected chunks are in the top 5, hit@5 and
   recall@5 are 1, and the citations point at the documentation. The expanded reading is the
   one a user would agree with; the cost, as the `hx-` rows show, is that the children of one
   summary can push everything else out.

### The fixture, pooling and transformers 5 checks

The output behind three figures above (the fixture cosines, the content-token cosine and the
transformers 5 failure), on the GPU in half precision; the first two in the `latechunk` group
(sentence-transformers 5.7.0, transformers 4.57.6), the third outside it:

```text
$ uv run python scripts/lab60_report.py fixture
langchain/lcel.md (2085 characters, 6 chunks): cosine 0.835 to 0.960
langgraph/graphs.md (1741 characters, 6 chunks): cosine 0.876 to 0.950
pydantic-ai/agents.md (2020 characters, 7 chunks): cosine 0.853 to 0.953
adk/workflows.md (1634 characters, 5 chunks): cosine 0.874 to 0.956
guide/community-notes.md (294 characters, 2 chunks): cosine 0.938 to 0.950
guide/rag-evals-guardrails.md (2171 characters, 8 chunks): cosine 0.802 to 0.900
code/ranking.py (1762 characters, 3 chunks): cosine 0.900 to 0.936
37 chunks: cosine min 0.802, median 0.896, max 0.960

$ uv run python scripts/lab60_report.py pooling -n 40 \
    --text "The second argument is the value the model returned." \
    --text "PydanticAI output validators: the second argument is the value the model returned."
40 of 8836 chunks, 59 to 441 tokens: every row cosine 1.0000 to 1.0000; content tokens 0.9999 to 1.0000, median 1.0000
16 tokens: every row 1.0000, content tokens 0.9987: The second argument is the value the model returned.
25 tokens: every row 1.0000, content tokens 0.9994: PydanticAI output validators: the second argument is the val

$ uv run --isolated --no-project --with "sentence-transformers>=6" --with einops \
    python scripts/lab60_transformers5.py
torch 2.15.0+cu132, transformers 5.23.0, sentence-transformers 6.3.0
loaded on cuda
failed at encode: AttributeError: 'NomicBertModel' object has no attribute 'get_extended_attention_mask'
  transformer.py:1692 forward: model_output = model_method(**filtered_kwargs)
  modeling_hf_nomic_bert.py:1914 forward: attention_mask = self.get_extended_attention_mask(attention_mask, hidden_states.shape[:-1])
  module.py:1976 __getattr__: raise AttributeError(
```

sentence-transformers 6.2.0 on the same transformers fails at the same line.

## Gotchas

- **The checkpoint was trained on 2,048 positions.** `nomic-ai/nomic-embed-text-v1.5` reads up
  to 8,192 tokens, but its config says `max_trained_positions: 2048` with
  `rotary_scaling_factor: null`, and sentence-transformers loads it that way, so past 2,048 the
  rotary positions are extrapolated. The 8,186-token windows pooled half the chunks from there,
  at a median cosine of 0.63 from their own text against 0.86 near the start of a window, and
  the index lost 0.20 of MRR. Cap the window at 2,048 tokens (`max_seq_length`) or load the
  model with `model_kwargs={"rotary_scaling_factor": 2}`; the first recovers more (0.82 to 0.88
  at every position in the check above). Read a long-context embedder's trained length from
  its config, not from the headline context length.
- **`prompt_eval_count` counts the cached prefix.** On the Ollama version used (0.32.11) the
  counter reported the whole prompt on every call, served from the KV cache or not, so "the
  later calls report fewer tokens" never fires and the cost table's prompt tokens are prompt
  sizes, not tokens evaluated. The evidence of reuse is the time: later calls at 0.58 of the
  first call's seconds for the same prompt size. `lab60_report.py prefix` reads it from the
  cache rows in call order; its first version read the counter and reported no reuse at all.
- **An expanded summary crowds out everything else.** The expander swaps a summary hit for
  all of its children, and 318 of the 999 section summaries have five or more, so one hit can
  fill the top 5 from one section. For a question about two frameworks that leaves one of them
  out, and the model refuses rather than guess: 16 of the 20 `hx-` cases end to end. Cap the
  children one summary may contribute (two, or the summary's own slot and the next), or
  interleave them with the leaves that were already there.
- **"Longer than the chunk" rejects the chunks that need a line most.** The 886 rejected lines
  belonged to chunks of a median 166 characters (the accepted ones, 816), and 841 of the
  1,103 chunks under 300 characters lost their line. A heading and one sentence, or a
  two-line function, is exactly where a line saying which framework and page it is from
  matters. Compare the line with a fixed cap (300 characters, or two sentences) instead.
- **Model-written context names the framework, not the project.** Of the 862 lines on the
  project's own source, 376 name the project and 209 name only LangChain, LangGraph, ADK or
  PydanticAI ("from the ADK (Agent Development Kit) framework, specifically the agent.py
  file in the web/slop_study/ directory" for `src/slop_academy/engines/adk/agent.py`, which
  is the wrong file as well). The prompt carries the document and the chunk but never says
  which corpus the document belongs to; put the source's name and the path in the system
  message. The `hr-` metrics did not move detectably either way, so only reading the lines
  catches it.
- **Hiding the summaries is not quite the plain index.** Qdrant computes BM25's IDF over the
  whole collection, summaries included, so `hide` moved two cases (`hx-10` recall, `hm-03`
  MRR) while searching the same leaves. Compare a synthetic-node index against the plain one,
  not against itself with the nodes hidden. qdrant-client 1.19 can scope the statistics to a
  filter (`SearchParams(idf=models.IdfCorpusParams(corpus=<filter>))`); `hide` does not pass
  it, and it was not tried here.
- **Overlapping chunks and the window floor.** A window used to start where the previous one's
  last chunk ended, which put the first chunk of 15 of the 72 later windows partly before its
  window (the chunker's 150-character overlap): its head was never encoded and the document
  prefix's tokens were pooled into its vector. `windows()` now starts a window at its first
  chunk when that chunk starts earlier. The late index measured above was built before the
  fix; 15 of 8,836 chunks is too few to move a metric.
- **The output cap cuts summaries mid-sentence.** `MAX_TOKENS = 220` stopped 148 of the 1,292
  summaries at exactly 220 output tokens: 118 of the 293 page summaries (their median is
  210) and 30 of the 999 section ones, and 132 summaries do not end in a full stop. Nothing
  flags it: a cut summary is not empty, so it is indexed, and with `keep` it can be cited.
  The prompt asks a page summary for four to six sentences, which this model does not fit
  into 220 tokens four times in ten; raise the cap or ask for fewer sentences, and check
  `done_reason` in `response_metadata` (`length` means cut). 39 of the 6,252 context lines hit their cap of 96 the same way.
- **The untitled top of a page was labelled as the whole page.** Chunks above the first
  heading share the empty section key, and `summary_node()` wrote "A summary of the whole
  page" for any empty key, so 16 section summaries carried the page summary's context line
  (15 of them beside a real page summary of the same document). The function now takes
  `page=True` for the page node and says "the top of the page" for the other. The tree
  measured above was built before the fix; 16 of 1,292 nodes is too few to move a metric,
  and the counts in these notes tell the two apart by the cache key.
- **`trust_remote_code` runs code from the model hub.** nomic's checkpoint has no model class
  in transformers; its `config.json` points (`auto_map`) at Python in a second repository,
  `nomic-ai/nomic-bert-2048`, which is downloaded and executed at load time with the
  process's rights, at whatever revision is current. The encoder first passed
  `trust_remote_code=True` for any `SLOP_EMBED_MODEL`, so a typo or a copied model name
  would have run that repository's code too. It is now limited to
  `REMOTE_CODE_CHECKPOINTS`; read the code before adding a name, and pin `revision` and
  `code_revision` if the index has to be reproducible.
- **The dependency group moves two of the app's own packages.** uv locks one version of each
  package for the whole project. `transformers<5` needs `huggingface-hub<1` and an older
  `tokenizers`, so adding the group moved `huggingface-hub` from 1.32.0 to 0.36.2 and
  `tokenizers` from 0.23.2 to 0.22.2 in `uv.lock`, for a plain `uv sync` as well. fastembed
  (the BM25 side of every index) uses both; all four indexes here were built and searched
  on the older pair and the test suite passes on it, but it is a change to the default
  install, and one reason the code stays on the branch.
- **What a document can do at ingest time.** Both writers put document text into a chat
  prompt, so a page that carries instructions can steer its own context line or summary.
  A context line reaches only the embedded text (it can make that page's chunks rank for
  other questions, within the length check), never the answer prompt. A summary does reach
  it: with `keep` it is a retrieved chunk, the citation check accepts a quote from it as
  verbatim, and the only screen is the one every chunk gets when it is retrieved
  (`check_context_injection()` over the chunk's text). Nothing scans either at ingest, and
  the `<document>`, `<chunk>` and `<section>` delimiters in the two prompts are not escaped
  the way `format_context()` escapes `<doc>`. `expand` and `hide` keep model-written text
  out of the answer prompt altogether.
- **The checkpoint's model code does not run on transformers 5.** `sentence-transformers`
  6.2.0 (the version the lab names) requires transformers 5, and nomic's remote code
  (`modeling_hf_nomic_bert.py`) calls `get_extended_attention_mask()` in its `forward()`,
  which transformers 5 removed. The checkpoint loads; the first `encode()` fails with
  `AttributeError: 'NomicBertModel' object has no attribute 'get_extended_attention_mask'`
  (sentence-transformers 6.2.0 and 6.3.0 on transformers 5.23.0,
  `scripts/lab60_transformers5.py`). The group pins
  `sentence-transformers<6` and `transformers<5` (5.7.0 and 4.57.6 resolved), which run it.
  `trust_remote_code=True` is still needed (see the Gotcha above on what that runs), and
  `einops` is imported by that code.
- **Chunks are not verbatim slices.** `str.find()` of a chunk in its document found 2,468 of
  the 8,836 chunks: all 1,210 code chunks but only 1,258 of the 7,626 markdown ones.
  `MarkdownHeaderTextSplitter` strips every line's indentation (code blocks included) and
  joins lines with two trailing spaces, and the size splitter rewraps. Matching with all
  whitespace collapsed finds 8,830; the six left are tables whose tabs the splitter removed.
  Code chunks have line ranges, but `chunk_python()` strips the blank lines at either end of
  a window without moving `line_start` or `line_end`, so 318 of them are not exactly the
  text of their line range; the collapsed match covers them too.
- **What sentence-transformers pools.** For this checkpoint `encode()` is the mean over every
  token including `[CLS]` and `[SEP]`. The checkpoint's `modules.json` has a Transformer and
  a Pooling module and no Normalize, so the vector is unit length only because the encoder
  passes `normalize_embeddings=True`. The mean of `output_value="token_embeddings"` over all
  rows reproduces `encode()` to a cosine of 1.0000, and over the content tokens alone to
  0.9999 or closer on 40 random chunks of 59 to 441 tokens (`lab60_report.py pooling -n 40`);
  the two special tokens weigh enough to show only in a sentence-length text, 0.9987 for a
  16-token one. The span pooling skips the specials (they
  belong to the window, not the chunk); the check that matters is the stored vector against
  the chunk embedded alone, which `lab60_report.py pooled` prints.
- **A context line does not change the chunk id.** Ids hash the source, path, heading and
  text, so a new prompt under the old name leaves every unchanged document's old lines in
  the index; the name (`contextual-v1`) is part of the build settings and is the only thing
  that forces the rebuild. Change the name with the prompt, and the cache keys on it too.
- **`num_predict` is set on the model, not per call.** `ChatOllama.invoke(..., options=...)`
  replaces the whole options block the client builds from its own fields (the temperature,
  and `SLOP_NUM_CTX` when it is set, go with it; the Modelfile's own parameters stay, they
  live on the server), so the writer assigns `llm.num_predict` after `langchain_chat_model()`
  built the model.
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

- Late chunking inside the trained length: rebuild `lab60-late` with 2,048-token windows
  (`MAX_SEQ_LENGTH` in `store/late.py` is a constant today; make it a setting that is part of
  the transform's name) and, separately, with `rotary_scaling_factor=2` at 8,192, about a
  minute of GPU time each, then the same retrieval run and diff, and
  `pooled --by-position` to see the drift gone. Then the late index end to end
  (`lab60_build_indexes.sh answer late`), the one index without an answer run.
- Two runs of `lab60-plain-answers` before reading any end-to-end flip as an effect: at
  temperature 0.1 some statuses will flip between runs of the same index, and the four `hx-`
  cases ctx gained should be compared with that count.
- An expander that caps the children one summary may put into the top k (two, or its own slot
  and the next), measured on the `hx-` cases end to end, where `expand` refused 16 of 20.
- Context lines with the corpus named in the system message and a fixed length cap instead of
  the chunk-length check (see Gotchas). It is a new prompt, so a new transform name and all
  6,252 calls again; read 30 lines with `lab60_report.py lines` before paying for the rest.
- Summaries that finish: a cap of 320 tokens (or three to four sentences in the prompt) under
  a new transform name, counting `done_reason == "length"` per build, since 40% of the page
  summaries here stop mid-sentence.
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
