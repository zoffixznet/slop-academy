# Lab 60: chunk context: contextual retrieval, late chunking and RAPTOR

## Goal

Give every chunk its document back. A chunk is embedded with its title and heading path above
it and nothing else, so "the second argument", "this callback" and "the option above" embed as
nothing in particular, and a question that names the framework and the page misses the chunk
that answers it. Build three fixes as chunk transforms and measure each against the index you
have: contextual retrieval (a model writes one line of context per chunk, embedded above the
text in both vectors), late chunking (the whole document goes through a long-context embedder
and each chunk's vector is pooled from its token span) and RAPTOR (a tree of summaries indexed
beside the leaves). Measure retrieval on `golden-hard`, then the answers themselves, and report
what each index cost to build: model calls, tokens and minutes.

## Time and requirements

- About 6 hours hands-on. Unattended GPU time is about 6 hours: contextual retrieval is one
  chat-model call per chunk (the default corpus has about 9,000 chunks, and `./slop doctor`
  prints the exact count; a second or two each when the document prefix is reused and several
  seconds when it is not), RAPTOR is one call per section and one per document, late chunking
  is one forward pass per document, and each full run on `golden-hard` takes about 20 minutes.
- GPU: the budgeted chat model next to the embedding model for the context lines and the
  summaries, as any ingest. Late chunking needs token-level embeddings, which Ollama's
  `/api/embed` does not return, so it runs an in-process model: `nomic-ai/nomic-embed-text-v1.5`
  (about 270 MB of fp16 weights, plus the CUDA runtime and activations that grow with the
  window) fits the budget on its own, with the chat model unloaded; on the CPU it is acceptable
  for a one-off index build, and the query side then runs on the CPU as well. Say which you
  chose in your notes, and check `nvidia-smi` rather than `./slop vram`, which knows nothing
  about a PyTorch process.
- Dependencies: nothing new for contextual retrieval and RAPTOR. Late chunking needs
  `sentence-transformers` and `einops` for nomic's model code, in a dependency group of your
  own, with two upper bounds:

  ```sh
  uv add --group latechunk "sentence-transformers<6" "transformers<5" einops
  uv sync --group latechunk
  ```

  The bounds are there because `sentence-transformers` 6 requires `transformers` 5, and the
  model code `nomic-embed-text-v1.5` ships calls `get_extended_attention_mask`, which
  `transformers` 5 removed: without them the checkpoint loads and then fails on the first
  `encode()` with an `AttributeError`. A group keeps PyTorch out of the default install, as in lab 43, but it
  shares the project's one `uv.lock`, so these bounds move two packages for every install:
  `huggingface-hub` from 1.32.0 to 0.36.2 and `tokenizers` from 0.23.2 to 0.22.2. Run the
  tests after the sync, and pin what you installed in your notes.

## Before you start

- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Corpus and
  chunking", "Embedding and the vector store" and "Ingest" under "Where this repo uses it".
  The last one says what the embedder sees: the title and heading path above the text. That is
  all the context a chunk has today.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md#chunk-context-contextual-retrieval-late-chunking-and-raptor):
  "Chunk context", for the three methods, what each costs at ingest and at query time, how
  the hook carries them, and what a 4B model gets wrong when it writes context.
- [Context engineering](../field-guide/context-engineering.md): "The concept", for the 8K
  window a document and its chunk have to share when a model writes the context line.
- [LLM evals](../field-guide/evals.md): "Datasets", for the kinds of case in `golden-hard`
  and its retrieval scope, and "Paired differences", for what a diff between two indexes can
  and cannot say with 63 cases.
- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "The knobs and
  their trade-offs", before the late-chunking model goes on the GPU.
- Reading guide: [the Ollama HTTP API](../field-guide/reading-the-source/ollama.md), item 1,
  for `prompt_eval_count` and `prompt_eval_duration` on a chat response: the size of the
  prompt and the time spent evaluating it, and the time is the one that tells you whether a
  document prefix was reused.
- Failure mode [11, retrieval misses on multi-hop questions](../field-guide/failure-modes.md#11-retrieval-misses-on-multi-hop-questions):
  the `hm-` cases need two chunks of one framework, and a summary that covers both is the
  pitch for a tree.
- Design rationale: [hybrid retrieval with fusion](../design-rationale.md#hybrid-retrieval-with-fusion),
  since a context line changes the sparse leg too, and
  [named experiments](../design-rationale.md#named-experiments).
- Related labs: [01](01-tune-chunking-and-recall.md) is the chunking loop this lab repeats
  with a transform instead of a size; [25](25-long-context-versus-rag.md) puts whole documents
  in the prompt, the other answer to lost context; [28](28-graphrag-lite.md) built an
  `Expander`, which a summary tree needs; [39](39-embedding-model-comparison.md) compares
  indexes the way this lab does, one per variant; [43](43-fine-tune-the-embedder.md) runs an
  embedder in process, which late chunking needs;
  [40](40-incremental-git-aware-indexing.md) is about what an ingest costs.

## Background

The default chunker (`chunk_document()` in `src/slop_academy/corpus/chunk.py`) splits markdown
by heading and then by size, 1,200 characters with 150 of overlap; the chunks in the default
index average about 760 characters, around 190 tokens. `_embed_text()` in
`src/slop_academy/store/ingest.py` puts `title > heading` above the text before the dense
and the sparse encoder see it, and that is the whole context a chunk carries. A paragraph in
the middle of PydanticAI's page on output validators that says "the second argument is the
value the model returned" has no "PydanticAI", no "validator" and no "output" in it unless the
heading happens to. The committed baseline for the chain engine on `golden-hard` has `hit@5`
0.73, `recall@5` 0.49 and `mrr` 0.51; the dataset card says `recall@5` is the metric to watch,
because the `hx-` and `hm-` cases need two chunks and `hit@5` is happy with one.

Three published fixes attack the same gap from different sides.

**Contextual retrieval** (Anthropic, 2024) asks a model, for every chunk, to write a short
line that situates it in its document, and prepends the line before embedding and before
BM25. Their report puts the top-20 retrieval failure rate 35% lower with contextual embeddings,
49% lower with contextual BM25 as well, and 67% lower with a reranker on top. The price is one
model call per chunk, with the whole document in the prompt each time; their numbers assume
prompt caching, so the document is paid for once. Ollama reuses the KV cache when a request
shares a prefix with the previous one on the same slot, which is the same economy if the
document comes first in the prompt, the chunk last, and a document's chunks go through back
to back. The evidence of reuse is time: `prompt_eval_duration` on the response, or a later
call's seconds against the first call's for the same document. Recent Ollama (0.32.x) reports
the whole prompt in `prompt_eval_count` even when the prefix came from the KV cache, so the
count gives the prompt's size, not the tokens evaluated.

**Late chunking** (Jina AI, 2024) changes nothing in the text and everything in the embedding:
the long-context embedder reads the whole document once, producing one vector per token, and
each chunk's vector is the mean of its token span. The tokens have already attended to the
rest of the document, so "it" and "the second argument" carry what they refer to. No model
writes anything, one forward pass per document, and a chunk's text is still what gets cited.
It needs token-level output (`sentence-transformers` returns it with
`output_value="token_embeddings"`), a model whose window holds the document
(`nomic-embed-text-v1.5` and `jina-embeddings-v2-small-en` take 8,192 tokens, but read the
trained length from the model's config rather than the headline figure: nomic's has
`max_trained_positions: 2048` and `rotary_scaling_factor: null`, so keep its windows at or
under 2,048 tokens, or load it with `model_kwargs={"rotary_scaling_factor": 2}`), and the same
model on the query side: the Ollama tag and the Hugging Face checkpoint are the same weights in
different runtimes, and whether their vectors are close enough to mix is a thing to measure, not
assume.

**RAPTOR** (Sarthi et al., 2024) builds a tree: cluster the chunks, summarize each cluster with
a model, embed the summaries, cluster and summarize again until one root remains, and search
over every level at once (their "collapsed tree"). A question whose answer is spread over a
section finds the section's summary. Here the tree is cheap to build per document (the
chunks under one heading become a section summary, the sections a document summary), and
expensive across documents, which is the stretch. A summary is a synthetic node: it has the
document's path, so it is replaced when the document changes, and it has no heading an eval
case expects, so a summary at rank 1 scores nothing for retrieval until something swaps its
children in, and an answer that cites it quotes a sentence the documentation never contained.

The hook that carries all three is `ChunkTransform` in `src/slop_academy/store/transform.py`.
`ingest_documents()` hands it every new or changed document with the chunks cut from it, and
indexes what comes back: `transform()` returns the chunks to index (rewritten, with extra
nodes, or both) and `embed()` may return their dense vectors (or `None`, and the encoder
embeds the usual text). `Chunk` in `src/slop_academy/schemas.py` has three fields for it:
`context`, which `_embed_text()` places between the heading path and the text and the
citation check never sees; `kind`, `"chunk"` for a piece of the document and anything else
for a node a transform added; and `children`, the ids a node stands for. The transform's
`name` is one of the collection's build settings next to the chunk size: a new name rebuilds
the index, and a new prompt with the old name does not, because the chunk ids come from the
text and the text did not change. `tests/test_lab_hooks_60.py` shows every piece of that
contract, including what the sparse encoder gets and what happens to a node when its document
goes away.

## Where to work

- One subclass of `ChunkTransform` per method, in a module of your own next to
  `src/slop_academy/store/transform.py`, registered in `CHUNK_TRANSFORMS` under the name
  `SLOP_CHUNK_TRANSFORM` selects (`src/slop_academy/config.py`). Put the prompt version in the
  name (`contextual-v2`), so the index rebuilds when the prompt changes. The ingest report and
  `./slop ingest --json` carry the name, the model calls (`calls` on the transform, which you
  keep current) and the seconds the stage took.
- The model: `langchain_chat_model()` in `src/slop_academy/llm.py`, built as `./slop eval synth`
  builds it in `src/slop_academy/evals/synth.py`, at a low temperature. The response's
  `response_metadata` carries Ollama's `prompt_eval_count` and `prompt_eval_duration`.
- A cache of context lines and summaries under the data dir, keyed by the document's hash,
  the chunk id, the prompt version and the model, as lab 56 caches image descriptions: an
  ingest that dies at chunk 6,000 must not pay for the first 6,000 again.
- Late chunking: the in-process encoder lab 43 describes, registered in
  `DENSE_PROVIDERS` in `src/slop_academy/store/embeddings.py` and selected with
  `SLOP_EMBED_PROVIDER` and `SLOP_EMBED_MODEL`, so the query side uses the same model; the
  transform's `embed()` runs the token-level pass over the document and pools each chunk's
  span. Markdown chunks are not verbatim slices of `doc.text`: the header splitter strips
  every line's indentation, drops the heading and blank lines and joins paragraphs with
  `"  \n"`, so `str.find()` misses every chunk that spans a paragraph break, which is most of
  them. Match with the whitespace collapsed on both sides and map the offsets back, and embed
  the few chunks that still are not found on their own; code chunks carry `line_start` and
  `line_end`.
- RAPTOR: nodes made with `chunk_id()` from `src/slop_academy/corpus/chunk.py`, `kind`
  `"summary"`, `children` set, the document's `source`, `path` and `doc_hash`; an `Expander`
  for `src/slop_academy/store/retriever.py` (lab 28's hook) that replaces a summary hit with
  its children, or adds them beside it; a payload filter on `kind` when you want leaves only.
- One index per method in one data dir: `SLOP_COLLECTION` names the collection, and the
  runs all land in the same `runs/`, which is what `./slop eval diff` reads. Link or copy the
  fetched `corpus` directory into a fresh data dir if you would rather not touch the default
  index at all.
- Tests: each transform against a fake chat model (`tests/fakes.py`), the cache, the span
  finder on a chunked fixture document, and the expander on a store with a summary node.

## Hints

- Start with one source. `./slop ingest -s field-guide` into a fresh collection is about 50
  documents and about 1,200 chunks: measure seconds per chunk and `prompt_eval_duration` per
  call there, then multiply before you commit the whole corpus to an evening. Compare the
  time of the second chunk of a document with the first: if the prefix was reused, the
  later calls are clearly quicker. Do not look for it in `prompt_eval_count`, which on Ollama
  0.32.x is the size of the whole prompt whether or not the prefix came from the cache.
- The document does not always fit. A page longer than the window gets its first part and the
  chunk's own section, not everything; say what you dropped. Never pass a `num_ctx` larger
  than the Modelfile's to make room.
- Ask for context, not a summary: which product or framework, which page, which concept the
  chunk is about, in one or two sentences, without restating the chunk. Reject a line longer
  than the chunk or one that repeats its first sentence, and count the rejections.
- Read thirty context lines against their chunks before you look at a metric. A 4B model names
  the wrong framework for a chunk that compares two of them, and writes "this code" for a
  chunk of the repository's own source. Those lines retrieve for the wrong questions.
- For late chunking, check the span map before the metrics: a chunk's pooled vector and the
  same chunk embedded alone should be close (cosine well above 0.8); a value near zero means an
  off-by-one in the token offsets or a prefix (`search_document: `) you pooled over.
- Check the two runtimes before you mix them: embed the same string through the Ollama tag and
  through the checkpoint, and look at the cosine. If it is not close to 1, the query side has
  to go through the checkpoint too, and `SLOP_EMBED_PROVIDER` is how.
- A summary that retrieves for everything is the tree's failure mode. Count how often summary
  nodes appear in the top five for the `hn-` cases (the ones the corpus cannot answer), and
  what their dense scores do to the refusal floor.
- `./slop eval diff` lists the settings that differ between two runs; `chunk_transform` is one
  of them. Give each run a `--note` that names the prompt version and the model.
- A context line is a model's claim about the document. Treat it like a caption from lab 56:
  it is text the injection scanner never saw and the citation check cannot reach.

## Eval command

```sh
./slop eval run -d golden-hard --retrieval-only -x lab60-plain --note "default index"
SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 ./slop ingest --json | jq .transform_calls
SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 ./slop eval run -d golden-hard --retrieval-only -x lab60-ctx
SLOP_COLLECTION=lab60-late SLOP_CHUNK_TRANSFORM=late-v1 ./slop ingest
SLOP_COLLECTION=lab60-late SLOP_CHUNK_TRANSFORM=late-v1 ./slop eval run -d golden-hard --retrieval-only -x lab60-late
SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 ./slop ingest
SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 ./slop eval run -d golden-hard --retrieval-only -x lab60-raptor
./slop eval diff <lab60-plain run> <lab60-ctx run>
./slop eval diff <lab60-plain run> <lab60-late run>
./slop eval diff <lab60-plain run> <lab60-raptor run>
./slop eval run -d golden-hard -x lab60-plain-answers --note "chain, default index"
SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 ./slop eval run -d golden-hard -x lab60-ctx-answers
./slop eval diff <lab60-plain-answers run> <lab60-ctx-answers run>
./slop eval history -p lab60-
```

The two `late-v1` lines also need your embed provider settings
(`SLOP_EMBED_PROVIDER=<your provider> SLOP_EMBED_MODEL=<the checkpoint>`) when the query side
goes through the checkpoint. The experiment record keeps `embed_model` but not the provider,
so name the provider in the run's `--note`. Report `hit@5`, `recall@5` and `mrr`
for the four indexes with their intervals, and the three paired differences against the plain
index, then `coverage`, `faithfulness` and `citations_valid` for the plain and the best index
end to end. Say where the retrieval gains come from, by case kind (`hx-`, `hm-`, `hr-`), and
whether the `hn-` cases stayed refused. Next to the numbers, one row per index: model calls,
prompt and output tokens, wall-clock minutes for the `transform` and `embed` phases, and the
collection's size. With 63 cases the intervals are wide; say so, and do not promote a method
whose interval straddles zero.

## Stretch goal

Build the tree across documents: cluster the leaf vectors of one source (k-means over the
dense vectors is enough; the paper uses a Gaussian mixture over a UMAP projection), summarize
each cluster, recurse to a root, and index every level. Measure it on the `hx-` cases, which
need two frameworks' pages at once, against the per-document tree. Then stack: context lines
plus late chunking in one transform, with lab 02's reranker over the fused list, and report
whether the gains add or overlap.

## Checkpoint questions

1. A context line says a chunk is from the LangGraph documentation about resuming after an
   interrupt, and the chunk is in fact PydanticAI's. Walk through what that does to the dense
   leg, to BM25, to a citation that quotes the chunk, and say which of the three you would
   notice first and with what.
2. You switched the query side back to the Ollama tag after building the late-chunked index
   from the checkpoint. What fails, when (at ingest, on the first query, or never), what does
   the collection's metadata know about it, and what would make it refuse?
3. A summary node is at rank 1 for an `hm-` case whose two expected chunks are its children.
   With and without an expander, what do `hit@5`, `recall@5` and the citation check report,
   and which of those readings is the one a user would agree with?

---

Solution notes: [solutions/60-chunk-context.md](solutions/60-chunk-context.md). Open them only after attempting the lab.
