# Lab 25: long context versus RAG inside an 8K window

## Goal

Build a `long-context` engine that answers from whole documents stuffed into the prompt
instead of the top five chunks, and compare it with `chain` on the same questions inside the
same 8K-token context window: answer `coverage`, `faithfulness`, citation validity, input
tokens and latency, with paired intervals. Find where each approach wins (single-page
questions, questions spread over one long page, questions spread over several pages) and
what happens at the edge of the window.

## Before you start

- [Running local models on a VRAM budget](../field-guide/vram-budget.md): "Where VRAM
  actually goes" (the KV cache grows with the window), "The knobs, as configured here"
  (`num_ctx` pinned in the Modelfile) and in "Common mistakes" the entry "Applying
  `SLOP_NUM_CTX` to every model in the plan".
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): "Corpus and
  chunking" (how a page becomes chunks with stable ids, which is what lets a whole page keep
  its citations) and "Design trade-offs and alternatives" (what the chunked hybrid
  retrieval you are comparing against was chosen over).
- [LLM evals](../field-guide/evals.md), "Datasets": the three datasets pull in different
  directions, and the section says what each was built for.
- [The chain walkthrough](../field-guide/walkthroughs/chain.md): one retrieval, one
  schema-constrained generation, the citation check. That is the RAG side of the
  comparison, and the prompt it shows is the one you are about to make several times longer.
- [Reading the Ollama source](../field-guide/reading-the-source/ollama.md): `num_ctx` as a
  Modelfile parameter and a request option, and the token counts the server reports
  (`prompt_eval_count`, `eval_count`), which is how you find out what it did with a prompt
  longer than the window.
- [Exercise 06](../exercises/06-vram-kv-estimate.md): the estimate says it fits, the GPU
  disagrees. The KV cache cost of the window you are filling is the same arithmetic.
- Failure modes: [4, answering when it should refuse](../field-guide/failure-modes.md#4-answering-when-it-should-refuse)
  (24 of 243 answers built on retrieval that missed every expected source; a whole page is
  one answer to that, with its own cost) and
  [1, unfounded citations](../field-guide/failure-modes.md#1-unfounded-citations) (a longer
  context gives the model more real chunk ids to cite for the wrong reason).
- [Design rationale](../design-rationale.md#mechanically-checked-citations): why a citation
  must name a chunk id that is in `run.retrieved`, which is the constraint the engine
  design below turns on, and
  [The VRAM budget and derived model tags](../design-rationale.md#the-vram-budget-and-derived-model-tags)
  for why the window is 8K and not a knob.
- Related: [lab 35](35-context-engineering.md) builds on this lab's measurements of the
  window, [lab 12](12-vram-budget-bigger-model.md) is where a bigger window is paid for,
  and [lab 17](17-provider-swap.md) supplies the long-window cloud model the stretch goal
  needs.

## Background

The default chat model runs with `num_ctx 8192`, pinned in
`ollama/slop-qwen3-4b-instruct.Modelfile` so its VRAM footprint is predictable; the
[VRAM budget](../field-guide/vram-budget.md) page explains why a bigger window costs KV-cache
memory, and why `SLOP_NUM_CTX` must never exceed the Modelfile's value. Everything has to fit
in those 8192 tokens: the system prompt, the documents, the question, any retry feedback and
the answer the model writes.

`load_document(manifest, source_name, path, corpus_dir)` in `src/slop_academy/corpus/load.py`
returns one whole corpus file, normalised exactly as ingest saw it. Passing it to
`chunk_document(doc, chunk_size, chunk_overlap)` (`src/slop_academy/corpus/chunk.py`) with the
store's chunk settings gives back the stored chunks of that page, same ids, in reading
order. That matters because the citation check (`citation_problems()` in
`src/slop_academy/citations.py`) and the output guard only accept chunk ids that are in
`run.retrieved`: a whole page formatted as its chunks, in order, keeps citations working
with no other change. `format_context()` in `src/slop_academy/engines/common.py` formats
them; `RunState` (same file) carries the run. `ChainEngine`
(`src/slop_academy/engines/chain.py`) is the RAG side of the comparison and the shape to
copy: retrieve, one structured generation, bounded retry.

Report rows carry `input_tokens` and `output_tokens` as the model server counted them, which
is the ground truth for "did it fit". The datasets pull in different directions: the main
golden set is mostly single-chunk questions, the `coverage` set has broad questions whose key
points span several pages, and `golden-hard`'s `hm-` cases need two chunks, some of them from
the same page.

## Where to work

- A new engine module next to `src/slop_academy/engines/chain.py` and its `REGISTRY` entry in
  `src/slop_academy/engines/base.py`.
- `src/slop_academy/corpus/manifest.py`: `load_manifest()`, and `Settings.corpus_dir` in
  `src/slop_academy/config.py`, are the other two arguments `load_document()` needs.
- `tests/test_lab_hooks.py` shows `load_document()` round-tripping to the stored chunks on
  the fixture corpus; `tests/test_engine_chain.py` has the fake model for engine tests.

## Hints

- Measure the corpus before designing anything: the token size of every page (characters
  divided by about four is close enough for English prose; code and tables tokenize worse).
  How many pages fit in the space left after the system prompt and an answer? The answer
  decides whether "whole document" can mean one page, a few, or a page and a half.
- Choosing which documents: the honest baseline is to retrieve as usual and take the pages
  the top hits come from, in rank order, until the budget is full. Then the comparison
  isolates context shape (whole pages versus chunks), not document selection. Routing to
  pages some other way is a second experiment.
- Pages that do not fit must be cut somewhere. Compare cutting at the end, keeping the
  sections around the best-scoring chunk, and dropping the page in favour of the next one.
  Whatever you do, record it on the run (`run.step(...)`), so the per-case table shows it.
- Find out what the server does with a prompt longer than the window instead of guessing:
  send one deliberately, compare the `input_tokens` it reports with what you sent, and check
  whether the answer still sees the question. An engine that silently loses the start or the
  end of its prompt will look like a model failure in the scores.
- Position matters inside a long prompt. Put the page that holds the best chunk first, last
  and in the middle, and see whether `coverage` moves ("lost in the middle").
- Keep `hit@5` and `recall@5` comparable: call `run.set_retrieved()` first with the plain
  retrieval hits (that call is what the metrics score, see `first_retrieval` on `RunState`)
  and then with the page chunks you actually send.
- Latency and tokens are the price. Put mean `input_tokens` per question in the table next
  to `coverage`; a long-context answer that is no better costs several times the prompt.

## Eval command

```sh
./slop eval run -e chain -n 40 -x lab25-rag --note "top-5 chunks"
./slop eval run -e long-context -n 40 -x lab25-pages --note "whole pages of the top hits, to 7K tokens"
./slop eval list
./slop eval diff <lab25-rag run> <lab25-pages run>
./slop eval run -e chain -d coverage -x lab25-rag-cov
./slop eval run -e long-context -d coverage -x lab25-pages-cov
./slop eval diff <lab25-rag-cov run> <lab25-pages-cov run>
./slop eval run -e chain -d golden-hard --case 'hm-*' -x lab25-rag-hm
./slop eval run -e long-context -d golden-hard --case 'hm-*' -x lab25-pages-hm
./slop eval diff <lab25-rag-hm run> <lab25-pages-hm run>
./slop eval history -p lab25-
```

Success is three paired diffs whose `coverage`, `faithfulness` and `citations_valid` rows
you can explain, each with its interval (six coverage cases and fifteen `hm-` cases make
wide brackets, so expect "no detectable difference" there unless the effect is large, and
say so rather than reading the means), a cost line per dataset (mean input tokens and
`mean_latency_s` for each engine, the latter from the diff's row with its interval), no
case whose `input_tokens` reached the window without your engine knowing (the `trace` on
the row should say what was cut), and a one-paragraph answer to "when would you choose
long context over RAG at this window size, and when at 128K?".

## Stretch goal

Make it hybrid: whole pages when the top hits concentrate on one or two pages that fit, the
usual chunks otherwise, and show with the three diffs that it keeps the wins of both. Then
repeat the comparison with a cloud model with a long window (lab 17) and a budget of whole
pages ten times larger, and see whether the ranking flips.

## Checkpoint questions

1. Why does formatting a page as its stored chunks, in order, keep the citation check and
   the output guard working, and what would break if the engine sent the raw page text?
2. What does the model server do with a prompt longer than `num_ctx`, how did you find out
   rather than guess, and which field on the row is the ground truth for "did it fit"?
3. Why call `run.set_retrieved()` first with the plain retrieval hits, and what would
   `recall@5` measure if you only called it with the page chunks?

---

Solution notes: [solutions/25-long-context-versus-rag.md](solutions/25-long-context-versus-rag.md). Open them only after attempting the lab.
