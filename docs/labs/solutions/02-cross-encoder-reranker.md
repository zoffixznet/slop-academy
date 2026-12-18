# Lab 02 solution notes: a cross-encoder reranker

Open this only after attempting [the lab](../02-cross-encoder-reranker.md).

## Approach

Hybrid retrieval already finds good candidates: dense similarity and BM25, fused with
reciprocal rank fusion, over `fetch_k` (20) chunks, cut to `top_k` (5). What it cannot do is
read the query and a passage together; each side is embedded on its own. A cross-encoder does
exactly that, at a cost that rules it out for the whole index and makes it fine for 20
candidates. So the change is small: keep retrieval as it is, and reorder the 20 fused
candidates with a cross-encoder before the `top_k` cut.

The model is fastembed's ONNX build of `Xenova/ms-marco-MiniLM-L-6-v2` (80 MB), which runs on
the CPU. That matters here: the GPU budget is spoken for by the chat and embedding models, and
a torch-based reranker would either compete for VRAM or pull in a very large dependency.
fastembed is already installed for the BM25 sparse vectors.

## The code

The retriever already has the hook (`Reranker` protocol and the `reranker=` argument on
`Retriever` in `src/slop_academy/store/retriever.py`): when a reranker is set it keeps
`fetch_k` candidates instead of `top_k`, calls `rerank(query, candidates)`, cuts to `top_k`
and renumbers the ranks. Three pieces plug into it.

`src/slop_academy/store/rerank.py`:

```python
from fastembed.rerank.cross_encoder import TextCrossEncoder

class CrossEncoderReranker:
    def __init__(self, model_name="Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=None):
        self.model_name = model_name
        self.cache = os.environ.get("FASTEMBED_CACHE_PATH") or str(cache_dir or default_model_cache())
        self._model = None  # loaded on first use

    def _load(self):
        if self._model is None:
            try:
                self._model = TextCrossEncoder(self.model_name, cache_dir=self.cache)
            except ValueError as exc:
                raise ConfigError(f"unknown reranker model {self.model_name!r}: {exc}") from exc
        return self._model

    def scores(self, query, texts):
        return [float(s) for s in self._load().rerank(query, texts)]

    def rerank(self, query, candidates):
        scored = self.scores(query, [c.chunk.text for c in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -scored[i])
        return [candidates[i].model_copy(update={"score": round(scored[i], 4)}) for i in order]
```

`scores()` is split out so a unit test can subclass it with a fake scorer and never load the
model. The cross-encoder's score replaces the RRF score on each hit, so what `./slop search` and
the web inspector print is the number the final order came from; the dense and sparse ranks
stay on the hit for comparison.

`src/slop_academy/config.py`: one setting, empty by default.

```python
reranker: str = ""  # a fastembed cross-encoder name; empty keeps the RRF order
```

`src/slop_academy/runtime.py`: build it when set and hand it to the retriever.

```python
reranker = CrossEncoderReranker(settings.reranker) if settings.reranker else None
retriever = Retriever(store, dense, sparse, top_k=settings.top_k, fetch_k=settings.fetch_k, reranker=reranker)
```

Add `"reranker"` to `SETTING_KEYS` in `src/slop_academy/evals/experiments.py` so the
experiment record shows which runs had it on; `./slop eval diff` then lists it under "Settings
that differ".

Tests (`tests/test_rerank.py`): a `WordScorer(CrossEncoderReranker)` that scores a passage by
how often the query's last word appears in it proves the reordering, the score on the hits and
the renumbered ranks with the in-memory store and hash encoders; a second test checks the
setting wires a reranker into the runtime and that the default leaves `retriever.reranker`
as `None`.

## Measurement

Two retrieval-only runs over the full golden set (254 cases with expected sources), fetch-k
20, top-k 5 (experiments `lab02-rrf` and `lab02-rerank`), then `./slop eval diff` between them
(B minus A, paired):

| metric | RRF only | cross-encoder | difference |
|---|---|---|---|
| hit@5 | 0.89 [0.85, 0.93] | 0.89 [0.85, 0.93] | +0.00 [-0.04, +0.04], no detectable difference |
| recall@5 | 0.88 [0.84, 0.92] | 0.88 [0.84, 0.92] | +0.00 [-0.04, +0.04], no detectable difference |
| MRR | 0.74 [0.69, 0.78] | 0.71 [0.67, 0.76] | -0.02 [-0.07, +0.02], no detectable difference |

The reranker moved a score of 0.25 or more on 153 of the 254 cases, 71 up and 82 down. It
reorders a great deal and improves nothing: the expected chunk is already in the top 5 for
nine cases in ten, and when the cross-encoder moves it, it moves it down slightly more often
than up. `ms-marco-MiniLM-L-6-v2` was trained on web search passages; on API documentation
where the right chunk shares exact identifiers with the question, BM25 inside the RRF fusion
is already doing the cross-encoder's job.

End to end, `chain` on the first 40 golden cases with the reranker (experiment
`lab02-chain-rerank`), paired against the chain run behind the committed baseline on the same
40 case ids (`20261021-161835-chain-golden`, the `rebaseline` run then recorded as
`chain/golden/258` in `evals/baseline.json`; A and B are means over the shared cases):

| metric | baseline | reranker | difference |
|---|---|---|---|
| citations ok | 0.71 | 0.68 | -0.03 [-0.24, +0.18], no detectable difference |
| coverage | 0.61 | 0.60 | -0.00 [-0.14, +0.13], no detectable difference |
| faithful | 0.76 | 0.78 | +0.02 [-0.05, +0.10], no detectable difference |
| hit@5 | 0.75 | 0.72 | -0.03 [-0.17, +0.11], no detectable difference |
| MRR | 0.52 | 0.49 | -0.03 [-0.15, +0.09], no detectable difference |
| latency s | 4.04 | 4.79 | +0.74 [-0.16, +1.61], no detectable difference |
| LLM calls | 1.68 | 1.73 | +0.05 [-0.30, +0.40], no detectable difference |

Eight citation checks flipped, four each way, and one refusal turned into an answer. The only
row with a direction is latency: scoring 20 candidates on the CPU costs most of a second per
question. The honest conclusion for this corpus and this model is to leave the reranker off,
and to treat the two retrieval runs (two minutes each, no model) as the test to repeat with
the next candidate reranker before paying for a judged run.

## Gotchas

- The first use downloads the model into the fastembed cache (`~/.cache/fastembed`, or
  `FASTEMBED_CACHE_PATH`), the same place the BM25 model lives. Do it once before an eval run,
  or the first case pays for it.
- `fetch_k` is now the real knob. With `fetch_k=20` the reranker can only promote something RRF
  already ranked in the top 20; if the expected chunk sits at 25, no reranker helps. Raising
  `fetch_k` costs cross-encoder time linearly.
- The scores are raw logits (negative numbers are normal); only their order matters. Do not
  compare them with the RRF scores of a run without the reranker.
- Reranking changes the ranking the retrieval metrics score (`first_retrieval` is taken after
  the reranker), which is the point, but it means `hit@5` and `MRR` are no longer the
  retriever's own numbers: keep a run without the reranker next to one with it.
- The `langgraph` engine grades documents with the model anyway; a reranker and a grader are
  doing overlapping work, so measure that engine separately before keeping both.

## What to try next

- `fetch_k=40` with the reranker, to see whether the ceiling or the reranker was the limit.
- A larger cross-encoder (`Xenova/ms-marco-MiniLM-L-12-v2`, `BAAI/bge-reranker-base`) and
  the latency row of the diff next to the quality rows.
- Rerank only when the fused scores are close (a confidence gate), to spend the CPU where the
  order was uncertain.

## Part 2: graded relevance and nDCG

### Approach

Part 1's numbers say the reranker changes nothing, but they only ask one question: is a chunk
from an expected source in the top 5, and how high is the first one? A section that answers the
question just as well from another page counts as a miss. Part 2 grades the candidates 0 to 2,
scores the order with nDCG, and runs a current reranker next to MiniLM. The second reranker is
`BAAI/bge-reranker-v2-m3`, an XLM-RoBERTa-large cross-encoder that fastembed runs as ONNX on
the CPU through the same `CrossEncoderReranker`, so the comparison changes one setting and
nothing else. A decoder reranker such as `Qwen3-Reranker-0.6B` needs torch and its own
environment; that is the stretch goal, not this table.

### The code

Part 1's code is on the solutions branch as the notes above describe it:
`src/slop_academy/store/rerank.py`, the `reranker` setting (also in
`experiments.SETTING_KEYS`, with `""` in `SETTING_DEFAULTS` so older runs do not show it as a
change), and `tests/test_rerank.py`. Part 2 adds:

- `src/slop_academy/evals/evaluators.py:graded_gains` turns a ranking into gains: the grade of
  the most specific matching label, `None` for an unjudged chunk. The unit is the label: a
  section earns its grade once, at its best rank, and a second chunk of the same section counts
  0. The ideal ordering is one entry per label, so the run and the ideal count the same units.
- `src/slop_academy/evals/evaluators.py:ndcg_at_k` uses linear gains and a log2(rank + 1)
  discount, with the ideal taken from every label of the case. It returns `None` when no label
  is above 0, because nDCG is undefined there and a 0 would drag the mean down.
- `src/slop_academy/evals/evaluators.py:GradedRelevance` reports `ndcg@5`, `ndcg@10` and
  `judged@10` for a case with labels at `-k 10` and nothing for a case without, plus `hit@5`
  from the same ranking when the run's own k is not 5. A shallower run reports only the cuts it
  ranked and names the judged fraction after its depth (`judged@5` at `-k 5`). Both evaluator lists in `runner.py` include it, so the
  committed sets, which have no labels, score exactly as before.
- `src/slop_academy/evals/pooling.py` builds the pool: `pool` writes the union of the `top`
  lists of several runs as a sheet sorted by name, with no system names or ranks on it, and
  `labels` turns the graded sheet into `relevance` lists. It refuses a sheet with a grade
  missing.
- `evals/datasets/golden-graded.yaml` holds 30 answerable golden cases (5 LangGraph, 5 ADK,
  4 each PydanticAI and LangChain, 3 evals, 3 guardrails, 2 each structured output, RAG and
  VRAM), copied with their expected sources and 355 labels: 201 graded 0, 96 graded 1 and 58
  graded 2.

`tests/test_lab02_ndcg.py` covers the field guide's worked example (0.540 against every label,
0.674 against the retrieved list), an ideal ranking, a ranking of only unjudged chunks, a case
with all labels at 0, a relevant chunk below k, the once-per-section rule, the evaluator in a
retrieval-only run, and the pooling round trip. Part 1's hook test that said the labels are
never scored now checks that the built-in metrics still ignore them while nDCG reads them.

### Labelling

The rubric, written before the first label: 2 means the section answers the question, or the
main part of it, on its own; 1 means it is on topic and gives part of the answer or context the
answer needs; 0 means it does not help with this question. A section about the same feature in
another framework is a 0.

```sh
./slop eval run --retrieval-only -d golden-graded -k 10 -x lab02g-rrf
SLOP_RERANKER=Xenova/ms-marco-MiniLM-L-6-v2 ./slop eval run --retrieval-only -d golden-graded -k 10 -x lab02g-minilm
SLOP_RERANKER=BAAI/bge-reranker-v2-m3 ./slop eval run --retrieval-only -d golden-graded -k 10 -x lab02g-bge
uv run python -m slop_academy.evals.pooling pool data/runs/<rrf run> data/runs/<minilm run> data/runs/<bge run> -o sheet.yaml
# grade every candidate in sheet.yaml, then
uv run python -m slop_academy.evals.pooling labels sheet.yaml -o labels.yaml
```

A run's `top` entry names a section (`source:path > heading`), not a chunk, so the pool held 353
sections: 7 to 15 per question and about 12 on average, since several chunks of one section
collapse into one line. Two expected sources never made
any system's top 10 (`pai-01`'s agent introduction and `fg-10`'s per-framework hooks section).
Both went in as grade 2 labels: they are known to be relevant, and leaving them out would raise
every system's score on those questions. One person labelled the whole sheet in one sitting
from each section's heading and its first lines. The twice-labelled subset the hints suggest
was not done, so these labels carry an unmeasured amount of label noise.

### Measurement

The three runs again after labelling (experiments `lab02g-rrf-scored`, `lab02g-minilm-scored`
and `lab02g-bge-scored`), each one straight after its pool run, which served as the warm-up.
Thirty questions, `-k 10`, `fetch_k` 20, means with 95% bootstrap intervals. A re-run on
2026-12-18 (experiments `lab02m-rrf-1`, `lab02m-minilm` and `lab02m-bge`, each straight after a
warm-up run of its own) gave the same quality numbers, intervals and paired differences, to
the second decimal. The rerank and memory columns are from that re-run; the paragraphs under
the second table say how they were taken and which numbers changed.

| system | nDCG@5 | nDCG@10 | MRR (top 10) | hit@5 | judged top 10 | rerank s/query | peak RSS |
|---|---|---|---|---|---|---|---|
| RRF alone | 0.64 [0.56, 0.70] | 0.73 [0.65, 0.79] | 0.71 [0.58, 0.85] | 0.87 [0.73, 0.97] | 1.00 | none (search 0.13 s) | 0.66 GB |
| MiniLM-L-6 | 0.74 [0.68, 0.80] | 0.81 [0.75, 0.86] | 0.77 [0.64, 0.89] | 0.90 [0.77, 1.00] | 1.00 | 0.40 | 1.95 GB |
| bge-reranker-v2-m3 | 0.71 [0.65, 0.76] | 0.80 [0.75, 0.85] | 0.82 [0.70, 0.93] | 0.93 [0.83, 1.00] | 1.00 | 7.5 | 6.79 GB |

Paired differences (`./slop eval diff`, B minus A):

| comparison | nDCG@5 | nDCG@10 | MRR | hit@5 |
|---|---|---|---|---|
| MiniLM minus RRF | +0.10 [+0.02, +0.20], better | +0.08 [-0.00, +0.18], no detectable difference | +0.06 [-0.09, +0.19], no detectable difference | +0.03 [-0.07, +0.13], no detectable difference |
| bge minus MiniLM | -0.03 [-0.07, -0.00], worse | -0.01 [-0.05, +0.03], no detectable difference | +0.05 [-0.04, +0.16], no detectable difference | +0.03 [+0.00, +0.10], no detectable difference |
| bge minus RRF | +0.07 [-0.01, +0.16], no detectable difference | +0.07 [-0.01, +0.17], no detectable difference | +0.11 [-0.03, +0.25], no detectable difference | +0.07 [+0.00, +0.17], no detectable difference |

The rerank column is the time to score one question's 20 candidates, timed apart from the eval
runs on the saved candidates. Each timing set loaded the model, ran one untimed warm-up pass
over five questions, then three timed passes over all 30. The column is the median of the
mean times of three passes that had the machine to themselves: 0.40, 0.40 and 0.41 s for
MiniLM, all from one set, and 7.3, 7.5 and 7.5 s for bge-reranker-v2-m3, from two sets,
because other work started partway through both. Neither reranker uses the GPU; both ran on a
recent 24-core laptop processor, with ONNX Runtime spreading each call over every core, so
anything else running slows them down. Passes that overlapped other work averaged 0.52 to
0.95 s for MiniLM and 9.5 to 13.1 s for bge-reranker-v2-m3.

What changed from the first measurement: the RRF search took a median 0.13 s a question, not
0.17 s. The rerank column was first a run's mean `latency_s` minus that 0.17 s: 0.66 s for
MiniLM, now 0.40 s, and 6.98 s for bge-reranker-v2-m3, now 7.5 s. So bge-reranker-v2-m3 now
takes about 18 times MiniLM's rerank time, not about ten times.

Peak RSS is the whole `slop` process (`/usr/bin/time -v`), so a reranker's own share is the
difference from RRF's 0.66 GB: about 1.3 GB for MiniLM and 6.1 GB for bge-reranker-v2-m3. RRF
and MiniLM measured the same as before. bge-reranker-v2-m3 changed: both of its re-run eval
runs peaked at 6.79 GB, not the 7.13 GB first reported, including the warm-up run that loaded
the model first. The 7.9 GB the first pool run reached is not comparable: that run was the
model's first use and downloaded it, while the re-run found it already in the cache. The
re-run had a 9 GB memory cap with no swap; the first runs had an 8 GB cap.

What this shows:

- Graded labels find what part 1's binary metric missed. On these 30 questions MiniLM's nDCG@5
  is 0.10 better than RRF alone, an interval that excludes 0, while its MRR and hit@5 moved by
  amounts the interval cannot tell from noise, as they did in part 1. The reranker does not find
  the expected chunk sooner. It fills the rest of the top 5 with other relevant sections in
  place of repeats and near misses.
- The newer model, about 25 times larger, is not better here. bge-reranker-v2-m3 has the best MRR and
  hit@5 of the three but no detectable gain on either. Its nDCG@5 is 0.03 below MiniLM's, with
  an interval that only just excludes 0, and it costs about 18 times the rerank time (about ten
  times in the first measurement) and about five times the memory. "MiniLM and bge are
  indistinguishable" is the honest reading on nDCG@10 and MRR. To separate a 0.05 MRR
  difference with this spread (an interval about ±0.10 wide at 30 questions) would take about
  120 questions. bge against RRF on nDCG@5 (+0.07, ±0.085) would need about 45.
- The judged fraction is 1.00 for all three only because all three were pooled. With labels
  from RRF's top 10 alone, the same rankings give RRF 0.69 nDCG@5 (instead of 0.64), MiniLM 0.75
  and bge 0.72, with only 77% and 78% of the rerankers' top 10 judged. The ideal ordering loses
  the relevant sections RRF never found, so RRF is flattered and the gap shrinks from 0.10 to
  0.06. That is checkpoint question 3 measured.

Cases where nDCG@5 and MRR moved in opposite directions:

| case | systems | nDCG@5 | MRR | what the reranker did |
|---|---|---|---|---|
| `lc-02` | RRF to MiniLM | 0.66 to 0.81 | 1.00 to 0.50 | RRF's top 5 holds three chunks of the expected PII section. MiniLM puts the guardrails page's PII section (grade 2, not the expected source) first and the expected one second, so MRR halves while the top 5 gains a second relevant section. |
| `pai-46` | RRF to MiniLM | 0.64 to 0.71 | 1.00 to 0.33 | RRF's second and third places are two chunks of the general Evaluators section (0). MiniLM moves the span-based page's overview (2) and the `HasMatchingSpan` section (1) up and the expected "How It Works" down to third. |
| `pai-46` | MiniLM to bge | 0.71 to 0.64 | 0.33 to 1.00 | bge puts "How It Works" back first and "Real-World Scenarios" (2) second, then three sections graded 0. |
| `pai-06` | MiniLM to bge | 0.78 to 0.85 | 1.00 to 0.50 | bge ranks the core-concepts overview (2) above the expected Key Concepts section (2) and adds "Code-First Evaluation" (2). |
| `lc-15` | RRF to bge | 0.61 to 0.52 | 0.50 to 1.00 | bge finds the observability page first but fills the rest of the top 5 with weaker sections. |

For a prompt that holds the top 5 chunks, nDCG@5 is the number to act on. The model reads all
five, and MRR's question (where the first expected-source chunk lands) matters most when only
the first chunk is read or when the expected source is the only relevant one. `lc-02` shows
the other side: the unit choice decides the score. If every chunk earned its grade, RRF's three
copies of one section would score close to 1.0.

### Licences

| model | revision tested | licence | where read | base model (licence) | training data's terms |
|---|---|---|---|---|---|
| `Xenova/ms-marco-MiniLM-L-6-v2` (fastembed) | `a0914435` | none on the ONNX repo; fastembed's list says apache-2.0 | Hugging Face model API (`cardData`) for the ONNX repo and for `cross-encoder/ms-marco-MiniLM-L6-v2` at `233902d2` (apache-2.0) | `cross-encoder/ms-marco-MiniLM-L12-v2`, from Microsoft's MiniLM | MS MARCO (`sentence-transformers/msmarco` on the card), whose terms limit it to non-commercial research |
| `BAAI/bge-reranker-v2-m3` (fastembed, from `onnx-community/bge-reranker-v2-m3-ONNX`) | ONNX `6f5ff652`, original `953dc6f6` | none on the ONNX repo; apache-2.0 on the original card | Hugging Face model API and the original model card | `BAAI/bge-m3` (MIT, at `5617a9f6`), itself from XLM-RoBERTa-large | not named on the card; FlagEmbedding's training notes are the next place to read |

The sources disagree in two places. The ONNX conversions that fastembed downloads carry no
licence field of their own; the apache-2.0 on fastembed's list comes from the original repo.
And MiniLM's apache-2.0 weights were trained on MS MARCO, whose terms are non-commercial. A
model card's licence covers the weights, not the data they came from. Whether that matters for
a product is a question for whoever signs off on licences, and these notes do not settle it.
Of the rerankers on fastembed's list, `jinaai/jina-reranker-v2-base-multilingual` is
cc-by-nc-4.0, so "runs in the same library" says nothing about "may ship".

### Gotchas

- A label with an empty heading (a file's introduction, `source:path > ` in the sheet) matches
  every chunk of the file. A section of that file that nobody labelled inherits the
  introduction's grade. `labels` writes such a target without a `heading`, which is the matching
  rule, but it is a wider label than the line on the sheet looks.
- A heading label is a prefix, so a section label also grades its subsections unless they have
  labels of their own.
- bge-reranker-v2-m3 downloads 2.3 GB on first use, and its first run paid for the download in
  its first query. Compare latency only on a run after the warm-up.
- With a memory cap, give the ONNX model room. A 30-question run at `fetch_k` 20 peaked at
  6.8 GB in the re-run; the first runs peaked at 7.1 to 7.9 GB, and their 8 GB cap was barely
  enough.
- Time a CPU reranker on an otherwise idle machine, and time several passes. ONNX Runtime
  spreads each call over every core, so it slows down as soon as other work needs a core: a
  pass over the same 30 questions that overlapped other work took up to 2.4 times as long as
  one that had the machine to itself (MiniLM 0.95 s against 0.40 s, bge-reranker-v2-m3 13.1 s
  against 7.3 s).

## Changelog

- 2026-10-22: named the runs behind both tables; the end-to-end baseline is the run behind
  `chain/golden/258` in `evals/baseline.json`, not the 40-case `chain/golden/40` entry.
- 2026-10-22: the runs predate the golden set's second pass (`fg-16`'s expected source
  changed; see `docs/evals/dataset-changelog.md`), so a re-run against the current file can
  differ on that one case.
- 2026-10-23: the baselines were re-recorded, so the baseline entry named here now holds a newer
  run; the comparison still stands against the run it names.
- 2026-11-20: added part 2 (graded relevance, nDCG and a second reranker), with its own runs
  over `golden-graded`; part 1's tables are unchanged.
- 2026-12-18: re-measured part 2. Every quality number, interval and paired difference came
  out the same. Changed: the RRF search time (0.17 to 0.13 s), the rerank times (now timed
  apart from the eval runs, as the median of three timed passes after a warm-up that had the
  machine to themselves: MiniLM 0.66 to 0.40 s, bge-reranker-v2-m3 6.98 to 7.5 s, so about 18
  times MiniLM's time instead of about ten) and bge-reranker-v2-m3's peak RSS (7.13 to
  6.79 GB).
