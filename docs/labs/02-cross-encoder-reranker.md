# Lab 02: add a cross-encoder reranker and measure it

## Goal

Implement the `Reranker` extension point in `src/slop_academy/store/retriever.py` with a
real cross-encoder, and measure whether it improves ranking quality over plain RRF fusion.

## Time and requirements

- About 7 hours hands-on: 3 for part 1 (the reranker module and its test, the setting, the
  three pairs of runs) and 4 for part 2 (the pool, about an hour of labelling, the nDCG
  evaluator and its tests, the second reranker and the comparison).
- GPU: part 1's end-to-end runs use the budgeted chat model (also the judge) and the embedding
  model, about an hour unattended; its retrieval-only runs and the MiniLM cross-encoder run on
  the embedding model and the CPU. Part 2 makes no chat-model call: retrieval-only runs of a
  few minutes each, about 20 minutes in all, plus the second reranker, which needs about
  1.5 GB of VRAM next to the embedding model if it is a 0.6B decoder reranker on the GPU, or
  runs slowly on the CPU. It loads outside Ollama, so `./slop vram` does not see it: check
  `nvidia-smi` before you load it and never load it next to the chat model.
- Dependencies: part 1 needs nothing beyond `fastembed`, which is already pinned. Part 2's
  second reranker may need transformers or sentence-transformers and torch, installed in an
  environment of its own (the lab's, not the project's), and its weights from Hugging Face.

## Background

`Retriever._search()` runs a dense and a sparse search over `fetch_k` candidates each, fuses
the two rankings with reciprocal rank fusion (`rrf_fuse()`, `RRF_K` 60) and cuts the result to
`top_k`. Each `RetrievedChunk` (`src/slop_academy/schemas.py`) keeps the fused `score`, its
`rank`, and its `dense_score`, `dense_rank` and `sparse_rank`, which `./slop search` prints. A
cross-encoder scores each `(query, candidate)` pair jointly (a dense embedding scores query
and document independently), which is usually more accurate but too slow to run over the
whole corpus, so it only makes sense as a second pass over a small candidate pool. The
retriever already has a hook for exactly that:

```python
class Reranker(Protocol):
    """Extension point: reorder fused candidates (for example with a cross-encoder)."""

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...
```

When a reranker is set, `_search()` keeps `fetch_k` fused candidates instead of `top_k`, calls
`rerank(query, results)`, cuts to `k` and renumbers `rank` from 1, so the reranker has a wider
pool to reorder than the results RRF already ranked highest. The eval's retrieval metrics
score what the retriever returns, so with a reranker on, `hit@5`, `recall@5` and `mrr`
measure the reranked order. Nothing sets the hook by default: `build_runtime()` in
`src/slop_academy/runtime.py` constructs `Retriever(store, dense, sparse, top_k=...,
fetch_k=...)` and leaves `reranker` as `None`.

## Before you start

- Lab [01](01-tune-chunking-and-recall.md), or at least its eval command: the same
  retrieval-only loop measures this lab.
- [RAG and vector databases](../field-guide/rag-and-vector-databases.md): hybrid retrieval
  and fusion, and "Design trade-offs and alternatives" on rerankers versus RRF.
- [LLM evals](../field-guide/evals.md#confidence-intervals-and-experiment-discipline),
  "Confidence intervals and experiment discipline".
- The [chain walkthrough](../field-guide/walkthroughs/chain.md): the retrieval span and its
  share of a request's time, which a reranker adds to.
- Reading guide: [the Qdrant client](../field-guide/reading-the-source/qdrant-client.md),
  for what the two search legs return before fusion.
- Failure modes [1, unfounded
  citations](../field-guide/failure-modes.md#1-unfounded-citations) (14 of 189 citation-clean
  answers cite a real chunk that does not answer the question) and [4, answering when it
  should refuse](../field-guide/failure-modes.md#4-answering-when-it-should-refuse), the two
  this lab is listed under.
- Design rationale: [Hybrid retrieval with
  fusion](../design-rationale.md#hybrid-retrieval-with-fusion), which names this hook and
  this lab.

## Where to work

These hooks, settings and modules exist today; nothing below is solved.

- `src/slop_academy/store/retriever.py`: `Reranker`, `Retriever(..., reranker=...)` and
  `fetch_k`. The hook's contract is tested in `tests/test_store.py`
  (`test_reranker_hook_reorders`, a reversing fake over the in-memory store). Your
  implementation goes in a new module next to the retriever, with a test next to that one
  that subclasses it with a fake scorer so no model loads in the unit suite.
- `src/slop_academy/runtime.py`: `build_runtime()`, where a configured reranker is built and
  handed to `Retriever`.
- `src/slop_academy/config.py`: a setting, empty by default, that names the reranker model,
  the way `guard_classifier` and `guard_model` make the safety classifier optional. Add it to
  `SETTING_KEYS` in `src/slop_academy/evals/experiments.py` so the experiment record shows
  which runs had it and `./slop eval diff` lists it under "Settings that differ".
- `src/slop_academy/store/embeddings.py`: `FastEmbedBM25` shows how this repository loads a
  fastembed model (`default_model_cache()`, `FASTEMBED_CACHE_PATH`, the error raised when the
  model is not cached); a fastembed cross-encoder fits the same pattern.

## Hints

- `fastembed` (pinned here for the BM25 sparse vectors) ships `TextCrossEncoder` in
  `fastembed.rerank.cross_encoder`, with ONNX builds of the `ms-marco-MiniLM` cross-encoders
  that run on the CPU: no Ollama call, nothing against the VRAM budget, no torch dependency.
  The first use downloads the model into the fastembed cache; do that once before an eval run
  or the first case pays for it.
- Decide what `score` means after reranking. Replacing the RRF score with the cross-encoder's
  makes `./slop search` and the web inspector show the number the final order came from. Those
  scores are raw logits (negative is normal) and only their order matters, so never compare
  them with a run without the reranker. Keep `dense_rank` and `sparse_rank` on the hit so the
  hybrid ranking stays visible.
- `fetch_k` is the real knob once a reranker is in: it can only promote something RRF already
  ranked in the top `fetch_k`. Raising it costs cross-encoder time linearly.
- Measure latency, not just quality: `./slop search` for one query, the `latency s` row of a diff
  of two retrieval-only runs (each row times the search, the rerank included), and the same
  row of a diff with the model in the loop. Scoring 20 candidates on the CPU costs a fraction of a
  second per question, on every question.
- Expect the reranker to reorder a great deal and improve less than that. On API documentation
  where the right chunk shares exact identifiers with the question, BM25 inside the fusion is
  already doing much of a cross-encoder's job. The per-case table of the diff (which cases
  gained, which lost) is the finding, not the aggregate.
- The `langgraph` engine grades retrieved documents with the model; a reranker and a grader do
  overlapping work, so measure that engine separately before keeping both.

## Eval command

```sh
./slop eval run --retrieval-only -x lab02-rrf --note "RRF only, fetch_k 20"
SLOP_RERANKER=<model name> ./slop eval run --retrieval-only -x lab02-rerank --note "cross-encoder over fetch_k 20"
./slop eval diff <lab02-rrf run> <lab02-rerank run>
# the hard set, where recall@5 needs both sources of a multi-hop case:
./slop eval run --retrieval-only -d golden-hard -x lab02-hard-rrf
SLOP_RERANKER=<model name> ./slop eval run --retrieval-only -d golden-hard -x lab02-hard-rerank
./slop eval diff <lab02-hard-rrf run> <lab02-hard-rerank run>
# end to end, with the citation check and the judge in the loop:
./slop eval run -e chain -n 40 -x lab02-chain-rrf
SLOP_RERANKER=<model name> ./slop eval run -e chain -n 40 -x lab02-chain-rerank
./slop eval diff <lab02-chain-rrf run> <lab02-chain-rerank run>
./slop eval history -p lab02-
```

(`SLOP_RERANKER` is the setting you add; name it as you like.) Success is a table of `hit@5`,
`recall@5` and `mrr` for the two retrieval-only runs on each set with their paired differences,
a count of how many cases moved each way, and the end-to-end diff's `citations ok`,
`coverage`, `faithful` and `latency s` rows. "No detectable difference" on every quality row
at the default `fetch_k` is a real result; say what it cost and what you would try before
paying for another judged run.

## Stretch goal

Make the reranker configurable (on or off, which model) and compare configurations.
`./slop compare` varies engines and chat models (`--model`), not retriever settings, so either
script one run per setting and `./slop eval diff` them, or add a repeatable option for the
reranker the way `--model` repeats. Then `fetch_k` 40 with the reranker (was the pool or the
reranker the limit?), a larger cross-encoder, and a confidence gate that reranks only when the
fused scores are close, so the CPU is spent where the order was uncertain.

## Checkpoint questions

1. Why does the retriever fetch `fetch_k` candidates instead of `top_k` once a reranker is set,
   and what can no reranker fix?
2. After reranking, which fields of a `RetrievedChunk` still describe the hybrid search and
   which describes the reranker, and why must the scores of a reranked run never be compared
   with a plain one?
3. A retrieval-only diff says "no detectable difference" on every metric while most cases
   moved by 0.25 or more. What happened, and what do you look at next?

## Part 2: graded relevance and nDCG, with a current small reranker and its licence

### Goal

Part 1 measured the reranker against binary labels: a chunk matches an expected source or it
does not. Grade the candidates instead, score rankings with nDCG, and compare the MiniLM
cross-encoder with one current small reranker, recording each model's licence. Concretely:

- grade relevance 0 to 2 for the pooled top 10 candidates of 30 golden questions;
- add nDCG@5 and nDCG@10 as an evaluator, next to `hit@5` and `mrr`;
- run RRF alone, the MiniLM cross-encoder and a second reranker over the same 30 questions,
  with paired intervals;
- record each reranker's rerank latency, its memory (VRAM or CPU) and its licence;
- find the cases where nDCG and MRR disagree, and say what each one shows.

### Background

Read [Graded relevance, nDCG and choosing a
reranker](../field-guide/rag-and-vector-databases.md#graded-relevance-ndcg-and-choosing-a-reranker)
first: the formula, why the ideal ordering comes from the labels and not from the run,
pooling and unjudged results, and the reranker families with their licences. The learning
guides cover what this part builds on: [retrieval metrics, worked by
hand](../learn/08-evals-from-scratch.md#retrieval-metrics-worked-by-hand) for the binary
`hit@k` and MRR that nDCG grades, [comparing two runs question by
question](../learn/09-statistics-for-evals.md#comparing-two-runs-look-at-the-differences-question-by-question)
and [how many questions a change
needs](../learn/09-statistics-for-evals.md#how-many-questions-a-change-needs) for the paired
intervals, and [the ceiling: a reranker only sees the
pool](../learn/18-better-retrieval.md#the-ceiling-a-reranker-only-sees-the-pool) for what
`fetch_k` allows any reranker.

A golden case can carry graded labels. `relevance` is a list of `RelevanceLabel` (`source`,
`path`, an optional `heading` prefix, and a `grade` from 0 to 3) in
`src/slop_academy/evals/datasets.py`, matched like `expected_sources`.
`GoldenCase.grade_of(source, path, heading)` returns the grade of the most specific matching
label, or `None` when nobody judged the chunk; judged 0 and unjudged are different answers.
The dataset loader validates the grades and rejects two labels for the same target. Nothing
reads the labels yet: `RetrievalMetrics` still scores `expected_sources`, and no evaluator
computes nDCG. A retrieval-only run now records each search's time as `latency_s` (the
reranker's pass included), so `./slop eval diff` has a `latency s` row for two retrieval-only
runs; the first query of a run also pays for loading the reranker.

Rerankers moved a long way since `ms-marco-MiniLM` (2021). Current small ones include
cross-encoders such as `bge-reranker-v2-m3`, which fastembed runs on the CPU, and rerankers
built on a small decoder model such as `Qwen3-Reranker-0.6B`, which score a pair from the
model's "yes" logit after a prompt that can carry an instruction. Several strong ones are
licensed for non-commercial use only, so "open weights" needs a licence check before the
model goes anywhere near a product.

### Where to work

- A new dataset file under `evals/datasets/` (the lab's own, so the committed sets and their
  baselines stay as they are): 30 golden cases copied with their `expected_sources`, each
  with the `relevance` labels you write. Pick cases that answer (no `should_refuse`) and
  that are not all one topic.
- `src/slop_academy/evals/evaluators.py`: an nDCG function next to `first_relevant_rank` and
  `recall_at_k`, and an evaluator that reports `ndcg@5` and `ndcg@10` for a case with labels
  (and nothing for a case without), added where `_run_retrieval_only()` and `_run_eval()` in
  `src/slop_academy/evals/runner.py` build their evaluator lists. Tests with hand-built
  rankings: the worked example in the field guide, an ideal ranking (1.0), a ranking with
  only unjudged chunks, a case whose labels are all 0, and a relevant chunk ranked below k.
- A pooling script (yours, in the lab's directory or a scratch file): read the `top` lists of
  several retrieval-only runs of the same cases and write the union of each case's
  candidates as a labelling sheet.
- Your part 1 reranker module: a second scorer behind the same `Reranker` protocol, chosen
  by the part 1 setting, and its test with a fake scorer.
- Your notes: a table of model id, revision, licence, where you read it, base model, and
  training data's terms, one row per reranker.

### Hints

- Pool before you label. Run RRF alone, the MiniLM reranker and the second reranker at
  `-k 10` over the 30 questions first, then label the union of their top 10 per question;
  label only one run's top 10 and the other systems are penalised for every chunk they bring
  up that nobody judged. A run's `top` names each chunk by its section, so several chunks of
  one section are one line to label; with three systems the union is often 7 to 15 sections
  per question.
- Write the rubric down before the first label, with one example per grade from this corpus,
  and label from the sheet without the system names on it. Label a few questions twice a day
  apart; the disagreement is your own label noise.
- Decide the unit. A label without a `heading` grades every chunk of a file, and a section
  often has several chunks. Decide whether the second chunk of a grade 2 section earns the
  gain again, make the ideal ordering use the same unit, and say which you chose.
- The ideal comes from every label of the case, not from the retrieved list. With linear
  gains, the field guide's example (`[0, 2, 1, 0, 2]` against labels 2, 2, 2, 1) gives
  nDCG@5 0.54; computed against the retrieved list it gives 0.674. Use that as a test.
- Count the unjudged chunks in each run's top 10 and report the judged fraction next to its
  nDCG. A system you add after labelling needs its new candidates labelled before its score
  means anything.
- `-k 10` makes the built-in metrics `hit@10`, `recall@10` and MRR over 10, under their own
  baseline key. Compute `hit@5` from the same ranking in your evaluator, or run the default
  `k` alongside.
- For the second reranker, start from the fastembed list
  (`TextCrossEncoder.list_supported_models` gives each model's licence and size) and from
  the model cards on Hugging Face. A decoder reranker such as `Qwen3-Reranker-0.6B` needs the
  loading code on its card, in an environment of its own; keep it on the GPU within the VRAM
  budget, or on the CPU and report the time.
- Time the rerank, not the run: the mean `latency_s` of a retrieval-only run, minus the same
  run's mean without a reranker, is the rerank's cost per query at that `fetch_k`. Run each
  configuration once to warm up before the measured run.
- The licence on a library's model list is a convenience, not the source. Read the model
  card's `license` field and the LICENSE file at the revision you tested, and the base
  model's terms for a fine-tune.

### Measurement

```sh
# the pool: the three systems' top 10 over your 30 labelled questions
./slop eval run --retrieval-only -d <your graded set> -k 10 -x lab02g-rrf
SLOP_RERANKER=<MiniLM model> ./slop eval run --retrieval-only -d <your graded set> -k 10 -x lab02g-minilm
SLOP_RERANKER=<second model> ./slop eval run --retrieval-only -d <your graded set> -k 10 -x lab02g-second
# label the union, add the labels to the dataset, add the evaluator, then the measured runs:
./slop eval run --retrieval-only -d <your graded set> -k 10 -x lab02g-rrf-scored
SLOP_RERANKER=<MiniLM model> ./slop eval run --retrieval-only -d <your graded set> -k 10 -x lab02g-minilm-scored
SLOP_RERANKER=<second model> ./slop eval run --retrieval-only -d <your graded set> -k 10 -x lab02g-second-scored
./slop eval diff <lab02g-rrf-scored run> <lab02g-minilm-scored run>
./slop eval diff <lab02g-minilm-scored run> <lab02g-second-scored run>
./slop eval history -p lab02g-
```

(`SLOP_RERANKER` is part 1's setting; the dataset and the nDCG scores are what you add.)
Success is a table with one row per system (RRF alone, MiniLM, the second reranker) and
columns for nDCG@5, nDCG@10, MRR and hit@5 with intervals, the paired differences between
neighbouring rows, the judged fraction of each top 10, and the rerank latency per query and
peak memory for each reranker; the licence table; and the cases where nDCG and MRR moved in
opposite directions, with what the reranker did in each. "MiniLM and the newer model are
indistinguishable on 30 questions" is a real result; say how wide the interval was and how
many questions would separate them.

### Stretch goal

Agree with yourself, then with a model. Relabel ten questions a week later and report how
often your grades changed. Then have the budgeted chat model grade the same pool with your
rubric (a judge prompt that returns 0, 1 or 2 per chunk), measure its agreement with your
labels (exact agreement and Cohen's kappa; [agreement with
you](../learn/20-judging-the-judge.md#agreement-with-you-why-percent-agreement-flatters) works
kappa by hand), and score the three systems with its labels: do
they put the systems in the same order? Then try the decoder reranker's instruction: one
written for this corpus against the default, on the same pool.

### Checkpoint questions

1. Why must the ideal ordering in nDCG come from all the labels of a question and not from the
   retrieved list, and what does a run that missed the best chunk score each way?
2. A reranker raises MRR and lowers nDCG@5 on the same question. Describe a ranking that does
   it, and say which number you would act on for a prompt that holds the top 5.
3. You labelled only the RRF run's top 10 and the new reranker loses on nDCG. What do you check
   before you believe it, and how does pooling change the comparison?
4. What did you have to read to know whether each reranker could ship in a commercial product,
   and which of those sources disagreed?

---

Solution notes: [solutions/02-cross-encoder-reranker.md](solutions/02-cross-encoder-reranker.md). Open them only after attempting the lab.
