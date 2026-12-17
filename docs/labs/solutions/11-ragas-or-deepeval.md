# Lab 11 solution notes: RAGAS next to this project's judge

Open this only after attempting [the lab](../11-ragas-or-deepeval.md).

## Approach

RAGAS rather than DeepEval, for two reasons: its core metrics map one to one onto columns
this project already has (faithfulness, context precision and recall), and it takes any
LangChain chat model as its judge, so the same local 4B tag that judges this project's runs
can judge for RAGAS too. Then whatever differs is the metric definition and the prompt, not
the model.

The comparison is over the same answers, not a second run. A `./slop eval run` already holds
everything RAGAS needs except the context text: the answer, the reference answer from the
golden case, and the retrieved chunks as locators. The chain engine makes exactly one
retriever call, so searching the same question again returns the same five chunks; the
export step does that and checks the locators against the run's. Scoring the same answers
twice means a disagreement is a disagreement between judges.

RAGAS stays in its own virtual environment. It pins a different line of langchain than this
project (see the gotchas), so the two never share an interpreter; a JSONL file of cases goes
one way and a JSON file of scores comes back, and the table step merges them in the project
environment, where the bootstrap code lives.

What sits next to what:

| this project | RAGAS | what each one asks |
|---|---|---|
| `faithful` (judge, 1-5 rubric mapped to 0-1) | `faithfulness` | are the answer's claims supported by the context |
| `coverage` (fraction of the case's key points stated) | `answer_correctness`, factual part only | how much of the reference the answer states (RAGAS: statement F1 against the reference) |
| `recall@5` (expected pages found, by path and heading) | `context_recall` | can the reference answer be attributed to the retrieved context (RAGAS: judged by the LLM) |
| `MRR` (rank of the first expected page) | `context_precision` | are the relevant chunks ranked first (RAGAS: the LLM judges each chunk's relevance to the reference) |
| - | `answer_relevancy` | does the answer address the question (questions generated from the answer, embedded, compared with the real one) |

The retrieval rows are the interesting ones: this project scores retrieval
deterministically against a labelled page, RAGAS asks the judge model whether each chunk
was useful. Same question, two methods.

## The code

One script, `scripts/lab11_ragas.py`, three subcommands. Export, in the project environment:

```python
report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
cases = {c.id: c for c in load_dataset(report["dataset"]).cases}
with build_runtime(get_settings()) as rt:
    for row in report["cases"]:
        if row["status"] != "answered" or not row.get("answer"):
            continue  # the project's judge skips refusals and errors; keep the pairing honest
        hits = rt.retriever.search(row["question"])
        locators = [f"{h.chunk.source}:{h.chunk.locator}" for h in hits]
        records.append({
            "id": row["id"], "question": row["question"], "answer": row["answer"],
            "contexts": [h.chunk.text for h in hits],
            "reference": cases[row["id"]].reference_answer,
            "project": {**row["scores"], **{k: 1.0 if v else 0.0 for k, v in row["assertions"].items()}},
            "context_matches": locators == row.get("retrieved"),
        })
```

Score, in the RAGAS environment (`uv venv` plus `ragas==0.4.3 "langchain-community<0.4"
"langchain-core<1" "langchain<1" "langchain-ollama<1"`):

```python
llm = LangchainLLMWrapper(ChatOllama(model=chat_model, temperature=0, keep_alive=keep_alive))
embeddings = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=embed_model, keep_alive=keep_alive))
samples = [
    SingleTurnSample(user_input=r["question"], response=r["answer"],
                     retrieved_contexts=r["contexts"], reference=r["reference"])
    for r in records
]
result = evaluate(
    EvaluationDataset(samples=samples),
    metrics=[Faithfulness(), AnswerCorrectness(weights=[1.0, 0.0]), LLMContextRecall(),
             LLMContextPrecisionWithReference(), ResponseRelevancy()],
    llm=llm, embeddings=embeddings,
    run_config=RunConfig(timeout=timeout, max_workers=1, max_retries=2),
    show_progress=False,
)
rows = result.scores  # one dict per sample; NaN where the judge's output never parsed
```

No `num_ctx` on `ChatOllama`: the budgeted tag's Modelfile pins it, and a larger per-request
value grows the KV cache past the VRAM budget. `AnswerCorrectness(weights=[1.0, 0.0])` keeps
the statement-level F1 and drops the embedding-similarity term, so the number is about what
the answer says rather than how it is worded.

Table, back in the project environment: for each pair of metrics, `bootstrap_mean` from
`slop_academy.evals.stats` gives both means their intervals over the shared cases, and two
plain-Python correlations (Pearson on the values, Spearman on average ranks) say whether the
judges order the cases the same way. Cases RAGAS left as NaN drop out of that pair only.

The commands, start to finish:

```sh
./slop eval run -e chain -n 15 -x lab11-chain-n15 --note "project-side numbers for the RAGAS comparison"
uv run python scripts/lab11_ragas.py export data/runs/<run> -o <out-dir>
<ragas-venv>/bin/python scripts/lab11_ragas.py score <out-dir>
uv run python scripts/lab11_ragas.py table <out-dir>
```

## Measurement

Project side: experiment `lab11-chain-n15`, the chain engine on the first 15 golden cases with
the local judge. 14 answered, `lg-01` was refused (as in the baseline). Its paired
`./slop eval diff` against the chain baseline over the same 15 cases (the run then behind
`chain/golden/258` in `evals/baseline.json`, `20261021-161835-chain-golden`) finds no detectable
difference on any metric (faithfulness 0.75 vs 0.75, coverage 0.58 to 0.62, difference 0.04
[0.00, 0.11]; recall@5 and MRR identical), so the run is a fair stand-in for the baseline
and the RAGAS comparison below is about judges, not about a lucky run.

RAGAS side: the same 14 answers, five metrics, the same budgeted 4B judge and the project's
embedding tag, one worker. 659 seconds, about 47 seconds per case. Every rebuilt context
matched the run's locators.

| this project | mean [95% CI] | RAGAS | mean [95% CI] | n | Pearson r | Spearman rho |
|---|---|---|---|---|---|---|
| faithful | 0.73 [0.58, 0.87] | faithfulness | 0.93 [0.84, 1.00] | 13 | +0.13 | +0.16 |
| coverage | 0.62 [0.42, 0.82] | answer correctness (factual) | 0.63 [0.59, 0.68] | 14 | +0.40 | +0.25 |
| recall@5 | 0.68 [0.43, 0.89] | context recall | 0.86 [0.68, 1.00] | 14 | +0.19 | +0.33 |
| MRR | 0.51 [0.27, 0.74] | context precision | 0.77 [0.63, 0.91] | 11 | +0.25 | +0.27 |
| - | - | answer relevancy | 0.82 [0.78, 0.86] | 14 | - | - |

RAGAS left four of the 70 scores unparsed (one faithfulness, three context precision); those
cases drop out of their pair only, which is why `n` varies.

How to read it:

- **The means are not comparable across columns, and the intervals say so.** Each pair
  measures something slightly different on a different scale; the intervals are there to
  show how wide 14 cases leave each mean (recall@5 spans 0.43 to 0.89), not to test one
  framework against the other. RAGAS is higher on every pair; for faithfulness most of
  the gap turns out to be a defect in how this project's judge is prompted (below).
- **The two judges barely agree on which cases are good.** No correlation is distinguishable
  from zero: with 14 pairs, |r| has to clear about 0.53 for p < 0.05 (0.60 with 11). The
  closest is coverage against factual correctness (+0.40), the pair whose definitions are
  most alike. Faithfulness, the metric both sides call by the same name, is at +0.13.
- **RAGAS's factual correctness barely moves.** 0.48 to 0.82 over the 14 cases, a 95%
  interval of 0.09 wide, while coverage ranges from 0 to 1. Statement F1 against a
  reference rewards an answer for restating the question's terms, so even `lg-03`, which
  this project's judge scores 0 on coverage, gets 0.63.

Where they disagree, with the reason:

- `lg-04` (turning on persistence): recall@5 is 0 because the labelled page was not in the
  top five, but RAGAS context recall is 1.0, and it is right. The retrieved durability-modes
  and stateless-mode chunks say the same thing as the labelled page. The deterministic metric
  checks for a page; RAGAS checks for the content. This is the case for an LLM-judged recall
  when the corpus repeats itself.
- `lg-03` (why compile with a checkpointer): same pattern, recall@5 0 and RAGAS 1.0, but
  here RAGAS is generous. The reference names human-in-the-loop, thread memory, time travel
  and fault tolerance; the retrieved chunks are mostly this repository's own notes about its
  SQLite checkpointer, which loosely support three of the four and say nothing about time
  travel. A full 1.0 is more than the context earns.
- `lg-06` (stream modes): the reverse. The labelled page is retrieved, and its second chunk
  lists every mode by name (`updates`, `values`, `messages`, `custom`, `checkpoints`, `tasks`,
  `debug`), yet RAGAS context recall is 0.0: the judge marked every reference sentence
  unattributed. A plain miss by the 4B judge, and a reminder that a 0 from an LLM-judged
  retrieval metric needs reading before it means anything.

The faithfulness gap has a different cause, and it is on this project's side. Read
`reasons.faithfulness` in the run's `report.json` for the seven cases this project's judge
scored below 1.0, and every one of them blames the answer for a claim that is not in the
answer but in the case's key points. `lc-02`'s answer lists "emails, credit cards, IP
addresses, and more"; the judge's reason:

> it claims built-in types include 'ip', 'mac_address', and 'url', which are not explicitly
> stated in the excerpts

`mac_address` and `url` come from the first key point. `lg-06`'s answer never mentions `values`; the
reason says it "incorrectly states that 'values' streams the full state after each step", which is
the first key point word for word. `lc-05`, `lc-06`, `lg-03`, `lg-04` and `lg-05` read the same way.
The judge prompt puts the key points right under the answer (`judge_prompt` in
`src/slop_academy/evals/judge.py`, one call for both scores), and the 4B judge grades faithfulness
on the key points instead of, or as well as, the answer. RAGAS's faithfulness never sees the
reference: it splits the response into statements and checks only those against the context, so it
cannot make this mistake, which is most of why it sits at 0.93 against 0.73 and why the two barely
correlate.

That diagnosis is cheap to test. Re-judge the same 14 answers twice with the project's own
judge agent and rubric, once with the prompt exactly as `judge_prompt` builds it and once
with the key points replaced by `(none)`:

```python
agent = build_judge_agent(pydantic_ai_model(s.judge, s))
for r in records:  # the exported cases.jsonl
    hits = rt.retriever.search(r["question"])  # same chunks as the run
    for with_kp in (True, False):
        pts = "\n".join(f"{i}. {p}" for i, p in enumerate(r["key_points"], 1)) if with_kp else "(none)"
        prompt = (f"Question:\n{r['question']}\n\nExcerpts the assistant was given:\n"
                  f"{format_context(hits)}\n\nAssistant's answer:\n{r['answer']}\n\nKey points:\n{pts}")
        verdict = (await agent.run(prompt)).output  # faithfulness 1-5, mapped to (v - 1) / 4
```

| faithfulness | mean [95% CI] | vs RAGAS: mean abs. difference | Pearson r | Spearman rho |
|---|---|---|---|---|
| key points in the prompt (as shipped) | 0.75 [0.61, 0.89] | 0.26 | +0.13 | +0.16 |
| key points removed | 0.89 [0.80, 0.96] | 0.12 | +0.20 | +0.25 |
| paired difference | +0.14 [+0.02, +0.29] | | | |

The run with key points reproduced the report's faithfulness on all 14 cases, so the judge
is deterministic here and the change is the prompt, not noise. Removing the key points
raises faithfulness by 0.14, an interval that excludes zero, and halves the average
distance to RAGAS. The reasons change with it: `lc-02`, `lg-03` and `lg-05` go to 1.0, and
the ones still below 1.0 now talk about the answer's own claims (`lg-06`: the three modes
it lists without a description). The correlation stays weak, mostly because RAGAS gives
1.0 to 10 of 13 cases and leaves little to rank. One defect survives: `lc-06` stays at 0.5
with a reason about what the answer leaves out, which is coverage, not faithfulness. A 4B
judge blends the two scores even when it can only see one of them.

The useful conclusions for this project. First, the second framework paid for itself by exposing a
bug in the first: faithfulness should be judged without the key points in view (a separate judge
call per score), and the lab 04 hand labels are the place to check whether that improves its
agreement with a human before changing the shipped judge, since every recorded baseline's
faithfulness would shift with it. Second, RAGAS does not replace the existing judge and does not
agree with it case by case at this judge size, but its context recall catches a real blind spot of
recall@5 (the right content on an unlabelled page, `lg-04`) while also giving credit the context
does not earn (`lg-03`) and missing what is plainly there (`lg-06`). Use it as a second opinion on
the cases where recall@5 is 0, read those cases, and keep the deterministic number as the one that
gates. A stronger judge model on both sides is the obvious next measurement; it needs a cloud key.

## Gotchas

- `ragas==0.4.3` imports `langchain_community.chat_models.vertexai`, which no longer exists in
  langchain-community 0.4 (the langchain 1.x line this project is on). Installing it next to
  the project either fails at import or downgrades `langchain-core`, which is why the script
  is split across two environments instead of adding an extra to `pyproject.toml`. Pin the 0.3
  line of `langchain-community`, `langchain-core`, `langchain` and `langchain-ollama` in the
  RAGAS venv.
- `ChatOllama` takes `keep_alive` in Ollama's own form (`"2m"`) and `OllamaEmbeddings` only as
  an integer of seconds; the string fails pydantic validation before the first request. Pass
  seconds to both.
- `RunConfig` defaults to 16 workers. Against a local Ollama that is sixteen concurrent
  requests queueing on one model; set `max_workers=1`, which also keeps the VRAM footprint
  flat.
- Scoring is slow and partly lossy with a small local judge: 659 seconds for 14 cases and five
  metrics on one worker, and 4 of the 70 scores came back as NaN because the judge's JSON
  never parsed within the retries (context precision lost 3 of 14). RAGAS reports a mean over
  whatever parsed, so count the NaNs before reading any mean; the table step prints them.
- `report.json` stores retrieved chunks as `source:path` locators, not text. Rebuilding the
  context through the retriever is exact for engines that make one retriever call (the export
  flags any case whose locators differ); for the agentic engines, which search more than once,
  use `first_retrieval` semantics or capture the text at run time. Runs recorded now also
  keep `retrieved_ids` per case, and `rt.store.get_chunks(row["retrieved_ids"])` returns
  exactly the excerpts the model saw, for any engine; the `lab11-chain-n15` run predates them.
- The project's judge only scores answered cases; RAGAS will score a refusal message
  against the reference without complaint. Skip them before scoring or the pairing is off.
- `answer_relevancy` embeds the generated questions and the real one with the embedding
  model; nomic's `search_query:` prefix is not applied through `OllamaEmbeddings`. Both sides
  are embedded the same way, so the cosine is still comparable within the run, but not with
  relevancy numbers from a different embedder.

## What to try next

- Run DeepEval's `FaithfulnessMetric` and `ContextualRecallMetric` over the same
  `cases.jsonl`; the export step is the reusable part.
- Point both judges at a stronger cloud model (`SLOP_JUDGE_MODEL`, and RAGAS's `llm`) and see
  whether the two frameworks agree more with each other when neither is grading its own
  kind of answer.
- Split the project's judge into a faithfulness call that never sees the key points and a
  coverage call that does, score it against the lab 04 hand labels, and only then rerun the
  baselines with it.
- The stretch, not done here: export the `adk` and `pydantic-ai` runs over the same 15 cases
  and ask whether RAGAS orders the engines the way this project's judge does. Those engines
  search more than once, so the export has to rebuild the context from the rows'
  `retrieved_ids` (`VectorStore.get_chunks()`) rather than from a fresh search.

## Changelog

- 2026-10-22: named the baseline run behind the project-side diff, and pointed the context
  rebuild at `retrieved_ids` and `VectorStore.get_chunks()`, which eval runs now record.
- 2026-10-22: cited the module under `src/slop_academy/evals/` by its full path; a bare
  `evals/` is the datasets directory at the top of the repository.
- 2026-10-23: the baselines were re-recorded, so the baseline entry named here now holds a newer
  run; the comparison still stands against the run it names.
