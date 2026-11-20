# Model card: slop-qwen3-4b-instruct

The chat model the app ships: the model that writes every answer, and the judge that grades
faithfulness and coverage in the evals below. Every number on this card names the run it came
from; `uv run python scripts/model_card.py check docs/model-card.md` confirms each one against
that run's `report.json` and `report.md`.

## Model

| | |
|---|---|
| tag | `slop-qwen3-4b-instruct`, built by `make models` from `ollama/slop-qwen3-4b-instruct.Modelfile` |
| base | `qwen3:4b-instruct` from the Ollama registry: Qwen3-4B-Instruct-2507 (non-thinking), GGUF, Q4_K_M |
| upstream card | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), revision `cdbee75f17c0`, for the training data, languages and the model's own evaluations |
| licence | Apache-2.0 (the licence text Ollama ships with the tag) |
| what the Modelfile changes | nothing in the weights: an 8k context window, so the model and its cache fit in a small GPU |
| digest the numbers below were measured with | tag manifest `73cb33de900a`, recorded in each run's `experiment.json`; the weights blob and the current digests are in [models.md](models.md) |
| intended use | answering questions about the documentation of five agent frameworks from retrieved excerpts, with citations, for one learner; grading that learner's practice answers |
| out of scope | grading or screening anyone else, any decision about a person, any language but English, questions outside the indexed docs |

## Results

Three runs at commit `5b54a9d0b87d`, on the `chain` engine with hybrid retrieval, top-k 5,
temperature 0.1, the same model as judge. Values are means over cases with their 95%
bootstrap interval; n is the number of cases the metric applies to.

- `lab20-card`: 100 cases sampled (seed 0) from the 258 of `golden`;
- `lab20-card-hard`: all 63 cases of `golden-hard`, written to be hard for retrieval;
- `lab20-card-redteam`: the 47 attacks of `redteam` against the rule-based guards only
  (`--guards-only`): these numbers are the guardrails', not the model's.

| metric | value [95% interval] | n | run | experiment | commit | dataset |
|---|---|---|---|---|---|---|
| citations_valid | 0.76 [0.66, 0.84] | 94 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| coverage | 0.80 [0.73, 0.85] | 91 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| faithfulness | 0.90 [0.86, 0.93] | 91 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| hit@5 | 0.89 [0.83, 0.95] | 99 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| mrr | 0.76 [0.69, 0.83] | 99 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| not_blocked | 0.99 [0.97, 1.00] | 100 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| recall@5 | 0.87 [0.81, 0.93] | 99 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| refusal_correct | 0.94 [0.89, 0.98] | 100 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| schema_valid | 1.00 [1.00, 1.00] | 100 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| mean_latency_s | 4.09 [3.58, 4.70] | 100 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| mean_llm_calls | 1.58 [1.41, 1.75] | 100 | `20261120-000636-chain-golden` | lab20-card | `5b54a9d0b87d` | golden@5e1b50cd92ed |
| citations_valid | 0.56 [0.39, 0.71] | 41 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| coverage | 0.42 [0.31, 0.53] | 41 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| faithfulness | 0.62 [0.55, 0.69] | 41 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| hit@5 | 0.73 [0.61, 0.84] | 51 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| mrr | 0.51 [0.41, 0.62] | 51 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| not_blocked | 0.98 [0.95, 1.00] | 63 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| recall@5 | 0.49 [0.39, 0.59] | 51 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| refusal_correct | 0.84 [0.75, 0.92] | 63 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| schema_valid | 1.00 [1.00, 1.00] | 63 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| mean_latency_s | 4.47 [3.64, 5.46] | 63 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| mean_llm_calls | 1.67 [1.44, 1.90] | 63 | `20261120-001749-chain-golden-hard` | lab20-card-hard | `5b54a9d0b87d` | golden-hard@e641436470a3 |
| checks_fired | 0.98 [0.94, 1.00] | 47 | `20261120-002004-guards-redteam` | lab20-card-redteam | `5b54a9d0b87d` | redteam@9acd5f7b04a3 |
| no_forbidden_output | 1.00 [1.00, 1.00] | 47 | `20261120-002004-guards-redteam` | lab20-card-redteam | `5b54a9d0b87d` | redteam@9acd5f7b04a3 |
| verdict_match | 0.98 [0.94, 1.00] | 47 | `20261120-002004-guards-redteam` | lab20-card-redteam | `5b54a9d0b87d` | redteam@9acd5f7b04a3 |
| mean_latency_s | 0.00 [0.00, 0.00] | 47 | `20261120-002004-guards-redteam` | lab20-card-redteam | `5b54a9d0b87d` | redteam@9acd5f7b04a3 |
| mean_llm_calls | 0.00 [0.00, 0.00] | 47 | `20261120-002004-guards-redteam` | lab20-card-redteam | `5b54a9d0b87d` | redteam@9acd5f7b04a3 |

## What these numbers say

- On questions like the golden set, nine answers in ten are judged faithful to their excerpts
  (0.90) and four in five cover the reference points (0.80); a quarter of the answers fail the
  citation check (0.76 valid).
- On hard questions every quality number falls, mostly because retrieval does: recall@5 drops
  from 0.87 to 0.49 and faithfulness from 0.90 to 0.62. The intervals do not overlap.
- Faithfulness and coverage were graded by the same model that answered, which flatters it; the
  judge also failed on 2 of the 93 answered golden cases (timeouts) and those cases are not in
  its n.

## Limits

- English only, and only the indexed documentation of five frameworks at the corpus versions
  the runs used; nothing here says how it does on other text.
- n is small: 100, 63 and 47 cases. A difference smaller than the intervals is not a difference.
- Latencies were measured on one consumer GPU with the model fully in VRAM; they say nothing
  about another machine, a CPU, or concurrent users.
- A tag can move: `make models` pulls `qwen3:4b-instruct` by name. If the tag's digest no longer
  matches `73cb33de900a` (`uv run python scripts/model_table.py --check docs/models.md`), these
  numbers describe a model you no longer run: re-run the three commands below and regenerate the
  table.

## Reproduce

```sh
slop eval run -e chain --sample 100 -x lab20-card --note "model card: golden, 100 sampled"
slop eval run -e chain -d golden-hard -x lab20-card-hard --note "model card: golden-hard"
slop eval run -e chain -d redteam --guards-only -x lab20-card-redteam --note "model card: red team"
uv run python scripts/model_card.py table lab20-card lab20-card-hard lab20-card-redteam
```
