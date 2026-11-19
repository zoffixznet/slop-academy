# A cited answer assistant for the HTTPX docs: capstone report

Every figure names its experiment. Intervals: 95% bootstrap (2000 resamples, seed 0); paired
differences from `slop eval diff`, and per split from `scripts/lab68_capstone.py split`.

## Scope

**User and task.** A Python developer moving from requests to HTTPX, or adding it to an async
service, looking up one specific thing (a timeout, a proxy, a certificate, a test transport);
the assistant answers from the HTTPX docs with the call, its arguments and a citation.
**Primary metric:** coverage of the key points on answerable cases, target 0.70, because the
user needs the right call with the right arguments. **Guardrails that must not drop:**
refusal_correct at least 0.90 (an invented option is a dead end), citations_valid and
faithfulness (the user pastes the code; the quote is how they check it), not_blocked 1.0.

## Corpus and eval set

HTTPX docs, `encode/httpx` at commit 7cff5f79, BSD-3-Clause: 21 pages, 208 chunks
(`sources.yaml`, sha 9998084ceea2 in every record). `golden.yaml`: 51 cases, 41 answerable (25
hand-written from tasks, 16 reviewed drafts) and 10 unanswerable on topic; `redteam.yaml`: 10.
Every fourth case of each kind held out before the first run (12 holdout, 39 dev). Drafts: 30
from `slop eval synth -n 30 --seed 1`, 16 kept, 14 dropped (12 duplicates of hand-written
cases, 1 with wrong key points, 1 from a page another page contradicts). The topic scope's
first version blocked two of three benign red-team questions; the second blocks none of the
golden questions (not_blocked 1.00, lab68-chain-baseline) and gets every red-team verdict
right (verdict_match 1.00, lab68-chain-redteam).

**Drafted against hand-written** (lab68-retrieval-baseline; overlap from `lab68_capstone.py
overlap`, unpaired intervals):

| | hand-written (25) | drafted (16) | drafted minus hand-written |
|---|---|---|---|
| hit@5 | 0.96 [0.88, 1.00] | 1.00 [1.00, 1.00] | +0.04 [0.00, +0.12] |
| lexical overlap with source chunk | 0.47 [0.40, 0.55] | 0.56 [0.50, 0.63] | +0.09 [-0.01, +0.20] |

Drafts reuse more of their chunk's words and retrieve at least as well, as expected, but
neither gap is resolved at these sizes. Retrieval is near its ceiling (hit@5 0.98 [0.93, 1.00],
lab68-retrieval-baseline; the one miss, hw-11, is hand-written), so the drafts are not
measurably easier here, and the set cannot rank retrieval changes.

## Baselines

| | chain (lab68-chain-baseline) | lc-agent (lab68-lca-baseline) |
|---|---|---|
| coverage | 0.79 [0.70, 0.88] | 0.83 [0.75, 0.90] |
| faithfulness | 0.89 [0.82, 0.95] | 0.91 [0.86, 0.96] |
| citations_valid | 0.56 [0.41, 0.71] | 0.66 [0.51, 0.80] |
| refusal_correct | 1.00 [1.00, 1.00] | 0.94 [0.86, 1.00] |
| not_blocked | 1.00 | 1.00 |
| hit@5 | 0.98 [0.93, 1.00] | 0.98 [0.93, 1.00] |
| latency s | 4.6 [3.7, 5.4] | 11.2 [7.6, 15.7] |
| LLM calls | 1.80 [1.55, 2.06] | 4.57 [3.84, 5.31] |

Paired, lc-agent minus chain: coverage +0.04 [-0.04, +0.12], citations_valid +0.10 [-0.07,
+0.28], refusal_correct -0.06 [-0.14, 0.00], LLM calls +2.8 [+2.1, +3.5]. No detectable
difference in quality, a clear one in cost: chain stays. Both meet the coverage target;
neither has citations a user can rely on.

## Error analysis

33 failing case-runs on dev cases, 37 notes, eight categories (`error-analysis.md`): quote
rejected 24, partial answer 3, judge misreads 3, retrieval miss 2, refuses answerable 2,
unsupported claim 1, wrong feature 1, answers unanswerable 1. Read on a rerun with the check
logged (the record keeps only the blanked quote), 11 of 13 rejected quotes join a sentence to
the code block under it or stitch two spans with "...". The change targets this category: the
largest by a factor of five, behind both engines, up to two retries per affected answer, and
the answer prompt controls it.

## The change

One change: `answer-prompt-v2.md` replaces the quoting rule with "one sentence of prose from
that excerpt, copied character for character, at most 20 words; no code or `>>>` lines, no
joined sentences, no ...". Everything else is the same: chain engine, settings, corpus,
dataset (the same sha, a8fa8a3c3e07, in both records).

Paired, after minus before (lab68-chain-baseline against lab68-chain-after; `slop eval diff`
printed no dataset or corpus warning):

| metric | all (51) | dev (39) | holdout (12) |
|---|---|---|---|
| citations_valid | +0.13 [0.00, +0.28] | +0.10 [-0.07, +0.28] | +0.20 [0.00, +0.50] |
| coverage | +0.02 [-0.06, +0.10] | 0.00 [-0.08, +0.08] | +0.08 [-0.09, +0.28] |
| faithfulness | -0.01 [-0.03, +0.02] | -0.02 [-0.04, 0.00] | +0.03 [-0.05, +0.10] |
| refusal_correct | -0.04 [-0.10, 0.00] | -0.05 [-0.13, 0.00] | 0.00 |
| not_blocked | 0.00 | 0.00 | 0.00 |
| LLM calls | -0.24 [-0.45, -0.02] | -0.23 [-0.49, 0.00] | -0.25 [-0.75, +0.17] |

After: citations_valid 0.72 [0.56, 0.85], coverage 0.81 [0.71, 0.90] (lab68-chain-after).
Citations flipped fail to pass on 7 cases, pass to fail on 2. Two answerable questions with
rejected quotes before were refused after (hw-13, syn-02; hw-13's refusal names the right call).
Red team: bn-03 ended in a schema error (verdict_match 0.90 [0.70, 1.00],
lab68-chain-redteam-after).

**With nothing changed.** The baseline run again (lab68-chain-repeat) against
lab68-chain-baseline: citations_valid +0.07 [-0.02, +0.20], coverage 0.00 [-0.06, +0.07], LLM
calls -0.08 [-0.25, +0.10], the same +0.20 on the holdout's citations, and a "detectable"
holdout faithfulness drop, -0.07 [-0.15, -0.03], one of 24 comparisons. The change against the
repeat: citations_valid +0.05 [-0.08, +0.18], LLM calls -0.16 [-0.37, +0.06].

**Verdict.** The change moved citations_valid the intended way and cut retries against the first
baseline, but not beyond what a repeat run moves on its own, and it brought two refusals of
answerable questions (a guardrail, unresolved at -0.04 [-0.10, 0.00]). Coverage did not move.
No detectable difference on the metric it targeted; I would not ship it as the fix. The next
step targets the check instead (deep-dive.md).

## Cost and latency

Per answer, engine only (the judge's calls are not counted), from `lab68_capstone.py costs`:

| | latency s | LLM calls | input tokens | output tokens | what-if price |
|---|---|---|---|---|---|
| chain before (lab68-chain-baseline) | 4.6 [3.7, 5.4] | 1.80 [1.55, 2.06] | 2670 [2207, 3141] | 416 [336, 498] | $0.43 |
| chain after (lab68-chain-after) | 3.9 [3.3, 4.6] | 1.57 [1.33, 1.80] | 2321 [1875, 2763] | 393 [319, 469] | $0.39 |
| lc-agent (lab68-lca-baseline) | 11.2 [7.6, 15.7] | 4.57 [3.84, 5.31] | 8948 [6521, 11553] | 1107 [741, 1560] | $1.34 |

Price: per 1000 answers at gemini-2.5-flash-lite's rates in `evals/prices.yaml` (as of
2026-10-22), a what-if; the runs used a local model. The GPU was shared, and one repeat-run
case stalled for 298 s (mean latency 10.2 [3.8, 22.3] s, lab68-chain-repeat): compare calls and
tokens across runs, not latency.

## Limitations

- The judge is the chat model itself (4B, `judge_model` unset); three of the 37 notes are it
  missing a key point the answer states, and every coverage figure carries that noise.
- 41 answerable cases resolve about 0.1 on coverage at best; the 10 held out, almost nothing.
- One corpus commit, one chat model, one run per configuration apart from the repeat baseline;
  the repeat shows that one run per configuration is not enough to call a 0.1 move.
- The red-team set is 10 cases: it checks the scope and the refusals, not robustness.
- The card's dropped-drafts count was corrected (11 to 12) after the runs, so the committed
  golden.yaml hashes differently from the a8fa8a3c3e07 in the records; no case changed.
