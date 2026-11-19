# Deep dive: a cited answer assistant for the HTTPX docs (ten minutes)

Every figure here is in report.md with the experiment it came from.

## 1. The user and the bar (1 min)

- A Python developer moving from requests, or adding HTTPX to an async service, looking up one
  specific thing: a timeout, a proxy, a certificate, a test transport.
- Primary metric: coverage of the key points on answerable cases, target 0.70. Guardrails:
  refusal_correct 0.90, citations_valid, faithfulness, not_blocked 1.0.
- Why coverage: the user needs the call and its arguments. Why citations as a guardrail: they
  paste the code, and the quote is how they check it came from the page.

## 2. Corpus and scope (1 min)

- HTTPX docs pinned to a commit, BSD-3-Clause, 21 pages, 208 chunks. Small enough to grade by
  hand; the same words (client, timeout, transport, proxy) on half the pages.
- The built-in topic guard blocks every HTTPX question. A scope file of HTTP terms; the first
  version blocked two of my own benign questions ("timing out", "a JSON body in a POST"), which
  the guards-only run caught in a second, before any golden run.

## 3. The eval set and why to trust it (2 min)

- 51 golden cases: 25 hand-written from tasks, 16 reviewed drafts out of 30, 10 unanswerable
  and on topic. 10 red-team cases. A quarter held out before the first run.
- What review caught in the drafts: 12 duplicates of hand-written cases, one with wrong key
  points, one written from a page that contradicts another page (the quickstart says HTTPX
  guesses a missing charset, text-encodings.md says it assumes utf-8).
- Drafted against hand-written: drafts reuse more of their chunk's words and retrieve at least
  as well, but at 16 and 25 cases neither gap is resolved. Retrieval is near its ceiling on
  this corpus, so the eval set says little about retrieval either way.

## 4. Baselines (1 min)

- chain and lc-agent: coverage above the target, no detectable difference between them; the
  agent costs about 2.5 times the latency and LLM calls.
- The surprise: citations_valid near 0.6 for both. Every other guardrail fine.

## 5. Error analysis (2 min)

- 33 failing case-runs on dev cases (18 chain, 15 lc-agent), 37 notes, eight categories.
  Rejected quotes are 24 of the notes.
- The mechanism: the run record only keeps the blanked quote, so I reran the failures with the
  check logged. The model quotes a sentence together with the code block under it, skipping
  the fence's language tag, or stitches two spans with "...". HTTPX puts a code block under
  nearly every sentence that introduces one. Not an HTTPX problem only: the course's own chain
  baseline is at 0.76 on its 258-case golden set and 0.59 on a 40-case subset
  (evals/baseline.json). HTTPX sits at the low end, so its layout makes the habit more
  frequent; it does not create it.
- Each rejected quote also costs up to two retries that return the same quote.

## 6. The change and what it did (2 min)

- One change: the answer prompt's quoting rule, one sentence of prose and no code. An added
  rule (draft A) was ignored; replacing the rule did better on eight dev cases.
- Against the baseline: citations_valid +0.13 [0.00, +0.28], LLM calls -0.24 [-0.45, -0.02],
  coverage +0.02 [-0.06, +0.10]. Looks like a win.
- Then the repeat: the baseline run again with nothing changed moved citations_valid +0.07
  [-0.02, +0.20], and produced a "detectable" faithfulness drop on the holdout. Against the
  repeat the change is +0.05 [-0.08, +0.18]. Two answerable questions were refused only after
  the change. So: no detectable difference beyond run-to-run noise, a guardrail moving the
  wrong way, and I did not ship it. The repeat run was the most useful run of the project.

## 7. What I would do next, and why that first (1 min)

- Next: make the citation check read a code fence's language tag as markup, as it already
  reads backticks, emphasis and links. Why first: several rejected quotes are verbatim in the
  rendered page and only skip the tag; there the check is stricter than the user reading it. It is a code change that
  affects every engine, so it gets its own test and its own paired run.
- How to measure it: lab68-chain-checker against the same prompt, citations_valid paired on
  all answerable cases, with the guardrails and coverage unchanged; and a hand check of 20
  accepted quotes that each one is findable in the rendered page, so the check did not just
  get looser.
- After that: a stronger judge or a hand-graded subset of 20, because three of the failures I
  read were the judge misreading the answer, and every coverage figure above rests on it.
