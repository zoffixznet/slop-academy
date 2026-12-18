# Lab 25 solution notes: long context versus RAG inside an 8K window

Open this only after attempting [the lab](../25-long-context-versus-rag.md).

## Approach

Measure first. Loading every corpus page with `load_source()` and re-chunking it the way
ingest does gives 376 pages and 6551 chunks. At about four characters per token the median
page is 1,900 tokens, the 75th percentile 3,900, the 90th 7,100 and the largest (the agent
page of the PydanticAI docs) 25,500. A quarter of the pages are under 1,000 tokens. So inside an 8,192
token window, after the system prompt (about 400 tokens with the format hint), the question
and room for an answer and one retry, "whole document" means two or three typical pages, one
long one, or a slice of a very long one. It never means "the whole source".

The engine keeps retrieval as the selector, as the lab suggests, so the comparison isolates
context shape. It runs the usual hybrid search, takes the pages its top 5 hits come from in
the rank order of their best hit, reloads each page with `load_document()` and re-chunks it
with the store's settings, and sends whole pages until a token budget is spent. The chunks of
each page go into the prompt in reading order through the ordinary `format_context()`, so
every id the model can cite is in `run.retrieved` and the citation check and the output guard
need no change.

A page that does not fit the rest of the budget is cut by one of three policies (a window of
consecutive chunks grown around the page's best hit, the start of the page, or skip it and
try the next), and where the best page sits is a second knob (first, last next to the
question, or in the middle). Both are settings, so each variant is a named experiment with
the setting recorded in `experiment.json`. Every page's fate is a step on the run (`page
langchain/src/oss/langgraph/interrupts.mdx window 6/14 chunks ~5880t`), which is what the
per-case table of `./slop eval diff` shows when two runs took different paths.

The hybrid of the stretch goal is one more setting: send whole pages only when the hits sit
on at most two pages and those pages fit whole, and the plain top-5 chunks otherwise.

## The code

All of it is one new module, `src/slop_academy/engines/long_context.py`, a registry line, and
five settings. The snippets below are enough to rebuild it; the rest of the module is the
`answer()` loop copied from `chain` with the three changes shown further down.

`src/slop_academy/config.py`, next to `top_k`:

```python
long_context_tokens: int = Field(6000, ge=0)
long_context_cut: Literal["window", "end", "skip"] = "window"
long_context_order: Literal["rank", "reverse", "middle"] = "rank"
long_context_hybrid: bool = False
long_context_keep_hits: bool = False
```

Add the five names to `SETTING_KEYS` in `src/slop_academy/evals/experiments.py` (so `./slop eval
diff` lists them under "Settings that differ") and register the engine in
`src/slop_academy/engines/base.py`:

```python
"long-context": "slop_academy.engines.long_context:LongContextEngine",
```

Token estimates. The budget is in estimated tokens, so the estimate has to run high, never
low (see Measurement for the ratio this was checked against):

```python
DEFAULT_WINDOW = 8192   # num_ctx in the chat model's Modelfile; SLOP_NUM_CTX overrides it
CHARS_PER_TOKEN = 3.3
DOC_TAG_TOKENS = 30     # the <doc id=... source=... section=...> wrapper per chunk
ANSWER_RESERVE = 1200   # the answer, plus the rejected answer and feedback of one retry

def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)

def chunk_tokens(r: RetrievedChunk) -> int:
    return estimate_tokens(r.chunk.text) + DOC_TAG_TOKENS

@dataclass
class Page:
    source: str
    path: str
    chunks: list[RetrievedChunk]  # reading order
    best: int                     # index of the page's best-ranked hit
    whole: bool = True            # False: could not be reloaded, holds only its hits

    @property
    def tokens(self) -> int:
        return sum(chunk_tokens(r) for r in self.chunks)
```

From hits to pages. A hit whose id is not in the re-chunked page means the file changed
since ingest (the repository source is the one that drifts); the page then falls back to its
hits instead of sending text whose ids nothing else knows:

```python
def collect_pages(hits, load) -> list[Page]:
    by_page = {}
    for h in sorted(hits, key=lambda h: h.rank):
        by_page.setdefault((h.chunk.source, h.chunk.path), []).append(h)
    pages = []
    for (source, path), page_hits in by_page.items():
        chunks = load(source, path)
        ids = {c.id for c in chunks or []}
        if not chunks or any(h.chunk.id not in ids for h in page_hits):
            pages.append(Page(source, path, page_hits, best=0, whole=False))
            continue
        hit_by_id = {h.chunk.id: h for h in page_hits}
        page = [hit_by_id.get(c.id) or RetrievedChunk(chunk=c, score=0.0, rank=0) for c in chunks]
        best = next(i for i, r in enumerate(page) if r.chunk.id == page_hits[0].chunk.id)
        pages.append(Page(source, path, page, best))
    return pages
```

Filling the budget. Whole pages while they fit, then the cut policy for the first one that
does not; the window grows one chunk after, then one before, until the next would not fit:

```python
def window_around(page, budget):
    lo = hi = page.best
    used = chunk_tokens(page.chunks[page.best])
    if used > budget:
        return []
    grew = True
    while grew:
        grew = False
        for side in ("after", "before"):
            i = hi + 1 if side == "after" else lo - 1
            if 0 <= i < len(page.chunks) and used + chunk_tokens(page.chunks[i]) <= budget:
                used += chunk_tokens(page.chunks[i])
                hi, lo = (i, lo) if side == "after" else (hi, i)
                grew = True
    return page.chunks[lo : hi + 1]

def fit_pages(pages, budget, cut):
    kept, notes, left = [], [], budget
    for page in pages:
        size = page.tokens
        how = "full" if page.whole else "hits-only"
        if size <= left:
            piece = page.chunks
        elif cut == "window":
            piece, how = window_around(page, left), "window"
        elif cut == "end":
            piece, how = leading_chunks(page, left), "cut-end"   # the start, to the budget
        else:
            piece = []
        if not piece:
            notes.append(f"page {page.source}/{page.path} dropped ~{size}t")
            continue
        used = sum(chunk_tokens(r) for r in piece)
        left -= used
        kept.append(piece)
        notes.append(f"page {page.source}/{page.path} {how} ~{used}t")
    return kept, notes

def arrange(pieces, order):
    if order == "reverse":
        return pieces[::-1]
    if order == "middle" and len(pieces) > 2:
        rest = pieces[1:]
        mid = (len(rest) + 1) // 2
        return [*rest[:mid], pieces[0], *rest[mid:]]
    return pieces

def concentrated(pages, budget, most=2):   # the hybrid's test
    return 0 < len(pages) <= most and all(p.whole for p in pages) and (
        sum(p.tokens for p in pages) <= budget)
```

The engine subclasses `ChainEngine` for its model and its structured `generate` runnable, and
replaces the retrieval half of `answer()`. The page budget is clamped to what the window
leaves next to the system prompt, the question and the answer reserve, and keep-hits sets
aside room for the plain hits before the pages are fitted:

```python
class LongContextEngine(ChainEngine):
    name = "long-context"

    def __init__(self, rt, model=None):
        super().__init__(rt, model)
        self.manifest = load_manifest()
        self.window = self.settings.num_ctx or DEFAULT_WINDOW
        self._pages = {}

    def load_page(self, source, path):
        if (source, path) not in self._pages:
            doc = load_document(self.manifest, source, path, self.settings.corpus_dir)
            self._pages[source, path] = (
                chunk_document(doc, self.settings.chunk_size, self.settings.chunk_overlap)
                if doc else None)
        return self._pages[source, path]

    def page_budget(self, run, system):
        room = self.window - ANSWER_RESERVE - estimate_tokens(system + run.clean_question) - 20
        budget = max(0, min(self.settings.long_context_tokens, room))
        if budget < self.settings.long_context_tokens:
            run.step(f"budget {self.settings.long_context_tokens}->{budget}t")
        return budget

    def context_for(self, run, budget):
        run.step("retrieve")
        hits = run.set_retrieved(self.rt.retriever.search(run.clean_question))
        top_dense = run.top_dense
        run.step("load_pages")
        pages = collect_pages(hits, self.load_page)
        s = self.settings
        if s.long_context_hybrid and not concentrated(pages, budget):
            run.step(f"chunks: {len(pages)} pages ~{sum(p.tokens for p in pages)}t")
            return format_context(run.retrieved)
        reserve = sum(chunk_tokens(h) for h in hits) if s.long_context_keep_hits else 0
        pieces, notes = fit_pages(pages, max(budget - reserve, 0), s.long_context_cut)
        for note in notes:
            run.step(note)
        chunks = [r for piece in arrange(pieces, s.long_context_order) for r in piece]
        if s.long_context_keep_hits:
            sent = {r.chunk.id for r in chunks}
            extra = [h for h in hits if h.chunk.id not in sent]
            if extra:
                run.step(f"plus {len(extra)} hits ~{sum(chunk_tokens(h) for h in extra)}t")
                chunks += extra
        run.set_retrieved([r.model_copy(update={"rank": i}) for i, r in enumerate(chunks, 1)])
        run.top_dense = top_dense
        return format_context(run.retrieved)
```

The first `set_retrieved()` call fixes `first_retrieval`, so `hit@5`, `recall@5` and MRR
score the plain search exactly as for `chain`; the second one runs the context guard over
every page chunk (a whole page can carry an injection the top 5 did not) and becomes what
citations are checked against. Restoring `top_dense` afterwards matters, see Gotchas.

`answer()` is `chain`'s loop with three changes. The retry sends back only the latest
attempt and its feedback instead of accumulating them; each call's own token count is checked
against the window; and a prompt the server refuses as too long becomes a reported failure
(or keeps the previous answer, on a retry) instead of an exception:

```python
def context_overflow(exc) -> bool:
    text = str(exc).lower()   # Ollama: "... exceeds the available context size"
    return "context" in text and ("exceed" in text or "maximum context length" in text)

try:
    out = self.generate.invoke({**inputs, "feedback": feedback})
except Exception as exc:
    if not context_overflow(exc):
        raise
    run.step("window_exceeded")
    if parsed is not None:   # a retry did not fit: keep the answer we have
        break
    return run.failed(f"prompt exceeds the {self.window}-token window: {exc}")
tokens_in, tokens_out = usage_from_langchain(out.get("raw"))
run.usage.add_tokens(tokens_in, tokens_out)
if tokens_in is not None and tokens_in + (tokens_out or 0) >= self.window:
    run.step(f"window_full {tokens_in}+{tokens_out or 0}t")
...
feedback = [raw_as_ai_message, HumanMessage(content=retry_feedback(problems))]
```

Tests (`tests/test_engine_long_context.py`, fixture corpus and the fake chat model): the
engine sends the top page whole in reading order and accepts a citation of a chunk that
retrieval never ranked; `first_retrieval` stays the plain hits; a 1-token budget with `skip`
drops every page and the answer is refused for its citation, not by the empty-retrieval
floor; a fake usage of 8100+92 tokens records `window_full`; the third call of a double
retry carries one previous AI message, not two; and unit tests for `collect_pages` (rank
order, kept scores, the hits-only fallback), each cut policy, a window at the end of a page,
`arrange` and `concentrated`, plus the hybrid sending pages when they fit and chunks when the
budget is too small. Four more cover the edge: a 100,000-token budget is clamped to what the
window leaves (and to less with `num_ctx=2048`); a fake model that raises the server's
"exceeds the available context size" error on the first call gives a run with status `error`
and the message, and on a retry keeps the first answer for the output guard to judge; and
with a budget only the hits fit in, keep-hits sends exactly the hits, as chunks.

## Measurement

### What the server does at the edge

Before any eval, the window itself. Sample pages of every source sent alone, with Ollama's
own `prompt_eval_count` as the ruler, came out at 3.95 to 4.5 characters per token (the
PydanticAI pages and the field guide are the most code-heavy, at 3.95). The engine's 3.3 is
deliberately pessimistic: a budget of 6,000 estimated tokens put 5,250 real tokens in the
first prompt, system prompt and question included.

Then a fact at the start of a long prompt and the question at its end, growing the middle:

| prompt sent | `prompt_eval_count` | result |
|---|---|---|
| 32,125 chars | 7,479 | correct answer |
| 34,000 chars | 7,924 | correct answer |
| 36,000 chars | (8,355 counted) | HTTP 400 `exceed_context_size_error` |
| 60,000 chars | (13,458 counted) | HTTP 400 |
| 31,000 chars, 1,500 tokens asked for | 7,204 | 1,500 tokens generated, `done_reason: length` |
| 33,500 chars, 1,500 tokens asked for | 7,791 | 1,500 tokens generated |

So the current Ollama runner does not truncate a prompt that is too long; it refuses it, and
through `langchain-ollama` that surfaces as `ollama.ResponseError` (status 400), which the
app's error translation does not map. The silent failure is the other one: a prompt that
fits but leaves too little room lets generation run past the end of the window (7,791 +
1,500 = 9,291 of 8,192), and the server makes room by dropping the start of the context
without telling anyone. With `num_predict` at 2,048, that is the case the engine has to know
about, and the reason it checks `input_tokens + output_tokens` against the window on every
call.

### The three comparisons

`chain` against `long-context` with its defaults (6,000 estimated tokens of pages, window
cut, best page first), same commit, same local model as generator and judge, paired by case
id with `./slop eval diff`:

| dataset | metric | chain | long-context | difference (B minus A) |
|---|---|---|---|---|
| golden, first 40 | coverage | 0.58 | 0.74 | +0.17 [+0.03, +0.30], better |
| | faithfulness | 0.77 | 0.86 | +0.09 [+0.01, +0.18], better |
| | citations valid | 0.67 | 0.58 | -0.09 [-0.33, +0.15], no detectable difference |
| | refusal correct | 0.97 | 0.93 | -0.05 [-0.12, +0.00], no detectable difference |
| coverage (6) | coverage | 0.53 | 0.63 | +0.11 [-0.06, +0.27], no detectable difference |
| | faithfulness | 0.62 | 0.67 | +0.04 [+0.00, +0.12], no detectable difference |
| | citations valid | 0.67 | 0.50 | -0.17 [-0.67, +0.33], no detectable difference |
| golden-hard `hm-*` (15) | coverage | 0.54 | 0.46 | -0.08 [-0.35, +0.19], no detectable difference |
| | faithfulness | 0.69 | 0.67 | -0.02 [-0.19, +0.15], no detectable difference |
| | citations valid | 0.69 | 1.00 | +0.31 [+0.08, +0.62], better |

`hit@5`, `recall@5` and MRR are identical in every pair (difference exactly 0): both engines
score the same first retrieval, which is the point of the two `set_retrieved()` calls. The
quality rows are judged on the cases both runs answered (33 of 40 on golden), as `./slop eval
diff` reports them.

The cost line, from the report rows (input tokens as the server counted them, summed over
retries; latency with its interval):

| dataset | engine | input tokens per question | per call | mean latency s |
|---|---|---|---|---|
| golden 40 | chain | 2,944 | 1,615 | 4.76 [3.73, 6.01] |
| | long-context | 10,700 | 5,416 | 7.46 [6.37, 8.62] |
| coverage 6 | chain | 4,299 | 1,809 | 7.60 [6.04, 9.12] |
| | long-context | 11,686 | 5,205 | 12.51 [7.58, 18.15] |
| hm 15 | chain | 3,692 | 1,915 | 8.24 [3.65, 16.14] |
| | long-context | 9,142 | 5,394 | 6.64 [5.69, 7.59] |

Whole pages cost 2.5 to 3.6 times the input tokens and, on golden, +2.70 s [+1.09, +4.26] per
question. No call of the default configuration reached the window: the largest single prompt
was 6,219 tokens, and no run recorded `window_full`.

Reading the rows: on single-topic questions (golden) the neighbouring sections of the page
that holds the answer are what the judge's key points ask for, and coverage rises by about a
sixth; faithfulness rises with it because the extra text is the right text. Citations do not
improve, and they are the noisiest row (see the noise floor below): with 15 to 25 chunks to
choose ids from, the 4B model still paraphrases a quote instead of copying it (every
citation failure in both runs is "quote not found verbatim in the cited chunk"). On the multi-hop
set the picture flips. Its answers need two chunks, often from different pages, and the
budget holds about 1.7 pages: 29 pages were dropped across 15 cases and the best page itself
was cut to a window in 9 of them. Coverage drops (not significantly), while citation validity
rises, plausibly because the model sees fewer, longer, more coherent passages and copies from
them more reliably; neither multi-hop result survived a rerun on a later index (see "Keep
the hits as well as the pages" below), so treat both as noise until shown otherwise. The coverage set is six questions; nothing on it is distinguishable at that size.

A second run of the default configuration on the final commit, paired with the first,
moved nothing: coverage -0.02 [-0.10, +0.05], faithfulness -0.02 [-0.06, +0.01],
citations +0.03 [-0.09, +0.18] (n = 32 to 33). Paired with `chain` it reproduces the main
result: coverage +0.15 [+0.02, +0.30], better; faithfulness +0.07 [-0.01, +0.16], which this
time does not clear zero; latency +2.61 s [+1.04, +4.12], worse. The coverage gain is real; the
faithfulness gain is at the edge of what 40 questions can show.

### Variants

All paired against the default `long-context` run on the same cases:

| variant | dataset | coverage | other rows that moved |
|---|---|---|---|
| best page last (`reverse`) | golden 40 | +0.02 [-0.04, +0.11] | none |
| best page in the middle | golden 40 | +0.01 [+0.00, +0.03] | citations +0.12 [+0.00, +0.27] |
| best page last | hm 15 | -0.02 [-0.10, +0.06] | none |
| best page in the middle | hm 15 | +0.00 [-0.07, +0.07] | citations -0.27 [-0.53, -0.07], latency +1.03 s |
| cut at the end | golden 40 | -0.01 [-0.11, +0.10] | refusal correct -0.12 [-0.25, +0.00] |
| skip a page that does not fit | golden 40 | -0.18 [-0.35, -0.02], worse | latency -2.38 s [-3.76, -0.98] |
| 9,000 estimated tokens, no clamp | golden 40 | -0.07 [-0.14, +0.00] on 14 judged | schema valid -0.20 [-0.33, -0.07]: 8 crashes |

Position does nothing measurable here, and that is mostly because there is little to
position: the budget holds three pieces in 5 of 40 golden cases and 3 of 15 multi-hop cases,
so "middle" equals "first" for everything else. Which also makes the "middle" runs a free
estimate of the noise floor: a configuration that differs on 5 of 40 cases moved
`citations_valid` by +0.12 on golden and -0.27 on hm. That row swings by a tenth or more
between repeated runs of the same engine at temperature 0.1, so no citation difference in
this lab means much below about 0.15. Lost-in-the-middle needs many pieces and a longer
window to show up.

Skipping a page that does not fit is clearly worse: half of the best pages are larger than
the budget, so skipping throws away the page that held the answer and sends the next page
instead. Cutting at the end keeps coverage but loses the answer's section on long pages often
enough that refusals go wrong more often (-0.12, borderline). The window around the best hit
is the right cut.

The 9,000-token run is the edge of the window on purpose (about 7,300 real tokens of
pages). Eight of 40 cases crashed with the server's 400 (prompts of 8,296 to 8,794 tokens: a
code-heavy page set where the estimate ran low, or a retry carrying the rejected answer
back), and 13 more recorded `window_full`: prompt and answer together passed 8,192, which,
going by the probe above, means the server dropped the start of the context while the answer
was being written. Its coverage of 0.80 looks like the best number in the lab and is
computed on 14 judged cases: the crashes left the denominator, which is exactly how a broken
engine looks good in a summary table.

The same 9,000 asked for after the clamp went in (`budget 9000->6685t` or close to it on
every case) is the check that the clamp works: no case crashed and none recorded
`window_full`, against 8 crashes in the unclamped run. Paired with it, `schema_valid` rose by
+0.20 [+0.07, +0.33] and `refusal_correct` by +0.12 [+0.03, +0.25]; coverage did not move
(+0.05 [-0.05, +0.14]). The largest prompt per call was 6,906 tokens, so a request that asks
for more than the window holds now gets what the window holds and says so on the run.

### Keep the hits as well as the pages

Whole pages cut to a window around the best hit leave out the hits on every other page, and
the multi-hop questions need exactly those. `long_context_keep_hits` sets aside room for
the top 5 as chunks and sends any hit no page brought in after the pages. It fired on 32 of
40 golden cases, adding 2.5 hits (about 790 estimated tokens) on average, paid for with that
much less page.

The shared index had been re-ingested between the first runs and this one (a new
field-guide page now ranks for one golden question, and multi-hop MRR moved by -0.14), so the
keep-hits runs are paired with `pages` and `chain` runs made the same day, after checking
that `hit@5` and `recall@5` differ by exactly 0 and MRR by at most 0.01 in every pair:

| pair | dataset | coverage | faithfulness | citations valid |
|---|---|---|---|---|
| `chain` vs pages | golden 40 | +0.16 [+0.07, +0.27], better | +0.12 [+0.05, +0.20], better | -0.06 [-0.27, +0.15] |
| pages vs keep-hits | golden 40 | -0.02 [-0.12, +0.09] | +0.02 [-0.04, +0.07] | -0.15 [-0.32, +0.03] |
| `chain` vs keep-hits | golden 40 | +0.14 [+0.03, +0.25], better | +0.13 [+0.06, +0.20], better | -0.21 [-0.38, -0.03], worse |
| `chain` vs pages | hm 15 | +0.05 [-0.07, +0.18] | +0.08 [-0.03, +0.22] | +0.00 [-0.27, +0.27] |
| pages vs keep-hits | hm 15 | +0.00 [-0.15, +0.13] | +0.02 [-0.12, +0.13] | -0.13 [-0.40, +0.20] |
| `chain` vs keep-hits | hm 15 | +0.08 [-0.08, +0.21] | +0.10 [+0.00, +0.19] | -0.13 [-0.40, +0.13] |

The first row is the main result again on the new index, a third time: whole pages beat the
plain chunks on coverage and faithfulness, at 11,055 against 2,990 input tokens per question
and +3.56 s [+2.25, +4.99]. Keep-hits changes nothing measurable on golden, where the answer
sits on one page and the extra hits are mostly from pages that do not hold it; its citation
row is the weakest of the lab against `chain`, consistent with the earlier reading that more
pieces from more places make the 4B model quote less exactly.

On the multi-hop set keep-hits fired on 11 of 15 cases with 3 hits (about 1,000 estimated
tokens) each, and still moved nothing: coverage +0.00 [-0.15, +0.13] against plain pages.
The second source the question needs is usually among the hits it adds, but the 4B model
answers from the long coherent passage in front of it and leaves the stray chunk at the end
alone. Against `chain` it is the best multi-hop configuration of the lab on paper (coverage
+0.08, faithfulness +0.10 [+0.00, +0.19], right at the edge), and no row clears zero at
n = 15. Its latency was higher than plain pages on both sets (+2.20 s [+0.83, +3.67] on hm),
with fewer input tokens per call (4,365 against 4,607), so that difference is more likely the
hours between the runs on a shared GPU than the engine; repeat both back to back before
believing it.

The multi-hop rows also say something about the first comparison. On the new index, pages
against `chain` on hm is coverage +0.05 and citations +0.00 [-0.27, +0.27]; on the old index
it was coverage -0.08 and citations +0.31 [+0.08, +0.62], "better". Neither multi-hop result
reproduced across a re-ingest and a day, which is what the noise floor below predicts for 15
cases, and the honest reading of the multi-hop set is "no detectable difference either way".

### When long context, when RAG

At an 8K window, choose whole pages when the question lives on one page and the retriever
finds that page: the neighbouring sections are what a complete answer needs, coverage rises
by about a sixth, and the price is three times the input tokens and three seconds or so per
question. Choose RAG when the answer is spread over several pages (the budget holds fewer
than two pages, so whole pages crowd out the second source a multi-hop question needs and
buy nothing measurable there), when latency or tokens matter more than completeness, and
whenever the page that holds the answer is much larger than the window, since a window cut
of a long page is just a bigger chunk. At 128K the trade-off changes shape rather than
direction: every page of the top hits fits whole, so whatever the multi-hop set loses here to
the budget should come back, and the cut policy stops mattering. What remains is cost (tens
of thousands of input tokens per question instead of three thousand), latency, and position
effects with a dozen pieces instead of two. Long context at 128K is the choice for questions
about a few known documents read end to end; RAG stays the choice for a corpus far larger
than any window, and as the selector in front of either.

## Gotchas

- The prompt that is too long is not the dangerous one. Ollama refuses it with a 400 that
  `translate_errors()` does not recognise, so the eval marks the case `crashed` and it leaves
  every quality denominator. The dangerous one fits, and then the answer runs past the window
  and the server quietly drops the start of the context. Only `input_tokens +
  output_tokens >= num_ctx` on the response shows it.
- Retries grow the prompt. `chain` sends back every rejected answer with its feedback; at
  about 500 tokens per answer, two retries add over 1,000 tokens to a prompt that was sized to
  fill the window. The engine sends back only the latest attempt and keeps 1,200 tokens free
  for it, and the budget is clamped to what the window leaves (`budget 9000->6448t` on the
  run when it bites).
- The 0.5 empty-retrieval floor in the output guard reads `run.top_dense`, which
  `set_retrieved()` recomputes from whatever it is given. Page chunks that were not hits
  have no dense score, so a page cut away from its hit would set it to 0 and every answer
  would be refused as "nothing relevant found". Save it after the first call and restore it
  after the second.
- Chunk overlap is paid twice. Re-chunking a page gives back the stored chunks, including
  the 150 characters each one shares with the next, so about a tenth of a whole page's tokens
  are repeats. Stripping the overlap from the text sent would save them, but the quotes are
  checked against the stored chunk text, so only strip what is shown, never the chunk.
- The index drifts from the files. The repository source is re-read from the working tree,
  and any file edited since the last ingest re-chunks to different ids. `collect_pages()`
  checks that each hit is in its page's chunks and falls back to the hits when it is not
  (`hits-only` in the trace; one case in 40 on golden).
- A hybrid that waits for concentration almost never fires at this size. The top 5 sit on
  one or two pages in 10 of 40 golden cases, and in every one of those the pages together
  are larger than the budget, so `long_context_hybrid` sent the plain chunks for all 40
  golden and all 15 multi-hop cases, and pages for 2 of the 6 coverage cases. Paired with
  `chain` it shows no difference on golden (coverage +0.01 [-0.05, +0.07]) or coverage
  (+0.00), which is the "keeps the wins of RAG" half of the stretch goal and none of the
  other half.
- Identical prompts still produce a significant-looking difference. On the multi-hop set
  the hybrid's first prompt was `chain`'s for every case, and `./slop eval diff` still said
  "B worse by 0.12 [-0.23, -0.02]" on coverage. Fifteen cases, a sampling temperature of
  0.1, retries that diverge and a judge that scores a reworded answer differently are enough
  to push a paired interval off zero. At n = 15, one excluded zero in a dozen rows is what
  chance alone produces; repeat the run before believing it.
- Pair runs made on the same index. A re-ingest between two runs (new corpus pages,
  re-chunked files) changes the first retrieval under both engines, and a paired diff cannot
  tell that apart from the change being measured: between the first runs of this lab and the
  keep-hits runs, multi-hop MRR moved by -0.14 with no code change. Two engines that share
  retrieval should show `hit@5` and `recall@5` differing by exactly 0 (MRR by no more than a
  near-tie swapping two ranks); check that before reading the other rows, and rerun the
  baseline when it does not hold.
- Unanswered cases leave the quality rows. A case that crashed, was refused or failed the
  schema has no coverage or faithfulness score, so the judged rows of a pair are computed
  on the cases both runs answered (33 of 40 on golden for the default pair). Quote the `n`
  from the diff with every number.

## What to try next

- The stretch goal's second half needs a cloud key: `long-context` against `chain` with a
  long-window model (lab 17), `SLOP_NUM_CTX` raised to match and `SLOP_LONG_CONTEXT_TOKENS`
  at 60,000. At that size every page of the top 5 fits whole, the cut policy stops mattering,
  and the multi-hop set is the one to watch: at 8K the budget holds under two pages,
  so it cannot show what whole pages do for questions that need two of them. Position should start to matter too, with a dozen pieces instead of two.
- A looser hybrid test. Concentration on two pages almost never held with pages this size;
  "the best page fits whole, else chunks" or "the top 3 hits share a page" would fire on more
  cases and is the hybrid worth measuring.
- Strip the chunk overlap from the text shown (not from the chunks the quotes are checked
  against) and spend the tenth of the budget it frees on more page.
- Count tokens with the model's own tokenizer instead of characters over 3.3. The estimate
  runs 15 to 25 percent high; a real count from the model's tokenizer, done before the
  call, would let the budget grow by a page fragment without the crashes of the 9,000 run.
- Run the pairs on the whole golden set instead of the first 40 before trusting any
  citation row: that row moves by a tenth between identical runs.

## Changelog

- 2026-10-24: `golden-hard` now runs inside a retrieval scope (see
  `docs/evals/dataset-changelog.md`). The golden-hard runs here searched the whole index, so a
  re-run gives different absolute numbers; the paired differences within each run pair stand.
