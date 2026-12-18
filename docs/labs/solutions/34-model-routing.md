# Lab 34 solution notes: model routing between a small and a large model

Open this only after attempting [the lab](../34-model-routing.md).

## Approach

Two instances of `chain`, one per model, behind a `router` engine that picks one per
question. `chain` because it never asks the model to call tools, which a 1.7B model does
badly (lab 26). The small side is Qwen3 1.7B (Q4_K_M, about 1.4 GB on disk, 2.1 GB loaded with
an 8k context) with thinking turned off the same way `llm.py` does it for every Qwen3 tag; the
large side is the default 4B instruct model (3.6 GB loaded). The two do not fit next to each
other plus the embedder in a 5 GB budget, so the router owns a `ModelSwapper` that unloads the
other model, waits until `/api/ps` no longer lists it, loads the next one with an empty
generate request, and checks the loaded total against `SLOP_VRAM_BUDGET_MB` after every load.
The judge is the default model too, so a judged run with the small model needs the same
swapping between the answer and the judge: an eval case hook (`SLOP_SWAP_MODELS=1`) loads the
judge after each answer and puts the answering model back before the next case, outside the
case's measured latency.

Two routing modes:

- `difficulty`, decided before answering from signals that exist without a model: two or more
  frameworks named, comparison wording, retrieval spread over three or more sources, a long
  question. Weighted into a 0 to 1 score; at or above `SLOP_ROUTER_THRESHOLD` (0.5) the
  question goes to the large model.
- `cascade`: the small model answers first; a refusal, an error, a citation retry or an output
  guard warning sends the question to the large model, and the usage of both answers is
  summed into the result. `SLOP_ROUTER_ESCALATE` picks which of those four reasons count.

## The code

`src/slop_academy/engines/router.py`, the signals and the rule:

```python
FRAMEWORKS = {name: re.compile(p, re.IGNORECASE) for name, p in {
    "langgraph": r"\blang\s?graph\b", "langchain": r"\blang\s?chain\b",
    "pydantic-ai": r"\bpydantic[\s-]?ai\b", "adk": r"\b(google\s+)?adk\b|agent development kit",
    "litellm": r"\blite\s?llm\b", "qdrant": r"\bqdrant\b", "pydantic-evals": r"\bpydantic[\s-]?evals\b",
}.items()}
COMPARISON = re.compile(
    r"\b(differ\w*|difference\w*|compar\w*|versus|vs\.?|whereas|contrast\w*|both|each)\b", re.IGNORECASE)

@dataclass
class Signals:
    words: int; frameworks: int; comparison: bool
    top_dense: float; gap: float; sources: int; documents: int

def signals(question, hits):
    fused = [h.score for h in hits]
    return Signals(
        words=len(question.split()),
        frameworks=sum(1 for p in FRAMEWORKS.values() if p.search(question)),
        comparison=bool(COMPARISON.search(question)),
        top_dense=max((h.dense_score or 0.0 for h in hits), default=0.0),
        gap=(fused[0] - fused[1]) if len(fused) > 1 else 0.0,
        sources=len({h.chunk.source for h in hits}),
        documents=len({(h.chunk.source, h.chunk.path) for h in hits}),
    )

def difficulty(s):
    score = 0.0
    if s.frameworks >= 2: score += 0.5
    if s.comparison: score += 0.3
    if s.sources >= 3: score += 0.2
    if s.words >= 30: score += 0.2
    return min(score, 1.0)

ESCALATE_REASONS = ("refused", "error", "retried", "output_guard")

def weak_answer(result, reasons=ESCALATE_REASONS):
    allowed = set(reasons)
    found = []
    if result.status in ("refused", "error"):
        found.append(result.status)
    if result.usage.retries:
        found.append("retried")
    if any(v.stage == "output" and v.status != "pass" for v in result.verdicts):
        found.append("output_guard")
    return next((r for r in found if r in allowed), None)
```

The engine builds one inner engine per side from a copy of the runtime with a different
`chat_model`, and records the route and every swap in `trace`:

```python
class RouterEngine(Engine):
    name = "router"

    @classmethod
    def missing_config(cls, settings):
        if not settings.router_small_model:
            return "the router needs a small model (SLOP_ROUTER_SMALL_MODEL)"
        if settings.router_engine == cls.name:
            return "the router cannot route to itself; set SLOP_ROUTER_ENGINE to another engine"
        return None

    def __init__(self, rt, model=None):
        super().__init__(rt, model)
        s = self.settings
        if problem := self.missing_config(s):
            raise ConfigError(problem)
        self.specs = {"small": s.router_small_model, "large": s.router_large_model or s.chat_model}
        injected = model if isinstance(model, dict) else {}  # tests: one fake model per side
        self.engines = {}
        for size, spec in self.specs.items():
            side = dataclasses.replace(rt, settings=s.model_copy(update={"chat_model": spec}))
            self.engines[size] = build_engine(s.router_engine, side, model=injected.get(size))
        self.swapper = ModelSwapper.from_settings(s, list(self.specs.values()))
        self.resident = None  # what the eval hook puts back after the judge

    def tag(self, size):
        provider, _, name = self.specs[size].partition(":")
        return self.settings.ollama_tag(name) if provider == "ollama" else None

    def route(self, question):
        score = difficulty(signals(question, self.rt.retriever.search(question)))
        return ("large" if score >= self.settings.router_threshold else "small"), score

    def _run(self, size, question, trace):
        trace.append(f"route:{size}")
        if (tag := self.tag(size)) is not None:
            if self.swapper.use(tag):
                trace.append("swap")
            self.resident = tag
        result = self.engines[size].answer(question)
        trace.extend(result.trace)
        return result

    def answer(self, question):
        started = time.perf_counter()
        trace = []
        if self.settings.router_mode == "cascade":
            first = self._run("small", question, trace)
            escalate = self.settings.router_escalate.split(",")
            reason = weak_answer(first, escalate) if first.status != "blocked" else None
            if reason is None:
                return self._result(first, [first], trace, started)
            trace.append(f"escalate:{reason}")
            final = self._run("large", question, trace)
            return self._result(final, [first, final], trace, started)
        size, _ = self.route(question)
        result = self._run(size, question, trace)
        return self._result(result, [result], trace, started)

    def _result(self, final, parts, trace, started):
        return final.model_copy(update={
            "engine": self.name, "trace": trace,
            "usage": _merge_usage([p.usage for p in parts], time.perf_counter() - started),
        })
```

`_merge_usage()` sums calls, tool calls, retries and tokens over every answer the router paid
for and keeps the largest single prompt; the latency is the router's own wall clock, swaps
included. The inner engine's `model` stays on the result, so the summary's `models` counts show
the split. Register it in `REGISTRY` in `engines/base.py` (see the gotcha about where).

`src/slop_academy/vram.py`, the swap that keeps one chat model resident:

```python
class ModelSwapper:
    @classmethod
    def from_settings(cls, settings, models):
        specs = [m for m in [*models, settings.chat_model, settings.judge_model] if m]
        managed = [settings.ollama_tag(m.partition(":")[2]) for m in specs if m.startswith("ollama:")]
        keep = []
        if settings.embed_provider == "ollama":
            keep.append(settings.ollama_tag(settings.embed_model))
        if settings.guard_classifier:
            keep.append(settings.ollama_tag(settings.guard_model))
        return cls(OllamaClient(settings.ollama_base_url), settings.vram_budget_mb,
                   managed=managed, keep=keep, keep_alive=settings.ollama_keep_alive)

    def use(self, tag):
        target = _norm(tag)
        self.managed.add(target)
        loaded = self._loaded()
        others = [n for n in loaded if n in self.managed and n != target]
        for name in others:
            self.client.unload(name)              # keep_alive: 0
        deadline = time.monotonic() + self.settle_s
        while others and time.monotonic() < deadline:
            loaded = self._loaded()
            if not any(n in loaded for n in others):
                break
            time.sleep(0.2)
        if target in loaded:
            self.check(loaded)
            return False
        started = time.perf_counter()
        self.client.load(tag, keep_alive=self.keep_alive)   # empty /api/generate
        self.loads += 1
        self.load_s += time.perf_counter() - started
        self.check()                              # raises VramBudgetExceeded over the budget
        return True

    def check(self, loaded=None):
        loaded = self._loaded() if loaded is None else loaded
        ours = self.managed | self.keep
        total = sum(m.get("size_vram", 0) for n, m in loaded.items() if n in ours) / MB
        self.peak_mb = max(self.peak_mb, total)
        if total > self.budget_mb:
            raise VramBudgetExceeded(f"{total:.0f} MB of VRAM in use, over the {self.budget_mb} MB budget")
        return total
```

Models the app does not manage (someone else's model on the same server) are neither unloaded
nor counted. `OllamaClient.load()` in `ollama_api.py` is the mirror of `unload()`: a
`/api/generate` request with only `model` and `keep_alive`.

`src/slop_academy/evals/runner.py`, the case hook behind `SLOP_SWAP_MODELS`:

```python
class ModelSwapHook:
    def __init__(self, rt, engine, judged, inner=None):
        s = rt.settings
        self.engine, self.inner = engine, inner
        self.swapper = getattr(engine, "swapper", None) or ModelSwapper.from_settings(s, [])
        self.chat = s.ollama_tag(s.chat.name) if s.chat.provider == "ollama" else None
        self.judge = s.ollama_tag(s.judge.name) if judged and s.judge.provider == "ollama" else None

    def before_case(self, case_id, question):
        tag = self.engine.resident if hasattr(self.engine, "resident") else self.chat
        if tag:
            self.swapper.use(tag)
        if self.inner is not None:
            self.inner.before_case(case_id, question)

    def after_case(self, case_id, result):
        if self.inner is not None:
            self.inner.after_case(case_id, result)
        if self.judge:
            self.swapper.use(self.judge)

# in run_eval(), after the judge is chosen:
if rt.settings.swap_models:
    case_hook = ModelSwapHook(rt, engine, judged=judge is not None, inner=case_hook)
```

Settings (`config.py`, and the router ones in `SETTING_KEYS` in
`src/slop_academy/evals/experiments.py` so the experiment record names them):

```python
router_small_model: str = ""
router_large_model: str = ""          # empty means chat_model
router_mode: Literal["difficulty", "cascade"] = "difficulty"
router_engine: str = "chain"
router_threshold: float = 0.5
router_escalate: str = "refused,error,retried,output_guard"   # validated against the four names
swap_models: bool = False
```

`Engine.missing_config()` (a classmethod returning None by default) lets `./slop compare` skip the
router when no small model is set instead of failing the whole comparison.

`ollama/optional/slop-qwen3-1.7b.Modelfile`, created by hand with `ollama create`. It sits in a
subdirectory because `make models` builds every `ollama/*.Modelfile` and
`test_derived_tag_bases_match_the_modelfiles` requires each of those to have a
`DERIVED_TAG_BASES` entry. `chain` sends `think: false` itself and never needs the PydanticAI
profile that entry provides; with `SLOP_ROUTER_ENGINE=pydantic-ai` the small tag would need it.

```
FROM qwen3:1.7b
PARAMETER num_ctx 8192
PARAMETER num_gpu 99
```

Tests (`tests/test_router.py`): two `FakeStructuredChat` models behind the two sides, a lookup
that stays small and a comparison that goes large (and the same side twice loads nothing), the
threshold moving the split, a cascade that keeps a good small answer, one that escalates a
refusal and sums both answers' usage, one that escalates after a citation retry and one that
keeps the retried answer when `router_escalate` leaves retries out; the swapper against a fake
`/api/ps` (unloads before loading, ignores unmanaged models, raises over the budget); the eval
hook putting the answering model back and loading the judge.

## Measurement

All runs: `golden-hard` (63 cases: 20 `hx-` comparisons, 15 `hm-` multi-hop, 16 `hr-`
repository, 12 `hn-` should-refuse), `chain` inside the router, the default 4B model as judge,
`SLOP_ROUTER_SMALL_MODEL=ollama:slop-qwen3-1.7b` and `SLOP_SWAP_MODELS=1` for every run so the
judge and the answering model take turns. Experiments `lab34-small`, `lab34-large`,
`lab34-difficulty`, `lab34-cascade` and `lab34-cascade-noretry` (the cascade with
`SLOP_ROUTER_ESCALATE=refused,error,output_guard`). Means with 95% bootstrap intervals from each
run's summary:

| configuration | coverage | faithfulness | refusal_correct | citations_valid | latency s | LLM calls | answered by 1.7B / 4B | router swaps | run wall clock |
|---|---|---|---|---|---|---|---|---|---|
| small only | 0.30 [0.21, 0.40] | 0.52 [0.46, 0.58] | 0.87 [0.79, 0.95] | 0.21 [0.11, 0.32] | 3.40 [2.94, 3.88] | 2.33 | 63 / 0 | - | 582 s |
| large only | 0.41 [0.30, 0.51] | 0.62 [0.56, 0.68] | 0.92 [0.84, 0.98] | 0.70 [0.57, 0.83] | 4.60 [3.68, 5.75] | 1.63 | 0 / 63 | - | 427 s |
| difficulty | 0.33 [0.24, 0.43] | 0.54 [0.49, 0.60] | 0.83 [0.73, 0.92] | 0.29 [0.16, 0.41] | 4.66 [3.99, 5.30] | 2.21 | 39 / 24 | 11 | 565 s |
| cascade | 0.34 [0.25, 0.43] | 0.56 [0.51, 0.63] | 0.92 [0.86, 0.98] | 0.72 [0.60, 0.84] | 10.23 [9.04, 11.39] | 3.81 | 9 / 54 | 109 | 834 s |
| cascade, no retry signal | 0.33 [0.24, 0.42] | 0.56 [0.50, 0.62] | 0.92 [0.86, 0.98] | 0.73 [0.60, 0.85] | 10.04 [8.73, 11.48] | 3.67 | 14 / 49 | 99 | 845 s |

`./slop eval history -p lab34-` lists the same runs grouped by engine and model, next to the
committed `chain/golden-hard/63` baseline. Latency is per case and includes the router's own
swaps; the judge's swaps happen outside it (they are why the small-only run takes longer on the
wall clock than the large-only run: two loads per case). After every run `./slop vram` showed one chat model (the 4B judge, 3611 MB) plus
the embedder (308 MB), 3919 MB of a 5000 MB budget, and the swapper's in-run peak was the same
3919 MB: the two chat models were never resident together. That proof is in the run, not
by hand: `ModelSwapper.check()` reads `/api/ps` after every load and raises
`VramBudgetExceeded` over the budget. With the server's `OLLAMA_MAX_LOADED_MODELS` above 1 and
nothing unloading them, Ollama would have kept both models loaded until `keep_alive` ran out.

Paired diffs (`./slop eval diff`, B minus A over the shared cases):

| A to B | coverage | faithfulness | citations_valid | refusal_correct | latency s |
|---|---|---|---|---|---|
| lab34-large to lab34-difficulty | -0.07 [-0.15, +0.00], none detectable | -0.07 [-0.12, -0.02], worse | -0.44 [-0.63, -0.26], worse | -0.10 [-0.19, +0.00], none detectable | +0.06 [-1.03, +0.95], none detectable |
| lab34-small to lab34-cascade | +0.02 [-0.04, +0.08], none detectable | +0.04 [-0.02, +0.11], none detectable | +0.51 [+0.36, +0.66], better | +0.05 [-0.05, +0.14], none detectable | +6.83 [+5.77, +7.89], worse |
| lab34-small to lab34-large | +0.08 [+0.02, +0.15], better | +0.08 [+0.02, +0.15], better | +0.51 [+0.37, +0.65], better | +0.05 [-0.06, +0.16], none detectable | +1.20 [+0.29, +2.32], worse |
| lab34-cascade to lab34-cascade-noretry | +0.00 [-0.04, +0.05], none detectable | -0.01 [-0.04, +0.02], none detectable | +0.00 [-0.12, +0.10], none detectable | +0.00 [-0.06, +0.06], none detectable | -0.20 [-1.42, +1.11], none detectable |

Two runs of the same configuration differ by up to 0.08 on coverage here (see Gotchas), so the
-0.07 on faithfulness for the difficulty router is at the edge of what a re-run alone produces;
its citations row, and the cascade's latency, are far outside it.

Putting the routed runs between the other two on coverage: the difficulty router closes about a
quarter of the gap ((0.33 - 0.30) / (0.41 - 0.30)) while spending all of the time gap and a
little more (4.66 s against 3.40 and 4.60); the cascade closes about a third and spends more
than twice the large model's time. Neither router is worth running with this pair. The reason
is in the first two rows: the 1.7B model is only 1.2 s per case faster, because both models sit
fully on the GPU, generation of a few hundred tokens is short for either, and the small model
needs a citation retry on most questions (1.35 retries per case against 0.65), which eats most
of its speed. Its citations pass the check on 21% of cases against 70%.

The router against the `golden-hard` kinds (the pre-answer rule alone, no model, from
`signals()` over every case):

| kind | sent to large | sent to small |
|---|---|---|
| `hx-` comparisons | 19 | 1 |
| `hm-` multi-hop | 3 | 12 |
| `hr-` repository | 2 | 14 |
| `hn-` should refuse | 0 | 12 |

With `hx-` and `hm-` as the hard label that is 48 of 63 right (0.76), precision 22/24, recall
22/35. The rule finds comparisons almost perfectly and misses multi-hop questions, which name one
framework and use no comparison words. The cascade's escalations are not a router at all on
this pair: 54 of 63 escalated (43 for a citation retry, 11 refusals). Dropping the retry signal
changed almost nothing, because 40 of those answers then escalated on an output guard warning
instead: the retry had not fixed the citations.

Swap cost, measured on its own (`OllamaClient` directly, five times each way, median): loading
either model takes 0.93 s. Unloading is the asymmetric part: after `keep_alive: 0` the 4B model
leaves `/api/ps` in 0.12 s and the 1.7B model in 4.07 s. A switch to the large model therefore
costs about 5 s and a switch back about 1 s.

Answer time with no judge, the same 63 questions, routes computed once up front, every order
starting with the large model loaded:

| order | wall clock | loads | load time (excluding unload waits) |
|---|---|---|---|
| small only | 211 s | 1 | 0.9 s |
| large only | 266 s | 0 | 0 s |
| routed, file order | 266 s | 11 | 11.6 s |
| routed, shuffled (seed 0) | 312 s | 37 | 39.0 s |
| routed, two-pass (all small, one swap, all large) | 256 s | 2 | 2.1 s |

`golden-hard` is grouped by kind, so file order already switches only 11 times; shuffled, the
same routes switch 37 times and cost 46 s more than file order. Two-pass is the cheapest routed
order, and still saves only 10 s over the large model alone, for a quarter of the quality gap.

Not measured: the stretch goal's cloud large model (needs an API key), where the large side is
slow and priced and the trade looks completely different.

## Gotchas

- The small model was not fast. Pick the pair by measurement, as the lab says: on a GPU that
  holds the 4B model completely, a 1.7B model saves little per call, and its extra citation
  retries give most of that back. Routing pays when the large side is expensive (partially on
  the CPU, or a priced cloud model), not here.
- Unloading is not instant and not symmetric. `/api/ps` kept listing the 1.7B model for about
  4 s after the `keep_alive: 0` request, so the swapper has to poll until the model is gone
  before loading the next one, or the budget check sees both. The swapper's `load_s` counter
  covers only the load; the unload wait shows up only in latency and wall clock.
- `./slop eval run --model ollama:slop-qwen3-1.7b` printed "the configured models need about
  6538 MB of VRAM, over the 5000 MB budget": the preflight adds the model under test and the
  judge as if both were resident. With `SLOP_SWAP_MODELS=1` they never are, which the after-run
  `./slop vram` and the swapper's peak confirm. `./slop vram` also lists the small model with role
  "other", because only `chat_model` and `judge_model` have roles.
- The cascade's signals overlap. The citation retry and the output guard's grounding warning
  fire on the same weak answers, so turning one off moves the escalations to the other. Look at
  `escalate:` reasons in the trace before tuning them.
- The same model on the same questions scored differently from run to run, by more than the
  paired intervals allow for. On the 24 questions the difficulty router sent to the 4B model,
  its coverage was 0.32 inside the router and 0.38 in `lab34-large` (17 cases scored in both),
  with the same retry rate (1.04 against 1.00). And `lab34-large` against the committed
  `chain/golden-hard/63` baseline (experiment `hard-baselines`, the same configuration and
  identical retrieval) reads coverage +0.08 [+0.03, +0.13] and faithfulness +0.04 [+0.01,
  +0.08]. The bootstrap resamples cases, not generations: temperature 0.1 answers and a 4B
  judge vary between runs, and that variance is not in the interval. Compare against a run
  recorded in the same session, and treat differences under about 0.08 between two runs as
  possibly run-to-run noise even when the diff calls them detectable.
- Registering a new engine touches pinned text. Adding `router` to `REGISTRY` changes the
  engine choices in `docs/cli.md` (regenerate with `uv run python scripts/cli_reference.py`)
  and in tests that pin the list, and the cookbook's "Add an engine" recipe anchors its hunk on
  the last `REGISTRY` line (`lc-agent` followed by `}`), so put the router before `lc-agent`.
- In difficulty mode the question is retrieved twice: once by `route()` for the signals and
  again inside `chain`. It is one embedding call and a Qdrant query, small next to a model call,
  but passing the hits through would remove it.

## What to try next

- A pair where the large side is genuinely expensive: lab 12's partially offloaded 8B model, or
  a cloud model with lab 17's key and lab 32's cost table. Then two-pass routing and a
  cost-targeted cascade threshold have something to save.
- A multi-hop signal. 12 of 15 `hm-` questions went small; candidates are the number of
  clauses ("and", "but", "then"), the number of distinct documents in the top hits, or a weak
  score gap. Score each against the kinds first, as above, before paying for a judged run.
- Escalate before the small model's retry: when the small answer's quotes fail the check, go
  straight to the large model instead of retrying on the small one. That saves one small call
  on most escalations, which is where the cascade's extra time goes.
- Make two-pass routing a runner option (route the dataset, answer grouped by model, write the
  rows back in file order), so a judged run measures the batched latency directly.
- The stretch goal's learned rule: label each `golden` case by whether the small answer scored
  as well as the large one, fit a small classifier on `Signals`, and check it on `golden-hard`.

## Changelog

- 2026-10-24: `golden-hard` now runs inside a retrieval scope (see
  `docs/evals/dataset-changelog.md`). The golden-hard runs here searched the whole index, so a
  re-run gives different absolute numbers; the paired differences within each run pair stand.
