# Lab 32 solution notes: a cost model, a budget guard and an accounting you can check

Open this only after attempting [the lab](../32-cost-model.md).

## Approach

Count first, then price. The engines already put their tokens on each row; the judge was the
hole, and with a cloud judge it is most of the bill. So the first change gets the judge's
tokens onto the rows, retries and failed verdicts included, and only then does a new
`src/slop_academy/evals/cost.py` multiply anything.

Three rules decide the arithmetic before any of it is written:

- **Unknown is not zero.** A row that ran without counts (a crashed case, whose engine may
  have made calls before it died, or a report written before the judge was counted) makes
  every total over it a lower bound, printed as `>=`. A model missing from the price table
  has no cost at all (`unknown`), never a free one.
- **Engine and judge are priced apart.** The engine per row (`row["model"]`, so a run that
  mixed models is priced right), the judge at the run's judge model. A projection reuses the
  run's counts on another model, prints the price table's date, and says it is an estimate:
  no provider tokenizer was available to calibrate a ratio, and a wordier model answers at
  more length than the run measured.
- **A stopped run is partial, not failed.** Cases a budget stop never started are recorded
  as `skipped`, with no scores and no assertions, so they drop out of every mean instead of
  counting as crashes. The report, the experiment record, `./slop eval list` and `./slop eval
  diff` all say the run stopped, and `--save-baseline` never sees it.

The guard has two halves. The pre-flight half runs before anything loads a model: it finds
the newest earlier run of the same engine label on the same dataset (one of the same
experiment first) that has the counts it needs, takes its mean tokens per case, prices them
for this run's chat and judge models, multiplies by the number of cases this run will cover
and refuses with exit code 10 when that is over `--budget`. With no such run it refuses to
guess, unless every model involved is priced at zero. The in-flight half is a `case_hook`.
The engine's tokens arrive in `after_case`; the judge scores a case after the hook, so its
tokens are read from the judge's own ledger at the start of the next case, by which time the
previous case has been judged. Before each case the guard checks that the spend so far plus
one more case (this run's mean so far, the estimate before the first case) fits under the
limit, and skips every remaining case once it does not.

The independent check is a small counting proxy between the app and Ollama that logs the
`prompt_eval_count` and `eval_count` (or the OpenAI-style `usage`) the server returns for
every response. Pointing `SLOP_OLLAMA_BASE_URL` at it gives the server's own totals for the
same run, split by endpoint: `/api/chat` is the LangChain engines, `/v1/chat/completions`
the PydanticAI judge, `/api/embed` the query embeddings.

## The code

The change is about 1,100 lines with its tests (`src/slop_academy/evals/cost.py`, the judge ledger, the
runner's skipped rows, `--budget`, `./slop eval cost`, the report sections), more than the
snippets below carry in full; it lives on the `solutions/lab-32` branch. The snippets are
the parts that hold the method.

`src/slop_academy/evals/judge.py`: the judge keeps a ledger per case id. The `RunUsage` is
passed in rather than read from the result, because PydanticAI adds to the object it is
given as each request completes, so a run that fails after its retries still leaves its
tokens behind. The ledger is a field on the evaluator, not a score: scores are averaged into
every summary, compared by every diff and checked against the baseline.

```python
usage: dict[str, tuple[int, int, int]] = field(default_factory=dict, repr=False)

async def evaluate(self, ctx):
    ...
    from pydantic_ai.usage import RunUsage

    spent = RunUsage()
    try:
        run = await self._agent.run(self.prompt(case.question, result, case.key_points),
                                    usage=spent)
    except JudgeError:
        raise
    except Exception as exc:
        raise judge_error(exc, self.model) from exc
    finally:
        self.usage[ctx.name or case.id] = (spent.input_tokens, spent.output_tokens,
                                           spent.requests)
```

`src/slop_academy/evals/runner.py`: a hook can skip a case instead of crashing it, the
judge's ledger goes onto the rows, and the run says when it stopped.

```python
class CaseSkipped(Exception):
    """Raised by a `before_case` hook to skip a case instead of crashing it."""

# in run_eval's task():
if case_hook is not None:
    try:
        case_hook.before_case(case.id, question)
    except CaseSkipped as exc:
        skipped[case.id] = str(exc)
        raise

# after the report, before the failures become rows:
judge_usage = getattr(judge, "usage", None)
if isinstance(judge_usage, dict):
    for row in rows:
        inp, out, requests = judge_usage.get(row["id"], (0, 0, 0))
        row.update(judge_input_tokens=inp, judge_output_tokens=out, judge_requests=requests)
for failure in report.failures:
    if failure.name in skipped:
        rows.append({"id": failure.name, "status": "skipped", "question": failure.inputs,
                     "error": skipped[failure.name], "scores": {}, "assertions": {}})
        continue
    ...
summary["judge_tokens_counted"] = isinstance(judge_usage, dict)
if skipped:
    result["stopped"] = {"skipped": len(skipped), "reason": next(iter(skipped.values()))}
```

`aggregate()` leaves skipped rows out of the cost means (`ran` excludes `"skipped"` as well
as `"crashed"`) and counts them under `summary["skipped"]`, not `errored`. The evaluator's
ledger is cleared at the start of each `run_eval`, so an evaluator reused across runs does
not carry one run's tokens into the next.

`src/slop_academy/evals/cost.py`, the accounting. `row_tokens()` is where the `None` rules
live; everything else adds up what it returns.

```python
def row_tokens(row, result):
    if row.get("status") in ("skipped",):
        return {"engine": (0, 0), "judge": (0, 0)}
    if row.get("status") == "crashed":
        engine = (None, None)  # it may have made calls before it crashed; nothing recorded them
    else:
        engine = (row.get("input_tokens"), row.get("output_tokens"))
    if not result.get("judge_model"):
        judge = (0, 0)
    elif result["summary"].get("judge_tokens_counted"):
        judge = (row.get("judge_input_tokens") or 0, row.get("judge_output_tokens") or 0)
    else:
        judge = (None, None)  # a report from before the judge was counted
    return {"engine": engine, "judge": judge}

def price_tokens(price, inp, out):
    return None if price is None else (inp * price.input + out * price.output) / 1_000_000
```

`run_cost(result, prices)` sums `row_tokens()` into a `Tokens(input, output, rows, unknown)`
per side, prices the engine row by row and the judge once, and returns both sides, the
total, `lower_bound` (any unknown rows), `unpriced` (models missing from the table) and the
table's `as_of`. `project(cost, model, prices)` prices the same two token totals at another
model, and `rollup(costs)` adds the runs of one experiment together.

The estimate and the pre-flight check:

```python
def estimate_per_case(previous, source, chat_model, judge_model, prices):
    engine, judge = Tokens(), Tokens()
    for row in previous.get("cases", []):
        if row.get("status") in ("skipped", "crashed"):
            continue
        t = row_tokens(row, previous)
        engine.add(*t["engine"])
        if judge_model:
            judge.add(*t["judge"])
    if not engine.rows or (judge_model and not judge.rows):
        return None  # nothing to go on: no guess
    ...  # mean tokens per case on each side, priced for chat_model and judge_model

def preflight(limit, cases, estimate, models, prices):
    unpriced = [m for m in models if prices.price_for(m) is None]
    if unpriced:
        raise BudgetExceeded(f"no price for {', '.join(unpriced)} ...; a budget cannot be enforced")
    if all(prices.price_for(m) == Price(0.0, 0.0) for m in models):
        return 0.0
    if estimate is None:
        raise BudgetExceeded("no previous run with token counts to project this run's cost from",
                             hint="run a few cases without --budget first (./slop eval run -n 3 ...)")
    projected = estimate.cost * cases
    if projected > limit:
        raise BudgetExceeded(f"projected cost ${projected:.4f} for {cases} cases is over the "
                             f"budget of ${limit:.4f} (${estimate.cost:.5f} per case from "
                             f"{estimate.source}, prices as of {prices.as_of})")
    return projected
```

The guard, a `case_hook` (`BudgetStop` subclasses the runner's `CaseSkipped`):

```python
@dataclass
class BudgetGuard:
    limit: float
    prices: PriceTable
    chat_model: str
    judge_model: str | None = None
    judge: Any = None                     # the JudgeEvaluator whose ledger it reads
    estimate: CaseEstimate | None = None
    engine_cost: float = 0.0
    cases_done: int = 0
    stopped: dict | None = None

    def judge_cost(self):
        if not self.judge_model or self.judge is None:
            return 0.0
        usage = self.judge.usage.values()  # every case judged so far: one case late
        return price_tokens(self.prices.price_for(self.judge_model),
                            sum(u[0] for u in usage), sum(u[1] for u in usage)) or 0.0

    def spent(self):
        return self.engine_cost + self.judge_cost()

    def next_case(self):
        if self.cases_done:
            return self.spent() / self.cases_done
        return self.estimate.cost if self.estimate else 0.0

    def before_case(self, case_id, question):
        if self.stopped is None and self.spent() + self.next_case() > self.limit:
            self.stopped = {"limit": self.limit, "spent": round(self.spent(), 6),
                            "next_case": round(self.next_case(), 6),
                            "after_cases": self.cases_done, "first_skipped": case_id}
        if self.stopped is not None:
            raise BudgetStop(f"budget ${self.limit:.4f} reached: ...")

    def after_case(self, case_id, result):
        self.cases_done += 1
        inp, out = result.usage.input_tokens, result.usage.output_tokens
        if inp is None and out is None:  # unknown: charge the estimate's engine share
            self.engine_cost += self.estimate.engine_cost if self.estimate else 0.0
            return
        price = self.prices.price_for(result.model or self.chat_model)
        self.engine_cost += price_tokens(price, inp or 0, out or 0) or 0.0
```

`src/slop_academy/errors.py`: `class BudgetExceeded(SlopError)` with `exit_code = 10`, used
for both a refusal and a stop (the stopped run's report is written first).

`src/slop_academy/config.py`: `eval_budget_usd: float | None = None` (`SLOP_EVAL_BUDGET_USD`,
also in `SETTING_KEYS` so the experiment record shows the budget a run ran under) and
`prices_file: Path | None = None` (`SLOP_PRICES_FILE`, a table other than the committed one).

`src/slop_academy/cli.py` (`eval_run`): the order is what makes a refusal free. The price
table loads and the guard's pre-flight runs before `vram_preflight()` and before the judge
model is built, so a refused run with a cloud judge needs no API key and sends nothing.

```python
prices = load_prices(s.prices_file)
guard = None
if s.eval_budget_usd is not None and not retrieval_only:
    guard = _budget_guard(s, prices, dataset, label, limit, case, judge, experiment)
vram_preflight(s)
judge_model = None if retrieval_only else _judge_for(s, judge)
judge_eval = None
if guard is not None and judge_model is not None:
    judge_eval = guard.judge = JudgeEvaluator(model=judge_model)
with build_runtime(s) as rt:
    result = run_eval(rt, ..., judge_model=judge_model, judge_evaluator=judge_eval,
                      case_hook=guard)
result["cost"] = run_cost(result, prices)
record = experiment_record(s, [dataset], name=experiment, note=note)
if guard is not None:
    result["budget"] = guard.summary()
if result.get("stopped"):
    record["stopped"] = {**result["stopped"], **(guard.stopped or {})}
out = write_run(result, s.runs_dir, experiment=record)
...
if result.get("stopped"):
    raise BudgetExceeded(f"run stopped by its budget: ...", hint=f"the report is marked as "
                         f"partial: {out / 'report.md'}")
```

`_budget_guard()` resolves the cases the run will cover with the runner's own selection
(`select_cases(dataset, limit, case_ids)`, split out of `run_eval`), bills the judge only on
a golden set with the judge on, finds the estimate with `services.reference_estimate()` and
calls `preflight()`. `./slop eval cost NAME [--project MODEL ...] [--all-models] [--json]`
takes an experiment name or a run directory, prints one row per run (engine and judge
tokens, cost, `N of M (stopped)` for a stopped run), the total, and a projection table with
the price table's date and the tokenizer caveat. `render_run()` gains a `## Cost` section
and a "stopped early" line under the header; `diff_results()` leaves skipped rows out of
the shared cases and `render_diff()` names the side that stopped.

Tests (`tests/test_cost.py`, 14): the arithmetic per row and per model, unknown counts as a
lower bound and an unpriced model as no cost, skipped rows spending nothing, projection and
roll-up; the judge's tokens landing on the rows with a PydanticAI `TestModel`, and a
`FunctionModel` judge that never produces a valid verdict still reporting its 3 billed
requests; the pre-flight refusals; the guard stopping a three-case run with the fake chat
model (100 in, 20 out per call) under a table that prices local tokens, within one case of
the limit, with the skipped row out of the means and out of `errored`; the guard counting
the judge one case late; the diff marking a stopped side; and the CLI: a refused run raises
`BudgetExceeded` with exit code 10 while a monkeypatched `vram_preflight` that fails the
test proves nothing past the pre-flight ran, and `./slop eval cost` prints and emits the
totals and the projection.

## Measurement

All runs with the default local models (chat and judge `qwen3:4b-instruct`, both fully on
the GPU at 4.2 GB with the embedding model), price table as of 2026-10-22.

**The accounting agrees with the server.** The counting proxy, in full apart from the
argument handling (it buffers each response, streamed or not, which every client here
tolerates):

```python
import json, httpx
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

client = httpx.Client(base_url="http://localhost:11434", timeout=600)
log = open("proxy.jsonl", "a", buffering=1)

def counts(body):  # native NDJSON, OpenAI-style JSON, or SSE
    inp = out = None
    for line in body.decode("utf-8", "replace").splitlines():
        line = line.removeprefix("data: ").strip()
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if "prompt_eval_count" in obj or "eval_count" in obj:
            inp, out = obj.get("prompt_eval_count", inp), obj.get("eval_count", out)
        if usage := obj.get("usage"):
            inp, out = usage.get("prompt_tokens", inp), usage.get("completion_tokens", out)
    return inp, out

class Proxy(BaseHTTPRequestHandler):
    def _forward(self):
        data = self.rfile.read(int(self.headers.get("content-length") or 0))
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in ("host", "content-length")}
        r = client.request(self.command, self.path, content=data, headers=headers)
        self.send_response(r.status_code)
        for k, v in r.headers.items():
            if k.lower() not in ("content-length", "transfer-encoding", "content-encoding",
                                 "connection"):
                self.send_header(k, v)
        self.send_header("content-length", str(len(r.content)))
        self.end_headers()
        self.wfile.write(r.content)
        if self.command == "POST":
            inp, out = counts(r.content)
            log.write(json.dumps({"path": self.path, "input": inp, "output": out}) + "\n")

    do_GET = do_POST = do_HEAD = do_DELETE = _forward

ThreadingHTTPServer(("127.0.0.1", 11555), Proxy).serve_forever()
```

Then `SLOP_OLLAMA_BASE_URL=http://127.0.0.1:11555 ./slop eval run -e langgraph -n 30 -x
lab32-accounting`, and the proxy's log summed by path:

| | requests | input tokens | output tokens |
|---|---|---|---|
| report, engine (`llm_calls`, `input_tokens`, `output_tokens`) | 106 | 118,806 | 29,948 |
| server, `/api/chat` | 106 | 118,806 | 29,948 |
| report, judge (`judge_requests`, `judge_*_tokens`) | 30 | 42,273 | 6,510 |
| server, `/v1/chat/completions` | 30 | 42,273 | 6,510 |
| server, `/api/embed` (not counted by the app) | 42 | 1,215 | - |

Exact on both sides, request for request. The only spend the app does not see is the query
embeddings: 42 requests (the langgraph engine re-embeds after a query rewrite), under 1% of
the input tokens. The guarded run below agrees just as exactly (engine 42 calls, 129,863 in,
17,552 out; judge 18 requests, 58,593 in, 4,161 out).

**The per-experiment table and the projection.** `./slop eval cost lab32-accounting --project
...`, prices as of 2026-10-22, the same 30 cases:

| same tokens on | engine | judge | total |
|---|---|---|---|
| this run (`ollama:*`) | 0.0000 | 0.0000 | 0.0000 |
| `google:gemini-2.5-flash-lite` | 0.0239 | 0.0068 | 0.0307 |
| `openai:gpt-5-mini` | 0.0896 | 0.0236 | 0.1132 |
| `google:gemini-2.5-flash` | 0.1105 | 0.0290 | 0.1395 |
| `anthropic:claude-haiku-4-5` | 0.2685 | 0.0748 | 0.3434 |

USD for 30 cases, an estimate (the counts are Qwen's tokenizer and Qwen's answer lengths).
The judge is 26% of the input tokens here; with a local engine and a cloud judge it is the
whole bill, about $0.001 per case on Gemini 2.5 Flash.

**Pre-flight refusal.** `SLOP_JUDGE_MODEL=google:gemini-2.5-flash ./slop eval run -e
langgraph -n 30 --budget 0.01 -x lab32-guard` exits with code 10:

```
error: projected cost $0.0290 for 30 cases is over the budget of $0.0100 ($0.00097 per
case from 20261022-102319-langgraph-golden, prices as of 2026-10-22) (lower -n, raise
--budget, or pick cheaper models)
```

The proxy logged no request between the start and the end of that command: no chat call,
no embedding, not even the VRAM check's `/api/show`. No API key was set, and none was
needed.

**A stop in flight, without a cloud key.** The stop is a property of the guard, not of the
provider, so it can be measured with local tokens priced like a cloud model: a copy of the
price table with `ollama:*` at Gemini 2.5 Flash's rates (`input: 0.30`, `output: 2.50`),
passed with `SLOP_PRICES_FILE`. The pre-flight
projection only passes when the budget covers it, so the stop has to come from the estimate
being wrong, which is what the in-flight half is for. A five-case seed run at the default
top-k (`-e chain -n 5 -x lab32-guard-local`) cost $0.00322 per case; the budget was set 15%
above its projection for 30 cases, and the guarded run changed a setting that makes cases
dearer:

```sh
SLOP_PRICES_FILE=prices-local-as-flash.yaml ./slop eval run -e chain -n 30 --top-k 10 \
    --budget 0.1111 -x lab32-guard-local --note "top-k 10 under a budget projected from top-k 5"
```

```
budget $0.1111: projected $0.0966 for 30 cases (from 20261022-102358-chain-golden, prices as of 2026-10-22)
error: run stopped by its budget: budget $0.1111 reached: $0.1108 spent after 19 cases, next
case ~$0.0058; 11 cases skipped (the report is marked as partial: ...)
```

Twice the context made a case cost $0.00583, 1.8 times the estimate. The guard stopped after
19 cases with $0.1108 spent, $0.0003 under the limit and well within one case ($0.0058) of
it; the report's cost section, the guard's ledger and the server's counts all give the same
$0.1108. The summary says 30 cases, 11 skipped, 1 errored (a case whose answer failed schema validation after its retries, tokens counted
all the same), and
`./slop eval diff` against the committed chain baseline pairs only the 19 cases that ran and
says, under the header, "B stopped early (11 cases skipped): only the cases it ran are
paired; its summary means are not comparable with a complete run's".

**Quality, paired against the baseline.** The accounting run against the langgraph result of
the committed baseline (`compare-20261021-165910`, 30 shared cases):

| metric | baseline | accounting run | difference |
|---|---|---|---|
| citations ok | 0.77 | 0.77 | +0.00 [-0.20, +0.20], no detectable difference |
| coverage | 0.54 | 0.53 | -0.01 [-0.13, +0.11], no detectable difference |
| faithful | 0.77 | 0.70 | -0.07 [-0.12, -0.01], B worse |
| hit@5 | 0.73 | 0.73 | +0.00 [+0.00, +0.00], no detectable difference |
| LLM calls | 3.07 | 3.53 | +0.47 [-0.03, +1.07], no detectable difference |
| latency s | 7.95 | 9.63 | +1.68 [+0.15, +3.22], B worse |

The accounting adds nothing to any prompt and changes no setting the engine or the judge
reads, yet faithfulness is down by an interval that excludes zero. The same diff against a
more recent 20-case langgraph run (`lab16-langgraph-stream-off`) gives -0.06 [-0.12, -0.01].
Both reference runs predate two changes on the PydanticAI path, which is the judge's path:
derived Ollama tags are now profiled as their base model, and the configured temperature is
now sent on every path. 17 of the 30 cases also took a different route through the graph.
That points at the judge having changed under the baseline rather than at this change, but
it is not proven: the clean control is the same 30 cases on the branch's base commit, run
back to back with this one, and it was not run. Latency is worse partly by construction,
since every request went through the counting proxy, which buffers each streamed response
before passing it on.

**Is a repeated prefix counted again?** Three `/api/chat` requests with the same 2,068-token
prompt prefix: the first, the same prompt again, and the same prefix with a different last
message.

| request | `prompt_eval_count` | prompt eval time |
|---|---|---|
| cold | 2,068 | 324 ms |
| same prompt again | 2,068 | 6.7 ms |
| same prefix, new question | 2,068 | 10.5 ms |

Ollama serves the prefix from its KV cache (the time drops fifty-fold) and still reports
every prompt token, so local counts are what a provider would bill without a cache
discount. Cloud providers price a cached prefix at a fraction of the input rate (implicit
caching on Gemini and OpenAI, explicit cache breakpoints on Anthropic), and the price table
lists only the base rate, so a projection of a run whose prompts share a long prefix (the
system prompt and the rubric) overstates what a cache-aware cloud bill would be.

## Gotchas

- The lab's own example budget for the refusal (`--budget 0.05` for 30 langgraph cases with
  a Flash judge) is not a refusal with these counts: the projection is $0.029. Pick the
  limit from `./slop eval cost ... --project`, not by feel.
- With the pre-flight in place, a stop in flight only happens when the estimate is wrong.
  That is the realistic case (a setting change, a wordier model, retries), but it means a
  test of the stop has to make cases dearer than the run the estimate came from.
- The judge cannot be counted from `run.usage()` alone: a judge that fails after its retries
  raises and returns nothing, yet every one of its requests is billed. Passing a `RunUsage`
  into `agent.run(usage=...)` keeps the count; the failing-judge test sees 3 requests.
- The judge's tokens are a ledger on the evaluator, not a score. As a score they would be
  averaged into every summary, compared by every diff and checked by `--check` against a
  baseline that has no such metric.
- A crashed case reports no tokens but may well have spent some (a validation retry before a
  timeout). Its cost is unknown, and every total over it is a lower bound.
- `[stopped]` in a rich table cell is markup and silently disappears; the CLI prints
  `N of M (stopped)` instead.
- The budget preflight has to come before anything else that talks to Ollama, including the
  VRAM check, or a refused run still loads a model's metadata.

## What to try next

- Calibrate the projection: count a few dozen of the run's prompts with each provider's
  token-counting endpoint (Gemini `countTokens`, Anthropic `count_tokens`, OpenAI's
  tokenizer) and store a ratio per provider next to the prices, with the date it was
  measured.
- Add cached-input rates to the price table and price the shared prefix (system prompt,
  rubric) at the cached rate, to see how much of a cloud judge's bill caching would save.
- The stretch goal: sample `nvidia-smi --query-gpu=power.draw` during a run, add an
  electricity price, and give `ollama:*` a real per-run cost; then a cost-per-case metric in
  `./slop eval diff`, so a change that doubles the judge's tokens shows up as a regression.
- Count the embeddings and the guard classifier, the two remaining blind spots.
