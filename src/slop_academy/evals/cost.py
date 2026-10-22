"""Token accounting and money: what a run spent, what it would cost on another model, what
the next run will probably cost, and a guard that keeps a run under a limit.

Counts come from the report rows: the engine's `input_tokens`/`output_tokens` and the judge's
`judge_input_tokens`/`judge_output_tokens`. A row that ran but reported no counts (a crashed
case, an engine path that does not count, a report written before the judge was counted) has
an unknown cost, not a zero one, and any total over such rows is a lower bound. Skipped rows
(cases a budget stop never started) spent nothing.

Not counted anywhere: query embeddings, the optional guard classifier, `slop eval synth`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..errors import BudgetExceeded
from ..schemas import EngineResult
from .prices import Price, PriceTable
from .runner import CaseSkipped

# Row statuses that never reached the engine (or crashed before reporting counts).
NOT_RUN = ("skipped",)


@dataclass
class Tokens:
    """Token totals of one side of a run (the engine or the judge)."""

    input: int = 0
    output: int = 0
    rows: int = 0  # rows with counts
    unknown: int = 0  # rows that ran without counts

    def add(self, inp: int | None, out: int | None) -> None:
        if inp is None and out is None:
            self.unknown += 1
            return
        self.input += inp or 0
        self.output += out or 0
        self.rows += 1

    def merge(self, other: Tokens) -> None:
        self.input += other.input
        self.output += other.output
        self.rows += other.rows
        self.unknown += other.unknown


def price_tokens(price: Price | None, inp: int, out: int) -> float | None:
    """Cost of a token count at a price per million tokens; None when the price is unknown."""
    if price is None:
        return None
    return (inp * price.input + out * price.output) / 1_000_000


def _add(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a + b


def judge_counted(result: dict[str, Any]) -> bool:
    """Whether this run's rows carry the judge's token counts (reports written before the
    judge was counted do not)."""
    return bool((result.get("summary") or {}).get("judge_tokens_counted"))


def row_tokens(row: dict[str, Any], result: dict[str, Any]) -> dict[str, tuple]:
    """`{"engine": (in, out), "judge": (in, out)}` for one row; `(None, None)` is unknown."""
    if row.get("status") in NOT_RUN:
        return {"engine": (0, 0), "judge": (0, 0)}
    if row.get("status") == "crashed":
        # The engine may have made calls before it crashed; nothing recorded them.
        engine = (None, None)
    else:
        engine = (row.get("input_tokens"), row.get("output_tokens"))
    if not result.get("judge_model"):
        judge = (0, 0)
    elif judge_counted(result):
        judge = (row.get("judge_input_tokens") or 0, row.get("judge_output_tokens") or 0)
    else:
        judge = (None, None)
    return {"engine": engine, "judge": judge}


def run_cost(result: dict[str, Any], prices: PriceTable) -> dict[str, Any]:
    """Engine and judge token totals of one run and what they cost at the table's prices.

    The engine is priced per row (`row["model"]`, else the run's chat model), so a run that
    mixed models is priced correctly. A cost is None when a model is not in the table, and
    `lower_bound` is set when some rows ran without counts.
    """
    engine, judge = Tokens(), Tokens()
    engine_cost: float | None = 0.0
    unpriced: set[str] = set()
    judge_model = result.get("judge_model")
    for row in result.get("cases", []):
        if row.get("status") in NOT_RUN:
            continue
        t = row_tokens(row, result)
        engine.add(*t["engine"])
        judge.add(*t["judge"])
        if t["engine"] != (None, None):
            model = row.get("model") or result.get("chat_model")
            price = prices.price_for(model) if model else None
            if price is None:
                unpriced.add(model or "unknown model")
            engine_cost = _add(
                engine_cost,
                price_tokens(price, t["engine"][0] or 0, t["engine"][1] or 0),
            )
    judge_cost: float | None = 0.0
    if judge_model:
        jp = prices.price_for(judge_model)
        if jp is None:
            unpriced.add(judge_model)
        judge_cost = price_tokens(jp, judge.input, judge.output)
    return {
        "as_of": prices.as_of,
        "currency": prices.currency,
        "engine": {**asdict(engine), "cost": _round(engine_cost)},
        "judge": {**asdict(judge), "model": judge_model, "cost": _round(judge_cost)},
        "total": _round(_add(engine_cost, judge_cost)),
        "lower_bound": bool(engine.unknown or judge.unknown),
        "unpriced": sorted(unpriced),
    }


def _round(v: float | None) -> float | None:
    return None if v is None else round(v, 6)


def project(cost: dict[str, Any], model: str, prices: PriceTable) -> dict[str, Any]:
    """A run's token counts priced as if `model` had been the engine's model and the judge.

    Reuses this run's counts as they are. Tokenizers differ (the same prompt is a different
    number of tokens to each model family) and so does answer length, so this is an estimate,
    and a floor for a wordier model.
    """
    price = prices.price_for(model)
    e, j = cost["engine"], cost["judge"]
    engine = price_tokens(price, e["input"], e["output"])
    judge = price_tokens(price, j["input"], j["output"]) if j.get("model") else 0.0
    return {
        "model": model,
        "engine": _round(engine),
        "judge": _round(judge),
        "total": _round(_add(engine, judge)),
        "lower_bound": cost["lower_bound"],
    }


def rollup(costs: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum the costs of several runs (the runs of one named experiment)."""
    engine, judge = Tokens(), Tokens()
    engine_cost: float | None = 0.0
    judge_cost: float | None = 0.0
    for c in costs:
        engine.merge(Tokens(**{k: c["engine"][k] for k in ("input", "output", "rows", "unknown")}))
        judge.merge(Tokens(**{k: c["judge"][k] for k in ("input", "output", "rows", "unknown")}))
        engine_cost = _add(engine_cost, c["engine"]["cost"])
        judge_cost = _add(judge_cost, c["judge"]["cost"])
    judges = {c["judge"].get("model") for c in costs} - {None}
    return {
        "as_of": costs[0]["as_of"] if costs else None,
        "currency": costs[0]["currency"] if costs else None,
        "runs": len(costs),
        "engine": {**asdict(engine), "cost": _round(engine_cost)},
        # A projection prices the judge only when some run had one.
        "judge": {
            **asdict(judge),
            "model": ", ".join(sorted(judges)) or None,
            "cost": _round(judge_cost),
        },
        "total": _round(_add(engine_cost, judge_cost)),
        "lower_bound": any(c["lower_bound"] for c in costs),
        "unpriced": sorted({m for c in costs for m in c["unpriced"]}),
    }


# --- what the next run will cost --------------------------------------------------------------


@dataclass
class CaseEstimate:
    """Mean tokens per case from a previous run, and their cost at the current models."""

    source: str  # the run the means came from
    cases: int  # rows the means are over
    engine_input: float
    engine_output: float
    judge_input: float
    judge_output: float
    engine_cost: float
    judge_cost: float

    @property
    def cost(self) -> float:
        return self.engine_cost + self.judge_cost


def estimate_per_case(
    previous: dict[str, Any],
    source: str,
    chat_model: str,
    judge_model: str | None,
    prices: PriceTable,
) -> CaseEstimate | None:
    """Mean engine and judge tokens per case of `previous`, priced for `chat_model` and
    `judge_model` (None: no judge). None when the previous run has no usable counts or a
    model is not in the price table: with nothing to go on, no guess."""
    engine, judge = Tokens(), Tokens()
    for row in previous.get("cases", []):
        if row.get("status") in NOT_RUN or row.get("status") == "crashed":
            continue
        t = row_tokens(row, previous)
        engine.add(*t["engine"])
        if judge_model:
            judge.add(*t["judge"])
    if not engine.rows or (judge_model and not judge.rows):
        return None
    chat_price = prices.price_for(chat_model)
    judge_price = prices.price_for(judge_model) if judge_model else Price(0.0, 0.0)
    if chat_price is None or judge_price is None:
        return None
    ei, eo = engine.input / engine.rows, engine.output / engine.rows
    ji, jo = (judge.input / judge.rows, judge.output / judge.rows) if judge.rows else (0.0, 0.0)
    return CaseEstimate(
        source=source,
        cases=engine.rows,
        engine_input=ei,
        engine_output=eo,
        judge_input=ji,
        judge_output=jo,
        engine_cost=(ei * chat_price.input + eo * chat_price.output) / 1_000_000,
        judge_cost=(ji * judge_price.input + jo * judge_price.output) / 1_000_000,
    )


def preflight(
    limit: float, cases: int, estimate: CaseEstimate | None, models: list[str], prices: PriceTable
) -> float:
    """The projected cost of `cases` cases, or BudgetExceeded when it is over `limit` or
    cannot be projected. Runs before anything calls a model."""
    unpriced = [m for m in models if prices.price_for(m) is None]
    if unpriced:
        raise BudgetExceeded(
            f"no price for {', '.join(unpriced)} in the price table (as of {prices.as_of}); "
            "a budget cannot be enforced",
            hint="add the model to evals/prices.yaml or run without --budget",
        )
    if all(prices.price_for(m) == Price(0.0, 0.0) for m in models):
        return 0.0  # nothing here bills per token
    if estimate is None:
        raise BudgetExceeded(
            "no previous run with token counts to project this run's cost from",
            hint="run a few cases without --budget first (slop eval run -n 3 ...)",
        )
    projected = estimate.cost * cases
    if projected > limit:
        raise BudgetExceeded(
            f"projected cost ${projected:.4f} for {cases} cases is over the budget of "
            f"${limit:.4f} (${estimate.cost:.5f} per case from {estimate.source}, "
            f"prices as of {prices.as_of})",
            hint="lower -n, raise --budget, or pick cheaper models",
        )
    return projected


class BudgetStop(CaseSkipped):
    """Raised by the guard instead of starting a case the budget cannot pay for."""


@dataclass
class BudgetGuard:
    """A `case_hook` that keeps a run's actual spend under `limit`.

    The engine's tokens arrive in `after_case`. The judge scores a case after the hook, so
    its tokens are read from the judge evaluator's own ledger (`JudgeEvaluator.usage`) at the
    start of the next case: by then the previous case has been judged. Before each case the
    guard checks that what has been spent plus one more case (this run's mean so far, or the
    estimate from a previous run before the first case finishes) fits; once it does not,
    every remaining case is skipped. The spend at the stop is therefore within one case's
    cost of the limit, on the side of the limit when cases cost what they did before.
    """

    limit: float
    prices: PriceTable
    chat_model: str
    judge_model: str | None = None
    judge: Any = None  # a JudgeEvaluator, whose `usage` maps case id to tokens
    estimate: CaseEstimate | None = None
    engine_cost: float = 0.0
    cases_done: int = 0
    unknown: int = 0
    stopped: dict[str, Any] | None = None
    skipped: list[str] = field(default_factory=list)

    def judge_cost(self) -> float:
        if not self.judge_model or self.judge is None:
            return 0.0
        price = self.prices.price_for(self.judge_model)
        usage = getattr(self.judge, "usage", {}) or {}
        inp = sum(u[0] for u in usage.values())
        out = sum(u[1] for u in usage.values())
        return price_tokens(price, inp, out) or 0.0

    def spent(self) -> float:
        return self.engine_cost + self.judge_cost()

    def next_case(self) -> float:
        if self.cases_done:
            return self.spent() / self.cases_done
        return self.estimate.cost if self.estimate else 0.0

    def before_case(self, case_id: str, question: str) -> None:
        if self.stopped is None:
            spent, nxt = self.spent(), self.next_case()
            if spent + nxt > self.limit:
                self.stopped = {
                    "limit": self.limit,
                    "spent": round(spent, 6),
                    "next_case": round(nxt, 6),
                    "after_cases": self.cases_done,
                    "first_skipped": case_id,
                }
        if self.stopped is not None:
            self.skipped.append(case_id)
            raise BudgetStop(
                f"budget ${self.limit:.4f} reached: ${self.stopped['spent']:.4f} spent after "
                f"{self.stopped['after_cases']} cases, next case ~${self.stopped['next_case']:.4f}"
            )

    def after_case(self, case_id: str, result: EngineResult) -> None:
        self.cases_done += 1
        inp, out = result.usage.input_tokens, result.usage.output_tokens
        if inp is None and out is None:
            # Unknown spend: charge the estimate's engine share rather than nothing.
            self.unknown += 1
            self.engine_cost += self.estimate.engine_cost if self.estimate else 0.0
            return
        price = self.prices.price_for(result.model or self.chat_model)
        self.engine_cost += price_tokens(price, inp or 0, out or 0) or 0.0

    def summary(self) -> dict[str, Any]:
        """What goes into the report and the experiment record."""
        return {
            "limit": self.limit,
            "spent": round(self.spent(), 6),
            "engine": round(self.engine_cost, 6),
            "judge": round(self.judge_cost(), 6),
            "cases_run": self.cases_done,
            "unknown_rows": self.unknown,
            "prices_as_of": self.prices.as_of,
            "estimate": asdict(self.estimate) if self.estimate else None,
            "stopped": self.stopped,
        }
