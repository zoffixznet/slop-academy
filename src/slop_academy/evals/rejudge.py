"""Score existing answers again, so a diff isolates the judge from the engine.

`rejudge()` shows each answered case of a report (its excerpts and answer) to a judge again and
returns a run whose engine columns (status, citations, retrieval scores, cost) are the
original's: `slop eval diff` between the two then lists only what the judge changed, whether
that is a second judge model, a rubric edit, or the same judge a second time (test-retest).
`pairwise()` asks a judge which of two runs' answers is better, each pair twice with A and B
swapped, so position bias is measured rather than assumed. `agreement()` is Cohen's kappa over
per-key-point decisions between two judges, or between a judge and hand labels.
"""

from __future__ import annotations

import copy
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ..config import checkout_root
from ..engines.common import format_context
from ..errors import EvalError
from ..runtime import Runtime
from ..schemas import Answer, Chunk, EngineResult, RetrievedChunk
from .datasets import GoldenCase, GoldenSet, load_dataset
from .judge import (
    JudgeError,
    build_judge_agent,
    build_pair_judge_agent,
    coverage_marks,
    judge_error,
    judge_prompt,
    pair_prompt,
    verdict_scores,
)
from .runner import aggregate
from .stats import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    Interval,
    bootstrap_mean,
    fmt_interval,
    kappa_bootstrap,
    paired_bootstrap,
    verdict,
)

JUDGE_KEYS = ("faithfulness", "coverage")
PAIRWISE_FILE = "pairwise.json"


def dataset_name(result: dict[str, Any]) -> str:
    """The dataset a report was run on, as its experiment record names it (a bare name for a
    committed dataset, a path relative to the checkout otherwise)."""
    for ds in (result.get("experiment") or {}).get("datasets") or []:
        if isinstance(ds, dict) and isinstance(ds.get("name"), str):
            return ds["name"]
    return result["dataset"]


def golden_cases(result: dict[str, Any]) -> dict[str, GoldenCase]:
    """The golden cases behind a report, by id: the key points the judge grades against."""
    name = dataset_name(result)
    path = Path(name)
    root = checkout_root()
    if path.suffix in (".yaml", ".yml") and not path.exists() and root is not None:
        name = str(root / path)
    ds = load_dataset(name)
    if not isinstance(ds, GoldenSet):
        raise EvalError(f"{name} is not a golden dataset; only golden runs carry judge scores")
    return {c.id: c for c in ds.cases}


class Excerpts:
    """What the engine saw, rebuilt for the judge.

    By chunk id when the report stored them (`retrieved_ids`), otherwise by running retrieval
    again, which reproduces the excerpts of an engine that retrieves once with the question and
    is checked against the stored locators. `how` says which, per row.
    """

    def __init__(self, rt: Runtime) -> None:
        self.rt = rt
        self._by_id: dict[str, Chunk] | None = None

    def _chunks(self) -> dict[str, Chunk]:
        if self._by_id is None:
            self._by_id = {c.id: c for c in self.rt.store.all_chunks()}
        return self._by_id

    def for_row(self, row: dict[str, Any]) -> tuple[list[RetrievedChunk], str]:
        ids = row.get("retrieved_ids")
        if ids is not None:
            by_id = self._chunks()
            missing = [i for i in ids if i not in by_id]
            if missing:
                raise JudgeError(
                    f"{len(missing)} of {len(ids)} excerpts for {row['id']} are no longer in "
                    "the index",
                    hint="the corpus was re-ingested since the run; re-run the engine instead",
                )
            hits = [RetrievedChunk(chunk=by_id[i], score=0.0, rank=r) for r, i in enumerate(ids, 1)]
            return hits, "stored"
        hits = self.rt.retriever.search(row["question"])
        same = [f"{h.chunk.source}:{h.chunk.locator}" for h in hits] == list(
            row.get("retrieved") or []
        )
        return hits, "retrieved" if same else "retrieved, differs"


def _judge_failure(exc: BaseException, model: Any) -> str:
    return str(exc) if isinstance(exc, JudgeError) else str(judge_error(exc, model))


def rejudge(
    result: dict[str, Any],
    rt: Runtime,
    judge_model: Any,
    judge_name: str,
    case_ids: list[str] | None = None,
    limit: int | None = None,
    source_run: str | None = None,
    excerpts: Excerpts | None = None,
) -> dict[str, Any]:
    """A copy of `result` with `faithfulness` and `coverage` scored again by `judge_model`.

    Rows keep every other column. Cases the judge cannot score carry `judge_error` and no judge
    scores, as in a normal run. `excerpts` on the result counts how the excerpts were rebuilt.
    """
    cases = golden_cases(result)
    rows = [r for r in result["cases"] if not case_ids or r["id"] in case_ids][: limit or None]
    if not rows:
        raise EvalError("no cases to re-judge", hint="check --case ids against the run")
    agent = build_judge_agent(judge_model)
    ex = excerpts or Excerpts(rt)
    started = time.perf_counter()
    out_rows: list[dict[str, Any]] = []
    how: Counter[str] = Counter()
    for row in rows:
        new = copy.deepcopy(row)
        new["scores"] = {k: v for k, v in row.get("scores", {}).items() if k not in JUDGE_KEYS}
        reasons = {k: v for k, v in (row.get("reasons") or {}).items() if k not in JUDGE_KEYS}
        new.pop("judge_error", None)
        case = cases.get(row["id"])
        if row.get("status") != "answered" or not row.get("answer") or case is None:
            if reasons:
                new["reasons"] = reasons
            else:
                new.pop("reasons", None)
            out_rows.append(new)
            continue
        try:
            hits, source = ex.for_row(row)
            how[source] += 1
            seen = EngineResult(
                engine=result.get("engine") or "rejudge",
                question=row["question"],
                status="answered",
                answer=Answer(answer=row["answer"], citations=[], refused=False),
                retrieved=hits,
            )
            run = agent.run_sync(judge_prompt(case.question, seen, case.key_points))
        except Exception as exc:
            new["judge_error"] = _judge_failure(exc, judge_model)
        else:
            for key, scored in verdict_scores(run.output, case.key_points).items():
                new["scores"][key] = scored.value
                reasons[key] = scored.reason
        new["reasons"] = reasons
        out_rows.append(new)
    s = rt.settings
    kept = {k: v for k, v in result.items() if k not in ("cases", "summary", "experiment")}
    return {
        **kept,
        "judge_model": judge_name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.perf_counter() - started, 1),
        "rejudged_from": {
            "run": source_run,
            "created": result.get("created"),
            "judge_model": result.get("judge_model"),
        },
        "excerpts": dict(how),
        "summary": aggregate(out_rows, resamples=s.bootstrap_resamples, seed=s.bootstrap_seed),
        "cases": out_rows,
    }


# --- pairwise -----------------------------------------------------------------------------

_SHOWN_AB = {"A": "a", "B": "b", "tie": "tie"}  # the verdict when run A was shown first
_SHOWN_BA = {"A": "b", "B": "a", "tie": "tie"}  # and when run B was
_B_SCORE = {"a": 0.0, "tie": 0.5, "b": 1.0}


def pairwise(
    a: dict[str, Any],
    b: dict[str, Any],
    rt: Runtime,
    judge_model: Any,
    judge_name: str,
    case_ids: list[str] | None = None,
    limit: int | None = None,
    excerpts: Excerpts | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Judge every shared answered case of two runs twice, with A and B swapped.

    A pair is consistent when both orders name the same run (or both say tie). The judge's
    position bias is the inconsistency rate, split by whether it took the first-shown or the
    second-shown answer both times. B's win rate counts a win as 1, a tie as 0.5, averaged over
    the two orders, and comes with a bootstrap interval; the paired difference in the absolute
    `coverage` and `faithfulness` over the same cases sits next to it.
    """
    if a["dataset"] != b["dataset"]:
        raise EvalError(f"{a['label']} is on {a['dataset']} and {b['label']} on {b['dataset']}")
    cases = golden_cases(a)
    rows_a = {r["id"]: r for r in a["cases"]}
    rows_b = {r["id"]: r for r in b["cases"]}
    ids = [
        cid
        for cid in rows_a
        if cid in rows_b
        and cid in cases
        and all(
            r.get("status") == "answered" and r.get("answer") for r in (rows_a[cid], rows_b[cid])
        )
        and (not case_ids or cid in case_ids)
    ][: limit or None]
    if not ids:
        raise EvalError("the two runs share no answered cases to pair")
    agent = build_pair_judge_agent(judge_model)
    ex = excerpts or Excerpts(rt)
    started = time.perf_counter()
    pairs: list[dict[str, Any]] = []
    for cid in ids:
        ra, rb, case = rows_a[cid], rows_b[cid], cases[cid]
        pair: dict[str, Any] = {
            "id": cid,
            "question": case.question,
            "coverage_a": ra["scores"].get("coverage"),
            "coverage_b": rb["scores"].get("coverage"),
        }
        try:
            seen: dict[str, RetrievedChunk] = {}
            for hit in [*ex.for_row(ra)[0], *ex.for_row(rb)[0]]:
                seen.setdefault(hit.chunk.id, hit)
            context = format_context(list(seen.values()))
            first = agent.run_sync(
                pair_prompt(case.question, context, ra["answer"], rb["answer"], case.key_points)
            ).output
            swapped = agent.run_sync(
                pair_prompt(case.question, context, rb["answer"], ra["answer"], case.key_points)
            ).output
        except Exception as exc:
            pair["judge_error"] = _judge_failure(exc, judge_model)
            pairs.append(pair)
            continue
        shown_ab, shown_ba = _SHOWN_AB[first.winner], _SHOWN_BA[swapped.winner]
        pair.update(
            shown_ab=shown_ab,
            shown_ba=shown_ba,
            consistent=shown_ab == shown_ba,
            b_score=(_B_SCORE[shown_ab] + _B_SCORE[shown_ba]) / 2,
            reasons=[first.reason, swapped.reason],
        )
        pairs.append(pair)
    return {
        "kind": "pairwise",
        "a": {
            "label": a["label"],
            "judge_model": a.get("judge_model"),
            "created": a.get("created"),
        },
        "b": {
            "label": b["label"],
            "judge_model": b.get("judge_model"),
            "created": b.get("created"),
        },
        "dataset": a["dataset"],
        "judge_model": judge_name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.perf_counter() - started, 1),
        "summary": pairwise_summary(pairs, resamples=resamples, seed=seed),
        "pairs": pairs,
    }


def pairwise_summary(
    pairs: list[dict[str, Any]], resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    judged = [p for p in pairs if "judge_error" not in p]
    kw = {"resamples": resamples, "seed": seed}
    win = bootstrap_mean([p["b_score"] for p in judged], **kw)
    inconsistent = bootstrap_mean([0.0 if p["consistent"] else 1.0 for p in judged], **kw)
    settled = [p for p in judged if p["consistent"]]
    cov_a = {p["id"]: p["coverage_a"] for p in judged if p["coverage_a"] is not None}
    cov_b = {p["id"]: p["coverage_b"] for p in judged if p["coverage_b"] is not None}
    coverage = paired_bootstrap(cov_a, cov_b, **kw)
    # Does the pairwise verdict point the same way as the absolute scores? Only pairs the judge
    # settled on a winner and whose absolute coverage differs can say.
    decided = [
        p
        for p in settled
        if p["shown_ab"] != "tie"
        and p["coverage_a"] is not None
        and p["coverage_b"] is not None
        and p["coverage_a"] != p["coverage_b"]
    ]
    agree = sum(1 for p in decided if (p["coverage_b"] > p["coverage_a"]) == (p["shown_ab"] == "b"))
    out: dict[str, Any] = {
        "pairs": len(pairs),
        "judged": len(judged),
        "judge_errors": len(pairs) - len(judged),
        "b_win_rate": None if win is None else round(win.mean, 4),
        "b_wins": sum(1 for p in settled if p["shown_ab"] == "b"),
        "a_wins": sum(1 for p in settled if p["shown_ab"] == "a"),
        "ties": sum(1 for p in settled if p["shown_ab"] == "tie"),
        "inconsistent": None if inconsistent is None else round(inconsistent.mean, 4),
        "prefers_first": sum(1 for p in judged if p["shown_ab"] == "a" and p["shown_ba"] == "b"),
        "prefers_second": sum(1 for p in judged if p["shown_ab"] == "b" and p["shown_ba"] == "a"),
        "coverage_delta": None if coverage is None else round(coverage.mean, 4),
        "coverage_verdict": verdict(coverage),
        "agrees_with_absolute": {"agree": agree, "decided": len(decided)},
        "intervals": {
            k: ci.as_list()
            for k, ci in (
                ("b_win_rate", win),
                ("inconsistent", inconsistent),
                ("coverage_delta", coverage),
            )
            if ci is not None
        },
        "resamples": resamples,
        "seed": seed,
    }
    return out


def render_pairwise(result: dict[str, Any]) -> str:
    s = result["summary"]
    iv = s.get("intervals") or {}
    out = [
        f"# Pairwise: {result['a']['label']} (A) vs {result['b']['label']} (B) on {result['dataset']}",
        "",
        f"- created: {result.get('created')}, duration {result.get('duration_s', '-')}s",
        f"- judge: `{result['judge_model']}`; absolute scores by `{result['a'].get('judge_model')}`"
        f" (A) and `{result['b'].get('judge_model')}` (B)",
        f"- pairs: {s['pairs']} ({s['judged']} judged, {s['judge_errors']} judge errors), each"
        " shown in both orders",
        "",
        "## Summary",
        "",
        "| measure | value |",
        "|---|---|",
        f"| B win rate (win 1, tie 0.5, over both orders) | {fmt_interval(s['b_win_rate'], iv.get('b_win_rate'))} |",
        f"| consistent pairs: A wins / B wins / ties | {s['a_wins']} / {s['b_wins']} / {s['ties']} |",
        f"| inconsistent between orders (position bias) | {fmt_interval(s['inconsistent'], iv.get('inconsistent'))} |",
        f"| of which took the first shown / the second shown | {s['prefers_first']} / {s['prefers_second']} |",
        f"| absolute coverage, B minus A (paired) | {fmt_interval(s['coverage_delta'], iv.get('coverage_delta'))}, {s['coverage_verdict']} |",
        f"| pairwise winner agrees with absolute coverage | {s['agrees_with_absolute']['agree']} of {s['agrees_with_absolute']['decided']} decided pairs |",
        "",
        "## Pairs",
        "",
        "| case | A first | B first | consistent | B score | coverage A | coverage B | input |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in result["pairs"]:
        if "judge_error" in p:
            out.append(f"| {p['id']} | error | error | - | - | - | - | {_short(p['question'])} |")
            continue
        out.append(
            f"| {p['id']} | {p['shown_ab']} | {p['shown_ba']} | {'yes' if p['consistent'] else 'no'} | "
            f"{p['b_score']:.1f} | {_num(p['coverage_a'])} | {_num(p['coverage_b'])} | "
            f"{_short(p['question'])} |"
        )
    errors = [p for p in result["pairs"] if "judge_error" in p]
    if errors:
        out += ["", "## Judge errors", ""]
        out += [f"- `{p['id']}`: {p['judge_error']}" for p in errors]
    return "\n".join(out) + "\n"


def write_pairwise(
    result: dict[str, Any], runs_dir: Path, experiment: dict[str, Any] | None = None
) -> Path:
    from .experiments import write_record

    out = runs_dir / f"pairwise-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    if experiment is not None:
        result["experiment"] = experiment
        write_record(experiment, out)
    (out / PAIRWISE_FILE).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out / "pairwise.md").write_text(render_pairwise(result), encoding="utf-8")
    return out


# --- agreement ----------------------------------------------------------------------------


def judge_marks(
    result: dict[str, Any], cases: dict[str, GoldenCase]
) -> tuple[dict[str, list[bool]], dict[str, float]]:
    """Per-case key-point marks and faithfulness values from a report's judge columns."""
    marks: dict[str, list[bool]] = {}
    faith: dict[str, float] = {}
    for row in result["cases"]:
        case = cases.get(row["id"])
        scores = row.get("scores") or {}
        if case is None or row.get("judge_error"):
            continue
        if "coverage" in scores:
            found = coverage_marks((row.get("reasons") or {}).get("coverage", ""), case.key_points)
            if found is not None:
                marks[row["id"]] = found
        if "faithfulness" in scores:
            faith[row["id"]] = float(scores["faithfulness"])
    return marks, faith


def load_hand_labels(
    path: Path, cases: dict[str, GoldenCase]
) -> tuple[dict[str, list[bool]], dict[str, float]]:
    """Labels in lab 04's format: per case id, `faithfulness` on the rubric's 1-5 scale and
    `covered` as the 1-based numbers of the key points the answer states."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise EvalError(f"cannot read hand labels {path}: {exc}") from exc
    labels = data.get("labels", data) if isinstance(data, dict) else {}
    if not isinstance(labels, dict) or not labels:
        raise EvalError(f"{path} holds no labels (expected `labels: {{case id: {{...}}}}`)")
    marks: dict[str, list[bool]] = {}
    faith: dict[str, float] = {}
    for cid, label in labels.items():
        case = cases.get(cid)
        if case is None:
            raise EvalError(f"{cid} in {path} is not a case of the dataset")
        if not isinstance(label, dict):
            raise EvalError(f"{cid} in {path}: expected a mapping, got {label!r}")
        points = int(label.get("points") or len(case.key_points))
        if points != len(case.key_points):
            raise EvalError(
                f"{cid}: {points} key points labelled, the dataset has {len(case.key_points)}"
            )
        covered = {int(i) for i in label.get("covered") or []}
        marks[cid] = [i in covered for i in range(1, points + 1)]
        if label.get("faithfulness") is not None:
            faith[cid] = (int(label["faithfulness"]) - 1) / 4
    return marks, faith


def agreement(
    a: tuple[dict[str, list[bool]], dict[str, float]],
    b: tuple[dict[str, list[bool]], dict[str, float]],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """How two raters' marks agree: Cohen's kappa (interval from resampling case ids) and plain
    agreement over the key points they both graded, the coverage and faithfulness biases (B
    minus A, paired), and the points they disagree on."""
    kw = {"resamples": resamples, "seed": seed}
    marks_a, faith_a = a
    marks_b, faith_b = b
    ids = sorted(k for k in marks_a if k in marks_b and len(marks_a[k]) == len(marks_b[k]))
    items = [
        (k, i, x, y)
        for k in ids
        for i, (x, y) in enumerate(zip(marks_a[k], marks_b[k], strict=True), 1)
    ]
    kappa = kappa_bootstrap({k: marks_a[k] for k in ids}, {k: marks_b[k] for k in ids}, **kw)
    coverage = paired_bootstrap(
        {k: sum(marks_a[k]) / len(marks_a[k]) for k in ids if marks_a[k]},
        {k: sum(marks_b[k]) / len(marks_b[k]) for k in ids if marks_b[k]},
        **kw,
    )
    fids = sorted(k for k in faith_a if k in faith_b)
    levels = kappa_bootstrap(
        {k: [round(faith_a[k] * 4)] for k in fids}, {k: [round(faith_b[k] * 4)] for k in fids}, **kw
    )
    return {
        "cases": len(ids),
        "points": len(items),
        "agreement": round(sum(1 for *_, x, y in items if x == y) / len(items), 4)
        if items
        else None,
        "kappa": _ci(kappa),
        "a_covered_b_missed": sum(1 for *_, x, y in items if x and not y),
        "a_missed_b_covered": sum(1 for *_, x, y in items if y and not x),
        "coverage_delta": _ci(coverage),
        "faithfulness": {
            "cases": len(fids),
            "exact": round(sum(1 for k in fids if faith_a[k] == faith_b[k]) / len(fids), 4)
            if fids
            else None,
            "kappa": _ci(levels),
            "delta": _ci(
                paired_bootstrap({k: faith_a[k] for k in fids}, {k: faith_b[k] for k in fids}, **kw)
            ),
            "mae": _ci(bootstrap_mean([abs(faith_b[k] - faith_a[k]) for k in fids], **kw)),
        },
        "disagreements": [
            {
                "id": k,
                "point": i,
                "a": "covered" if x else "missed",
                "b": "covered" if y else "missed",
            }
            for k, i, x, y in items
            if x != y
        ],
        "resamples": resamples,
        "seed": seed,
    }


def render_agreement(result: dict[str, Any], name_a: str, name_b: str) -> str:
    f = result["faithfulness"]
    out = [
        f"# Agreement: {name_a} (A) vs {name_b} (B)",
        "",
        f"- key points: {result['points']} over {result['cases']} cases; "
        f"faithfulness: {f['cases']} cases",
        "",
        "| measure | value |",
        "|---|---|",
        f"| coverage: plain agreement per key point | {_num(result['agreement'])} |",
        f"| coverage: Cohen's kappa [95% interval over cases] | {_fmt_ci(result['kappa'])} |",
        f"| A covered, B missed / A missed, B covered | {result['a_covered_b_missed']} / {result['a_missed_b_covered']} |",
        f"| coverage, B minus A (paired) | {_fmt_ci(result['coverage_delta'])} |",
        f"| faithfulness: exact agreement | {_num(f['exact'])} |",
        f"| faithfulness: kappa on the 1-5 levels | {_fmt_ci(f['kappa'])} |",
        f"| faithfulness, B minus A (paired) | {_fmt_ci(f['delta'])} |",
        f"| faithfulness: mean absolute difference | {_fmt_ci(f['mae'])} |",
    ]
    if result["disagreements"]:
        out += [
            "",
            "## Key points the raters disagree on",
            "",
            "| case | point | A | B |",
            "|---|---|---|---|",
        ]
        out += [
            f"| {d['id']} | {d['point']} | {d['a']} | {d['b']} |" for d in result["disagreements"]
        ]
    return "\n".join(out) + "\n"


def _ci(ci: Interval | None) -> dict[str, Any] | None:
    return None if ci is None else {"mean": round(ci.mean, 4), "interval": ci.as_list(), "n": ci.n}


def _fmt_ci(ci: dict[str, Any] | None) -> str:
    return "-" if ci is None else fmt_interval(ci["mean"], ci["interval"])


def _num(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}"


def _short(text: str, limit: int = 70) -> str:
    text = " ".join((text or "").split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 3] + "..."
