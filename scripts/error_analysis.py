"""Error analysis over annotation sheets (lab 64): counts with intervals, what the existing
checks already catch, agreement between two labellings, and the model labeller.

    uv run python scripts/error_analysis.py tables data/annotations/RUN.yaml
    uv run python scripts/error_analysis.py agree first.yaml retest.yaml
    uv run python scripts/error_analysis.py split data/annotations/RUN.yaml --tune 30 --seed 3
    flock /tmp/slop-ollama.lock uv run python scripts/error_analysis.py label SHEET \\
        --taxonomy taxonomy.yaml --ids-file measure.txt -o model.yaml
    uv run python scripts/error_analysis.py detect data/annotations/RUN.yaml CATEGORY

Every rate is a mean of 0/1 per row through bootstrap_mean(), every kappa has a bootstrap
interval over the rows, and every table says how many rows it stands on.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from slop_academy.config import get_settings
from slop_academy.evals.annotations import AnnotationSheet, SheetRow, read_sheet, write_sheet
from slop_academy.evals.runner import sample_cases
from slop_academy.evals.stats import bootstrap_mean, cohen_kappa, kappa_interval

ASSERTIONS = ("schema_valid", "citations_valid", "refusal_correct", "not_blocked")


def _pct(ci: Any) -> str:
    if ci is None:
        return "n/a"
    return f"{ci.mean * 100:.0f}% [{ci.lo * 100:.0f}, {ci.hi * 100:.0f}]"


def _report_rows(sheet: AnnotationSheet) -> dict[str, dict[str, Any]]:
    from slop_academy.services import load_eval_run

    _kind, results = load_eval_run(get_settings(), sheet.run)
    return {row["id"]: row for row in results[0].get("cases", [])}


def _judged(sheet: AnnotationSheet) -> list[SheetRow]:
    return [r for r in sheet.rows if r.judgement]


def tables(sheet_path: Path) -> None:
    sheet = read_sheet(sheet_path)
    rows = _judged(sheet)
    n = len(rows)
    fails = [r for r in rows if r.judgement == "fail"]
    print(f"{sheet.run} ({sheet.engine}, {sheet.dataset}): {n} rows judged, {len(fails)} fail")
    print(f"fail rate: {_pct(bootstrap_mean([float(r.judgement == 'fail') for r in rows]))}")
    unlabelled = [r.id for r in fails if not r.labels]
    if unlabelled:
        print(f"failing rows without a label: {len(unlabelled)} ({', '.join(unlabelled)})")
    labels_per_fail = Counter(len(r.labels) for r in fails)
    print(
        "labels per failing row: "
        + ", ".join(f"{k}: {v}" for k, v in sorted(labels_per_fail.items()))
    )

    first_seen: dict[str, int] = {}
    for i, r in enumerate(rows, start=1):
        for label in r.labels:
            first_seen.setdefault(label, i)
    report = _report_rows(sheet)

    print(
        "\n| category | rows | share of all rows | share of failing rows | first seen at row | example |"
    )
    print("|---|---|---|---|---|---|")
    order = sorted(sheet.categories, key=lambda c: -sum(c in r.labels for r in rows))
    for cat in order:
        k = sum(cat in r.labels for r in rows)
        all_ci = bootstrap_mean([float(cat in r.labels) for r in rows])
        fail_ci = bootstrap_mean([float(cat in r.labels) for r in fails]) if fails else None
        example = next((r.id for r in rows if cat in r.labels), "")
        print(
            f"| {cat} | {k} | {_pct(all_ci)} | {_pct(fail_ci)} | {first_seen.get(cat, '-')} | {example} |"
        )
    if first_seen:
        last = max(first_seen.values())
        print(
            f"\nrows read since the last new category: {n - last} (last new category at row {last})"
        )

    print(
        "\n| category | rows | fail an assertion | which (rows) | mean coverage | mean faithfulness |"
    )
    print("|---|---|---|---|---|---|")
    for cat in order:
        members = [r for r in rows if cat in r.labels]
        if not members:
            continue
        failed_any = 0
        which: Counter[str] = Counter()
        cov, faith = [], []
        for r in members:
            rep = report.get(r.id, {})
            failed = [a for a, ok in (rep.get("assertions") or {}).items() if not ok]
            failed_any += bool(failed)
            which.update(failed)
            scores = rep.get("scores") or {}
            if scores.get("coverage") is not None:
                cov.append(scores["coverage"])
            if scores.get("faithfulness") is not None:
                faith.append(scores["faithfulness"])
        detail = ", ".join(f"{a} {c}" for a, c in which.most_common()) or "-"
        mc = f"{sum(cov) / len(cov):.2f}" if cov else "-"
        mf = f"{sum(faith) / len(faith):.2f}" if faith else "-"
        print(f"| {cat} | {len(members)} | {failed_any} | {detail} | {mc} | {mf} |")

    me_fail_checks_pass, me_pass_checks_fail = [], []
    for r in rows:
        rep = report.get(r.id, {})
        any_failed = any(not ok for ok in (rep.get("assertions") or {}).values())
        if r.judgement == "fail" and not any_failed:
            me_fail_checks_pass.append(r.id)
        if r.judgement == "pass" and any_failed:
            me_pass_checks_fail.append(r.id)
    print(f"\nrows I failed that every assertion passed: {len(me_fail_checks_pass)}")
    print(
        f"rows I passed that an assertion failed: {len(me_pass_checks_fail)} "
        f"({', '.join(me_pass_checks_fail)})"
    )


def _labelling(sheet: AnnotationSheet, ids: list[str]) -> dict[str, SheetRow]:
    by_id = {r.id: r for r in sheet.rows}
    return {i: by_id[i] for i in ids}


def agree(a_path: Path, b_path: Path, ids_file: Path | None, resamples: int) -> None:
    a, b = read_sheet(a_path), read_sheet(b_path)
    shared = [r.id for r in a.rows if r.judgement and r.id in {x.id for x in b.rows if x.judgement}]
    if ids_file is not None:
        keep = set(ids_file.read_text(encoding="utf-8").split())
        shared = [i for i in shared if i in keep]
    ra, rb = _labelling(a, shared), _labelling(b, shared)
    print(f"{a_path.name} against {b_path.name}: {len(shared)} rows judged in both")
    ja = [ra[i].judgement for i in shared]
    jb = [rb[i].judgement for i in shared]
    _agreement_line("judgement (pass/fail)", ja, jb, resamples)
    cats = list(dict.fromkeys([*a.categories, *b.categories]))
    print(
        "\n| category | yes in A | yes in B | both | A only | B only | raw agreement | kappa [95% CI] |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for cat in cats:
        ya = [cat in ra[i].labels for i in shared]
        yb = [cat in rb[i].labels for i in shared]
        both = sum(x and y for x, y in zip(ya, yb, strict=True))
        a_only = sum(x and not y for x, y in zip(ya, yb, strict=True))
        b_only = sum(y and not x for x, y in zip(ya, yb, strict=True))
        k = cohen_kappa(ya, yb)
        ci = kappa_interval(ya, yb, resamples=resamples)
        kappa = "undefined" if ci is None else f"{ci.mean:.2f} [{ci.lo:.2f}, {ci.hi:.2f}]"
        print(
            f"| {cat} | {sum(ya)} | {sum(yb)} | {both} | {a_only} | {b_only} | "
            f"{k.observed:.2f} | {kappa} |"
        )


def _agreement_line(name: str, a: list[str], b: list[str], resamples: int) -> None:
    k = cohen_kappa(a, b)
    ci = kappa_interval(a, b, resamples=resamples)
    kappa = "undefined" if ci is None else f"{ci.mean:.2f} [{ci.lo:.2f}, {ci.hi:.2f}]"
    disagree = Counter((x, y) for x, y in zip(a, b, strict=True) if x != y)
    print(
        f"{name}: raw agreement {k.observed:.2f}, kappa {kappa}; "
        f"disagreements {dict(disagree) or 'none'}"
    )


def split(sheet_path: Path, tune: int, seed: int, out_dir: Path) -> None:
    sheet = read_sheet(sheet_path)
    rows = _judged(sheet)
    tuning = {r.id for r in sample_cases(rows, tune, seed)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tune.txt").write_text("\n".join(r.id for r in rows if r.id in tuning) + "\n")
    (out_dir / "measure.txt").write_text("\n".join(r.id for r in rows if r.id not in tuning) + "\n")
    print(f"{len(tuning)} tuning rows, {len(rows) - len(tuning)} measured rows -> {out_dir}")


def label(sheet_path: Path, taxonomy: Path, ids_file: Path | None, out: Path, force: bool) -> None:
    from slop_academy.evals.labeller import label_sheet, load_taxonomy
    from slop_academy.llm import langchain_chat_model, translate_errors

    settings = get_settings()
    sheet = read_sheet(sheet_path)
    tax = load_taxonomy(taxonomy)
    ids = ids_file.read_text(encoding="utf-8").split() if ids_file else None
    llm = langchain_chat_model(settings.chat, settings, temperature=0.0)
    with translate_errors(settings):
        labelled, stats = label_sheet(sheet, tax, llm, ids=ids)
    write_sheet(labelled, out, force=force)
    out.with_suffix(".reasons.json").write_text(json.dumps(stats.reasons, indent=1))
    print(
        f"{len(labelled.rows)} rows x {len(tax)} categories: {stats.calls} calls, "
        f"{stats.parse_failures} unparsed replies retried, {len(stats.unanswered)} unanswered, "
        f"{stats.seconds:.0f} s ({stats.seconds / max(stats.calls, 1):.2f} s per call) -> {out}"
    )


def detect(sheet_path: Path, category: str, ids_file: Path | None) -> None:
    """Precision and recall of the clean_prose check (prose_citation_problems on each stored
    answer, no engine run) against the hand labels for one category."""
    from slop_academy.evals.evaluators import prose_citation_problems

    sheet = read_sheet(sheet_path)
    report = _report_rows(sheet)
    rows = _judged(sheet)
    if ids_file is not None:
        keep = set(ids_file.read_text(encoding="utf-8").split())
        rows = [r for r in rows if r.id in keep]
    tp = fp = fn = tn = 0
    misses, alarms = [], []
    for r in rows:
        rep = report.get(r.id, {})
        answered = rep.get("status") == "answered"
        flagged = answered and bool(prose_citation_problems(rep.get("answer")))
        truth = category in r.labels
        tp += flagged and truth
        fp += flagged and not truth
        fn += truth and not flagged
        tn += not flagged and not truth
        if truth and not flagged:
            misses.append(r.id)
        if flagged and not truth:
            alarms.append(r.id)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    print(
        f"{category} on {len(rows)} rows: tp {tp}, fp {fp}, fn {fn}, tn {tn}; "
        f"precision {prec:.2f}, recall {rec:.2f}"
    )
    print(f"missed: {', '.join(misses) or '-'}\nfalse alarms: {', '.join(alarms) or '-'}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables", help="counts per category with intervals, and the checks")
    t.add_argument("sheet", type=Path)
    a = sub.add_parser("agree", help="kappa between two labellings of the same rows")
    a.add_argument("a", type=Path)
    a.add_argument("b", type=Path)
    a.add_argument("--ids-file", type=Path)
    a.add_argument("--resamples", type=int, default=2000)
    s = sub.add_parser("split", help="tuning and measured rows for the labeller")
    s.add_argument("sheet", type=Path)
    s.add_argument("--tune", type=int, default=30)
    s.add_argument("--seed", type=int, default=3)
    s.add_argument("--out-dir", type=Path, default=Path("data/annotations"))
    lab = sub.add_parser("label", help="apply a taxonomy with the chat model")
    lab.add_argument("sheet", type=Path)
    lab.add_argument("--taxonomy", type=Path, required=True)
    lab.add_argument("--ids-file", type=Path)
    lab.add_argument("-o", "--out", type=Path, required=True)
    lab.add_argument("--force", action="store_true")
    d = sub.add_parser("detect", help="the evaluator's precision and recall on stored rows")
    d.add_argument("sheet", type=Path)
    d.add_argument("category")
    d.add_argument("--ids-file", type=Path)
    args = p.parse_args(argv)
    if args.cmd == "tables":
        tables(args.sheet)
    elif args.cmd == "agree":
        agree(args.a, args.b, args.ids_file, args.resamples)
    elif args.cmd == "split":
        split(args.sheet, args.tune, args.seed, args.out_dir)
    elif args.cmd == "label":
        label(args.sheet, args.taxonomy, args.ids_file, args.out, args.force)
    elif args.cmd == "detect":
        detect(args.sheet, args.category, args.ids_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
