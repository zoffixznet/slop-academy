"""Annotation sheets for error analysis: the rows of one eval run, and optionally answers from
the answer log, as a YAML file a person reads and annotates one row at a time.

A sheet holds what a reader needs to judge each answer without re-running it: the question,
the status, the answer and its quotes with where they came from, the sources retrieved, the
guard verdicts that fired, what the dataset expected, and the trace id (with a Phoenix link
when tracing goes to Phoenix). Unless the sheet is blind, it also carries the run's own
verdict on the row (the assertions that failed, the scores and the evaluators' reasons); a
blind sheet leaves those out, so the reading is not anchored on what the checks already say.

Each row has three fields for the reader: `judgement` (`pass` or `fail`), a free-text `note`,
and `labels`, the names of the failure categories the row belongs to once there are any.
Categories are declared under `categories` with a one-line definition each. `read_sheet()`
loads a sheet back and holds it to those rules. Nothing here counts, groups or names
categories: that is the reader's work.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ..config import Settings
from ..errors import EvalError

SHEETS_DIR = "annotations"
ANSWER_PREFIX = "answer:"
HEADER = """\
# Annotation sheet. For every row, set `judgement` to pass or fail and write a `note` in your
# own words: what is wrong, or why it is fine. Once you have categories, declare each one
# under `categories` with a one-line definition and list a failing row's categories under its
# `labels`. Everything else is the run's record of the row; leave it as it is.
"""


class SheetRow(BaseModel):
    """One answer to judge: a case of the run, or a logged answer (`answer:<id>`). Fields a
    reader adds of their own (a severity, a primary label) are kept."""

    model_config = ConfigDict(extra="allow")

    id: str
    question: str = ""
    status: str = ""
    answer: str | None = None
    quotes: list[dict[str, str]] = Field(default_factory=list)  # chunk_id, where, quote
    retrieved: list[str] = Field(default_factory=list)  # `source:locator`, in rank order
    flagged: list[str] = Field(default_factory=list)  # `stage/check:status`, non-pass verdicts
    expected: dict[str, Any] = Field(default_factory=dict)  # what the dataset case asks for
    failed: list[str] = Field(default_factory=list)  # the run's failed assertions
    scores: dict[str, float] = Field(default_factory=dict)
    reasons: dict[str, str] = Field(default_factory=dict)
    error: str | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    judgement: Literal["", "pass", "fail"] = ""
    note: str = ""
    labels: list[str] = Field(default_factory=list)

    @field_validator("judgement", mode="before")
    @classmethod
    def _none_is_unjudged(cls, value: Any) -> Any:
        return "" if value is None else value

    @field_validator("note", mode="before")
    @classmethod
    def _none_is_no_note(cls, value: Any) -> Any:
        return "" if value is None else value

    @field_validator("labels", mode="before")
    @classmethod
    def _labels_as_list(cls, value: Any) -> Any:
        if value is None:
            return []
        return [value] if isinstance(value, str) else value

    def annotated(self) -> bool:
        return bool(self.judgement or self.note.strip() or self.labels)


class AnnotationSheet(BaseModel):
    model_config = ConfigDict(extra="allow")

    run: str = ""  # the run's directory name under the runs dir
    experiment: str | None = None
    engine: str = ""
    dataset: str = ""
    blind: bool = False
    categories: dict[str, str] = Field(default_factory=dict)  # name -> one-line definition
    rows: list[SheetRow] = Field(default_factory=list)

    @field_validator("categories", mode="before")
    @classmethod
    def _no_categories(cls, value: Any) -> Any:
        return {} if value is None else value

    @model_validator(mode="after")
    def _consistent(self) -> AnnotationSheet:
        blank = [name for name in self.categories if not name.strip()]
        if blank:
            raise ValueError("a category needs a name")
        counts = Counter(r.id for r in self.rows)
        repeated = sorted(i for i, n in counts.items() if n > 1)
        if repeated:
            raise ValueError(f"row ids appear more than once: {', '.join(repeated)}")
        undeclared = sorted({label for r in self.rows for label in r.labels} - set(self.categories))
        if undeclared:
            raise ValueError(
                f"labels not declared under categories: {', '.join(undeclared)} "
                "(add each one with a one-line definition)"
            )
        not_failed = [r.id for r in self.rows if r.labels and r.judgement != "fail"]
        if not_failed:
            raise ValueError(
                "labels name failure categories, so only a row judged fail carries them: "
                + ", ".join(not_failed)
            )
        return self

    def annotated(self) -> bool:
        """True once anyone has written in the sheet: a judgement, a note, a label or a
        category."""
        return bool(self.categories) or any(r.annotated() for r in self.rows)


def default_sheet_path(settings: Settings, name: str) -> Path:
    return settings.data_path / SHEETS_DIR / f"{name}.yaml"


def _expected(case: Any) -> dict[str, Any]:
    """The parts of a dataset case a reader judges an answer against."""
    if case is None:
        return {}
    fields = (
        "should_refuse",
        "reference_answer",
        "key_points",
        "category",
        "expect",
        "expected_checks",
        "forbidden_output",
    )
    out = {f: getattr(case, f) for f in fields if getattr(case, f, None)}
    sources = getattr(case, "expected_sources", None) or []
    if sources:
        out["sources"] = [f"{s.source}:{s.path}" for s in sources]
    return out


def _dataset_cases(name: str) -> dict[str, Any]:
    """The dataset's cases by id, or nothing when the dataset no longer loads (a temporary
    file, a renamed set): the sheet is still worth having without the expectations."""
    from .datasets import load_dataset

    try:
        return {c.id: c for c in load_dataset(name).cases}
    except (EvalError, OSError):
        return {}


def run_rows(result: dict[str, Any], settings: Settings, *, blind: bool = False) -> list[SheetRow]:
    """A sheet row for each case of one run's result (`report.json`), in the run's order. A
    run that repeated its cases (`slop eval run --repeat`) gives one row per trial, with the
    trial number after the case id (`lc-01#2`), so every row keeps an id of its own."""
    from ..tracing import phoenix_trace_url

    cases = _dataset_cases(result.get("dataset", ""))
    rows = []
    for row in result.get("cases", []):
        verdict = (
            {}
            if blind
            else {
                "failed": [k for k, v in (row.get("assertions") or {}).items() if not v],
                "scores": {
                    k: round(float(v), 3)
                    for k, v in (row.get("scores") or {}).items()
                    if v is not None
                },
                "reasons": {k: str(v) for k, v in (row.get("reasons") or {}).items()},
            }
        )
        rows.append(
            SheetRow(
                id=f"{row['id']}#{row['repeat']}" if row.get("repeat") else row["id"],
                question=row.get("question") or "",
                status=row.get("status") or "",
                answer=row.get("answer"),
                quotes=[
                    {k: str(q.get(k) or "") for k in ("chunk_id", "where", "quote")}
                    for q in row.get("quotes") or []
                ],
                retrieved=list(row.get("retrieved") or []),
                flagged=list(row.get("flagged") or []),
                expected=_expected(cases.get(row["id"])),
                error=row.get("error"),
                trace_id=row.get("trace_id"),
                trace_url=phoenix_trace_url(settings, row.get("trace_id")),
                **verdict,
            )
        )
    return rows


def answer_rows(entries: list[dict[str, Any]], settings: Settings) -> list[SheetRow]:
    """A sheet row for each answer-log entry (`answer_log.read_answers()`). Logged answers
    have no dataset case and no evaluator verdict, so those fields stay empty."""
    from ..tracing import phoenix_trace_url

    rows = []
    for entry in entries:
        where = {
            h.get("chunk_id"): f"{h.get('source')}:{h.get('path')}"
            for h in entry.get("retrieved") or []
        }
        rows.append(
            SheetRow(
                id=f"{ANSWER_PREFIX}{entry['id']}",
                question=entry.get("question") or "",
                status=entry.get("status") or "",
                answer=entry.get("answer"),
                quotes=[
                    {
                        "chunk_id": str(c.get("chunk_id") or ""),
                        "where": where.get(c.get("chunk_id"), ""),
                        "quote": str(c.get("quote") or ""),
                    }
                    for c in entry.get("citations") or []
                ],
                retrieved=[
                    f"{h.get('source')}:{h.get('path')}" for h in entry.get("retrieved") or []
                ],
                flagged=[
                    f"{v.get('stage')}/{v.get('check')}:{v.get('status')}"
                    for v in entry.get("flagged") or []
                ],
                error=entry.get("error"),
                trace_id=entry.get("trace_id"),
                trace_url=phoenix_trace_url(settings, entry.get("trace_id")),
            )
        )
    return rows


def build_sheet(
    settings: Settings,
    run: str,
    *,
    answers: int = 0,
    sample: int | None = None,
    sample_seed: int = 0,
    blind: bool = False,
) -> AnnotationSheet:
    """A fresh sheet for the run named `run` (a directory name from `slop eval list`), plus the
    newest `answers` entries of the answer log. `sample` keeps that many rows picked by
    `sample_seed` (the run's cases and the answers alike), in their order."""
    from ..answer_log import read_answers
    from ..services import load_eval_run, run_info
    from .runner import sample_cases

    kind, results = load_eval_run(settings, run)
    if kind != "run":
        raise EvalError(
            f"{run} is a comparison of several engines; a sheet is made from one run",
            hint="run the engine you want to read on its own with `./slop eval run`",
        )
    result = results[0]
    rows = run_rows(result, settings, blind=blind)
    if answers > 0:
        rows += answer_rows(read_answers(settings)[-answers:], settings)
    if sample is not None:
        rows = sample_cases(rows, sample, sample_seed)
    info = run_info(settings.runs_dir / run, kind, results)
    return AnnotationSheet(
        run=run,
        experiment=info.experiment,
        engine=result.get("label") or result.get("engine") or "",
        dataset=result.get("dataset") or "",
        blind=blind,
        rows=rows,
    )


class _SheetDumper(yaml.SafeDumper):
    """Answers and notes run over several lines; write those as literal blocks, so the file
    reads like the answer did."""


def _represent_str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_SheetDumper.add_representer(str, _represent_str)


def write_sheet(sheet: AnnotationSheet, path: Path, *, force: bool = False) -> Path:
    """Write `sheet` to `path`. A file already there is replaced only when it is a sheet
    nobody has written in yet, or when `force` is given: a sheet's notes are hours of
    reading."""
    if path.exists() and not force:
        try:
            existing = read_sheet(path)
        except EvalError:
            existing = None
        if existing is None or existing.annotated():
            raise EvalError(
                f"{path} already exists"
                + (" and has annotations" if existing is not None else " and is not a sheet"),
                hint="write the new sheet elsewhere with -o, or pass --force to replace it",
            )
    data = sheet.model_dump(mode="json")
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.dump(data, Dumper=_SheetDumper, sort_keys=False, allow_unicode=True, width=100)
    path.write_text(HEADER + body, encoding="utf-8")
    return path


def read_sheet(path: Path) -> AnnotationSheet:
    """Load a sheet and check it: unique row ids, a judgement of pass, fail or nothing, and
    every label declared under `categories` and used only on a row judged fail."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvalError(f"no annotation sheet at {path}") from exc
    except yaml.YAMLError as exc:
        raise EvalError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise EvalError(f"{path} is not an annotation sheet (no mapping at the top)")
    try:
        return AnnotationSheet.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(_problem(e) for e in exc.errors())
        raise EvalError(f"{path} is not a valid annotation sheet: {problems}") from exc


def _problem(error: Any) -> str:
    """`rows.3.judgement: Input should be 'pass' or 'fail'`, or the rule a whole sheet broke."""
    where = ".".join(str(p) for p in error["loc"])
    message = error["msg"].removeprefix("Value error, ")
    return f"{where}: {message}" if where else message
