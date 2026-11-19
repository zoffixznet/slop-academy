"""A model labeller for error analysis: the chat model applies a reader's failure categories to
the rows of an annotation sheet, one yes-or-no question per row and category.

The model sees what the reader saw on a blind sheet: the question, what the dataset case
expected, the status, the answer, its quotes and the sources retrieved. It never sees the
reader's notes, labels or judgement, and never the run's own scores. Each category comes with
its one-line definition and one worked example, written by the reader.

The output is a copy of the sheet with `labels` set to the categories the model said yes to
and `judgement` set to `fail` when any applies (`pass` otherwise), so `read_sheet()` holds it
to the same rules as a hand-labelled sheet and the two compare row by row.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from ..errors import EvalError
from ..logs import log_event
from .annotations import AnnotationSheet, SheetRow

log = logging.getLogger(__name__)

PROMPT = """\
You review answers from a documentation assistant. The assistant answers questions about AI
frameworks from retrieved excerpts of their docs and must cite quotes from those excerpts, or
refuse when the docs do not cover the question. Check ONE answer for ONE kind of failure.

The failure: {name}
Definition: {definition}
Example: {example}

The answer to check:
{row}

Does this answer have this failure? Judge only this failure, not any other problem the answer
may have. Most answers do not have any one failure: it is present only when you can point to
the words, the empty quote or the missing part that show it. The citations are listed after
the answer text and are not part of it. Give a one-sentence reason first, then failure:
"absent" or "present"."""


class Category(BaseModel):
    """One failure category: the one-line definition from the sheet, and an example of a row
    that has it (or a boundary case that does not)."""

    definition: str
    example: str = ""


class CategoryVerdict(BaseModel):
    """A self-describing choice instead of a bool: asked for `applies: true/false`, the small
    model often wrote a reason that found the failure and then answered false."""

    reason: str = Field(description="One sentence: why the failure is present or absent.")
    failure: Literal["absent", "present"] = Field(
        description='"present" when the answer has this failure, "absent" when it does not.'
    )


@dataclass
class LabelStats:
    calls: int = 0
    parse_failures: int = 0  # replies that did not parse, retried
    unanswered: list[tuple[str, str]] = field(default_factory=list)  # (row id, category)
    seconds: float = 0.0
    reasons: dict[str, dict[str, str]] = field(default_factory=dict)  # row -> category -> reason


def load_taxonomy(path: Path) -> dict[str, Category]:
    """A taxonomy file: a mapping of category name to `{definition, example}` (or to a bare
    definition string)."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise EvalError(f"cannot read the taxonomy {path}: {exc}") from exc
    if not isinstance(raw, dict) or not raw:
        raise EvalError(f"{path} should map each category name to its definition and example")
    out = {}
    for name, value in raw.items():
        out[str(name)] = (
            Category(definition=value) if isinstance(value, str) else Category.model_validate(value)
        )
    return out


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def render_row(row: SheetRow, *, answer_chars: int = 2000, quote_chars: int = 300) -> str:
    """The row as the labeller reads it: no note, no labels, no judgement, no run scores."""
    exp = row.expected
    lines = [f"Question: {row.question}"]
    if exp.get("should_refuse"):
        lines.append("Expected: a refusal (the docs do not answer this).")
    else:
        if exp.get("key_points"):
            lines.append("Expected key points: " + "; ".join(map(str, exp["key_points"])))
        if exp.get("reference_answer"):
            lines.append("Reference answer: " + _clip(str(exp["reference_answer"]), 600))
        if exp.get("sources"):
            lines.append("Expected sources: " + ", ".join(exp["sources"]))
    lines.append(f"Status: {row.status or 'unknown'}")
    if row.error:
        lines.append(f"Error: {_clip(row.error, 300)}")
    if row.answer:
        # Delimited, so a quote listed below is not read as text pasted into the answer.
        lines.append("Answer text, between the markers:")
        lines.append("<<<\n" + _clip(row.answer, answer_chars) + "\n>>>")
    else:
        lines.append("Answer: (none)")
    if row.quotes:
        lines.append("Quotes cited (shown under the answer, not part of its text):")
        for q in row.quotes:
            quote = _clip(q.get("quote", ""), quote_chars) or "(empty quote)"
            lines.append(f'- [{q.get("where", "")}] "{quote}"')
    else:
        lines.append("Quotes cited: none")
    if row.retrieved:
        lines.append("Retrieved, best first: " + ", ".join(row.retrieved))
    if row.flagged:
        lines.append("Guard flags: " + ", ".join(row.flagged))
    return "\n".join(lines)


def build_prompt(row: SheetRow, name: str, category: Category) -> str:
    return PROMPT.format(
        name=name,
        definition=category.definition,
        example=category.example or "(none given)",
        row=render_row(row),
    )


def label_sheet(
    sheet: AnnotationSheet,
    taxonomy: Mapping[str, Category],
    llm: Any,
    *,
    ids: Iterable[str] | None = None,
    retries: int = 1,
) -> tuple[AnnotationSheet, LabelStats]:
    """Ask `llm` (a LangChain chat model) about every row in `ids` (all rows by default) and
    every category. Returns a sheet with only those rows, labelled by the model, and the call
    counts. A reply that never parses counts as "does not apply" and is listed in
    `stats.unanswered`."""
    wanted = None if ids is None else set(ids)
    rows = [r for r in sheet.rows if wanted is None or r.id in wanted]
    if wanted is not None:
        missing = sorted(wanted - {r.id for r in rows})
        if missing:
            raise EvalError(f"rows not on the sheet: {', '.join(missing)}")
    structured = llm.with_structured_output(CategoryVerdict, method="json_schema", include_raw=True)
    stats = LabelStats()
    started = time.perf_counter()
    out_rows = []
    for row in rows:
        labels = []
        for name, category in taxonomy.items():
            prompt = build_prompt(row, name, category)
            verdict: CategoryVerdict | None = None
            for _ in range(retries + 1):
                stats.calls += 1
                verdict = structured.invoke(prompt).get("parsed")
                if verdict is not None:
                    break
                stats.parse_failures += 1
            if verdict is None:
                stats.unanswered.append((row.id, name))
                log_event(log, "labeller.unanswered", level=logging.WARNING, row=row.id, cat=name)
                continue
            stats.reasons.setdefault(row.id, {})[name] = verdict.reason
            if verdict.failure == "present":
                labels.append(name)
        out_rows.append(
            row.model_copy(
                update={
                    "labels": labels,
                    "judgement": "fail" if labels else "pass",
                    "note": "",
                }
            )
        )
    stats.seconds = time.perf_counter() - started
    labelled = sheet.model_copy(
        update={
            "rows": out_rows,
            "categories": {n: c.definition for n, c in taxonomy.items()},
        }
    )
    return AnnotationSheet.model_validate(labelled.model_dump()), stats
