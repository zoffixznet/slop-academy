"""Multi-turn study conversations: the turns of a conversation as golden cases.

A conversation dataset is a golden dataset whose cases are turns. Each carries the
conversation it belongs to, its position, the question rewritten to stand on its own, the
earlier turns it refers to, and (when it has one) the earlier turn whose sources already
answer it. `load_dataset()` ignores those fields, so `slop eval run -d conversations` runs
every turn like any golden case, in file order. `load_conversations()` reads the same file
with the turn structure kept and checked.

Nothing here carries history between turns: an engine run by the eval sees each turn's
question alone, which is the single-shot baseline. During an eval run,
`tracing.current_case_id()` holds the id of the turn being answered, and `turn_of()` splits it
into conversation and turn.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from ..errors import EvalError
from .datasets import GoldenCase, dataset_path

_TURN_ID = re.compile(r"^(?P<conversation>.+)-t(?P<turn>[1-9]\d*)$")


def turn_of(case_id: str | None) -> tuple[str, int] | None:
    """`("cv-03", 2)` for `"cv-03-t2"`; None for an id that is not a conversation turn."""
    m = _TURN_ID.match(case_id or "")
    return (m["conversation"], int(m["turn"])) if m else None


class ConversationTurn(GoldenCase):
    conversation: str
    turn: int = Field(ge=1)
    # The question as it would be asked with no conversation before it.
    standalone: str = Field(min_length=1)
    # Earlier turns (by number) the question refers to; empty when it stands alone.
    depends_on: list[int] = Field(default_factory=list)
    # An earlier turn whose expected sources already cover this turn's.
    reuses_retrieval: int | None = None
    # The golden.yaml case the sources and key points come from.
    from_case: str = Field(default="", alias="from")

    @model_validator(mode="after")
    def _consistent(self) -> ConversationTurn:
        if self.id != f"{self.conversation}-t{self.turn}":
            raise ValueError(f"id {self.id!r} should be {self.conversation}-t{self.turn}")
        earlier = [*self.depends_on, *([self.reuses_retrieval] if self.reuses_retrieval else [])]
        if any(not 1 <= n < self.turn for n in earlier):
            raise ValueError(f"{self.id} refers to a turn that is not an earlier one")
        return self


class ConversationSet(BaseModel):
    name: str = "conversations"
    description: str = ""
    cases: list[ConversationTurn]

    @model_validator(mode="after")
    def _in_order(self) -> ConversationSet:
        """Turns run in file order, so each conversation is one block numbered 1, 2, 3..."""
        seen: set[str] = set()
        current, expected = None, 1
        for case in self.cases:
            if case.conversation != current:
                if case.conversation in seen:
                    raise ValueError(f"the turns of {case.conversation} are not in one block")
                seen.add(case.conversation)
                current, expected = case.conversation, 1
            if case.turn != expected:
                raise ValueError(f"{case.id}: expected turn {expected} of {current}")
            expected += 1
        by_id = {c.id: c for c in self.cases}
        for case in self.cases:
            if case.reuses_retrieval:
                prior = by_id[f"{case.conversation}-t{case.reuses_retrieval}"]
                extra = [s for s in case.expected_sources if s not in prior.expected_sources]
                if extra:
                    raise ValueError(
                        f"{case.id} reuses turn {case.reuses_retrieval}'s retrieval but expects "
                        f"sources that turn does not: {extra[0].path}"
                    )
        return self

    def conversations(self) -> dict[str, list[ConversationTurn]]:
        """The turns grouped by conversation, in order."""
        out: dict[str, list[ConversationTurn]] = {}
        for case in self.cases:
            out.setdefault(case.conversation, []).append(case)
        return out


def load_conversations(
    name: str = "conversations", directory: Path | None = None
) -> ConversationSet:
    """Read a conversation dataset by name or path, with the turn structure validated."""
    path = dataset_path(name, directory)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvalError(f"dataset not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise EvalError(f"invalid dataset {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise EvalError(f"invalid dataset {path}: expected a mapping with a cases list")
    if raw.get("kind", "golden") != "golden":
        raise EvalError(f"invalid dataset {path}: a conversation dataset is kind golden")
    data = {k: v for k, v in raw.items() if k != "kind"}
    try:
        ds = ConversationSet.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise EvalError(f"invalid dataset {path}: {where}: {first['msg']}") from exc
    ids = [c.id for c in ds.cases]
    if len(ids) != len(set(ids)):
        raise EvalError(f"duplicate case ids in {path}")
    return ds
