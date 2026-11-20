"""The input guard's topic scope, for a corpus whose subject is not AI engineering.

`checks.check_topic` blocks a question that names none of its scope's terms. The built-in
scope is AI engineering, the subject of the shipped corpus. A corpus on anything else needs a
scope of its own, or the guard refuses every question about it: `SLOP_TOPIC_SCOPE` names a
YAML file that replaces the built-in scope.

    name: SQLite
    terms: [sqlite, sql, table*, index*, quer*, "foreign key", pragma, vacuum]
    refusal: I can only help with questions about SQLite.

A term matches as a whole word, ignoring case. A trailing `*` also matches any ending
(`index*` matches index, indexes and indexing), and the words of a phrase may be joined by
spaces, hyphens or underscores. `refusal` is what a blocked question is told; it defaults to
"I can only help with questions about <name>." Any other key is an error, so a misspelt one is
not silently ignored. The file replaces the built-in terms rather than adding to them: on a
corpus about SQLite, a question about LangGraph is off topic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..errors import ConfigError

SCOPE_HINT = (
    "SLOP_TOPIC_SCOPE names a YAML file with a name and a list of terms; unset it for the "
    "built-in AI-engineering scope"
)
# What separates the words of a phrase in a question: `foreign key`, `foreign-key`, `foreign_key`.
_JOINER = r"[\s_-]+"


class _ScopeFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    terms: list[str] = Field(min_length=1)
    refusal: str = ""

    @field_validator("terms")
    @classmethod
    def _terms_have_words(cls, terms: list[str]) -> list[str]:
        for term in terms:
            if not _words(term):
                raise ValueError(f"a term has no words in it: {term!r}")
        return terms


@dataclass(frozen=True)
class TopicScope:
    """A subject the input guard admits questions about: its name, its terms compiled into
    one pattern, and what a question outside it is told."""

    name: str
    terms: tuple[str, ...]
    refusal: str
    pattern: re.Pattern[str]


def _words(term: str) -> list[str]:
    """The words of a term, without its trailing `*`."""
    return [w for w in re.split(_JOINER, term.strip().rstrip("*")) if w]


def term_pattern(terms: list[str] | tuple[str, ...]) -> re.Pattern[str]:
    """One case-insensitive pattern that matches any of `terms` as whole words, with the
    module docstring's rules for `*` and for phrases."""
    parts = []
    for term in terms:
        words = _words(term)
        if not words:
            raise ValueError(f"a term has no words in it: {term!r}")
        tail = r"\w*" if term.strip().endswith("*") else ""
        parts.append(_JOINER.join(re.escape(w) for w in words) + tail)
    # Lookarounds rather than \b, so a term that starts or ends with a symbol (`c++`, `.net`)
    # still has to stand on its own.
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.I)


def load_topic_scope(path: Path) -> TopicScope:
    """The scope a `SLOP_TOPIC_SCOPE` file describes, or a ConfigError that says what is wrong
    with the file."""
    path = Path(path).expanduser()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(
            f"topic scope file {path} cannot be read: {exc.strerror or exc}", hint=SCOPE_HINT
        ) from exc
    except yaml.YAMLError as exc:
        raise ConfigError(
            f"topic scope file {path} is not valid YAML: {exc}", hint=SCOPE_HINT
        ) from exc
    if not isinstance(raw, dict):
        raise ConfigError(
            f"topic scope file {path} should be a mapping with name and terms", hint=SCOPE_HINT
        )
    try:
        spec = _ScopeFile.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        prefix = f"{where}: " if where else ""
        raise ConfigError(
            f"topic scope file {path}: {prefix}{first['msg']}", hint=SCOPE_HINT
        ) from exc
    name = spec.name.strip()
    refusal = spec.refusal.strip() or f"I can only help with questions about {name}."
    terms = tuple(t.strip() for t in spec.terms)
    return TopicScope(name=name, terms=terms, refusal=refusal, pattern=term_pattern(terms))
