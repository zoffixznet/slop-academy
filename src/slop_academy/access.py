"""Who is asking: the principal a request runs as, and the groups a chunk may be read by.

A chunk carries `allowed_groups` in its payload (`Chunk.allowed_groups`, filled at ingest from
a document's front matter). An empty list means anyone may read it. A `Principal` names a user
and the groups they belong to, and `Principal.can_read()` is the rule that joins the two: a
principal may read a chunk that is public or that lists at least one of their groups.

`acting_as()` sets the principal for the code that runs inside the block, in this thread or
asyncio task, and `current_principal()` reads it. That lets the retriever, an answer cache, a
memory store or a query transform find out who is asking without every signature between the
request and the store growing a parameter. `require_principal()` is the fail-closed read: it
raises instead of returning None.

Nothing here filters anything. Where the rule is enforced (inside the store query, after it,
in a cache key, in a memory namespace) and what a request with no principal may see are
decisions for the code that reads data.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from .errors import ConfigError

_CURRENT: ContextVar[Principal | None] = ContextVar("slop_principal", default=None)


class PrincipalRequired(ConfigError):
    """Data was read with no principal set, by code that refuses to guess. A wiring or
    configuration fault rather than a bad request, so it exits like one (code 2)."""


@dataclass(frozen=True)
class Principal:
    """A user and the groups they belong to. Groups are compared exactly (case matters)."""

    user: str
    groups: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not self.user.strip():
            raise ValueError("a principal needs a user id")
        groups = frozenset(self.groups) if not isinstance(self.groups, str) else None
        if groups is None or not all(isinstance(g, str) and g.strip() for g in groups):
            raise ValueError(f"groups must be non-empty strings, got {self.groups!r}")
        object.__setattr__(self, "groups", groups)

    def can_read(self, allowed_groups: Iterable[str]) -> bool:
        """True for a public chunk (no groups listed) or one that lists a group of ours."""
        allowed = set(allowed_groups)
        return not allowed or not allowed.isdisjoint(self.groups)


def current_principal() -> Principal | None:
    """The principal set by the innermost `acting_as()` block, or None outside every block."""
    return _CURRENT.get()


def require_principal() -> Principal:
    """The current principal; raises `PrincipalRequired` when none is set."""
    principal = _CURRENT.get()
    if principal is None:
        raise PrincipalRequired(
            "no principal is set for this request",
            hint="run the request inside `acting_as(principal)`",
        )
    return principal


@contextmanager
def acting_as(principal: Principal) -> Iterator[Principal]:
    """Run the block as `principal`; the previous one (or none) comes back when it ends.

    A context variable follows the code into asyncio tasks created inside the block, but not
    into a thread started by hand or a pool that does not copy the context: code there sees
    no principal."""
    token = _CURRENT.set(principal)
    try:
        yield principal
    finally:
        _CURRENT.reset(token)


def group_list(value: object) -> list[str]:
    """The `allowed_groups` of a document's front matter as a sorted list: one name or a list
    of names. Raises ValueError for anything else, including an empty list (a public document
    leaves the key out), so a typo never turns a private document into a public one."""
    names = [value] if isinstance(value, str) else value
    if not isinstance(names, list) or not names:
        raise ValueError(f"allowed_groups must be a name or a non-empty list, got {value!r}")
    if not all(isinstance(n, str) and n.strip() for n in names):
        raise ValueError(f"allowed_groups must list non-empty names, got {value!r}")
    return sorted({n.strip() for n in names})
