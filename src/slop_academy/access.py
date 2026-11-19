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

The retriever enforces the rule inside the store query (`store/retriever.py`,
`access_filter()`), and refuses a search with no principal on an index that holds any chunk
with an access list. `principal_from_settings()` is the front door: `SLOP_PRINCIPAL` names
the user, and `SLOP_PRINCIPALS_FILE` (a YAML mapping of user to groups) says which groups
they have.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from .errors import ConfigError

if TYPE_CHECKING:
    from .config import Settings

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

    def can_read_all(self, sources: Iterable[Iterable[str]]) -> bool:
        """True when every source's access list lets us read it: the rule for text derived
        from several chunks (a cached answer, a note), which may quote any of them."""
        return all(self.can_read(groups) for groups in sources)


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


def load_principals(path: Path) -> dict[str, Principal]:
    """Users and their groups from a YAML file shaped like `evals/access/principals.yaml`:
    a `principals:` mapping of user name to a list of groups (empty for none)."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(
            f"cannot read the principals file {path}: {exc}",
            hint="check SLOP_PRINCIPALS_FILE",
        ) from exc
    users = raw.get("principals") if isinstance(raw, dict) else None
    if not isinstance(users, dict):
        raise ConfigError(f"{path} has no `principals:` mapping", hint="check SLOP_PRINCIPALS_FILE")
    out = {}
    for user, groups in users.items():
        if not isinstance(groups, list | type(None)):
            raise ConfigError(f"{path}: the groups of {user!r} must be a list")
        try:
            out[str(user)] = Principal(str(user), frozenset(groups or []))
        except ValueError as exc:
            raise ConfigError(f"{path}: {exc}") from exc
    return out


def principal_from_settings(settings: Settings) -> Principal | None:
    """The principal `SLOP_PRINCIPAL` names, with the groups `SLOP_PRINCIPALS_FILE` gives it;
    None when SLOP_PRINCIPAL is unset. With no principals file the user has no groups (public
    chunks only); with one, a user it does not list is an error rather than a guest, so a
    typo is caught instead of quietly costing recall."""
    user = settings.principal.strip()
    if not user:
        return None
    if settings.principals_file is None:
        return Principal(user)
    known = load_principals(settings.principals_file)
    if user not in known:
        raise ConfigError(
            f"SLOP_PRINCIPAL is {user!r}, which {settings.principals_file} does not list",
            hint=f"choose one of {', '.join(sorted(known)) or 'none'}",
        )
    return known[user]
