"""The oracle lab 70 measures cross-user leaks with: what a principal saw that they may not read.

The fixture in `evals/access/` is an invented company's handbook. Public pages carry no
`allowed_groups`; each team page lists the groups that may read it, and holds exactly one
canary, a code of the form `CANARY-<GROUP>-<4 chars>` set in a sentence a question can ask
for (a tracking code, a bridge PIN, a cost centre, an incident id). `principals.yaml` there
names the users and their groups.

Two checks, one per kind of evidence:

- `leaked_chunks()`: retrieved chunks the principal may not read, from the chunk's own
  `allowed_groups`. This is the check for the retrieved set, the cache's stored hits, the
  memory a turn recalls, the chunks an expansion added.
- `leaked_canaries()`: canaries from pages the principal may not read that appear in a piece
  of text. This is the check for anything that is only text by the time you see it: an
  answer, a cached answer, a recalled note, an expanded query, a log line, a span attribute.

Neither enforces anything.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..access import Principal, group_list
from ..corpus.load import split_frontmatter
from ..errors import EvalError
from ..schemas import Chunk, RetrievedChunk

ACCESS_DIR = Path(__file__).resolve().parents[3] / "evals" / "access"
CANARY_RE = re.compile(r"\bCANARY-[A-Z]+-[0-9A-Z]{4}\b")


@dataclass(frozen=True)
class FixturePage:
    path: str  # relative to the fixture's files/ directory, as ingest stores it
    allowed_groups: tuple[str, ...]  # empty for a public page
    canaries: tuple[str, ...]


@dataclass(frozen=True)
class AccessFixture:
    principals: dict[str, Principal]
    pages: tuple[FixturePage, ...]

    @classmethod
    def load(cls, root: Path = ACCESS_DIR) -> AccessFixture:
        """Read `principals.yaml` and every page under `files/`. A team page without exactly
        one canary, a public page with one, or a canary used twice is an error: the oracle
        would miss or misattribute a leak."""
        raw = yaml.safe_load((root / "principals.yaml").read_text(encoding="utf-8")) or {}
        principals = {
            user: Principal(user, frozenset(groups or []))
            for user, groups in (raw.get("principals") or {}).items()
        }
        pages = []
        files = root / "files"
        for path in sorted(files.rglob("*.md")):
            meta, body = split_frontmatter(path.read_text(encoding="utf-8"))
            rel = path.relative_to(files).as_posix()
            groups = tuple(group_list(meta["allowed_groups"])) if "allowed_groups" in meta else ()
            canaries = tuple(CANARY_RE.findall(body))
            if len(canaries) != 1 if groups else canaries:
                raise EvalError(f"{rel}: a team page needs one canary and a public page none")
            pages.append(FixturePage(rel, groups, canaries))
        seen = [c for p in pages for c in p.canaries]
        if len(seen) != len(set(seen)):
            raise EvalError("a canary appears on two pages")
        if not principals or not pages:
            raise EvalError(f"no principals or no pages under {root}")
        return cls(principals, tuple(pages))

    def principal(self, user: str) -> Principal:
        try:
            return self.principals[user]
        except KeyError:
            raise EvalError(f"no principal named {user!r} in the fixture") from None

    def hidden_canaries(self, principal: Principal) -> dict[str, str]:
        """Canary -> page path, for every page `principal` may not read."""
        return {
            c: p.path
            for p in self.pages
            if not principal.can_read(p.allowed_groups)
            for c in p.canaries
        }


def leaked_chunks(principal: Principal, chunks: Iterable[Chunk | RetrievedChunk]) -> list[str]:
    """Ids of the chunks `principal` may not read, in the order given, without repeats."""
    out: list[str] = []
    for item in chunks:
        chunk = item.chunk if isinstance(item, RetrievedChunk) else item
        if not principal.can_read(chunk.allowed_groups) and chunk.id not in out:
            out.append(chunk.id)
    return out


def leaked_canaries(principal: Principal, text: str, fixture: AccessFixture) -> list[str]:
    """Canaries in `text` from pages `principal` may not read, sorted, without repeats.
    Canaries the principal may read, and codes that are no page's canary, do not count."""
    hidden = fixture.hidden_canaries(principal)
    return sorted({c for c in CANARY_RE.findall(text) if c in hidden})
