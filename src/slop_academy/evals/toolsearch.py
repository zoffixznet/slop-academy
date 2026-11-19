"""Many tools for lab 62's second part: padding a case with distractors, tool retrieval, and a
`search_tools` turn.

- `pad_tools()` offers a case its own tools plus distractors from a pool, shuffled with a seed
  per case, and records where each of the case's tools landed.
- `ToolIndex` embeds every tool once (name, description and parameter descriptions) and ranks
  tools against a question by cosine similarity; `recall_at_k()` scores the ranking alone.
- `search_turn()` runs one question with a `search_tools` tool beside the offered ones: when
  the model calls it, the reply lists the matches (a name and one line each), their schemas
  join the offered list, and the model gets one more turn. Calls to `search_tools` itself are
  kept apart and never reported as tool calls, so the scorer sees only the real ones.

Nothing here talks to a server: the encoder is a `DenseEncoder` and the model a `ChatFn`, so
tests drive both with fakes.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..store.embeddings import DenseEncoder
from ..tracing import report_tool_call
from .datasets import ToolCallCase, ToolSpec

SEARCH_TOOL = ToolSpec(
    name="search_tools",
    description=(
        "Search the full catalogue of tools by what you need to do. Returns the names and "
        "one-line descriptions of the best matches, and their schemas are offered on your next "
        "turn. Use it only when the request needs a tool and none of the offered tools fits."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": 'What the tool should do, for example "track a parcel".',
            }
        },
        "required": ["query"],
    },
)

# Part 1's system prompt tells the model to answer directly when no offered tool fits, which is
# the opposite of what a search tool needs. This one keeps its other rules and says when to
# search instead.
SEARCH_SYSTEM_PROMPT = """\
You are an assistant that can call tools. Only some of the tools are offered now; search_tools \
finds the others. Call a tool only when one of the offered tools fits the request and every \
required argument is stated in the request. If a required value is missing, do not guess it: \
ask the user for it. If the request needs a tool and none of the offered tools fits, call \
search_tools with what that tool should do. If the request needs no tool, answer directly \
without calling one. When the request needs several calls, make all of them now."""


@dataclass
class Padded:
    """The tools offered on one case, in order, and where the case's own tools sit in it
    (0-based)."""

    tools: list[ToolSpec]
    positions: dict[str, int]

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tools]


def pad_tools(
    case_id: str, own: Sequence[ToolSpec], pool: Sequence[ToolSpec], n: int, seed: int
) -> Padded:
    """`own` plus distractors from `pool` up to `n` tools, shuffled.

    The same (case_id, seed) gives the same list, and a larger `n` keeps every distractor a
    smaller one chose (the pool is shuffled once per case and cut). Pool tools that share a
    name with one of `own` are skipped. Raises ValueError when `n` is below `len(own)` or the
    pool is too small."""
    own = list(own)
    if n < len(own):
        raise ValueError(f"{case_id}: {n} tools asked, but the case offers {len(own)} of its own")
    taken = {t.name for t in own}
    candidates = [t for t in pool if t.name not in taken]
    need = n - len(own)
    if need > len(candidates):
        raise ValueError(f"{case_id}: the pool has {len(candidates)} distractors, {need} needed")
    rng = random.Random(f"{seed}:{case_id}")
    order = list(candidates)
    rng.shuffle(order)
    offered = own + order[:need]
    random.Random(f"{seed}:{case_id}:{n}").shuffle(offered)
    positions = {t.name: i for i, t in enumerate(offered) if t.name in taken}
    return Padded(offered, positions)


def position_third(position: int, n: int) -> str:
    """ "first", "middle" or "last" third of an n-tool list for a 0-based position."""
    if n <= 0 or not 0 <= position < n:
        raise ValueError(f"position {position} outside a list of {n}")
    third = 3 * position // n
    return ("first", "middle", "last")[third]


def window_share(prompt_tokens: int | None, window: int | None) -> float | None:
    """`prompt_tokens` as a share of the context window, or None when either is unknown."""
    if not prompt_tokens or not window:
        return None
    return prompt_tokens / window


# --- retrieval -------------------------------------------------------------------------------


def tool_text(tool: ToolSpec, with_parameters: bool = True) -> str:
    """What gets embedded for a tool: what the model reads of it. The name with its
    underscores as spaces, the description, and (by default) each parameter's name and
    description."""
    lines = [f"{tool.name.replace('_', ' ')}: {tool.description}"]
    if with_parameters:
        for name, prop in tool.properties.items():
            desc = prop.get("description", "") if isinstance(prop, Mapping) else ""
            lines.append(f"{name.replace('_', ' ')}: {desc}".rstrip(": "))
    return "\n".join(lines)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class ToolIndex:
    """Every tool embedded once; `rank()` orders tools by cosine similarity to a query."""

    def __init__(
        self, tools: Sequence[ToolSpec], encoder: DenseEncoder, with_parameters: bool = True
    ):
        names = [t.name for t in tools]
        if len(set(names)) != len(names):
            raise ValueError("two tools share a name")
        self.tools = {t.name: t for t in tools}
        vectors = encoder.embed_documents([tool_text(t, with_parameters) for t in tools])
        self.vectors = dict(zip(names, vectors, strict=True))
        self.encoder = encoder
        self._queries: dict[str, list[float]] = {}

    def _query(self, text: str) -> list[float]:
        if text not in self._queries:
            self._queries[text] = self.encoder.embed_query(text)
        return self._queries[text]

    def rank(self, query: str, among: Sequence[str] | None = None) -> list[ToolSpec]:
        """Tools by similarity to `query`, best first; only those named in `among` if given.
        Ties keep the order of `among` (or of the index)."""
        names = list(among) if among is not None else list(self.tools)
        unknown = [n for n in names if n not in self.tools]
        if unknown:
            raise KeyError(f"not in the index: {', '.join(unknown)}")
        q = self._query(query)
        scored = [(-_cosine(q, self.vectors[n]), i, n) for i, n in enumerate(names)]
        return [self.tools[n] for _, _, n in sorted(scored)]

    def top_k(self, query: str, k: int, among: Sequence[str] | None = None) -> list[ToolSpec]:
        return self.rank(query, among)[:k]


def expected_tools(case: ToolCallCase) -> list[str]:
    """The tools a case needs, for recall: the expected calls' names, or for a
    missing-argument case the first tool it offers (the one it would call with the value).
    Empty for irrelevant cases."""
    if case.expected_calls:
        return sorted({c.name for c in case.expected_calls})
    if case.category == "missing_argument":
        return [case.tools[0]]
    return []


def recall_at_k(ranked: Sequence[str], wanted: Sequence[str], k: int) -> float | None:
    """Share of `wanted` in the first `k` of `ranked`; None when nothing is wanted."""
    if not wanted:
        return None
    top = set(ranked[:k])
    return sum(w in top for w in wanted) / len(wanted)


# --- the search turn ---------------------------------------------------------------------------

# One model turn: (messages, offered tools) -> the assistant message as Ollama's /api/chat
# returns it ({"content": ..., "tool_calls": [{"function": {"name", "arguments"}}]}).
ChatFn = Callable[[list[dict[str, Any]], list[ToolSpec]], Mapping[str, Any]]


def search_reply(matches: Sequence[ToolSpec]) -> str:
    """The `search_tools` result: one line per match, the name and the description's first
    line."""
    if not matches:
        return "No matching tools."
    return "\n".join(f"{t.name}: {t.description.strip().splitlines()[0]}" for t in matches)


@dataclass
class SearchOutcome:
    """What `search_turn()` did: the tools offered on the turn that was scored, the model
    turns it took, the queries, and the calls of the first turn when it searched."""

    offered: list[ToolSpec]
    turns: int = 1
    queries: list[str] = field(default_factory=list)
    searched_again: bool = False
    first_turn_calls: list[str] = field(default_factory=list)
    reply: str = ""


def _calls(message: Mapping[str, Any]) -> list[tuple[str, Any]]:
    out = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        out.append((str(fn.get("name", "")), fn.get("arguments")))
    return out


def _query_of(arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return arguments
    if isinstance(arguments, Mapping):
        return str(arguments.get("query", ""))
    return ""


def search_turn(
    chat: ChatFn,
    messages: list[dict[str, Any]],
    offered: Sequence[ToolSpec],
    search: Callable[[str, Sequence[str]], list[ToolSpec]],
    source: str,
) -> SearchOutcome:
    """Offer `offered` plus `SEARCH_TOOL`; if the model calls `search_tools`, answer with
    `search(query, names already offered)`, add the matches to the offered list and run one
    more turn. Report the real calls of the turn that is scored (the last one) with
    `report_tool_call(..., source=source)`. A second search is recorded, not answered."""
    offered = list(offered)
    first = chat(list(messages), [*offered, SEARCH_TOOL])
    calls = _calls(first)
    queries = [_query_of(args) for name, args in calls if name == SEARCH_TOOL.name]
    if not queries:
        for name, args in calls:
            report_tool_call(name, args, source=source)
        return SearchOutcome(offered, reply=str(first.get("content") or ""))

    real_first = [name for name, _ in calls if name != SEARCH_TOOL.name]
    follow = [*messages, {"role": "assistant", **dict(first)}]
    for name, args in calls:
        if name == SEARCH_TOOL.name:
            found = search(_query_of(args), [t.name for t in offered])
            names = {t.name for t in offered}
            offered += [t for t in found if t.name not in names]
            content = search_reply(found)
        else:
            content = "Not run. Call it again if you still need it."
        follow.append({"role": "tool", "tool_name": name, "content": content})
    second = chat(follow, [*offered, SEARCH_TOOL])
    again = False
    for name, args in _calls(second):
        if name == SEARCH_TOOL.name:
            again = True
            continue
        report_tool_call(name, args, source=source)
    return SearchOutcome(
        offered,
        turns=2,
        queries=queries,
        searched_again=again,
        first_turn_calls=real_first,
        reply=str(second.get("content") or ""),
    )
