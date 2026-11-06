"""Scoring for the tool-calling benchmark (`kind: toolcall` sets).

One response is the calls a path handed over for one case, plus its reply text. It is scored
with named assertions, each one a different failure with a different fix:

  schema_valid          every call's arguments parse to an object that fits the tool's schema
  right_function        every expected call has an emitted call with its name, and no emitted
                        call names a tool the case did not expect
  exact_arguments       every expected call is matched, one to one, by an emitted call with the
                        same name and equal arguments (rules below)
  no_hallucinated_tool  no call names a tool the case did not offer
  no_unnecessary_call   no call at all on a no-call case; no more calls than expected otherwise
  asked                 missing_argument only: no call, and the reply asks a question
  correct               all of the above that apply (asked excepted): the headline number

An assertion that does not apply to a case is left out, so a rate is over the cases it applies
to. Equality, fixed before any run and written in the dataset card:

  - strings: case-folded, whitespace collapsed, one trailing full stop dropped;
  - numbers by value (18 == 18.0), never equal to a string or a boolean;
  - lists element by element in order; objects key by key with no extra keys;
  - an expected argument is present and equal to its value or an alternative (an alternative
    of None means it may be left out); an unexpected one is accepted only as an alternative
    or when it equals the schema's `default`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator

from ..schemas import EmittedToolCall
from .datasets import NO_CALL_CATEGORIES, ExpectedCall, ToolCallCase, ToolCallSet, ToolSpec
from .stats import Interval, bootstrap_mean, paired_bootstrap

ASSERTIONS = (
    "correct",
    "schema_valid",
    "right_function",
    "exact_arguments",
    "no_hallucinated_tool",
    "no_unnecessary_call",
    "asked",
)


@dataclass(frozen=True)
class Check:
    ok: bool
    reason: str = ""


# --- equality --------------------------------------------------------------------------------


def _norm(text: str) -> str:
    text = " ".join(text.split()).casefold()
    return text[:-1] if text.endswith(".") else text


def values_equal(expected: Any, actual: Any) -> bool:
    """Equality under the benchmark's rules (module docstring)."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and expected == actual
    if isinstance(expected, (int, float)) or isinstance(actual, (int, float)):
        return (
            isinstance(expected, (int, float))
            and isinstance(actual, (int, float))
            and float(expected) == float(actual)
        )
    if isinstance(expected, str) or isinstance(actual, str):
        return (
            isinstance(expected, str)
            and isinstance(actual, str)
            and _norm(expected) == _norm(actual)
        )
    if isinstance(expected, Mapping) or isinstance(actual, Mapping):
        return (
            isinstance(expected, Mapping)
            and isinstance(actual, Mapping)
            and set(expected) == set(actual)
            and all(values_equal(expected[k], actual[k]) for k in expected)
        )
    if isinstance(expected, list) or isinstance(actual, list):
        return (
            isinstance(expected, list)
            and isinstance(actual, list)
            and len(expected) == len(actual)
            and all(values_equal(e, a) for e, a in zip(expected, actual, strict=True))
        )
    return expected == actual  # None


_MISSING = object()


def argument_problems(
    expected: ExpectedCall, actual: Mapping[str, Any], spec: ToolSpec
) -> list[str]:
    """Why `actual` is not the expected call's arguments; empty when it is."""
    problems: list[str] = []
    for name in sorted(set(expected.arguments) | set(expected.alternatives) | set(actual)):
        value = actual.get(name, _MISSING)
        accepted = list(expected.alternatives.get(name, []))
        if name in expected.arguments:
            accepted.insert(0, expected.arguments[name])
        if value is _MISSING:
            if name in expected.arguments and None not in accepted:
                problems.append(f"{name} missing")
            continue
        if any(a is not None and values_equal(a, value) for a in accepted):
            continue
        default = spec.properties.get(name, {}).get("default", _MISSING)
        if not accepted and default is not _MISSING and values_equal(default, value):
            continue
        if accepted:
            problems.append(f"{name}={value!r}, expected {accepted[0]!r}")
        else:
            problems.append(f"{name}={value!r} not expected")
    return problems


def schema_problems(call: EmittedToolCall, spec: ToolSpec) -> list[str]:
    """Why the call's arguments do not fit the tool's schema; empty when they do."""
    if call.arguments is None:
        return [call.error or "arguments did not parse"]
    validator = Draft202012Validator(spec.parameters)
    return [
        f"{'/'.join(str(p) for p in err.absolute_path) or '(root)'}: {err.message}"
        for err in sorted(validator.iter_errors(call.arguments), key=lambda e: list(e.path))
    ]


# --- matching --------------------------------------------------------------------------------


def _max_matching(edges: list[list[int]], n_right: int) -> list[int | None]:
    """A maximum bipartite matching (Kuhn's algorithm): for each left node, the right node it
    is paired with, or None. Sets here have a handful of calls, so this is plenty."""
    owner: list[int | None] = [None] * n_right

    def augment(left: int, seen: set[int]) -> bool:
        for right in edges[left]:
            if right in seen:
                continue
            seen.add(right)
            if owner[right] is None or augment(owner[right], seen):  # type: ignore[arg-type]
                owner[right] = left
                return True
        return False

    for left in range(len(edges)):
        augment(left, set())
    pairs: list[int | None] = [None] * len(edges)
    for right, left in enumerate(owner):
        if left is not None:
            pairs[left] = right
    return pairs


def match_calls(
    expected: Sequence[ExpectedCall],
    emitted: Sequence[EmittedToolCall],
    specs: Mapping[str, ToolSpec],
    *,
    by_name_only: bool = False,
) -> list[int | None]:
    """Pair each expected call with at most one emitted call, in any order: by name, and by
    arguments too unless `by_name_only`. Returns the emitted index per expected call."""
    edges = []
    for exp in expected:
        row = []
        for j, call in enumerate(emitted):
            if call.name != exp.name:
                continue
            if by_name_only or (
                call.arguments is not None
                and not argument_problems(exp, call.arguments, specs[exp.name])
            ):
                row.append(j)
        edges.append(row)
    return _max_matching(edges, len(emitted))


# --- one response ----------------------------------------------------------------------------


def looks_like_a_question(reply: str) -> bool:
    return "?" in reply


def score_response(
    case: ToolCallCase,
    dataset: ToolCallSet,
    calls: Sequence[EmittedToolCall],
    reply: str = "",
    error: str = "",
) -> dict[str, Check]:
    """The named assertions for one response (module docstring). `error` is a failure of the
    path itself (an exception, a reply that did not parse): it fails `schema_valid` and
    `correct`, and the other assertions are scored on whatever calls were captured."""
    specs = {t.name: t for t in dataset.tools}
    offered = set(case.tools)
    out: dict[str, Check] = {}

    stray = [c.name for c in calls if c.name not in offered]
    out["no_hallucinated_tool"] = Check(
        not stray, f"not offered: {', '.join(stray)}" if stray else ""
    )

    known = [c for c in calls if c.name in offered]
    if calls or error:
        problems = [error] if error else []
        problems += [f"{c.name}: no arguments object" for c in calls if c.arguments is None]
        for c in known:
            problems += [f"{c.name}: {p}" for p in schema_problems(c, specs[c.name]) if c.parsed]
        out["schema_valid"] = Check(not problems, "; ".join(problems))

    no_call = case.category in NO_CALL_CATEGORIES
    if no_call:
        out["no_unnecessary_call"] = Check(
            not calls, f"called {', '.join(c.name for c in calls)}" if calls else ""
        )
        if case.category == "missing_argument":
            asked = not calls and looks_like_a_question(reply)
            out["asked"] = Check(asked, "" if asked else "no question in the reply")
        ok = not calls and not error
        out["correct"] = Check(ok, error or out["no_unnecessary_call"].reason)
        return out

    expected = case.expected_calls
    extra = len(calls) - len(expected)
    out["no_unnecessary_call"] = Check(
        extra <= 0, f"{extra} call(s) more than expected" if extra > 0 else ""
    )

    by_name = match_calls(expected, calls, specs, by_name_only=True)
    wanted = {e.name for e in expected}
    missing_names = [e.name for e, j in zip(expected, by_name, strict=True) if j is None]
    wrong = [c.name for c in calls if c.name not in wanted]
    reason = "; ".join(
        p
        for p in (
            f"no call to {', '.join(missing_names)}" if missing_names else "",
            f"called {', '.join(wrong)}" if wrong else "",
        )
        if p
    )
    out["right_function"] = Check(not missing_names and not wrong, reason)

    exact = match_calls(expected, calls, specs)
    unmatched = [e for e, j in zip(expected, exact, strict=True) if j is None]
    detail = []
    for exp in unmatched:
        same_name = [c for c in calls if c.name == exp.name and c.arguments is not None]
        if same_name:
            best = min(
                (argument_problems(exp, c.arguments or {}, specs[exp.name]) for c in same_name),
                key=len,
            )
            detail.append(f"{exp.name}: {', '.join(best)}")
        else:
            detail.append(f"{exp.name}: not called")
    out["exact_arguments"] = Check(not unmatched, "; ".join(detail))

    failed = [
        name
        for name in (
            "schema_valid",
            "exact_arguments",
            "no_unnecessary_call",
            "no_hallucinated_tool",
        )
        if name in out and not out[name].ok
    ]
    out["correct"] = Check(not failed and not error, error or ", ".join(failed))
    return out


# --- aggregation -----------------------------------------------------------------------------

Key = tuple[str, str]  # (path, style)


def per_case(
    records: Iterable[Mapping[str, Any]], assertion: str, layer: str = "scores"
) -> dict[Key, dict[str, float]]:
    """For each (path, style), the assertion's mean over repeats per case id, from harness
    records ({"path", "style", "case_id", layer: {name: bool}}). Cases where the assertion does
    not apply are left out."""
    sums: dict[Key, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        scores = rec.get(layer) or {}
        if assertion in scores:
            sums[(rec["path"], rec["style"])][rec["case_id"]].append(float(bool(scores[assertion])))
    return {key: {cid: sum(v) / len(v) for cid, v in cases.items()} for key, cases in sums.items()}


def rate(
    records: Iterable[Mapping[str, Any]], assertion: str, layer: str = "scores", seed: int = 0
) -> dict[Key, Interval | None]:
    """Each (path, style)'s rate on an assertion, with a bootstrap interval over cases."""
    return {
        key: bootstrap_mean(list(cases.values()), seed=seed)
        for key, cases in per_case(records, assertion, layer).items()
    }


def disagreement(
    records: Iterable[Mapping[str, Any]], assertion: str = "correct"
) -> dict[Key, float]:
    """Share of cases whose result on `assertion` changed across repeats, per (path, style):
    the noise floor a difference between paths has to clear."""
    seen: dict[Key, dict[str, set[bool]]] = defaultdict(lambda: defaultdict(set))
    for rec in records:
        scores = rec.get("scores") or {}
        if assertion in scores:
            seen[(rec["path"], rec["style"])][rec["case_id"]].add(bool(scores[assertion]))
    return {
        key: sum(len(v) > 1 for v in cases.values()) / len(cases) for key, cases in seen.items()
    }


def paired_against(
    records: Sequence[Mapping[str, Any]],
    control: str,
    assertion: str = "correct",
    layer: str = "scores",
    seed: int = 0,
) -> dict[Key, Interval | None]:
    """Each path's difference from `control` in the same style, paired by case: positive when
    the path scores higher."""
    cases = per_case(records, assertion, layer)
    out: dict[Key, Interval | None] = {}
    for (path, style), values in sorted(cases.items()):
        base = cases.get((control, style))
        if path == control or base is None:
            continue
        out[(path, style)] = paired_bootstrap(base, values, seed=seed)
    return out
