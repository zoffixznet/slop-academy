"""Lab 68 capstone checks and measurements the eval report does not print by itself.

    uv run python scripts/lab68_capstone.py check DATASET
    uv run python scripts/lab68_capstone.py overlap DATASET RETRIEVAL_RUN
    uv run python scripts/lab68_capstone.py quotes DATASET ENGINE CASE_ID [CASE_ID ...]
    uv run python scripts/lab68_capstone.py split DATASET RUN_A RUN_B
    uv run python scripts/lab68_capstone.py costs RUN [RUN ...]

`check` validates a golden set against the corpus `SLOP_CORPUS_MANIFEST` names, without a model
or the index: every case has a provenance mapping, every expected source matches at least one
chunk the ingest chunker makes from the fetched pages, and the ids are counted by prefix and
by `provenance.split` for the dataset card.

`overlap` compares drafted cases (`provenance.origin: synth`) with hand-written ones on two
things: hit@5 from a `--retrieval-only` run of the set, and lexical overlap, the share of a
question's content words (lowercased, stop words removed) that appear in its source chunk.
A draft's source chunk is the one its provenance names. A hand-written case has none, so it
gets the chunk of its first expected source with the highest overlap: that favours the
hand-written group, so a gap in the drafts' favour that survives it is not an artefact of
the choice. Each group gets a bootstrap interval, and the difference an unpaired one, since
the groups share no cases.

`quotes` runs an engine on the named cases with the citation check logged, and prints every
quote the check rejected, with where it stops matching its chunk. A run record keeps the answer
after the output guard has blanked a rejected quote, so this is how to read one. It needs the
model and the index, like `slop eval run`.

`split` is `slop eval diff` restricted to the cases of each `provenance.split` value: a change
designed from reading the dev cases' failures is judged on the holdout cases too.

`costs` prints mean latency, LLM calls and tokens per answer of each run with intervals.

A RUN is a directory under the runs dir (`slop eval list` names them) or its report.json.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from slop_academy import citations
from slop_academy.citations import normalise_quote, normalise_text, quote_in_chunk
from slop_academy.config import get_settings
from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.load import load_source
from slop_academy.corpus.manifest import load_manifest
from slop_academy.evals.datasets import GoldenCase, load_dataset
from slop_academy.evals.report import diff_results
from slop_academy.evals.stats import bootstrap_mean, fmt_interval, unpaired_bootstrap
from slop_academy.guardrails import checks
from slop_academy.schemas import Answer, Chunk, RetrievedChunk

# English function words and the words every question here starts with. Kept short on
# purpose: the measure is about the question's subject words, not about grammar.
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "to",
        "use",
        "using",
        "via",
        "was",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "without",
        "would",
        "you",
        "your",
        "should",
        "could",
        "get",
        "make",
        "want",
        "need",
        "there's",
        "i'm",
        "don't",
        "doesn't",
        "it's",
        "can't",
    ]
)
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def content_words(text: str) -> set[str]:
    """Distinct lowercased words of `text` without stop words. Identifiers are split at
    punctuation (`follow_redirects` gives follow and redirects), as BM25 tokenises them."""
    return {w for w in WORD.findall(text.lower()) if w not in STOP_WORDS and len(w) > 1}


def overlap(question: str, chunk_text: str) -> float | None:
    """Share of the question's content words that appear in the chunk. None when the question
    has none to compare."""
    words = content_words(question)
    if not words:
        return None
    return len(words & content_words(chunk_text)) / len(words)


def corpus_chunks() -> list[Chunk]:
    """Every chunk the ingest would make from the fetched pages of the configured corpus."""
    s = get_settings()
    manifest = load_manifest()
    chunks: list[Chunk] = []
    for source in manifest.sources:
        for doc in load_source(manifest, source, s.corpus_dir):
            chunks.extend(chunk_document(doc, s.chunk_size, s.chunk_overlap))
    return chunks


def matching(case: GoldenCase, chunks: Iterable[Chunk], first_only: bool = False) -> list[Chunk]:
    sources = case.expected_sources[:1] if first_only else case.expected_sources
    return [c for c in chunks if any(e.matches(c.source, c.path, c.heading) for e in sources)]


def origin(case: GoldenCase) -> str:
    return str((case.provenance or {}).get("origin", "none"))


def split_of(case: GoldenCase) -> str:
    return str((case.provenance or {}).get("split", "none"))


def source_chunk(case: GoldenCase, chunks: list[Chunk]) -> Chunk | None:
    """The chunk a case was written from: a draft's own, or for any other case the best
    overlapping chunk of its first expected source (see the module docstring)."""
    wanted = (case.provenance or {}).get("chunk")
    if wanted:
        return next((c for c in chunks if c.id == wanted), None)
    candidates = matching(case, chunks, first_only=True)
    if not candidates:
        return None
    return max(candidates, key=lambda c: overlap(case.question, c.text) or 0.0)


def golden_cases(path: str) -> list[GoldenCase]:
    ds = load_dataset(path)
    return [c for c in ds.cases if isinstance(c, GoldenCase)]


def check(path: str) -> list[str]:
    """Problems with a golden set, as lines; empty when there are none. Prints the counts."""
    cases = golden_cases(path)
    chunks = corpus_chunks()
    problems = []
    for case in cases:
        if not case.provenance:
            problems.append(f"{case.id}: no provenance")
        if case.should_refuse:
            if case.expected_sources or case.key_points:
                problems.append(f"{case.id}: a refusal case lists sources or key points")
            continue
        if not case.expected_sources:
            problems.append(f"{case.id}: no expected sources")
        if not case.key_points:
            problems.append(f"{case.id}: no key points")
        for e in case.expected_sources:
            if not any(e.matches(c.source, c.path, c.heading) for c in chunks):
                problems.append(f"{case.id}: no chunk matches {e.source}:{e.path} {e.heading!r}")
        wanted = (case.provenance or {}).get("chunk")
        if wanted and not any(c.id == wanted for c in chunks):
            problems.append(f"{case.id}: provenance chunk {wanted} is not in the corpus")
    prefixes = Counter(c.id.split("-")[0] for c in cases)
    splits = Counter((c.id.split("-")[0], split_of(c)) for c in cases)
    print(f"{len(cases)} cases, {len(chunks)} chunks in the corpus")
    for prefix, n in sorted(prefixes.items()):
        parts = ", ".join(f"{s} {k}" for (p, s), k in sorted(splits.items()) if p == prefix)
        print(f"  {prefix}-  {n:3d}  ({parts})")
    for line in problems:
        print(f"  problem: {line}")
    return problems


def report(name: str) -> dict[str, Any]:
    path = Path(name)
    if not path.exists():
        path = get_settings().runs_dir / name
    if path.is_dir():
        path = path / "report.json"
    return json.loads(path.read_text(encoding="utf-8"))


def first_trials(rep: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in rep["cases"]:
        rows.setdefault(row["id"], row)
    return rows


def overlap_table(cases: list[GoldenCase], chunks: list[Chunk], rep: dict[str, Any]) -> dict:
    """Per group (synth, hand): hit@5 and lexical overlap with intervals, and the unpaired
    difference synth minus hand. Refusal cases are left out: they have no source."""
    rows = first_trials(rep)
    groups: dict[str, dict[str, list[float]]] = {}
    per_case = []
    for case in cases:
        if case.should_refuse:
            continue
        chunk = source_chunk(case, chunks)
        lex = overlap(case.question, chunk.text) if chunk else None
        hit = rows.get(case.id, {}).get("scores", {}).get("hit@5")
        group = groups.setdefault(origin(case), {"hit@5": [], "overlap": []})
        if hit is not None:
            group["hit@5"].append(float(hit))
        if lex is not None:
            group["overlap"].append(lex)
        per_case.append({"id": case.id, "origin": origin(case), "hit@5": hit, "overlap": lex})
    out: dict[str, Any] = {"groups": {}, "difference": {}, "cases": per_case}
    for name, values in groups.items():
        out["groups"][name] = {
            metric: {"n": len(v), "interval": bootstrap_mean(v)} for metric, v in values.items()
        }
    if "synth" in groups and "hand" in groups:
        for metric in ("hit@5", "overlap"):
            out["difference"][metric] = unpaired_bootstrap(
                groups["hand"][metric], groups["synth"][metric]
            )
    return out


def print_overlap(table: dict) -> None:
    for name, metrics in sorted(table["groups"].items()):
        for metric, m in metrics.items():
            iv = m["interval"]
            shown = fmt_interval(iv.mean, (iv.lo, iv.hi)) if iv else "n/a"
            print(f"{name:6s} {metric:8s} n={m['n']:3d}  {shown}")
    for metric, iv in table["difference"].items():
        shown = fmt_interval(iv.mean, (iv.lo, iv.hi)) if iv else "n/a"
        print(f"synth - hand {metric:8s} {shown}  (unpaired)")
    ranked = sorted(
        (c for c in table["cases"] if c["overlap"] is not None), key=lambda c: c["overlap"]
    )
    for name in sorted(table["groups"]):
        mine = [c for c in ranked if c["origin"] == name]
        low = ", ".join(f"{c['id']} {c['overlap']:.2f}" for c in mine[:5])
        high = ", ".join(f"{c['id']} {c['overlap']:.2f}" for c in mine[-5:])
        print(f"{name}: lowest {low}; highest {high}")


def quote_break(quote: str, chunk_text: str) -> dict[str, Any]:
    """Where a quote stops matching its chunk, both normalised as the citation check
    normalises them: how many characters of the quote's start appear in the chunk, out of how
    many, and the next characters of the quote and of the chunk from that point."""
    q, t = normalise_quote(quote), normalise_text(chunk_text)
    # A prefix of a prefix found in the chunk is found too, so the longest one is a bisection.
    lo, hi = 0, len(q)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if q[:mid] in t:
            lo = mid
        else:
            hi = mid - 1
    at = t.find(q[:lo]) if lo else -1
    return {
        "matched": lo,
        "length": len(q),
        "quote_next": q[lo : lo + 40],
        "chunk_next": t[at + lo : at + lo + 40] if at >= 0 else "",
    }


def rejected_quotes(answer: Answer, retrieved: list[RetrievedChunk]) -> list[dict[str, Any]]:
    """Each quote of `answer` the citation check rejects (its chunk was retrieved but the quote
    is not in it), with `quote_break` on that chunk."""
    if answer.refused:
        return []
    text_of = {r.chunk.id: r.chunk.text for r in retrieved}
    out = []
    for c in answer.citations:
        cid = c.chunk_id.strip()
        if cid in text_of and not quote_in_chunk(c.quote, text_of[cid]):
            out.append({"chunk_id": cid, "quote": c.quote, **quote_break(c.quote, text_of[cid])})
    return out


def log_rejected_quotes(seen: list[dict[str, Any]]) -> Callable[[], None]:
    """Wrap the citation check so every quote it rejects, on an engine's retry or at the output
    guard, is appended to `seen`. Returns the function that unwraps it. Both callers look the
    check up by name at call time: `citation_problems` in `slop_academy.citations` and
    `check_citations` in `slop_academy.guardrails.checks`."""
    original = citations.citation_issues

    def logged(answer: Answer, retrieved: list[RetrievedChunk]) -> list:
        seen.extend(rejected_quotes(answer, retrieved))
        return original(answer, retrieved)

    citations.citation_issues = logged
    checks.citation_issues = logged

    def undo() -> None:
        citations.citation_issues = original
        checks.citation_issues = original

    return undo


def probe_quotes(path: str, engine: str, ids: list[str]) -> int:
    """Run `engine` on the cases `ids` and print each distinct quote the check rejected, with
    where it stops matching. Needs the model and the index, like `slop eval run`."""
    from slop_academy.engines.base import build_engine
    from slop_academy.runtime import build_runtime

    cases = {c.id: c for c in golden_cases(path)}
    missing = [i for i in ids if i not in cases]
    if missing:
        print(f"not in {path}: {', '.join(missing)}", file=sys.stderr)
        return 2
    eng = build_engine(engine, build_runtime(get_settings()))
    seen: list[dict[str, Any]] = []
    undo = log_rejected_quotes(seen)
    try:
        for cid in ids:
            seen.clear()
            result = eng.answer(cases[cid].question)
            tries = Counter((q["chunk_id"], q["quote"]) for q in seen)
            print(f"== {cid}: {result.status}, {len(tries)} rejected quote(s)")
            for q in {(q["chunk_id"], q["quote"]): q for q in seen}.values():
                n = tries[(q["chunk_id"], q["quote"])]
                print(f"  {q['chunk_id']} (rejected {n}x) {q['quote'][:200]!r}")
                print(
                    f"    {q['matched']}/{q['length']} chars match; then quote "
                    f"{q['quote_next']!r}, chunk {q['chunk_next']!r}"
                )
    finally:
        undo()
    return 0


def subset(rep: dict[str, Any], ids: set[str]) -> dict[str, Any]:
    return {**rep, "cases": [row for row in rep["cases"] if row["id"] in ids]}


def split_diffs(cases: list[GoldenCase], a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """`diff_results` on every split's cases (the refusal cases with them), plus all of them."""
    by_split: dict[str, set[str]] = {}
    for case in cases:
        by_split.setdefault(split_of(case), set()).add(case.id)
    by_split["all"] = {c.id for c in cases}
    s = get_settings()
    return {
        name: diff_results(
            subset(a, ids), subset(b, ids), resamples=s.bootstrap_resamples, seed=s.bootstrap_seed
        )
        for name, ids in sorted(by_split.items())
    }


def print_split(diffs: dict[str, Any], metrics: tuple[str, ...]) -> None:
    for name, diff in diffs.items():
        print(f"== {name}")
        for m in diff["metrics"]:
            if m["metric"] not in metrics or m["delta"] is None:
                continue
            lo, hi = m["interval"]
            print(
                f"  {m['metric']:18s} {m['a']:.2f} -> {m['b']:.2f}  "
                f"{m['delta']:+.2f} [{lo:+.2f}, {hi:+.2f}] n={m['n']}  {m['verdict']}"
            )


def costs(rep: dict[str, Any]) -> dict[str, Any]:
    """Mean latency, LLM calls and tokens per answer, each with its interval."""
    rows = list(first_trials(rep).values())
    out = {}
    for key in ("latency_s", "llm_calls", "input_tokens", "output_tokens"):
        values = [float(r[key]) for r in rows if r.get(key) is not None]
        out[key] = bootstrap_mean(values)
    return out


SPLIT_METRICS = (
    "coverage",
    "faithfulness",
    "citations_valid",
    "refusal_correct",
    "not_blocked",
    "hit@5",
    "mean_latency_s",
    "mean_llm_calls",
)


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "check":
        return 1 if check(argv[1]) else 0
    if len(argv) == 3 and argv[0] == "overlap":
        print_overlap(overlap_table(golden_cases(argv[1]), corpus_chunks(), report(argv[2])))
        return 0
    if len(argv) >= 4 and argv[0] == "quotes":
        return probe_quotes(argv[1], argv[2], argv[3:])
    if len(argv) == 4 and argv[0] == "split":
        diffs = split_diffs(golden_cases(argv[1]), report(argv[2]), report(argv[3]))
        print_split(diffs, SPLIT_METRICS)
        return 0
    if len(argv) >= 2 and argv[0] == "costs":
        for name in argv[1:]:
            parts = []
            for key, iv in costs(report(name)).items():
                shown = fmt_interval(iv.mean, (iv.lo, iv.hi), digits=1) if iv else "n/a"
                parts.append(f"{key} {shown}")
            print(f"{name}: " + "; ".join(parts))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
