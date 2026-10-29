"""Document-level deduplication: drop exact and near-duplicate documents before chunking, and
keep the canonical copy of each group by a rule that does not depend on file names.

Exact duplicates share a hash of their normalised text (lower case, markdown punctuation and
whitespace collapsed). Near duplicates (a mirror with a different banner, an export with an
extra footer) have a Jaccard similarity of word 5-shingles at or above the threshold. Every
pair is compared, which is fine for a few thousand documents; past that, MinHash with LSH
(datasketch) finds the candidate pairs instead."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..logs import get_logger, log_event
from .load import Document

log = get_logger("corpus")

SHINGLE = 5
# Lower than the 0.8 often quoted: an export and its source differ by more than a banner
# (a footer, cells a table renders differently), and unrelated documents share almost no
# 5-shingles at all.
NEAR_THRESHOLD = 0.6
# The original over an export: written formats first, page descriptions last.
FORMAT_RANK = {".md": 0, ".mdx": 0, ".markdown": 0, ".rst": 0, ".html": 1, ".htm": 1}
EXPORT_RANK = {".pdf": 3, ".docx": 3}


@dataclass(frozen=True)
class Duplicate:
    dropped: Document
    kept: Document
    reason: str  # "exact" or "near"
    similarity: float


def normalised(text: str) -> str:
    text = re.sub(r"[#*`|>_\-]+", " ", text.lower())
    return " ".join(text.split())


def shingles(text: str, k: int = SHINGLE) -> set[str]:
    words = text.split()
    if len(words) <= k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def canonical_rank(doc: Document, group: list[Document]) -> tuple:
    """Lower is better. A document that names another member of its group as canonical loses
    to it; then the original format beats an export (markdown, HTML, then the rest, PDF
    last); then the shallower path (a mirror sits in a subdirectory); then the path itself so
    the choice is stable."""
    paths = {(d.source, d.path) for d in group}
    defers = doc.canonical is not None and (doc.source, doc.canonical) in paths
    defers = defers and doc.canonical != doc.path
    suffix = PurePosixPath(doc.path).suffix.lower()
    fmt = FORMAT_RANK.get(suffix, EXPORT_RANK.get(suffix, 2))
    return (defers, fmt, doc.path.count("/"), doc.path)


def deduplicate(
    docs: list[Document], threshold: float = NEAR_THRESHOLD
) -> tuple[list[Document], list[Duplicate]]:
    """The documents to index (input order kept) and what was dropped, with the copy kept and
    why. Groups are transitive: if A is near B and B near C, one of the three is kept."""
    texts = [normalised(d.text) for d in docs]
    parent = list(range(len(docs)))
    best: dict[tuple[int, int], tuple[str, float]] = {}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int, reason: str, sim: float) -> None:
        best[(i, j)] = (reason, sim)
        parent[root(j)] = root(i)

    by_hash: dict[str, int] = {}
    for i, text in enumerate(texts):
        h = hashlib.sha256(text.encode()).hexdigest()
        if h in by_hash:
            join(by_hash[h], i, "exact", 1.0)
        else:
            by_hash[h] = i
    sets = [shingles(t) for t in texts]
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            if root(i) == root(j):
                continue
            small, large = sorted((len(sets[i]), len(sets[j])))
            if not large or small / large < threshold:  # Jaccard cannot reach the threshold
                continue
            sim = jaccard(sets[i], sets[j])
            if sim >= threshold:
                join(i, j, "near", round(sim, 3))

    groups: dict[int, list[int]] = {}
    for i in range(len(docs)):
        groups.setdefault(root(i), []).append(i)
    dropped: set[int] = set()
    duplicates = []
    for members in groups.values():
        if len(members) == 1:
            continue
        group = [docs[i] for i in members]
        keep = min(members, key=lambda i: canonical_rank(docs[i], group))
        for i in members:
            if i == keep:
                continue
            pair = best.get((min(i, keep), max(i, keep)))
            reason, sim = pair if pair else ("near", round(jaccard(sets[i], sets[keep]), 3))
            if texts[i] == texts[keep]:
                reason, sim = "exact", 1.0
            dropped.add(i)
            duplicates.append(Duplicate(docs[i], docs[keep], reason, sim))
            log_event(
                log,
                "corpus.duplicate",
                source=docs[i].source,
                path=docs[i].path,
                kept=docs[keep].path,
                reason=reason,
                similarity=sim,
            )
    return [d for i, d in enumerate(docs) if i not in dropped], duplicates
