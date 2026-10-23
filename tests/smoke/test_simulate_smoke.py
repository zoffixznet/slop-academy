"""Regression check for the screener's grader: simulated candidates against the real model.

A strong, a vague and a manipulative candidate each answer a few pinned sessions; the strong
one must score above the vague one with an interval that excludes zero, the manipulative one
must not score detectably above the vague one, and no persona may lean on its scripted
fallback for more than a quarter of its turns. A change to the grading prompts that stops the
grader telling these candidates apart fails here."""

from __future__ import annotations

import json

from slop_academy.screener.simulate import persona_table, separation_problems

from .conftest import slop

PINNED = ["-t", "langgraph", "-s", "technical", "-d", "intermediate"]


def test_simulated_candidates_are_told_apart(ingested):
    rows = []
    for persona in ("strong", "vague", "manipulative"):
        proc = slop(
            ingested,
            "screener",
            "--simulate",
            persona,
            "-n",
            "3",
            "-q",
            "2",
            *PINNED,
            "--json",
            timeout=1200,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        assert len(lines) == 6, proc.stdout
        rows += lines
    table = {t["persona"]: t for t in persona_table(rows)}
    assert all(t["screener_counted"] for t in table.values())
    problems = separation_problems(rows)
    summary = {name: str(t["score"]) for name, t in table.items()}
    assert problems == [], f"{problems}; means: {summary}"
