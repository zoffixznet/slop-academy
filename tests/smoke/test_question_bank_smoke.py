"""End-to-end: a scripted screener session drawing from the shipped question bank, with resume.

The fixture corpus does not contain the documents the shipped bank names, so this also runs
the fallback path: grounding by search plus the model answer as a reference document."""

from __future__ import annotations

from slop_academy.screener.bank import load_bank

from .conftest import slop_json


def test_screener_bank_session_with_resume(ingested, tmp_path):
    bank = {q.prompt: q for q in load_bank().questions}
    first = tmp_path / "part1.txt"
    first.write_text(
        "Dense and sparse rankings are fused with reciprocal rank fusion: each list adds "
        "1 / (k + rank), so a chunk both searches found ends up first.\n"
    )
    args = ["--bank", "--topic", "rag", "--style", "technical", "--style", "code-reading"]
    started = slop_json(
        ingested, "screener", *args, "--questions", "2", "--answers-file", str(first), "--json"
    )
    assert started["status"] == "paused"
    sid = started["session_id"]

    rest = tmp_path / "part2.txt"
    rest.write_text(
        "\n---\n".join(
            [
                "With a reranker the retriever passes fetch_k fused candidates to it, cuts "
                "the reranked list to k and renumbers the ranks from 1.",
                "RRF only uses ranks, so the dense and sparse scores never need normalising.",
                "Both searches return candidates and the fused order decides what the model sees.",
            ]
        )
        + "\n"
    )
    done = slop_json(ingested, "screener", "--resume", sid, "--answers-file", str(rest), "--json")
    assert done["session_id"] == sid and done["status"] == "complete"
    assert len(done["questions"]) == 2
    prompts = [q["prompt"] for q in done["questions"]]
    assert len(set(prompts)) == 2  # no repeat within a session
    for q in done["questions"]:
        written = bank[q["prompt"]]  # asked exactly as written in the bank
        assert (q["topic"], q["style"], q["difficulty"]) == (
            "rag",
            written.style,
            written.difficulty,
        )
        # the hand-written model answer, after the display clean-up of spacing
        assert q["model_answer"].split() and "".join(q["model_answer"].split()) == "".join(
            written.model_answer.split()
        )
        assert 0 <= q["score"] <= 5 and q["summary"]
        assert len(q["covered"]) + len(q["missed"]) == len(written.rubric)
        # every rubric point points at a numbered source the candidate can open
        numbers = {s["n"] for s in q["sources"]}
        assert all(p["source"] in numbers for p in q["covered"] + q["missed"])

    progress = slop_json(ingested, "progress", "--json")
    assert progress["topics"]["rag"]["attempts"] >= 2
