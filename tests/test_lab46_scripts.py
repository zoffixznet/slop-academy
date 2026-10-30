"""The lab 46 scripts end to end on the fixture bank with the fake structured chat: the
export writes the split, the turns and one grade per (question, rung) and resumes; the
measurement grades the held-out ladder per grader and repeat; the statistics print the table."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from slop_academy.schemas import Grade
from slop_academy.screener import distill
from slop_academy.screener.session import run_scripted, session_options
from test_question_bank import _fixture_bank
from test_screener import DocGroundedChat

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_export_writes_the_split_the_turns_and_the_grades_and_resumes(runtime, tmp_path):
    runtime.settings.question_bank = _fixture_bank(tmp_path)
    export = _script("lab46_export")
    out = tmp_path / "lab46" / "grades.jsonl"
    chat = DocGroundedChat(score=4)
    assert export.main(["--out", str(out), "--heldout-per-topic", "1"], rt=runtime, chat=chat) == 0
    heldout = distill.read_ids(out.with_name("heldout.txt").read_text(encoding="utf-8"))
    assert len(heldout) == 2
    turns = _jsonl(out.with_name("turns.jsonl"))
    assert sorted(t["question_id"] for t in turns) == [
        "langgraph-debugging-01",
        "rag-technical-01",
        "rag-technical-02",
    ]
    rows = _jsonl(out)
    assert len(rows) == 15 and chat.calls == 15
    assert {(r["question_id"], r["rung"]) for r in rows} == {
        (t["question_id"], rung) for t in turns for rung in distill.RUNGS
    }
    assert sum(r["heldout"] for r in rows) == 10
    assert all(r["heldout"] == (r["question_id"] in heldout) for r in rows)
    strong = next(
        r for r in rows if r["question_id"] == "rag-technical-01" and r["rung"] == "strong"
    )
    assert strong["prompt"][1]["content"].endswith(
        "Run both searches and fuse their rankings with RRF."
    )
    assert strong["score"] == 4 and strong["llm_calls"] == 1 and strong["latency_s"] >= 0
    assert json.loads(strong["completion"][0]["content"])["score"] == 4
    # A second run finds everything on file and grades nothing.
    again = DocGroundedChat(score=1)
    export.main(["--out", str(out)], rt=runtime, chat=again)
    assert again.calls == 0 and len(_jsonl(out)) == 15
    # A chunked run stops at the limit and the next one grades only what is missing.
    chunked = tmp_path / "chunked" / "grades.jsonl"
    export.main(["--out", str(chunked), "--limit", "4", "--heldout-first"], rt=runtime, chat=chat)
    first = _jsonl(chunked)
    assert len(first) == 4 and all(r["heldout"] for r in first)
    export.main(["--out", str(chunked)], rt=runtime, chat=chat)
    assert len(_jsonl(chunked)) == 15


def test_export_adds_the_typed_answers_of_recorded_sessions(runtime, tmp_path):
    bank_path = _fixture_bank(tmp_path)
    runtime.settings.question_bank = bank_path
    opts = session_options(["rag"], ["technical"], "basic", "bank", bank_path)
    summary = run_scripted(
        runtime, ["dense plus sparse, fused"], 1, model=DocGroundedChat(score=2), options=opts
    )
    export = _script("lab46_export")
    out = tmp_path / "lab46" / "grades.jsonl"
    chat = DocGroundedChat(score=3)
    export.main(
        ["--out", str(out), "--no-bank", "--session", summary.session_id], rt=runtime, chat=chat
    )
    (turn,) = _jsonl(out.with_name("turns.jsonl"))
    assert turn["question_id"] == "rag-technical-01" and turn["answers"] == {
        "typed": "dense plus sparse, fused"
    }
    (row,) = _jsonl(out)
    assert (row["rung"], row["score"], row["recorded_score"]) == ("typed", 3, 2)
    # The same session again adds nothing; the bank ladder can still be added afterwards.
    export.main(["--out", str(out), "--session", summary.session_id], rt=runtime, chat=chat)
    assert len(_jsonl(out.with_name("turns.jsonl"))) == 4 and len(_jsonl(out)) == 16


def test_measure_and_stats_cover_each_grader_item_and_repeat(runtime, tmp_path, capsys):
    runtime.settings.question_bank = _fixture_bank(tmp_path)
    export, measure, stats = (
        _script("lab46_export"),
        _script("lab46_measure"),
        _script("lab46_stats"),
    )
    out = tmp_path / "lab46" / "grades.jsonl"
    export.main(["--out", str(out), "--heldout-per-topic", "1"], rt=runtime, chat=DocGroundedChat())
    turns = out.with_name("turns.jsonl")
    measured = out.with_name("measure.jsonl")
    chats = {"ollama:teacher": DocGroundedChat(score=5), "ollama:student": DocGroundedChat(score=3)}
    argv = ["--grader", "ollama:teacher", "--grader", "ollama:student", "--turns", str(turns)]
    assert measure.main([*argv, "--repeats", "2"], chats=chats) == 0
    rows = _jsonl(measured)
    assert len(rows) == 2 * 2 * 5 * 2  # graders x held-out questions x rungs x repeats
    assert len({(r["grader"], r["question_id"], r["rung"], r["repeat"]) for r in rows}) == 40
    assert chats["ollama:teacher"].calls == 20 and chats["ollama:student"].calls == 20
    assert {r["score"] for r in rows if r["grader"] == "ollama:student"} == {3}
    assert set(rows[0]) >= {"covered", "missed", "llm_calls", "dropped_citations", "latency_s"}
    # More repeats on the same file grade only the missing repeat.
    measure.main([*argv, "--repeats", "3"], chats=chats)
    assert len(_jsonl(measured)) == 60 and chats["ollama:teacher"].calls == 30
    # A limit stops the run early and the rest comes on the next run.
    measure.main([*argv, "--repeats", "4", "--limit", "7"], chats=chats)
    assert len(_jsonl(measured)) == 67
    # The export's held-out grades are the teacher's first repeat in a fresh file.
    fresh = out.with_name("fresh.jsonl")
    importer = {"ollama:teacher": DocGroundedChat(score=5)}
    measure.main(
        [
            "--grader",
            "ollama:teacher",
            "--turns",
            str(turns),
            "--out",
            str(fresh),
            "--repeats",
            "1",
            "--import-grades",
            str(out),
            "--import-as",
            "ollama:teacher",
        ],
        chats=importer,
    )
    imported = _jsonl(fresh)
    assert len(imported) == 10 and importer["ollama:teacher"].calls == 0
    assert {r["repeat"] for r in imported} == {1} and {r["score"] for r in imported} == {4}
    assert set(imported[0]) == set(rows[0])

    report = tmp_path / "stats.json"
    stats.main(
        [
            str(measured),
            "--reference",
            "ollama:teacher",
            "--base",
            "ollama:student",
            "--tuned",
            "ollama:student",
            "--grades",
            str(out),
            "--json",
            str(report),
            "--resamples",
            "50",
        ]
    )
    printed = capsys.readouterr().out
    assert "exact agreement with `ollama:teacher`" in printed
    assert "| `ollama:teacher` | `ollama:student` |" in printed
    assert "no detectable difference" in printed  # the tuned grader is the base here
    numbers = json.loads(report.read_text(encoding="utf-8"))
    assert numbers["graders"]["ollama:teacher"]["exact"]["mean"] == 1.0
    assert numbers["graders"]["ollama:student"]["exact"]["mean"] == 0.0
    assert numbers["graders"]["ollama:student"]["abs_error"]["mean"] == 2.0
    assert numbers["training"]["rows"] == 15


def test_training_warmup_is_three_percent_of_the_optimizer_steps_and_at_least_one():
    train = _script("lab46_train")
    assert train.warmup_steps(501, 8, 2) == 4  # 63 steps per epoch, 126 in all
    assert train.warmup_steps(10, 8, 1) == 1
    assert isinstance(train.warmup_steps(501, 8, 2), int)


class _NeverValidChat(DocGroundedChat):
    """A grader whose output never matches the Grade schema, like a small model that runs
    out of tokens in the middle of the JSON."""

    def with_structured_output(self, schema, *, method=None, include_raw=False, **kwargs):
        def respond(messages):
            self.calls += 1
            raw = AIMessage(content='{"covered": [1], "feedback": "The answer')
            return {"raw": raw, "parsed": None, "parsing_error": ValueError("truncated JSON")}

        return RunnableLambda(respond)


def test_measure_records_a_grader_that_never_produces_a_valid_grade(runtime, tmp_path, capsys):
    runtime.settings.question_bank = _fixture_bank(tmp_path)
    export, measure, stats = (
        _script("lab46_export"),
        _script("lab46_measure"),
        _script("lab46_stats"),
    )
    out = tmp_path / "lab46" / "grades.jsonl"
    export.main(["--out", str(out), "--heldout-per-topic", "1"], rt=runtime, chat=DocGroundedChat())
    turns = out.with_name("turns.jsonl")
    measured = out.with_name("measure.jsonl")
    chats = {"ollama:teacher": DocGroundedChat(score=5), "ollama:broken": _NeverValidChat()}
    argv = ["--grader", "ollama:teacher", "--grader", "ollama:broken", "--turns", str(turns)]
    assert measure.main([*argv, "--repeats", "1"], chats=chats) == 0
    broken = [r for r in _jsonl(measured) if r["grader"] == "ollama:broken"]
    assert len(broken) == 10 and {r["score"] for r in broken} == {None}
    retries = runtime.settings.output_retries
    assert all(r["llm_calls"] == retries + 1 and "Grade" in r["error"] for r in broken)
    assert chats["ollama:broken"].calls == 10 * (retries + 1)
    # A failure is a measured outcome: the next run does not grade it again.
    measure.main([*argv, "--repeats", "1"], chats=chats)
    assert chats["ollama:broken"].calls == 10 * (retries + 1)

    report = tmp_path / "stats.json"
    stats.main(
        [str(measured), "--reference", "ollama:teacher", "--json", str(report), "--resamples", "50"]
    )
    printed = capsys.readouterr().out
    assert "| grades with no valid output | 0 | 10 |" in printed
    numbers = json.loads(report.read_text(encoding="utf-8"))["graders"]["ollama:broken"]
    assert numbers["failures"] == 10 and numbers["grades"] == 0 and numbers["exact"] is None
    assert numbers["llm_calls"] == retries + 1


def test_export_reorder_rewrites_the_completions_on_file_and_grades_nothing(runtime, tmp_path):
    runtime.settings.question_bank = _fixture_bank(tmp_path)
    export = _script("lab46_export")
    out = tmp_path / "lab46" / "grades.jsonl"
    export.main(["--out", str(out), "--heldout-per-topic", "1"], rt=runtime, chat=DocGroundedChat())
    rows = _jsonl(out)
    # An export written before the key-order fix: the declared order, score first.
    for r in rows:
        grade = json.loads(r["completion"][0]["content"])
        r["completion"][0]["content"] = json.dumps({k: grade[k] for k in Grade.model_fields})
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    chat = DocGroundedChat()
    assert export.main(["--out", str(out), "--reorder"], rt=runtime, chat=chat) == 0
    assert chat.calls == 0
    again = _jsonl(out)
    assert len(again) == len(rows)
    for before, after in zip(rows, again, strict=True):
        content = after["completion"][0]["content"]
        assert next(iter(json.loads(content))) == "covered"
        assert json.loads(content) == json.loads(before["completion"][0]["content"])
        assert {k: v for k, v in after.items() if k != "completion"} == {
            k: v for k, v in before.items() if k != "completion"
        }
