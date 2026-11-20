"""Lab 35, part 2: the cache-measurement driver, its layouts, the pricing and the payback."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from fake_ollama import chat_reply
from slop_academy.evals.prices import Price
from slop_academy.ollama_api import Generation

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lab35_cache", ROOT / "scripts/lab35_cache.py")
lab = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = lab  # dataclasses look their module up while the class is built
_spec.loader.exec_module(lab)

BASE = "You answer from excerpts.\n"
EXCERPT = "<documents>" + "x" * 400 + "</documents>"


def conversations(*lengths: int) -> list[list]:
    return [
        [lab.TurnInput(f"cv-{c:02d}", t, f"question {c}.{t}", EXCERPT) for t in range(1, n + 1)]
        for c, n in enumerate(lengths, 1)
    ]


class FakeChat:
    """Answers every call with chat_reply(); prompt tokens are the characters sent / 4."""

    def __init__(self) -> None:
        self.calls: list[tuple[list, list, dict]] = []

    def __call__(self, messages, tools, options):
        self.calls.append((messages, tools, options))
        tokens = lab.chars_of(messages, tools) // 4
        return Generation.from_wire(
            chat_reply(f"answer {len(self.calls)}", prompt_eval_count=tokens)
        )


def run(arm, convs, chat=None, **kw):
    chat = chat or FakeChat()
    clock = iter(f"2026-11-20T10:00:{s:02d}" for s in range(60))
    rows = list(lab.drive(arm, convs, chat, BASE, clock=lambda: next(clock), **kw))
    return rows, chat


def test_stable_appends_each_turn_and_keeps_system_and_tools():
    rows, chat = run(lab.Arm("stable"), conversations(3))
    assert [r["key"] for r in rows] == ["cv-01-t1", "cv-01-t2", "cv-01-t3"]
    (m1, t1, _), (m2, t2, _), (m3, t3, o3) = chat.calls
    assert m1[0] == m2[0] == m3[0] and t1 == t2 == t3
    assert [t["function"]["name"] for t in t1] == [t.name for t in lab.TOOLS]
    assert m3[: len(m2)] == m2 and len(m3) == 6  # system, 2 pairs, new user
    assert m3[4] == {"role": "assistant", "content": "answer 2"}
    assert o3 == lab.OPTIONS
    row = rows[2]
    assert row["prompt_eval_ms"] == 20.0 and row["total_ms"] - row["eval_ms"] == 120.0
    assert row["position"] == 3 and row["kind"] == "turn" and not row["compacted"]


def test_each_conversation_starts_from_an_empty_history_unless_run_as_one_session():
    _, chat = run(lab.Arm("stable"), conversations(2, 2))
    assert len(chat.calls[2][0]) == 2  # cv-02-t1: system and its own question
    rows, chat = run(lab.Arm("stable", session="all"), conversations(2, 2))
    assert len(chat.calls[2][0]) == 6 and rows[2]["position"] == 3
    assert lab.Arm("stable", session="all").label == "stable-session"


@pytest.mark.parametrize("where", ["top", "end", "user"])
def test_the_timestamp_moves_with_its_position(where):
    _, chat = run(lab.Arm("timestamp", timestamp_at=where), conversations(2))
    (m1, _, _), (m2, _, _) = chat.calls
    if where == "user":
        assert m1[0] == m2[0] and m2[1] == m1[1]  # the old question keeps its time
        assert m2[-1]["content"].startswith("Current time: 2026-11-20T10:00:01")
    else:
        assert m1[0] != m2[0]
        assert m1[0]["content"].startswith("Current time") == (where == "top")


def test_shuffled_tools_change_order_and_sorted_tools_do_not():
    _, chat = run(lab.Arm("tools-shuffled"), conversations(3, 3))
    orders = {tuple(t["function"]["name"] for t in tools) for _, tools, _ in chat.calls}
    assert len(orders) > 1
    _, chat = run(lab.Arm("tools-sorted"), conversations(3))
    orders = {tuple(t["function"]["name"] for t in tools) for _, tools, _ in chat.calls}
    assert orders == {tuple(sorted(t.name for t in lab.TOOLS))}


def test_trimming_each_turn_drops_just_enough_and_half_drops_more():
    one_turn = lab.estimate(
        [{"role": "system", "content": BASE}, {"role": "user", "content": EXCERPT * 1}],
        [t.openai_tool() for t in lab.TOOLS],
        0.25,
    )
    budget = one_turn + 150  # room for a new turn plus one earlier pair
    each, chat_each = run(lab.Arm("trimmed", trim="each", budget=budget), conversations(5))
    half, chat_half = run(lab.Arm("trimmed", trim="half", budget=budget), conversations(5))
    # each: past the budget every turn drops one pair, a miss on every turn
    assert [r["compacted"] for r in each] == [False, False, True, True, True]
    assert all(r["removed_est"] > 0 for r in each if r["compacted"])
    assert len(chat_each.calls[4][0]) == 4  # system, one kept pair, new question
    # half: drops down to half the budget, so it misses every other turn
    assert [r["compacted"] for r in half] == [False, False, True, False, True]
    assert len(chat_half.calls[4][0]) == 2


def test_summarizing_shares_the_prefix_and_counts_its_call():
    rows, chat = run(lab.Arm("summarized", budget=600), conversations(3))
    kinds = [r["kind"] for r in rows]
    assert "summarize" in kinds
    i = kinds.index("summarize")
    summary_request, _, _ = chat.calls[i]
    previous, _, _ = chat.calls[i - 1]
    # the summarizer's prompt is the last turn's prompt plus its reply, then the request
    assert summary_request[: len(previous)] == previous
    assert summary_request[-1]["content"] == lab.SUMMARY_REQUEST
    after, _, _ = chat.calls[i + 1]
    assert after[1]["content"].startswith("Summary of the conversation so far:\nanswer")
    assert len(after) == 2 + 2 * lab.KEEP_PAIRS + 1
    assert rows[i + 1]["compacted"] and rows[i]["key"] == rows[i + 1]["key"]


def test_calibration_fits_a_line_and_estimates_the_evaluated_tokens():
    c = lab.fit([(1000, 160.0), (2000, 320.0), (3000, 480.0)])
    assert c.a == pytest.approx(0.0, abs=1e-9) and c.b == pytest.approx(0.16)
    cal = lab.Calibration(a=10.0, b=0.16)
    assert cal.evaluated({"prompt_eval_ms": 26.0, "prompt_tokens": 3000}) == pytest.approx(100.0)
    # a fully cached prompt still evaluates one token; never more than the prompt
    assert cal.evaluated({"prompt_eval_ms": 5.0, "prompt_tokens": 3000}) == 1.0
    assert cal.evaluated({"prompt_eval_ms": 900.0, "prompt_tokens": 3000}) == 3000.0
    rows, _ = run(lab.Arm("stable"), conversations(1), calibration=lab.Calibration(12.0, 0.16))
    assert rows[0]["est_evaluated"] == 50  # (20 ms - 12) / 0.16
    assert rows[0]["est_reused"] == rows[0]["prompt_tokens"] - 50
    lab.reestimate(rows, lab.Calibration(4.0, 0.08))
    assert rows[0]["est_evaluated"] == 200


JOURNAL = """\
1763630450.100000 host ollama[1]: slot launch_slot_: id  0 | task 7 | new prompt, n_ctx_slot = 8192, n_keep = 4, task.n_tokens = 2087
1763630450.100100 host ollama[1]: slot update_slots: id  0 | task 7 | cached n_tokens = 1900, memory_seq_rm [1900, end)
1763630450.150000 host ollama[1]: slot update_slots: id  0 | task 7 | cached n_tokens = 1987, memory_seq_rm [1987, end)
1763630450.200000 host ollama[1]: slot print_timing: id  0 | task 7 | prompt eval time =      30.12 ms /   187 tokens (    0.16 ms per token)
1763630460.000000 host ollama[1]: slot launch_slot_: id  0 | task 0 | new prompt, n_ctx_slot = 8192, n_keep = 4, task.n_tokens = 500
1763630460.000100 host ollama[1]: slot update_slots: id  0 | task 0 | cached n_tokens = 0, memory_seq_rm [0, end)
"""


def test_the_server_log_is_matched_to_the_calls_by_time_and_length():
    records = lab.parse_journal(JOURNAL)
    assert records[0] | {} == {
        "ts": 1763630450.1,
        "n_tokens": 2087,
        "cached": 1900,
        "evaluated": 187,
        "eval_ms": 30.12,
    }
    rows = [
        {"started": 1763630450.0, "ended": 1763630451.0, "prompt_tokens": 2087},
        {"started": 1763630459.9, "ended": 1763630461.0, "prompt_tokens": 501},
    ]
    assert lab.attach_log(rows, records) == 1
    assert rows[0]["log_cached"] == 1900 and "log_cached" not in rows[1]
    assert lab.reused_of(rows[0]) == 1900


def test_billing_reads_the_previous_prompt_and_honours_the_minimum():
    # whole: the previous prompt is still a prefix, so all of it is read
    assert lab.bill(3000, 2200, 100, 2000, 1024, "whole") == lab.Billed(0, 1000, 2000, 100)
    # whole: the prefix broke inside the previous prompt, nothing is read
    assert lab.bill(3000, 800, 100, 2000, 1024, "whole") == lab.Billed(0, 3000, 0, 100)
    # blocks: the shared prefix is read in 128-token steps
    assert lab.bill(3000, 1300, 100, 2000, 1024, "blocks") == lab.Billed(0, 1720, 1280, 100)
    # under the minimum nothing is cached
    assert lab.bill(900, 800, 50, 850, 1024, "blocks") == lab.Billed(900, 0, 0, 50)


def test_cost_with_and_without_the_cache_rates():
    price = Price(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75)
    b = lab.Billed(uncached=0, write=1000, read=2000, output=100)
    assert lab.cost(b, price) == pytest.approx((3750 + 600 + 1500) / 1e6)
    assert lab.cost(b, price, cached=False) == pytest.approx((9000 + 1500) / 1e6)
    plain = Price(input=3.0, output=15.0)  # no cache rates: every input token at the base rate
    assert lab.cost(b, plain) == pytest.approx((9000 + 1500) / 1e6)


def test_payback_matches_the_worked_example():
    # K = 1,500 kept, R = 4,500 removed, summarizer 2,100u, write 1.25u, read 0.1u (u = $1/M)
    price = Price(input=1.0, output=5.0, cache_read=0.1, cache_write=1.25)
    one_off = lab.compaction_one_off(1500, 4500, 2100 / 1e6, price)
    assert one_off == pytest.approx(3375 / 1e6)
    assert lab.payback_turns(one_off, 4500 * 0.1 / 1e6) == pytest.approx(7.5)
    assert lab.payback_turns(one_off, 0.0) is None


def test_price_rows_report_cost_per_conversation_and_paybacks(tmp_path):
    rows, _ = run(
        lab.Arm("summarized", budget=600),
        conversations(3, 3),
        calibration=lab.Calibration(a=0.0, b=0.01),
    )
    table = tmp_path / "prices.yaml"
    table.write_text(
        "as_of: '2026-11-20'\ncurrency: USD\nmodels:\n"
        "  anthropic:claude-sonnet-4-5: {input: 3.0, output: 15.0, cache_read: 0.3, "
        "cache_write: 3.75}\n  ollama:*: {input: 0.0, output: 0.0}\n"
        "cache_minimum:\n  anthropic:claude-sonnet-4-5: 100\n"
    )
    from slop_academy.evals.prices import load_prices

    priced = lab.price_rows(rows, load_prices(table), {"anthropic:claude-sonnet-4-5": 100})
    p = priced["summarized-600"]["anthropic:claude-sonnet-4-5"]
    assert p["per_conversation_cached"] > 0 and p["per_conversation_uncached"] > 0
    assert p["paybacks"] and all(x["turns_left"] >= 0 for x in p["paybacks"])
    assert list(priced["summarized-600"]) == ["anthropic:claude-sonnet-4-5"]
