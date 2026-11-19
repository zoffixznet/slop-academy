"""Lab 62 part 2: the distractor pool, padding, window share, tool retrieval with a fake
encoder, the search_tools turn with a fake model, and the harness's many-tools tables."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

from slop_academy.evals.datasets import ToolCallSet, ToolSpec, load_dataset
from slop_academy.evals.toolbench import PATHS
from slop_academy.evals.toolsearch import (
    SEARCH_SYSTEM_PROMPT,
    SEARCH_TOOL,
    ToolIndex,
    expected_tools,
    pad_tools,
    position_third,
    recall_at_k,
    search_reply,
    search_turn,
    tool_text,
    window_share,
)
from slop_academy.tracing import capture_tool_calls

ROOT = Path(__file__).resolve().parents[1]


def _tool(name: str, description: str = "A tool.", tags=()) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {"x": {"type": "string", "description": f"x of {name}"}},
        },
        tags=list(tags),
    )


OWN = [_tool("get_weather"), _tool("get_stock_price")]
POOL = [_tool(f"distractor_{i:02d}") for i in range(30)]


# --- padding ---------------------------------------------------------------------------------


def test_padding_is_deterministic_for_a_seed_and_keeps_the_case_tools_once():
    a = pad_tools("c1", OWN, POOL, 10, seed=1)
    assert a.names == pad_tools("c1", OWN, POOL, 10, seed=1).names
    assert len(a.names) == 10 and len(set(a.names)) == 10
    assert {"get_weather", "get_stock_price"} <= set(a.names)
    assert all(a.names[p] == n for n, p in a.positions.items())
    assert set(a.positions) == {"get_weather", "get_stock_price"}


def test_padding_differs_by_case_and_seed_and_grows_without_swapping_distractors():
    assert pad_tools("c1", OWN, POOL, 10, 1).names != pad_tools("c2", OWN, POOL, 10, 1).names
    assert pad_tools("c1", OWN, POOL, 10, 1).names != pad_tools("c1", OWN, POOL, 10, 2).names
    small = set(pad_tools("c1", OWN, POOL, 10, 1).names)
    large = set(pad_tools("c1", OWN, POOL, 20, 1).names)
    assert small < large


def test_padding_skips_pool_tools_named_like_the_case_tools_and_checks_its_sizes():
    pool = [_tool("get_weather"), *POOL[:3]]
    padded = pad_tools("c1", OWN, pool, 5, 1)
    assert padded.names.count("get_weather") == 1
    assert pad_tools("c1", OWN, POOL, 2, 1).names.count("get_weather") == 1
    with pytest.raises(ValueError, match="offers 2 of its own"):
        pad_tools("c1", OWN, POOL, 1, 1)
    with pytest.raises(ValueError, match="3 distractors, 4 needed"):
        pad_tools("c1", OWN, pool, 6, 1)


def test_position_thirds_and_window_share():
    assert [position_third(p, 9) for p in (0, 2, 3, 5, 6, 8)] == [
        "first",
        "first",
        "middle",
        "middle",
        "last",
        "last",
    ]
    assert position_third(0, 1) == "first"
    with pytest.raises(ValueError):
        position_third(9, 9)
    assert window_share(4096, 8192) == 0.5
    assert window_share(None, 8192) is None and window_share(100, None) is None


# --- retrieval -------------------------------------------------------------------------------


class FakeEncoder:
    """Vectors chosen by keyword: a text's vector counts the keywords it contains."""

    KEYWORDS = ("weather", "stock", "parcel", "email")

    def __init__(self):
        self.documents: list[str] = []
        self.queries: list[str] = []

    def _vec(self, text: str) -> list[float]:
        text = text.lower()
        return [float(text.count(k)) for k in self.KEYWORDS] + [0.1]

    def embed_documents(self, texts):
        self.documents += texts
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return self._vec(text)


TOOLS = [
    _tool("get_weather", "Current weather for a city."),
    _tool("get_stock_price", "Latest stock price."),
    _tool("track_package", "Where a parcel is."),
    _tool("send_email", "Send an email."),
]


def test_tool_text_embeds_what_the_model_reads():
    text = tool_text(TOOLS[0])
    assert text.startswith("get weather: Current weather for a city.")
    assert "x: x of get_weather" in text
    assert "x of" not in tool_text(TOOLS[0], with_parameters=False)


def test_the_index_ranks_by_similarity_within_a_list_and_embeds_each_query_once():
    enc = FakeEncoder()
    index = ToolIndex(TOOLS, enc)
    assert len(enc.documents) == 4
    assert [t.name for t in index.top_k("Is the weather nice?", 1)] == ["get_weather"]
    among = ["send_email", "track_package"]
    assert [t.name for t in index.top_k("my parcel", 2, among=among)] == [
        "track_package",
        "send_email",
    ]
    index.rank("my parcel")
    assert enc.queries.count("my parcel") == 1
    with pytest.raises(KeyError):
        index.rank("q", among=["nope"])
    with pytest.raises(ValueError):
        ToolIndex([TOOLS[0], TOOLS[0]], enc)


def test_recall_at_k_and_the_tools_a_case_needs():
    assert recall_at_k(["a", "b", "c"], ["b", "d"], 2) == 0.5
    assert recall_at_k(["a"], [], 1) is None
    ds = load_dataset("toolcall")
    cases = {c.id: c for c in ds.cases}
    assert expected_tools(cases["tc-parallel-04"]) == ["get_weather", "translate_text"]
    assert expected_tools(cases["tc-missing-05"]) == ["set_reminder"]
    assert expected_tools(cases["tc-irrelevant-01"]) == []


# --- the search turn -------------------------------------------------------------------------


class FakeChat:
    """Answers each turn with the next scripted message and keeps what it was offered."""

    def __init__(self, *messages):
        self.messages = list(messages)
        self.seen: list[tuple[list[dict], list[str]]] = []

    def __call__(self, messages, tools):
        self.seen.append((messages, [t.name for t in tools]))
        return self.messages.pop(0)


def _call(name, args):
    return {"function": {"name": name, "arguments": args}}


def test_a_search_adds_the_matches_and_the_next_turn_is_the_one_scored():
    chat = FakeChat(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("search_tools", {"query": "parcel"})],
        },
        {"content": "", "tool_calls": [_call("track_package", {"x": "1Z"})]},
    )
    found = []

    def search(query, exclude):
        found.append((query, list(exclude)))
        return [TOOLS[2]]

    msgs = [{"role": "user", "content": "Where is my parcel 1Z?"}]
    with capture_tool_calls() as calls:
        out = search_turn(chat, msgs, [TOOLS[0]], search, source="raw")
    assert [c.name for c in calls] == ["track_package"]
    assert found == [("parcel", ["get_weather"])]
    assert out.turns == 2 and out.queries == ["parcel"] and not out.searched_again
    assert [t.name for t in out.offered] == ["get_weather", "track_package"]
    assert chat.seen[0][1] == ["get_weather", "search_tools"]
    assert chat.seen[1][1] == ["get_weather", "track_package", "search_tools"]
    follow = chat.seen[1][0]
    assert follow[-1] == {
        "role": "tool",
        "tool_name": "search_tools",
        "content": "track_package: Where a parcel is.",
    }
    assert follow[-2]["role"] == "assistant"


def test_no_search_reports_the_first_turn_and_a_second_search_is_not_answered():
    chat = FakeChat({"content": "", "tool_calls": [_call("get_weather", '{"x": "Oslo"}')]})
    with capture_tool_calls() as calls:
        out = search_turn(chat, [], [TOOLS[0]], lambda q, e: [], source="raw")
    assert [c.name for c in calls] == ["get_weather"] and out.turns == 1

    chat = FakeChat(
        {
            "content": "",
            "tool_calls": [_call("search_tools", '{"query": "x"}'), _call("get_weather", {})],
        },
        {"content": "Nothing fits.", "tool_calls": [_call("search_tools", {"query": "y"})]},
    )
    with capture_tool_calls() as calls:
        out = search_turn(chat, [], [TOOLS[0]], lambda q, e: [], source="raw")
    assert calls == [] and out.searched_again and out.reply == "Nothing fits."
    assert out.first_turn_calls == ["get_weather"]
    replies = [m["content"] for m in chat.seen[1][0] if m["role"] == "tool"]
    assert replies == ["No matching tools.", "Not run. Call it again if you still need it."]


def test_the_search_reply_is_one_short_line_per_match():
    multi = ToolSpec(name="t", description="First line.\nSecond line.")
    assert search_reply([multi, TOOLS[3]]) == "t: First line.\nsend_email: Send an email."
    assert SEARCH_TOOL.required == ["query"]


# --- the raw path and the harness ------------------------------------------------------------


def test_the_raw_path_keeps_the_servers_reason_for_a_refusal(settings):
    body = {"error": "exceed_context_size_error: the request has 13000 tokens"}
    path = PATHS["raw"](
        settings.model_copy(update={"ollama_base_url": "http://ollama.invalid:11434"}),
        1,
        transport=httpx.MockTransport(lambda r: httpx.Response(400, json=body)),
    )
    response = path.run("q", TOOLS, "native")
    assert response.error.startswith("HTTPStatusError: 400 from /api/chat")
    assert "exceed_context_size_error" in response.error


def test_the_pool_pads_every_case_to_100_and_tags_every_tool():
    ds = load_dataset("toolcall")
    pool = load_dataset("toolpool")
    assert isinstance(pool, ToolCallSet) and pool.cases == []
    set_names = {t.name for t in ds.tools}
    assert not set_names & {t.name for t in pool.tools}
    assert all(len(pool.tools) >= 100 - len(c.tools) for c in ds.cases)
    for tool in pool.tools:
        kinds = [t for t in tool.tags if t in ("near-miss", "unrelated")]
        assert len(kinds) == 1, tool.name
        near = [t.split(":", 1)[1] for t in tool.tags if t.startswith("near:")]
        assert (kinds[0] == "near-miss") == bool(near), tool.name
        assert set(near) <= set_names, tool.name
    for name in set_names:
        assert sum(f"near:{name}" in t.tags for t in pool.tools) == 2, name
    for case in ds.cases:
        assert len(pad_tools(case.id, ds.tools_for(case), pool.tools, 100, 1).names) == 100


def _script():
    spec = importlib.util.spec_from_file_location("tool_bench", ROOT / "scripts" / "tool_bench.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up while being built
    spec.loader.exec_module(module)
    return module


def test_the_harness_offers_each_variant_and_scores_against_what_was_offered():
    bench = _script()
    ds = load_dataset("toolcall")
    pool = load_dataset("toolpool").tools
    case = next(c for c in ds.cases if c.id == "tc-simple-01")
    offers = bench.offers(case, ds, pool, [0, 5, 20], 1)
    assert [o.variant for o in offers] == ["none", "n=5", "n=20"]
    assert offers[0].tools == [] and len(offers[2].tools) == 20
    assert offers[1].positions == {"get_weather": offers[1].tools.index(ds.tools[0])}
    assert [o.variant for o in bench.offers(case, ds, pool, [], 1)] == ["case"]

    index = ToolIndex([*ds.tools, *pool], FakeEncoder())
    top = bench.offers(case, ds, pool, [100], 1, retrieve=3, search=True, index=index)
    assert top[0].variant == "top3+search@100" and len(top[0].tools) == 3
    assert top[0].tools[0].name == "get_weather" and len(top[0].universe) == 100
    prompted = bench.offers(
        case, ds, pool, [100], 1, retrieve=3, search=True, index=index, search_prompt=True
    )
    assert prompted[0].variant == "top3+search+prompt@100"
    assert [t.name for t in prompted[0].tools] == [t.name for t in top[0].tools]

    scoring = ds.model_copy(update={"tools": [*ds.tools, *pool]})
    scored = bench.scored_case(case, scoring, ["get_weather", "get_air_quality"])
    from slop_academy.evals.toolcalls import score_response
    from slop_academy.tracing import report_tool_call

    with capture_tool_calls() as calls:
        report_tool_call("get_air_quality", {"city": "Lisbon"})
        report_tool_call("lock_door", {"door": "front"})
    checks = score_response(scored, scoring, list(calls))
    assert not checks["right_function"].ok
    assert checks["no_hallucinated_tool"].reason == "not offered: lock_door"
    specs = {t.name: t for t in scoring.tools}
    assert [bench._kind(c.name, case, specs) for c in calls] == ["near-miss", "unrelated"]
    assert bench._kind("nope", case, specs) == "unknown"


def _rec(variant, case_id, correct, tokens, status=200, cat="simple", **extra):
    rec = {
        "path": "raw",
        "style": "native",
        "variant": variant,
        "case_id": case_id,
        "category": cat,
        "latency_s": 1.0,
        "scores": {"correct": correct, "right_function": correct},
        "prompt_tokens": tokens if status < 400 else None,
        "error": ""
        if status < 400
        else 'HTTPStatusError: 400 from /api/chat: {"error":"exceed_context_size_error"}',
        "wire": [{"status": status, "prompt_tokens": tokens if status < 400 else None}],
        "window": 8192,
        "offered": ["t"] * int(variant[2:]) if variant.startswith("n=") else [],
        "expected": ["t0"],
        "positions": {"t0": 0},
    }
    rec.update(extra)
    return rec


def test_the_scaling_report_counts_refusals_and_pairs_against_what_fits():
    bench = _script()
    records = []
    for i in range(4):
        cid = f"c{i}"
        records += [
            _rec("none", cid, False, 100),
            _rec("n=5", cid, True, 750),
            _rec("n=50", cid, i < 2, 6600, near_misses_offered=["n"] if i else []),
            _rec("n=100", cid, False, 0, status=400),
        ]
    text = bench.scaling_report(records)
    assert "window 8192 tokens" in text
    row50 = next(line for line in text.splitlines() if line.startswith("| raw | n=50 |"))
    assert "6,600" in row50 and "0.81" in row50 and "| 130 |" in row50 and "0/4" in row50
    row100 = next(line for line in text.splitlines() if line.startswith("| raw | n=100 |"))
    assert "4/4" in row100 and "exceed_context_size_error" in row100
    paired = next(line for line in text.splitlines() if line.startswith("| raw | n=100 | -1.00"))
    assert "vs n=5" in paired and "vs n=50" in paired
    assert "At 50 tools" in text


def test_the_harness_runs_a_search_case_end_to_end_through_a_fake_server(settings):
    bench = _script()
    ds = load_dataset("toolcall")
    pool = load_dataset("toolpool").tools
    case = next(c for c in ds.cases if c.id == "tc-simple-04")
    index = ToolIndex([*ds.tools, *pool], FakeEncoder())
    offer = bench.offers(case, ds, pool, [100], 1, retrieve=2, search=True, index=index)[0]
    turns = [
        [("search_tools", {"query": "parcel"})],
        [("track_package", {"tracking_number": "1Z999AA10123456784"})],
    ]
    systems = []

    def handle(request):
        systems.append(json.loads(request.content)["messages"][0]["content"])
        message = {"role": "assistant", "content": ""}
        message["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in turns.pop(0)]
        return httpx.Response(200, json={"message": message, "prompt_eval_count": 9, "done": True})

    runner = PATHS["raw"](
        settings.model_copy(update={"ollama_base_url": "http://ollama.invalid:11434"}),
        1,
        transport=httpx.MockTransport(handle),
    )
    calls, response, _, outcome = bench._run_offer(runner, case, offer, "native", index)
    assert [c.name for c in calls] == ["track_package"] and response.error == ""
    assert outcome.turns == 2 and "track_package" in [t.name for t in outcome.offered]
    assert json.loads(json.dumps(outcome.queries)) == ["parcel"]
    assert systems == [bench.SYSTEM_PROMPT] * 2


def test_the_search_prompt_says_when_to_search_and_keeps_part_1s_rules(settings):
    from slop_academy.evals.toolbench import SYSTEM_PROMPT

    assert "If no offered tool fits, answer directly" in SYSTEM_PROMPT  # why it is needed
    assert "none of the offered tools fits, call search_tools" in SEARCH_SYSTEM_PROMPT
    assert "If a required value is missing, do not guess it" in SEARCH_SYSTEM_PROMPT
    assert "needs no tool, answer directly" in SEARCH_SYSTEM_PROMPT

    bench = _script()
    ds = load_dataset("toolcall")
    pool = load_dataset("toolpool").tools
    case = next(c for c in ds.cases if c.id == "tc-irrelevant-01")
    index = ToolIndex([*ds.tools, *pool], FakeEncoder())
    offer = bench.offers(
        case, ds, pool, [100], 1, retrieve=2, search=True, index=index, search_prompt=True
    )[0]
    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        message = {"role": "assistant", "content": "No tool needed."}
        return httpx.Response(200, json={"message": message, "prompt_eval_count": 9, "done": True})

    runner = PATHS["raw"](
        settings.model_copy(update={"ollama_base_url": "http://ollama.invalid:11434"}),
        1,
        transport=httpx.MockTransport(handle),
    )
    calls, response, _, outcome = bench._run_offer(runner, case, offer, "native", index)
    assert calls == [] and response.reply == "No tool needed." and outcome.turns == 1
    assert bodies[0]["messages"][0]["content"] == SEARCH_SYSTEM_PROMPT
    assert "search_tools" in [t["function"]["name"] for t in bodies[0]["tools"]]


def test_the_search_prompt_needs_the_search_tool():
    bench = _script()
    with pytest.raises(SystemExit, match="--search-prompt goes with --search-tool"):
        bench.main(["--pool", "toolpool", "--tools", "100", "--retrieve", "5", "--search-prompt"])


def test_search_from_nothing_offers_search_tools_alone_and_answers_with_search_k(settings):
    bench = _script()
    ds = load_dataset("toolcall")
    pool = load_dataset("toolpool").tools
    case = next(c for c in ds.cases if c.id == "tc-simple-04")
    index = ToolIndex([*ds.tools, *pool], FakeEncoder())
    offer = bench.offers(
        case, ds, pool, [100], 1, retrieve=0, search=True, index=index, search_k=4
    )[0]
    assert offer.variant == "top0+search@100" and offer.tools == [] and offer.search_k == 4
    assert len(offer.universe) == 100
    turns = [
        [("search_tools", {"query": "track a parcel"})],
        [("track_package", {"tracking_number": "1Z999AA10123456784"})],
    ]
    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        message = {"role": "assistant", "content": ""}
        message["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in turns.pop(0)]
        return httpx.Response(200, json={"message": message, "prompt_eval_count": 9, "done": True})

    runner = PATHS["raw"](
        settings.model_copy(update={"ollama_base_url": "http://ollama.invalid:11434"}),
        1,
        transport=httpx.MockTransport(handle),
    )
    calls, response, _, outcome = bench._run_offer(runner, case, offer, "native", index)
    assert [t["function"]["name"] for t in bodies[0]["tools"]] == ["search_tools"]
    assert len(bodies[1]["tools"]) == 4 + 1 and len(outcome.offered) == 4
    assert [c.name for c in calls] == ["track_package"] and response.error == ""


def test_search_from_nothing_needs_search_k():
    bench = _script()
    with pytest.raises(SystemExit, match="--search-k to search from nothing"):
        bench.main(
            ["--pool", "toolpool", "--tools", "100", "--search-tool", "--paths", "raw",
             "--styles", "native"]
        )  # fmt: skip
