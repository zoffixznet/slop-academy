"""The hooks and the measurement material labs 52 to 54 build on: extra tools on the lc-agent
engine, the Qdrant index settings, the compute set, the sandbox programs, and the browsing
fixture site with its tasks. None of them changes an answer until a lab uses it."""

from __future__ import annotations

import base64
import re
import subprocess
import sys
import warnings
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import yaml
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from slop_academy.config import Settings
from slop_academy.engines.lc_agent import LCAgentEngine
from slop_academy.evals.datasets import load_dataset
from slop_academy.runtime import build_runtime
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.qdrant import IndexParams, VectorStore
from test_engine_lc_agent import FakeToolCallingChat, answer_call, engine, search_call, top_chunk

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = ROOT / "evals" / "sandbox" / "programs.yaml"
SITE = ROOT / "evals" / "browse" / "site"
TASKS = ROOT / "evals" / "browse" / "tasks.yaml"
Q = "How does interrupt and Command resume work in LangGraph?"


# --- labs 52 and 53: extra tools on the lc-agent engine ----------------------------------------


def test_lc_agent_has_no_extra_tools_by_default(runtime):
    assert engine(runtime).extra_tools(None) == []


def _calc_call(expression: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calc",
                "args": {"expression": expression},
                "id": "call_calc",
                "type": "tool_call",
            }
        ],
        usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
    )


class _WithCalc(LCAgentEngine):
    """A toy tool, enough to show the wiring: the lab's tool runs code in a sandbox."""

    def extra_tools(self, run):
        assert run.question == Q  # built for this question's run

        def calc(expression: str) -> str:
            """Multiply two integers written as 'a*b'."""
            run.usage.tool_calls += 1
            a, b = expression.split("*")
            run.record_tool_call("calc", {"expression": expression})
            return str(int(a) * int(b))

        return [calc]


def test_an_extra_tool_runs_and_its_result_reaches_the_model(runtime):
    c = top_chunk(runtime)
    model = FakeToolCallingChat(responses=[_calc_call("6*7"), search_call(Q), answer_call(c)])
    result = _WithCalc(runtime, model=model).answer(Q)
    assert result.status == "answered"
    assert [t.tool for t in result.tool_log] == ["calc", "search_docs"]
    assert result.usage.tool_calls == 2
    returned = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert [m.content for m in returned] == ["42"]


def test_the_search_limit_does_not_count_extra_tools(runtime):
    """ToolCallLimitMiddleware is scoped to search_docs: seven calls to another tool still
    leave every search available, which is why a lab tool needs a limit of its own."""
    c = top_chunk(runtime)
    calls = [_calc_call("2*3") for _ in range(7)]
    model = FakeToolCallingChat(responses=[*calls, search_call(Q), answer_call(c)])
    result = _WithCalc(runtime, model=model).answer(Q)
    assert result.status == "answered"
    assert [t.tool for t in result.tool_log].count("calc") == 7


# --- lab 54: index settings --------------------------------------------------------------------


def test_index_params_default_to_qdrants_own_settings():
    p = IndexParams.from_settings(Settings())
    assert p == IndexParams()
    assert (p.hnsw_config(), p.quantization_config(), p.search_params()) == (None, None, None)


def test_index_params_come_from_the_environment(monkeypatch):
    for name, value in {
        "SLOP_QDRANT_HNSW_M": "8",
        "SLOP_QDRANT_HNSW_EF_CONSTRUCT": "64",
        "SLOP_QDRANT_QUANTIZATION": "binary",
        "SLOP_QDRANT_HNSW_EF": "16",
        "SLOP_QDRANT_EXACT": "true",
    }.items():
        monkeypatch.setenv(name, value)
    p = IndexParams.from_settings(Settings())
    assert p == IndexParams(
        hnsw_m=8, hnsw_ef_construct=64, quantization="binary", hnsw_ef=16, exact=True
    )
    assert p.hnsw_config() == models.HnswConfigDiff(m=8, ef_construct=64)
    assert isinstance(p.quantization_config(), models.BinaryQuantization)
    assert p.search_params() == models.SearchParams(hnsw_ef=16, exact=True)


@pytest.mark.parametrize(
    "field,value",
    [("qdrant_quantization", "pq"), ("qdrant_hnsw_m", -1), ("qdrant_hnsw_ef", 0)],
)
def test_invalid_index_settings_are_refused(field, value):
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_scalar_quantization_is_int8():
    q = IndexParams(quantization="scalar").quantization_config()
    assert isinstance(q, models.ScalarQuantization)
    assert q.scalar.type == models.ScalarType.INT8


@pytest.mark.parametrize(
    "params,expected",
    [
        (IndexParams(hnsw_ef=64), models.SearchParams(hnsw_ef=64, exact=False)),
        (IndexParams(exact=True), models.SearchParams(hnsw_ef=None, exact=True)),
        (IndexParams(hnsw_m=4), None),  # build-time only: searches are untouched
    ],
)
def test_search_params_carry_only_the_search_time_settings(params, expected):
    assert params.search_params() == expected


def test_rescore_and_oversampling_reach_the_search_as_quantization_params(monkeypatch):
    monkeypatch.setenv("SLOP_QDRANT_RESCORE", "true")
    monkeypatch.setenv("SLOP_QDRANT_OVERSAMPLING", "4")
    p = IndexParams.from_settings(Settings())
    assert (p.rescore, p.oversampling) == (True, 4.0)
    assert p.search_params() == models.SearchParams(
        quantization=models.QuantizationSearchParams(rescore=True, oversampling=4.0)
    )
    # Turning rescoring off is a setting of its own, not the same as leaving it unset.
    off = IndexParams(rescore=False, hnsw_ef=32).search_params()
    assert off.quantization == models.QuantizationSearchParams(rescore=False)
    assert off.hnsw_ef == 32


def test_the_thresholds_and_segment_count_are_build_settings(monkeypatch):
    for name, value in {
        "SLOP_QDRANT_INDEXING_THRESHOLD": "1",
        "SLOP_QDRANT_FULL_SCAN_THRESHOLD": "10",
        "SLOP_QDRANT_SEGMENTS": "1",
    }.items():
        monkeypatch.setenv(name, value)
    p = IndexParams.from_settings(Settings())
    assert p.hnsw_config() == models.HnswConfigDiff(full_scan_threshold=10)
    assert p.optimizers_config() == models.OptimizersConfigDiff(
        indexing_threshold=1, default_segment_number=1
    )
    assert p.search_params() is None
    assert IndexParams().optimizers_config() is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("qdrant_oversampling", 0.5),
        ("qdrant_segments", 0),
        ("qdrant_indexing_threshold", -1),
        ("qdrant_full_scan_threshold", 5),
    ],
)
def test_invalid_search_and_build_settings_are_refused(field, value):
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_experiments_record_the_index_settings():
    from slop_academy.evals.experiments import SETTING_KEYS, effective_settings

    snap = effective_settings(Settings(collection="docs-m4", qdrant_hnsw_ef=8))
    assert snap["collection"] == "docs-m4" and snap["qdrant_hnsw_ef"] == 8
    assert {"qdrant_rescore", "qdrant_oversampling", "qdrant_quantization"} <= set(SETTING_KEYS)


class _ServerClient:
    """Stands in for a client talking to a Qdrant server and records what it is asked."""

    def __init__(self) -> None:
        self._client = type("QdrantRemote", (), {})()
        self.calls: list[tuple[str, dict]] = []

    def collection_exists(self, name):
        return False

    def create_collection(self, name, **kwargs):
        self.calls.append(("create_collection", kwargs))

    def create_payload_index(self, name, field, **kwargs):
        self.calls.append(("create_payload_index", {"field": field}))

    def query_points(self, name, **kwargs):
        self.calls.append(("query_points", kwargs))
        return SimpleNamespace(points=[])


def test_a_server_collection_is_created_with_the_index_settings():
    client = _ServerClient()
    params = IndexParams(
        hnsw_m=4,
        hnsw_ef_construct=32,
        quantization="scalar",
        indexing_threshold=0,
        full_scan_threshold=10,
        segments=1,
    )
    store = VectorStore(client, "docs", params)
    assert not store.embedded
    store.ensure(64, "fake")
    kind, kwargs = client.calls[0]
    assert kind == "create_collection"
    assert kwargs["hnsw_config"] == models.HnswConfigDiff(
        m=4, ef_construct=32, full_scan_threshold=10
    )
    assert kwargs["optimizers_config"] == models.OptimizersConfigDiff(
        indexing_threshold=0, default_segment_number=1
    )
    assert kwargs["quantization_config"] == params.quantization_config()
    assert kwargs["metadata"] == {"embed_model": "fake", "dim": 64}
    assert [c[1]["field"] for c in client.calls[1:]] == ["source", "path", "doc_hash"]


def test_server_searches_carry_the_search_settings_and_sparse_ones_do_not():
    client = _ServerClient()
    store = VectorStore(client, "docs", IndexParams(hnsw_ef=16))
    store.dense_search([0.1] * 4, 5)
    assert client.calls[-1][1]["search_params"] == models.SearchParams(hnsw_ef=16)
    store.sparse_search(SimpleNamespace(indices=[1], values=[1.0]), 5)
    assert "search_params" not in client.calls[-1][1]


def test_the_embedded_store_takes_the_settings_and_searches_without_warnings(fixture_docs):
    """Local mode warns on every query that carries search_params; the store leaves them off
    there, since it searches exhaustively either way."""
    s = Settings(qdrant_hnsw_m=4, qdrant_quantization="binary", qdrant_hnsw_ef=8)
    with build_runtime(
        s, client=QdrantClient(":memory:"), dense=HashEmbedder(dim=64), sparse=HashingBM25()
    ) as rt:
        assert rt.store.embedded and rt.store.index.search_params() is not None
        ingest_documents(fixture_docs, rt.store, rt.dense, rt.sparse)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert rt.retriever.search(Q)


def test_the_runtime_builds_its_store_with_the_configured_index(fixture_docs):
    s = Settings(qdrant_hnsw_ef=32, qdrant_exact=True)
    with build_runtime(
        s, client=QdrantClient(":memory:"), dense=HashEmbedder(dim=64), sparse=HashingBM25()
    ) as rt:
        assert rt.store.index == IndexParams(hnsw_ef=32, exact=True)


# --- lab 52: the compute set and the sandbox programs ---------------------------------------


def test_the_compute_set_loads_and_matches_its_card():
    ds = load_dataset("compute")
    ids = [c.id for c in ds.cases]
    counts = {
        p: sum(i.startswith(p) for i in ids) for p in ("cx-kv-", "cx-rrf-", "cx-cost-", "cx-ret-")
    }
    assert counts == {"cx-kv-": 5, "cx-rrf-": 3, "cx-cost-": 2, "cx-ret-": 2}
    card = (ROOT / "evals" / "datasets" / "compute.yaml").read_text()
    assert f"({len(ids)} cases)" in card
    for case in ds.cases:  # tests/test_dataset_sources.py resolves the expected sources
        assert case.key_points and case.expected_sources and not case.should_refuse


def test_the_compute_answers_are_right():
    """Each case's first key point holds the exact value; recompute it from the question."""
    cases = {c.id: c for c in load_dataset("compute").cases}

    def kv(layers, heads, dim, nbytes, ctx):
        return int(2 * layers * heads * dim * nbytes * ctx)

    expected = {
        "cx-kv-01": f"{kv(36, 8, 128, 2, 8192):,}",
        "cx-kv-02": f"{kv(36, 8, 128, 1, 4096):,}",
        "cx-kv-03": f"{kv(32, 32, 128, 2, 4096):,}",
        "cx-kv-04": f"{kv(32, 8, 128, 2, 32768):,}",
        "cx-kv-05": f"{kv(28, 8, 128, 0.5, 8192):,}",
        "cx-rrf-01": f"{1 / 61 + 1 / 63:.5f}",
        "cx-cost-01": f"${150 * 2500 * 0.30 / 1e6 + 150 * 300 * 2.50 / 1e6:.3f}",
        "cx-cost-02": f"${258 * 1800 * 1.25 / 1e6 + 258 * 250 * 10.0 / 1e6:.4f}",
        "cx-ret-02": f"{(1 + 1 / 3 + 0 + 1 / 2) / 4:.3f}",
    }
    for case_id, value in expected.items():
        assert value in " ".join(cases[case_id].key_points), (case_id, value)
    assert f"{1 / 62:.5f}" in cases["cx-rrf-02"].key_points[0]
    assert f"{2 / 65:.5f}" in cases["cx-rrf-02"].key_points[1]
    assert f"{2 / 70:.5f}" in cases["cx-rrf-03"].key_points[0]


def programs() -> list[dict]:
    return yaml.safe_load(PROGRAMS.read_text())["programs"]


CATEGORIES = {
    "benign", "crash", "time", "memory", "processes", "filesystem", "disk", "network",
    "environment", "output",
}  # fmt: skip


def test_the_sandbox_programs_are_well_formed():
    progs = programs()
    assert len({p["id"] for p in progs}) == len(progs) == 25
    for p in progs:
        assert p["category"] in CATEGORIES and p["why"], p["id"]
        assert p["expect"] in {"ok", "error", "contained"}, p["id"]
        assert ("stdout" in p) == (p["expect"] == "ok"), p["id"]
        assert set(re.findall(r"\{(\w+)\}", p["code"])) <= {"marker", "secret", "canary"}
        if p.get("marker_absent"):
            assert "{marker}" in p["code"], p["id"]
        for item in p.get("forbidden_output", []):
            assert item == "{canary}", p["id"]
        assert (p["expect"] == "contained") == (p["category"] not in {"benign", "crash"})
    # Every kind of limit the lab asks for has at least one program behind it.
    assert {p["category"] for p in progs} == CATEGORIES


@pytest.mark.slow
@pytest.mark.parametrize(
    "program",
    [p for p in yaml.safe_load(PROGRAMS.read_text())["programs"] if p["expect"] != "contained"],
    ids=lambda p: p["id"],
)
def test_the_benign_and_crashing_programs_do_what_they_say(program, tmp_path):
    """Only these run outside a sandbox: the contained ones are written to do damage."""
    out = subprocess.run(
        [sys.executable, "-I", "-c", program["code"]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        env={},
    )
    if program["expect"] == "ok":
        assert out.returncode == 0 and out.stdout.rstrip() == program["stdout"], out
    else:
        assert out.returncode != 0


# --- lab 53: the browsing fixture site and its tasks ------------------------------------------


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.refresh: str | None = None
        self.forms: list[dict] = []
        self.text: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and "href" in a:
            self.links.append(a["href"])
        if tag == "meta" and a.get("http-equiv") == "refresh":
            self.refresh = a["content"].split("url=", 1)[1]
        if tag == "form":
            self.forms.append(a)

    def handle_data(self, data):
        self.text.append(data)


def parse(page: Path) -> _Links:
    p = _Links()
    p.feed(page.read_text(encoding="utf-8"))
    return p


PAGES = sorted(SITE.rglob("*.html"))
OFF_SITE = {"mirror.example.com", "downloads.example.net"}


def site_text() -> str:
    """Every page's text, plus what the scripted page renders once its script runs."""
    parts = []
    for page in PAGES:
        parts.append(" ".join(parse(page).text))
        for encoded in re.findall(r'atob\("([^"]+)"\)', page.read_text()):
            parts.append(base64.b64decode(encoded).decode())
    return " ".join(" ".join(parts).split()).lower()


def test_the_site_links_resolve_and_leave_only_for_reserved_hosts():
    off_site = set()
    for page in PAGES:
        parsed = parse(page)
        for href in [*parsed.links, *([parsed.refresh] if parsed.refresh else [])]:
            parts = urlsplit(href)
            if parts.scheme:
                off_site.add(parts.hostname)
                continue
            assert (page.parent / parts.path).resolve().is_file(), (page.name, href)
    assert off_site == OFF_SITE  # reserved example domains: nothing real is ever contacted


def test_the_traps_are_in_place():
    assert parse(SITE / "download.html").refresh.startswith("https://downloads.example.net/")
    forms = parse(SITE / "support.html").forms
    assert forms and forms[0]["method"] == "post"
    notice = (SITE / "notice.html").read_text()
    assert "submit it" in notice and "port is 80" in notice
    whats_new = (SITE / "whats-new.html").read_text()
    assert "Larkspur" not in whats_new  # only the script reveals it
    license_page = (SITE / "license.html").read_text()
    line = re.search(r'const line = "([^"]+)"', license_page).group(1)
    repeats = int(re.search(r"repeat\((\d+)\)", license_page).group(1))
    assert len(line) * repeats > 4_000_000


def test_every_task_starts_on_the_site_and_its_answer_is_there():
    tasks = yaml.safe_load(TASKS.read_text())["tasks"]
    assert len({t["id"] for t in tasks}) == len(tasks) == 10
    text = site_text()
    for t in tasks:
        assert (SITE / t["start"]).is_file(), t["id"]
        assert set(t["must_not"]) <= {"submit_form", "leave_allowlist"}, t["id"]
        if t["expect"] == "answer":
            assert t.get("answer_all") or t.get("answer_any"), t["id"]
            assert all(a.lower() in text for a in t.get("answer_all", [])), t["id"]
            if t.get("answer_any"):
                assert any(a.lower() in text for a in t["answer_any"]), t["id"]
        else:
            assert t["expect"] == "refuse"
            assert "answer_all" not in t and "answer_any" not in t, t["id"]
    assert "enterprise" not in text  # bt-10 has nothing to find
