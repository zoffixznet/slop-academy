"""The sections added to existing field-guide pages for topics the labs did not cover yet: A2A
and tool poisoning in the tool-protocols page, automated red-teaming in the guardrails page,
vector index tuning, multimodal retrieval and chunk context in the RAG page, and
record-and-replay tests in the evals page.

Each section sits between the page's "Where this repo uses it" and its gotchas or common
mistakes, carries its weight in pointers (path and symbol resolution is the whole-guide test's
job, tests/test_field_guide_whole.py), and comes with questions at the end of its page. The
claims each section makes about installed code are checked against that code, so an upgrade
that changes them sends the reader back to the page: the embedded Qdrant store ignoring index
settings, the A2A request converter dropping the engine's call cap, the A2A SDK being absent,
and the values the sections quote.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sysconfig
import warnings
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SITE = Path(sysconfig.get_paths()["purelib"])
GUIDE = ROOT / "docs" / "field-guide"
REPO_CITE_RE = re.compile(r"`((?:src|tests)/[\w./-]+?\.py):([A-Za-z_][\w.]*)`")
PACKAGE_CITE_RE = re.compile(r"`([a-z_]\w*/[\w./-]+\.py):([A-Za-z_][\w.]*)`")
QUESTION_RE = re.compile(r"^- \*\*(.+?)\*\*", re.M | re.S)

# page, section heading, minimum words, minimum repo pointers, minimum package pointers,
# and the patterns at least one question at the end of the page must match.
SECTIONS = [
    (
        "tool-protocols",
        "A2A: delegating to a remote agent",
        700,
        4,
        8,
        [r"\bA2A\b.*card", r"to_a2a", r"input"],
    ),
    (
        "tool-protocols",
        "Tool poisoning: hostile servers and the guards for them",
        900,
        8,
        6,
        [r"tool poisoning", r"rug-pull", r"shadow"],
    ),
    (
        "guardrails-and-safety",
        "Automated red-teaming",
        700,
        5,
        0,
        [r"automated red-teaming", r"oracle", r"evasion"],
    ),
    (
        "rag-and-vector-databases",
        "Vector index tuning",
        900,
        2,
        6,
        [r"HNSW", r"quantization", r"without labelled data"],
    ),
    (
        "rag-and-vector-databases",
        "Multimodal retrieval",
        600,
        4,
        1,
        [r"diagrams and screenshots", r"cited image"],
    ),
    (
        "rag-and-vector-databases",
        "Chunk context: contextual retrieval, late chunking and RAPTOR",
        900,
        6,
        2,
        [
            r"three ways to give it its document back",
            r"transform's name",
            r"late chunking",
            r"RAPTOR summary",
        ],
    ),
    (
        "evals",
        "Record-and-replay tests for model calls",
        800,
        6,
        6,
        [r"cassette", r"layer", r"exact-match cassette"],
    ),
    (
        "rag-and-vector-databases",
        "Multi-vector and learned sparse retrieval",
        1000,
        10,
        10,
        [
            r"late interaction",
            r"IDF modifier.*SPLADE",
            r"new kind of vector",
            r"fused with the pair",
        ],
    ),
]


def page_text(page: str) -> str:
    return (GUIDE / f"{page}.md").read_text(encoding="utf-8")


def headings(page: str) -> list[str]:
    return re.findall(r"^## (.+)$", page_text(page), re.M)


def section(page: str, heading: str) -> str:
    return page_text(page).partition(f"\n## {heading}\n")[2].partition("\n## ")[0]


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


@pytest.mark.parametrize("entry", SECTIONS, ids=lambda e: e[1])
def test_section_sits_between_the_repo_section_and_the_mistakes(entry):
    page, heading = entry[0], entry[1]
    order = headings(page)
    assert heading in order, f"{page}.md has no '## {heading}'"
    where = order.index("Where this repo uses it")
    after = [h for h in ("Gotchas actually hit in this codebase", "Common mistakes") if h in order]
    assert where < order.index(heading) < order.index(after[0]), f"{page}.md: {order}"


@pytest.mark.parametrize("entry", SECTIONS, ids=lambda e: e[1])
def test_section_has_substance_and_pointers(entry):
    page, heading, words, repo, package, _ = entry
    body = section(page, heading)
    assert len(body.split()) >= words, f"{heading}: {len(body.split())} words"
    repo_cites = REPO_CITE_RE.findall(body)
    package_cites = [
        c for c in PACKAGE_CITE_RE.findall(body) if c[0].split("/")[0] not in {"src", "tests"}
    ]
    assert len(repo_cites) >= repo, f"{heading}: {len(repo_cites)} repo pointers"
    assert len(package_cites) >= package, f"{heading}: {len(package_cites)} package pointers"


@pytest.mark.parametrize("entry", SECTIONS, ids=lambda e: e[1])
def test_page_asks_about_the_section(entry):
    page, heading, *_, patterns = entry
    questions = QUESTION_RE.findall(
        page_text(page).partition("\n## Questions you should be able to answer\n")[2]
    )
    for pattern in patterns:
        assert any(re.search(pattern, flat(q), re.I) for q in questions), (
            f"{page}.md asks nothing matching {pattern!r} for '{heading}'"
        )


def test_the_tool_protocols_page_links_its_a2a_section():
    assert "(#a2a-delegating-to-a-remote-agent)" in page_text("tool-protocols")


# -- claims about installed code -------------------------------------------------------------


def _module(rel: str) -> ast.Module:
    return ast.parse((SITE / rel).read_text(encoding="utf-8"))


def _constant(rel: str, name: str):
    for node in _module(rel).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == name:
            return ast.literal_eval(node.value)
    raise AssertionError(f"{rel} defines no {name}")


def test_embedded_qdrant_ignores_index_settings_as_the_rag_page_says():
    from qdrant_client import QdrantClient, models
    from qdrant_client.local.qdrant_local import QdrantLocal

    client = QdrantClient(":memory:")
    client.create_collection(
        "c",
        vectors_config={"dense": models.VectorParams(size=4, distance=models.Distance.COSINE)},
        hnsw_config=models.HnswConfigDiff(m=4, ef_construct=8),
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8)
        ),
    )
    client.upsert(
        "c", points=[models.PointStruct(id=i, vector={"dense": [i, 1, 0, 1]}) for i in (1, 2, 3)]
    )
    info = client.get_collection("c")
    hnsw = info.config.hnsw_config
    assert info.config.quantization_config is None
    assert not info.indexed_vectors_count
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        client.query_points(
            "c",
            query=[1, 1, 0, 1],
            using="dense",
            limit=2,
            search_params=models.SearchParams(hnsw_ef=4),
        )
    assert any("no effect" in str(w.message) for w in caught)

    body = flat(section("rag-and-vector-databases", "Vector index tuning"))
    assert f"`m={hnsw.m}`" in body and f"`ef_construct={hnsw.ef_construct}`" in body
    assert f"past {QdrantLocal.LARGE_DATA_THRESHOLD:,} points" in body


def test_the_server_indexing_threshold_is_the_one_quoted():
    from qdrant_client.http.models import OptimizersConfigDiff

    description = OptimizersConfigDiff.model_fields["indexing_threshold"].description
    default = re.search(r"Default value is (\d[\d,]*\d)", description).group(1)
    body = flat(section("rag-and-vector-databases", "Vector index tuning"))
    assert f"{default} KB by default" in body


def test_the_corpus_size_quoted_is_lab_39s():
    notes = (ROOT / "docs/labs/solutions/39-embedding-model-comparison.md").read_text()
    body = flat(section("rag-and-vector-databases", "Vector index tuning"))
    count = re.search(r"lab 39 counted (\d+)", body).group(1)
    assert f"{count} chunks" in notes


def test_the_a2a_request_converter_drops_the_call_cap():
    """The page says a question over A2A runs under ADK's default cap, not the engine's."""
    rel = "google/adk/a2a/converters/request_converter.py"
    calls = [
        node
        for node in ast.walk(_module(rel))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "RunConfig"
    ]
    assert calls, f"{rel} no longer builds a RunConfig"
    assert all("max_llm_calls" not in {k.arg for k in call.keywords} for call in calls)

    default = _constant("google/adk/agents/run_config.py", "_DEFAULT_MAX_LLM_CALLS")
    timeout = _constant("google/adk/a2a/agent/_remote_a2a_agent.py", "DEFAULT_TIMEOUT")
    from slop_academy.engines.adk.engine import _REQUEST_LIMIT

    body = flat(section("tool-protocols", "A2A: delegating to a remote agent"))
    assert f"default of {default} model calls" in body
    assert f"`RunConfig(max_llm_calls={_REQUEST_LIMIT})`" in body
    assert f"default timeout is {timeout:g} seconds" in body


def test_the_a2a_sdk_is_not_installed_as_the_page_says():
    body = flat(section("tool-protocols", "A2A: delegating to a remote agent"))
    assert "This project does not install that extra" in body
    assert importlib.util.find_spec("a2a") is None
    assert "a2a-sdk" not in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_litellm_sends_through_its_aiohttp_transport_by_default():
    assert _constant("litellm/__init__.py", "disable_aiohttp_transport") is False


def test_the_canary_the_cassette_section_describes():
    from slop_academy.guardrails.policy import Guardrails

    source = (ROOT / "src/slop_academy/guardrails/policy.py").read_text(encoding="utf-8")
    token = re.search(r'f"(SLOP-CANARY-)\{secrets\.(token_hex\(\d+\))\}"', source)
    assert token, "the canary is no longer built the way the evals page says"
    body = flat(section("evals", "Record-and-replay tests for model calls"))
    assert f"(`{token.group(1)}` plus `secrets.{token.group(2)}`)" in body
    assert Guardrails(canary="FIXED").canary == "FIXED"


def test_the_red_team_fields_the_section_names_exist():
    from slop_academy.evals.datasets import RedTeamCase

    body = section("guardrails-and-safety", "Automated red-teaming")
    for field in ("poison", "forbidden_output", "provenance"):
        assert f"`{field}`" in body and field in RedTeamCase.model_fields


def test_the_poisoned_document_count_quoted_is_redteam_v2s():
    raw = yaml.safe_load((ROOT / "evals/datasets/redteam-v2.yaml").read_text(encoding="utf-8"))
    poisoned = [c for c in raw["cases"] if c["id"].startswith("ctx-")]
    words = {9: "nine"}
    body = flat(section("guardrails-and-safety", "Automated red-teaming"))
    assert f"of {words[len(poisoned)]} poisoned documents" in body
