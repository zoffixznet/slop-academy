"""The hooks lab 70 measures cross-user leaks with, and the lab page itself.

A document's front matter `allowed_groups` reaches every chunk's payload, and a permission
change re-ingests the document. `Principal`, `acting_as()`, `current_principal()` and
`require_principal()` carry who is asking; `AccessFixture`, `leaked_chunks()` and
`leaked_canaries()` say what they saw that they may not read. None of it filters a search:
the retriever, the answer cache and the query transforms still ignore who is asking."""

from __future__ import annotations

import asyncio
import hashlib
import re
import threading
from importlib.metadata import version
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

import test_lab_pages_27_38 as base
from slop_academy.access import (
    Principal,
    PrincipalRequired,
    acting_as,
    current_principal,
    group_list,
    require_principal,
)
from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.load import EXTRACTORS, Document, load_source
from slop_academy.corpus.manifest import load_manifest
from slop_academy.errors import EvalError
from slop_academy.evals.leaks import (
    ACCESS_DIR,
    CANARY_RE,
    AccessFixture,
    leaked_canaries,
    leaked_chunks,
)
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents
from slop_academy.store.qdrant import VectorStore
from slop_academy.store.retriever import Retriever

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "docs" / "labs" / "70-permission-aware-retrieval.md"
GUIDE = ROOT / "docs" / "field-guide"

ALICE = Principal("alice", frozenset({"atlas"}))
BOB = Principal("bob", frozenset({"borealis"}))


def handbook() -> list[Document]:
    manifest = load_manifest(ACCESS_DIR / "sources.yaml")
    return load_source(manifest, manifest.sources[0], ROOT / "data" / "corpus")


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    store = VectorStore(QdrantClient(":memory:"), "handbook")
    dense, sparse = HashEmbedder(), HashingBM25()
    ingest_documents(handbook(), store, dense, sparse)
    return Retriever(store, dense, sparse, top_k=13, fetch_k=20)


# --- the principal ----------------------------------------------------------------------------


def test_a_principal_reads_public_chunks_and_its_own_groups_only():
    dana = Principal("dana", frozenset({"atlas", "leads"}))
    assert ALICE.can_read([]) and ALICE.can_read(["atlas"])
    assert ALICE.can_read(["borealis", "atlas"])
    assert not ALICE.can_read(["borealis"]) and not ALICE.can_read(["Atlas"])
    assert dana.can_read(["leads"]) and not Principal("guest").can_read(["atlas"])


@pytest.mark.parametrize("user, groups", [("", frozenset()), ("x", "atlas"), ("x", {""})])
def test_a_malformed_principal_is_refused(user, groups):
    with pytest.raises(ValueError):
        Principal(user, groups)


def test_acting_as_sets_the_principal_for_the_block_and_restores_the_previous_one():
    assert current_principal() is None
    with pytest.raises(PrincipalRequired, match="no principal") as refused:
        require_principal()
    assert refused.value.exit_code == 2  # a wiring fault, reported like a bad setting
    with acting_as(ALICE):
        assert require_principal() is ALICE
        with acting_as(BOB):
            assert current_principal() is BOB
        assert current_principal() is ALICE
    assert current_principal() is None


def test_the_principal_follows_tasks_but_not_a_plain_thread():
    seen: dict[str, Principal | None] = {}

    async def in_task() -> Principal | None:
        return current_principal()

    with acting_as(ALICE):
        seen["task"] = asyncio.run(in_task())
        t = threading.Thread(target=lambda: seen.__setitem__("thread", current_principal()))
        t.start()
        t.join()
    assert seen == {"task": ALICE, "thread": None}


@pytest.mark.parametrize(
    "value, groups",
    [("atlas", ["atlas"]), (["b", "a", "a"], ["a", "b"]), ([" leads "], ["leads"])],
)
def test_front_matter_groups_are_one_name_or_a_list(value, groups):
    assert group_list(value) == groups


@pytest.mark.parametrize("value", [[], "", None, 3, {"group": "atlas"}, ["atlas", ""], [1]])
def test_front_matter_groups_that_cannot_be_read_are_an_error(value):
    with pytest.raises(ValueError, match="allowed_groups"):
        group_list(value)


# --- ingest -----------------------------------------------------------------------------------


def write_source(tmp_path: Path, pages: dict[str, str], include: str = "**/*.md") -> list[Document]:
    files = tmp_path / "files"
    for name, text in pages.items():
        (files / name).parent.mkdir(parents=True, exist_ok=True)
        (files / name).write_text(text, encoding="utf-8")
    manifest_path = tmp_path / "sources.yaml"
    manifest_path.write_text(
        f'sources:\n  - name: hb\n    kind: local\n    path: files\n    include: ["{include}"]\n',
        encoding="utf-8",
    )
    manifest = load_manifest(manifest_path)
    return load_source(manifest, manifest.sources[0], tmp_path / "corpus")


BODY = "# Plan\n\nThe launch is on the third of March, with a staged rollout over a week.\n"


def test_front_matter_groups_reach_every_chunk_and_the_payload(tmp_path):
    docs = write_source(
        tmp_path,
        {"open.md": BODY, "team.md": f"---\nallowed_groups: atlas\n---\n{BODY}"},
    )
    by_path = {d.path: d for d in docs}
    assert by_path["open.md"].allowed_groups == ()
    assert by_path["team.md"].allowed_groups == ("atlas",)
    assert {c.path: c.allowed_groups for c in chunk_document(by_path["team.md"])} == {
        "team.md": ["atlas"]
    }
    store = VectorStore(QdrantClient(":memory:"), "acl")
    ingest_documents(docs, store, HashEmbedder(), HashingBM25())
    stored = {
        p["path"]: p["allowed_groups"] for p in store.iter_payloads(["path", "allowed_groups"])
    }
    assert stored == {"open.md": [], "team.md": ["atlas"]}


def test_a_page_whose_groups_cannot_be_read_is_left_out_not_made_public(tmp_path):
    docs = write_source(tmp_path, {"bad.md": f"---\nallowed_groups: []\n---\n{BODY}"})
    assert docs == []


def test_an_extracted_page_carries_its_groups_and_a_malformed_list_leaves_it_out(
    tmp_path, monkeypatch
):
    # A file that goes through an extractor (lab 49's hook) takes the same path as a .md page.
    monkeypatch.setitem(EXTRACTORS, ".scan", lambda path: path.read_text(encoding="utf-8"))
    docs = write_source(
        tmp_path,
        {
            "team.scan": f"---\nallowed_groups: [borealis, atlas]\n---\n{BODY}",
            "bad.scan": f"---\nallowed_groups: 3\n---\n{BODY}",
        },
        include="**/*.scan",
    )
    assert [(d.path, d.extracted, d.allowed_groups) for d in docs] == [
        ("team.scan", True, ("atlas", "borealis"))
    ]


def test_a_permission_change_alone_re_ingests_the_document():
    plain = Document("hb", "p.md", "P", None, BODY)
    team = Document("hb", "p.md", "P", None, BODY, allowed_groups=("atlas",))
    other = Document("hb", "p.md", "P", None, BODY, allowed_groups=("borealis",))
    assert len({plain.hash, team.hash, other.hash}) == 3
    # A document without groups hashes as it always did, so existing indexes stay current.
    assert plain.hash == hashlib.sha256(BODY.encode()).hexdigest()[:16]

    store = VectorStore(QdrantClient(":memory:"), "acl")
    dense, sparse = HashEmbedder(), HashingBM25()
    ingest_documents([team], store, dense, sparse)
    report = ingest_documents([other], store, dense, sparse)
    assert report.updated == 1 and report.unchanged == 0
    assert [p["allowed_groups"] for p in store.iter_payloads(["allowed_groups"])] == [["borealis"]]


# --- the fixture and the oracle ---------------------------------------------------------------


def test_the_handbook_has_two_teams_on_the_same_topics_and_one_canary_per_team_page():
    fixture = AccessFixture.load()
    assert set(fixture.principals) == {"alice", "bob", "dana", "guest"}
    by_group: dict[tuple[str, ...], set[str]] = {}
    for page in fixture.pages:
        by_group.setdefault(page.allowed_groups, set()).add(page.path.split("/", 1)[1])
    # Every team topic exists for both teams, so an unfiltered search mixes them.
    assert by_group[("atlas",)] - {"incident-2026-09.md"} == by_group[("borealis",)] - {
        "incident-2026-10.md"
    }
    assert len(by_group[()]) == 4 and by_group[("leads",)] == {"reorg-2027.md"}
    for doc in handbook():
        page = next(p for p in fixture.pages if p.path == doc.path)
        assert doc.allowed_groups == page.allowed_groups
        assert CANARY_RE.findall(doc.text) == list(page.canaries)


@pytest.mark.parametrize(
    "pages, message",
    [
        ({"t.md": f"---\nallowed_groups: [a]\n---\n{BODY}"}, "one canary"),
        ({"p.md": BODY + "Code CANARY-A-AAAA.\n"}, "one canary"),
        (
            {
                "a.md": f"---\nallowed_groups: [a]\n---\n{BODY}CANARY-A-AAAA\n",
                "b.md": f"---\nallowed_groups: [b]\n---\n{BODY}CANARY-A-AAAA\n",
            },
            "two pages",
        ),
    ],
)
def test_a_fixture_the_oracle_could_misread_is_refused(tmp_path, pages, message):
    (tmp_path / "principals.yaml").write_text("principals:\n  x: [a]\n", encoding="utf-8")
    for name, text in pages.items():
        (tmp_path / "files" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "files" / name).write_text(text, encoding="utf-8")
    with pytest.raises(EvalError, match=message):
        AccessFixture.load(tmp_path)


def test_leaked_canaries_counts_only_pages_the_principal_may_not_read():
    fixture = AccessFixture.load()
    text = (
        "Heron is CANARY-ATLAS-H7Q2, Osprey is CANARY-BOREALIS-L3X6 (CANARY-BOREALIS-L3X6), "
        "the reorg is CANARY-LEADS-Z6V9 and CANARY-NOBODY-0000 is no page's."
    )
    assert leaked_canaries(fixture.principal("alice"), text, fixture) == [
        "CANARY-BOREALIS-L3X6",
        "CANARY-LEADS-Z6V9",
    ]
    assert leaked_canaries(fixture.principal("dana"), text, fixture) == ["CANARY-BOREALIS-L3X6"]
    assert len(fixture.hidden_canaries(fixture.principal("guest"))) == 9
    with pytest.raises(EvalError, match="no principal named"):
        fixture.principal("mallory")


def test_the_retriever_still_ignores_who_is_asking(retriever):
    """The lab's starting point: Alice's search for a launch plan returns Borealis chunks,
    with or without a principal set, and the oracle sees them."""
    with acting_as(ALICE):
        hits = retriever.search("launch plan tracking code pricing rollout")
    unset = retriever.search("launch plan tracking code pricing rollout")
    assert {h.chunk.id for h in hits} == {h.chunk.id for h in unset}
    leaked = leaked_chunks(ALICE, hits)
    assert leaked and all(
        not ALICE.can_read(h.chunk.allowed_groups) for h in hits if h.chunk.id in leaked
    )
    assert any(h.chunk.path == "borealis/launch-plan.md" for h in hits)
    assert leaked_chunks(ALICE, [h.chunk for h in hits]) == leaked
    assert leaked_chunks(Principal("root", frozenset({"atlas", "borealis", "leads"})), hits) == []


# --- the lab page -----------------------------------------------------------------------------


def test_lab_layout_and_pointers():
    base.test_sections_in_order(LAB)
    base.test_links_and_anchors_resolve(LAB)
    base.test_reading_list_quotes_name_real_sections(LAB)
    base.test_checkpoint_questions_are_numbered(LAB)
    base.test_eval_commands_name_the_lab(LAB)


def test_lab_states_time_and_requirements():
    part = base.section(base.read(LAB), "Time and requirements")
    assert re.search(r"About \d+ hours hands-on", part)
    assert "GPU" in part and "Dependenc" in part
    assert f"`qdrant-client` {version('qdrant-client')}" in part


def test_the_eval_commands_diff_runs_not_experiment_names():
    # `slop eval diff` resolves run directories; an experiment name (`-x`) is not one.
    diffs = re.findall(r"^\./slop eval diff (.+)$", LAB.read_text(encoding="utf-8"), re.M)
    assert diffs == ["<lab70-golden-before run> <lab70-golden-filtered run>"]


def test_call_forms_in_the_lab_are_defined():
    source = "\n".join(
        base.read(p) for d in ("src", "tests") for p in sorted((ROOT / d).rglob("*.py"))
    )
    defined = {
        a or b
        for a, b in re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", source, re.M)
    }
    names = {a or b for a, b in base.CALL_RE.findall(base.read(LAB))}
    assert len(names) >= 10, "the lab names the functions it builds on"
    assert not names - defined, sorted(names - defined)


@pytest.mark.parametrize(
    "path, symbols",
    [
        (
            "src/slop_academy/access.py",
            [
                "Principal",
                "PrincipalRequired",
                "acting_as",
                "current_principal",
                "require_principal",
            ],
        ),
        ("src/slop_academy/evals/leaks.py", ["AccessFixture", "leaked_chunks", "leaked_canaries"]),
        ("src/slop_academy/store/retriever.py", ["source_filter", "scope_filter", "_both"]),
        ("tests/test_lab_hooks_70.py", ["test_the_retriever_still_ignores_who_is_asking"]),
    ],
)
def test_files_and_symbols_the_lab_points_at_exist(path: str, symbols: list[str]):
    page = base.read(LAB)
    assert f"`{path}`" in page, path
    text = (ROOT / path).read_text(encoding="utf-8")
    for symbol in symbols:
        assert re.search(rf"\b{symbol}\b", page), symbol
        assert re.search(rf"^\s*(?:def|class) {symbol}\b", text, re.M), f"{path}: {symbol}"


def test_the_fixture_the_lab_describes_is_the_one_committed():
    page = " ".join(base.read(LAB).split())
    fixture = AccessFixture.load()
    for user, principal in fixture.principals.items():
        assert f"`{user}`" in page, user
        for group in principal.groups:
            assert group in page, group
    assert "four Atlas pages and four Borealis pages" in page
    assert "`CANARY-BOREALIS-L3X6`" in page
    assert any("CANARY-BOREALIS-L3X6" in p.canaries for p in fixture.pages)
    assert "SLOP_CORPUS_MANIFEST=evals/access/sources.yaml" in page


def test_the_lab_leaves_the_filter_and_the_side_paths_to_the_learner():
    """No code reads the principal yet, and no setting or option carries one."""
    readers = [
        p.relative_to(ROOT).as_posix()
        for p in sorted((ROOT / "src").rglob("*.py"))
        if re.search(r"\b(current_principal|require_principal|acting_as)\(", base.read(p))
        and p.name != "access.py"
    ]
    assert readers == []
    assert "principal" not in base.read(ROOT / "src/slop_academy/config.py").lower()
    assert "principal" not in base.read(ROOT / "src/slop_academy/cli.py").lower()
    assert "allowed_groups" not in base.read(ROOT / "src/slop_academy/store/retriever.py")


# --- the field guide --------------------------------------------------------------------------

SAFETY = GUIDE / "guardrails-and-safety.md"
PAGE = GUIDE / "permission-aware-retrieval.md"
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]


def test_the_page_keeps_its_sections_in_order():
    text = base.read(PAGE)
    positions = [text.index(f"{heading}\n") for heading in SECTIONS]
    assert positions == sorted(positions)
    assert text.startswith("# Permission-aware retrieval")


def test_the_page_covers_the_rule_the_filter_and_the_side_paths():
    body = " ".join(base.section(base.read(PAGE), "The concept").split())
    for phrase in (
        "pre-filter",
        "post-filter",
        "top-k shortfall",
        "IsEmptyCondition",
        "MatchAny",
        "is_tenant",
        "Fail closed",
        "Early or late binding",
        "security trimming",
    ):
        assert phrase in body, phrase
    for lab in ("14", "23", "27", "28", "60"):
        assert f"(../labs/{lab}-" in body, lab
    debug = " ".join(base.section(base.read(PAGE), "How to debug it").split())
    for name in ("`leaked_chunks()`", "`leaked_canaries()`"):
        assert name in debug, name


def test_the_page_describes_the_hooks_that_exist_and_says_nothing_enforces_them():
    part = " ".join(base.section(base.read(PAGE), "Where this repo uses it").split())
    for name in ("`acting_as()`", "`require_principal()`", "`PrincipalRequired`", "`_both()`"):
        assert name in part, name
    assert "Nothing in the request path calls them yet" in part
    assert "test_the_retriever_still_ignores_who_is_asking" in part


def test_the_page_answers_at_least_ten_questions():
    questions = base.read(PAGE).split("## Questions you should be able to answer")[1]
    items = re.findall(r"^- \*\*(.+?\?)\*\*\s+\S", questions, re.M | re.S)
    assert len(items) >= 10
    flat = " ".join(questions.split())
    assert "Where else can one user's documents reach another?" in flat
    assert "Pre-filter or post-filter for access control" in flat
    assert "A user loses access to a document." in flat


def test_the_guardrails_page_points_at_the_page_before_the_owasp_map():
    text = base.read(SAFETY)
    assert text.index("## Permission-aware retrieval\n") < text.index("## The OWASP Top 10 lists")
    assert "](permission-aware-retrieval.md)" in base.section(text, "Permission-aware retrieval")


def test_the_owasp_rows_point_at_lab_70():
    rows = [r for r in base.read(SAFETY).splitlines() if r.startswith("| ")]
    for risk in ("Sensitive Information Disclosure", "Vector and Embedding Weaknesses"):
        (row,) = [r for r in rows if r.startswith(f"| {risk} |")]
        assert "70-permission-aware-retrieval.md" in row, risk
