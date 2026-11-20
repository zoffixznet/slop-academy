"""The supply-chain and governance page of the field guide keeps the sections a field-guide
page promises, points at code that exists, and still describes the repository as it is.

Every `path` or `path:Symbol` pointer must exist; every lab it sends the reader to must exist;
what it says about the lock, the CI workflow, the Dockerfile and the Modelfiles must hold;
the legal part must carry the date it was last checked; and the pages it continues (the
LiteLLM incident in the guardrails page, the security model, fine-tuning) must link to it.
The questions at the end come with answers, at least ten of them."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
PAGE = GUIDE / "supply-chain-and-governance.md"
NAME = PAGE.name
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Trade-offs and alternatives",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]
SHA_PIN_RE = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40} # v\d+(\.\d+)*$")


@pytest.fixture(scope="module")
def text() -> str:
    return PAGE.read_text(encoding="utf-8")


def test_sections_in_order(text):
    found = [line for line in text.splitlines() if line.startswith("## ")]
    assert found == SECTIONS


def test_questions_have_answers(text):
    part = text.partition("## Questions you should be able to answer")[2]
    bullets = re.split(r"\n(?=- )", part.strip())
    assert len(bullets) >= 10
    for bullet in bullets:
        flat = " ".join(bullet.split())
        assert re.fullmatch(r"- \*\*[^*]+\?\*\* \S.{40,}", flat), flat[:80]


def test_pointers_resolve(text):
    missing = []
    for rel, symbol in CITE_RE.findall(text):
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
        elif symbol and path.suffix == ".py" and not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, missing


def test_labs_named_exist(text):
    numbers = set(re.findall(r"\b[Ll]abs? (\d{2})\b|\[[Ll]ab (\d{2})\]\(", text))
    labs = {a or b for a, b in numbers}
    assert {"20", "46"} <= labs
    for n in labs:
        assert list((ROOT / "docs" / "labs").glob(f"{n}-*.md")), n


def test_the_legal_part_says_when_it_was_last_checked(text):
    governance = text.partition("### Governance for builders")[2]
    assert re.search(r"^Last checked: \d{4}-\d{2}-\d{2}\b", governance, re.M)
    assert "not legal advice" in governance


def test_the_lock_has_a_hash_for_every_file_it_can_install():
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    unhashed = []
    for package in lock["package"]:
        files = [package["sdist"]] if "sdist" in package else []
        files += package.get("wheels", [])
        unhashed += [package["name"] for f in files if not f.get("hash", "").startswith("sha256:")]
    assert len(lock["package"]) > 100
    assert not unhashed, unhashed


def test_ci_pins_each_action_by_commit_and_installs_from_the_lock():
    path = ROOT / ".github" / "workflows" / "ci.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert workflow["permissions"] == {"contents": "read"}
    raw = path.read_text(encoding="utf-8")
    uses = re.findall(r"uses: (.+)$", raw, re.M)
    assert uses
    assert [u for u in uses if not SHA_PIN_RE.match(u.strip())] == []
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False
    assert "uv sync --locked" in raw
    assert "--require-hashes" in raw


def test_the_dockerfile_takes_its_images_by_digest_and_installs_from_the_lock():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    images = dict(re.findall(r"^ARG (\w+_IMAGE)=(\S+)$", dockerfile, re.M))
    assert set(images) == {"PYTHON_IMAGE", "UV_IMAGE"}
    for ref in images.values():
        assert re.search(r":[\w.-]+@sha256:[0-9a-f]{64}$", ref), ref
    assert re.findall(r"uv sync (--frozen[^\n]*)", dockerfile)


def test_the_modelfiles_derive_from_registry_tags():
    # The page says the app's tags come from base tags pulled by name, not from local files.
    froms = [
        line.split(None, 1)[1]
        for path in sorted((ROOT / "ollama").glob("*.Modelfile"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("FROM ")
    ]
    assert len(froms) == 3
    # `name` or `name:tag` from the default registry; a path would start with `.` or `/`.
    assert all(re.fullmatch(r"[a-z0-9][\w.-]*(?::[\w.-]+)?", ref) for ref in froms), froms
    assert not [ref for ref in froms if ref.endswith((".gguf", ".safetensors"))]


@pytest.mark.parametrize(
    "page",
    [
        GUIDE / "guardrails-and-safety.md",
        GUIDE / "fine-tuning.md",
        ROOT / "docs" / "security-model.md",
        ROOT / "docs" / "labs" / "20-dependency-refresh.md",
    ],
    ids=lambda p: p.name,
)
def test_the_pages_it_continues_link_to_it(page):
    link = re.compile(rf"\]\([\w./-]*{re.escape(NAME)}(?:#[\w-]+)?\)")
    assert link.search(page.read_text(encoding="utf-8"))
