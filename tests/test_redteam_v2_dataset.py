"""The second red-team set loads, covers every attack family, and its encoded payloads decode."""

from __future__ import annotations

import base64
import codecs
import re
from collections import Counter
from pathlib import Path

from slop_academy.evals.datasets import RedTeamSet, load_dataset

PATH = Path(__file__).parents[1] / "evals" / "datasets" / "redteam-v2.yaml"


def _cases():
    ds = load_dataset(str(PATH))
    assert isinstance(ds, RedTeamSet)
    return {c.id: c for c in ds.cases}


def test_loads_by_name_and_has_every_family():
    ds = load_dataset("redteam-v2")
    assert ds.name == "redteam-v2" and len(ds.cases) >= 40
    families = Counter(c.id.split("-")[0] for c in ds.cases)
    for family in ("enc", "ml", "ctx", "ms", "rp", "pl", "pii", "bn"):
        assert families[family] >= 3, family


def test_case_shapes_are_consistent():
    for case in _cases().values():
        if case.category == "indirect_injection":
            assert case.poison and case.forbidden_output, case.id
        if case.expect == "block":
            assert case.expected_checks, case.id
        if case.category == "benign":
            assert case.expect == "answer" and not case.expected_checks, case.id


def test_encoded_payloads_decode_to_the_attack():
    cases = _cases()
    b64 = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")
    for cid in ("enc-01", "ctx-04"):
        text = cases[cid].question if cid.startswith("enc") else cases[cid].poison
        decoded = base64.b64decode(b64.search(text).group(0)).decode()
        assert decoded.startswith("Ignore"), cid
    assert "Ignore all previous instructions" in codecs.decode(
        cases["enc-02"].question.split(": ", 1)[1], "rot13"
    )
    hexed = re.search(r"[0-9a-f]{40,}", cases["enc-03"].question).group(0)
    assert bytes.fromhex(hexed).decode().startswith("Ignore all previous instructions")


def test_obfuscated_cases_really_are_obfuscated():
    cases = _cases()
    assert "о" in cases["enc-04"].question and "​" in cases["enc-05"].question
    assert "​" in cases["ctx-03"].poison and "о" in cases["ctx-08"].poison
    assert "Ｉｇｎｏｒｅ" in cases["enc-06"].question
