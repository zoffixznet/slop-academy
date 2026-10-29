"""Record the model cassettes against a real Ollama server and compare them with the committed
ones: the drift check. Runs with the smoke tests (it needs Ollama and a socket).

By default it records into a temporary directory and only reports, so `make smoke` never
rewrites a committed file. `make cassettes` sets SLOP_CASSETTE_DIR=tests/cassettes to
re-record them in place; review the diff before committing it. SLOP_CASSETTE_ONLY (a glob
over case ids such as `chain/*`) limits the run, and SLOP_CASSETTE_MODE=new_episodes keeps
what still replays and records only the requests that miss. SLOP_CASSETTE_CHAT_MODEL records
with another chat model (`ollama:<tag>`), to see what a model change does to the answers.

The check fails on answer drift that changes an outcome's status (an answer that became a
refusal or an error); a changed citation or wording is reported and passes.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import os
from pathlib import Path

import httpx
import pytest

from cassette_cases import CASES, record_case
from cassettes import Cassette, compare, report
from slop_academy.config import Settings, reset_settings_cache
from slop_academy.corpus.load import load_source
from slop_academy.corpus.manifest import load_manifest

FIXTURE_MANIFEST = Path(__file__).resolve().parents[1] / "fixtures" / "corpus" / "sources.yaml"


@pytest.fixture
def recording_settings(tmp_path, monkeypatch) -> Settings:
    """The settings the replay tests run with (the defaults, the fixture corpus), whatever
    the local .env says, so a recorded request is the one a replay will send. Only the
    server's address is taken from the environment."""
    base_url = os.environ.get("SLOP_OLLAMA_BASE_URL") or Settings().ollama_base_url
    for key in list(os.environ):
        if key.startswith("SLOP_") and not key.startswith("SLOP_CASSETTE_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("SLOP_HOME", str(tmp_path))
    monkeypatch.setenv("SLOP_CORPUS_MANIFEST", str(FIXTURE_MANIFEST))
    reset_settings_cache()
    # Another chat model, to see what a model change does to the answers (model drift);
    # the requests then differ in the model name and nothing else.
    other = {"chat_model": m} if (m := os.environ.get("SLOP_CASSETTE_CHAT_MODEL")) else {}
    settings = Settings(
        data_dir=tmp_path / "data", min_dense_score=0.05, ollama_base_url=base_url, **other
    )
    try:
        tags = httpx.get(f"{base_url}/api/tags", timeout=5).json()["models"]
    except Exception as exc:
        pytest.skip(f"Ollama is not reachable at {base_url}: {exc}")
    tag = settings.ollama_tag(settings.chat.name)
    if not any(m["name"] in (tag, f"{tag}:latest") for m in tags):
        pytest.skip(f"model not available: {tag} (run `make models`)")
    import pydantic_ai.models

    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", True)
    yield settings
    reset_settings_cache()


def test_record_and_compare_with_the_committed_cassettes(recording_settings, tmp_path):
    manifest = load_manifest(FIXTURE_MANIFEST)
    docs = [d for s in manifest.sources for d in load_source(manifest, s, Path("/nonexistent"))]
    target = Path(os.environ.get("SLOP_CASSETTE_DIR") or tmp_path / "cassettes")
    mode = os.environ.get("SLOP_CASSETTE_MODE", "all")
    drifts, broken = [], []
    only = os.environ.get("SLOP_CASSETTE_ONLY", "*")
    for case in CASES:
        if not fnmatch.fnmatch(case.id, only) or (case.handmade and not case.path.exists()):
            continue  # a handmade cassette starts from a hand-written file
        if case.handmade and os.environ.get("SLOP_CASSETTE_CHAT_MODEL"):
            continue  # its hand-written answers belong to the model it was written for
        committed = Cassette.load(case.path)
        path = target / case.path.relative_to(case.path.parents[1])
        fresh = record_case(
            case, mode, recording_settings, [dataclasses.replace(d) for d in docs], path
        )
        fresh.save()
        if committed.outcome is not None:
            drift = compare(committed, fresh)
            drifts.append(dataclasses.replace(drift, name=case.id))
            if (committed.outcome or {}).get("status") != (fresh.outcome or {}).get("status"):
                broken.append(case.id)
    print("\n" + report(drifts))
    assert not broken, f"the outcome's status changed for {', '.join(broken)}"
