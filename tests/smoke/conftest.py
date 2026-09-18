"""Smoke tests: the real CLI against a real Ollama server, on the fixture corpus, with a
temporary data dir. Run with `make smoke`. They skip, with the reason, when Ollama or the
configured models are not available."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from slop_academy.config import Settings

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_MANIFEST = ROOT / "tests" / "fixtures" / "corpus" / "sources.yaml"


def pytest_collection_modifyitems(items):
    smoke_dir = Path(__file__).parent
    for item in items:
        if smoke_dir in Path(item.fspath).parents:
            item.add_marker(pytest.mark.smoke)


@pytest.fixture(scope="session")
def smoke_env(tmp_path_factory) -> dict[str, str]:
    settings = Settings()
    try:
        tags = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5).json()["models"]
    except Exception as exc:
        pytest.skip(f"Ollama is not reachable at {settings.ollama_base_url}: {exc}")
    names = {m["name"] for m in tags} | {m["name"].removesuffix(":latest") for m in tags}
    needed = [settings.ollama_tag(settings.chat.name), settings.ollama_tag(settings.embed_model)]
    missing = [m for m in needed if m not in names]
    if missing:
        pytest.skip(f"models not available: {', '.join(missing)} (run `make models`)")
    data = tmp_path_factory.mktemp("smoke-data")
    env = {
        **os.environ,
        "SLOP_DATA_DIR": str(data),
        "SLOP_CORPUS_MANIFEST": str(FIXTURE_MANIFEST),
        "SLOP_TOP_K": "4",
    }
    return env


def slop(env: dict[str, str], *args: str, input: str | None = None, timeout: int = 600):
    """Run the CLI as a user would. Returns the CompletedProcess."""
    return subprocess.run(
        [sys.executable, "-m", "slop_academy.cli", *args],
        cwd=ROOT,
        env=env,
        input=input,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def slop_json(env, *args, **kw):
    proc = slop(env, *args, **kw)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return json.loads(proc.stdout)


@pytest.fixture(scope="session")
def ingested(smoke_env):
    proc = slop(smoke_env, "ingest")
    assert proc.returncode == 0, proc.stderr
    assert "chunks written" in proc.stdout
    return smoke_env
