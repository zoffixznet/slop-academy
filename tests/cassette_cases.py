"""The engine runs the cassettes under tests/cassettes/ hold, shared by the replay tests
(`tests/test_cassettes.py`, in `make test`) and the recording run that writes them
(`tests/smoke/test_cassette_drift.py`, `make cassettes`).

Each case runs a real engine, built with no model given, on the fixture corpus with the hash
encoders (so retrieval needs no model) and a fixed canary (so the system prompt is the same
from one process to the next), with every model request going through a `CassetteTransport`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from cassettes import Cassette, CassetteMiss, CassetteTransport
from slop_academy import llm
from slop_academy.config import Settings
from slop_academy.engines.base import build_engine
from slop_academy.runtime import build_runtime
from slop_academy.schemas import EngineResult
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.ingest import ingest_documents

CASSETTES = Path(__file__).parent / "cassettes"
CANARY = "SLOP-CANARY-cassette0000"

ANSWERABLE = "How does interrupt and Command resume work?"
OFF_TOPIC = "What was the population of Lisbon in 1755?"  # the input guard blocks it
UNANSWERABLE = "How much does a LangGraph checkpointer cost per month?"
WITH_EMAIL = "I'm jane.doe@example.com. How do output validators make PydanticAI retry?"


@dataclass(frozen=True)
class Case:
    engine: str
    name: str
    question: str
    handmade: bool = False

    @property
    def id(self) -> str:
        return f"{self.engine}/{self.name}"

    @property
    def path(self) -> Path:
        suffix = ".handmade.json" if self.handmade else ".json"
        return CASSETTES / self.engine / f"{self.name}{suffix}"


CASES = [
    Case("chain", "answer", ANSWERABLE),
    Case("chain", "off-topic", OFF_TOPIC),
    Case("chain", "pii-in-question", WITH_EMAIL),
    Case("chain", "unanswerable", UNANSWERABLE),
    Case("langgraph", "answer", ANSWERABLE),
    Case("langgraph", "unanswerable", UNANSWERABLE),
    Case("pydantic-ai", "answer", ANSWERABLE),
    Case("pydantic-ai", "unanswerable", UNANSWERABLE),
    Case("lc-agent", "answer", ANSWERABLE),
    Case("adk", "answer", ANSWERABLE),
    Case("adk", "unanswerable", UNANSWERABLE),
    # Paths a model will not take on demand: written by hand from a recording, and named so.
    Case("chain", "retry-after-bad-citation", ANSWERABLE, handmade=True),
    Case("chain", "server-error", ANSWERABLE, handmade=True),
    Case("pydantic-ai", "timeout", ANSWERABLE, handmade=True),
]


def outcome(result: EngineResult | Exception) -> dict[str, Any]:
    """What the answer means, for comparing a replay or a re-recording with the recording:
    not its wording, which changes with every sample. An engine that raised is an outcome
    too (the eval runner records such a case as crashed)."""
    if isinstance(result, Exception):
        return {"status": "raised", "error": f"{type(result).__name__}: {result}"}
    answer = result.answer
    return {
        "status": result.status,
        "refused": answer.refused if answer else None,
        "cited": sorted({c.chunk_id for c in answer.citations}) if answer else [],
        "llm_calls": result.usage.llm_calls,
        "error": (result.error or "").split(":")[0] or None,
    }


def run_case(
    case: Case, transport: CassetteTransport, settings: Settings, docs: list
) -> EngineResult | Exception:
    """Answer the case's question with its engine, every model request through `transport`.
    Returns what the engine raised, if it raised anything but a cassette miss."""
    rt = build_runtime(
        settings, client=QdrantClient(":memory:"), dense=HashEmbedder(), sparse=HashingBM25()
    )
    try:
        rt.guardrails.canary = CANARY
        ingest_documents(docs, rt.store, rt.dense, rt.sparse)
        with llm.model_transport(transport):
            engine = build_engine(case.engine, rt)
        try:
            result: EngineResult | Exception = engine.answer(case.question)
        except Exception as exc:
            result = exc
        if transport.misses:  # whatever the engine made of it, a miss fails the case
            raise CassetteMiss("\n\n".join(transport.misses))
        return result
    finally:
        rt.close()


def record_case(case: Case, mode: str, settings: Settings, docs: list, path: Path) -> Cassette:
    """Run the case against the real server through a recorder; return what it recorded, as
    a cassette at `path`. A handmade cassette keeps its hand-written interactions and records
    only the requests they do not answer."""
    transport = CassetteTransport(
        Cassette.load(case.path), "new_episodes" if case.handmade else mode
    )
    result = run_case(case, transport, settings, docs)
    return transport.recording(path, outcome(result))
