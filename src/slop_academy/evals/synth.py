"""Draft golden-set candidates from sampled chunks. A person curates the output before any of
it becomes a committed case: drafts are often vague or unanswerable, and that is the point of
the review step.

Every draft carries its `provenance`: `origin: synth`, the chunk it was written from, the model,
the sampling seed and a short hash of the prompt. Keep the mapping on a draft that becomes a
case, and a set that mixes drafted and hand-written cases can still be split by where each one
came from, which is how the two kinds are compared."""

from __future__ import annotations

import hashlib
import logging
import random

from pydantic import BaseModel, Field

from ..errors import LLMOutputError
from ..llm import langchain_chat_model, translate_errors
from ..logs import get_logger, log_event
from ..runtime import Runtime
from ..schemas import Chunk
from .datasets import ExpectedSource, GoldenCase, GoldenSet

PROMPT = """\
From the documentation excerpt below, write one question a technical interviewer could ask that \
this excerpt fully answers, 2-4 short key points a complete answer must contain (each stated in \
the excerpt), and a 1-3 sentence reference answer. If the excerpt is too thin for a good question \
(navigation, boilerplate, a bare code listing), set usable to false.

Topic hint: {source}. Section: {heading}

Excerpt:
{text}
"""


# Names the prompt in each draft's provenance, so drafts written by an edited prompt differ.
PROMPT_VERSION = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()[:12]


class Draft(BaseModel):
    usable: bool
    question: str
    key_points: list[str] = Field(description="2 to 4 short points")
    reference_answer: str


log = get_logger("eval")

TOPIC_BY_SOURCE = {"langchain": "langchain", "pydantic-ai": "pydantic-ai", "adk": "adk"}
# Path fragments that mark a page as being about a cross-cutting topic rather than the
# framework it is documented under. First match wins; the source's own topic is the fallback.
TOPIC_BY_PATH = [
    ("/langgraph/", "langgraph"),
    ("langgraph.md", "langgraph"),
    ("structured-output", "structured-output"),
    ("output.md", "structured-output"),
    ("/evals/", "evals"),
    ("evals.md", "evals"),
    ("/evaluate/", "evals"),
    ("guardrails", "guardrails"),
    ("/safety/", "guardrails"),
    ("vram", "vram"),
    ("rag", "rag"),
    ("retrieval", "rag"),
    ("knowledge-base", "rag"),
    ("google-adk", "adk"),
    ("pydantic-ai", "pydantic-ai"),
    ("langchain", "langchain"),
]


def infer_topic(source: str, path: str) -> str:
    """The golden-set topic for a chunk: the page's subject when the path names one, else
    the framework the source documents, else `rag`."""
    low = path.lower()
    for fragment, topic in TOPIC_BY_PATH:
        if fragment in low:
            return topic
    return TOPIC_BY_SOURCE.get(source, "rag")


def synthesize(
    rt: Runtime, n: int = 10, seed: int = 7, source: str | None = None
) -> tuple[GoldenSet, dict[str, Chunk]]:
    """Draft one candidate case per sampled chunk. Returns the drafts and, keyed by draft id,
    the chunk each one was written from, so a reviewer can check the draft against its
    excerpt without opening the index."""
    chunks = [c for c in rt.store.all_chunks() if len(c.text) > 400]
    if source:
        chunks = [c for c in chunks if c.source == source]
    rng = random.Random(seed)
    sample = rng.sample(chunks, min(n, len(chunks)))
    llm = langchain_chat_model(rt.settings.chat, rt.settings, temperature=0.4)
    # include_raw turns a malformed reply into data instead of an exception, so one bad draft
    # is retried and then skipped rather than losing every draft already made.
    structured = llm.with_structured_output(Draft, method="json_schema", include_raw=True)
    cases = []
    context: dict[str, Chunk] = {}
    failed = 0
    with translate_errors(rt.settings):
        for i, c in enumerate(sample, start=1):
            prompt = PROMPT.format(source=c.source, heading=c.heading or c.title, text=c.text)
            draft: Draft | None = None
            for _ in range(rt.settings.output_retries + 1):
                draft = structured.invoke(prompt).get("parsed")
                if draft is not None:
                    break
            if draft is None:
                failed += 1
                log_event(log, "synth.draft_failed", level=logging.WARNING, chunk=c.id)
                continue
            if not draft.usable:
                continue
            draft_id = f"draft-{i:02d}"
            context[draft_id] = c
            cases.append(
                GoldenCase(
                    id=draft_id,
                    question=draft.question,
                    topic=infer_topic(c.source, c.path),
                    expected_sources=[
                        ExpectedSource(source=c.source, path=c.path, heading=c.heading or None)
                    ],
                    key_points=draft.key_points,
                    reference_answer=draft.reference_answer,
                    provenance={
                        "origin": "synth",
                        "chunk": c.id,
                        "model": str(rt.settings.chat),
                        "seed": seed,
                        "prompt": PROMPT_VERSION,
                    },
                )
            )
    if sample and failed == len(sample):
        raise LLMOutputError(
            f"the model returned no parseable draft for any of the {failed} sampled chunks"
        )
    drafts = GoldenSet(
        name="drafts", description="Unreviewed drafts from `./slop eval synth`", cases=cases
    )
    return drafts, context
