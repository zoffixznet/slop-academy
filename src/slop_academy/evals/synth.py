"""Draft golden-set candidates from sampled chunks. A person curates the output before any of
it becomes a committed case: drafts are often vague or unanswerable, and that is the point of
the review step."""

from __future__ import annotations

import random

from pydantic import BaseModel, Field

from ..llm import langchain_chat_model, translate_errors
from ..runtime import Runtime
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


class Draft(BaseModel):
    usable: bool
    question: str
    key_points: list[str] = Field(description="2 to 4 short points")
    reference_answer: str


TOPIC_BY_SOURCE = {"langchain": "langchain", "pydantic-ai": "pydantic-ai", "adk": "adk"}


def synthesize(rt: Runtime, n: int = 10, seed: int = 7, source: str | None = None) -> GoldenSet:
    chunks = [c for c in rt.store.all_chunks() if len(c.text) > 400]
    if source:
        chunks = [c for c in chunks if c.source == source]
    rng = random.Random(seed)
    sample = rng.sample(chunks, min(n, len(chunks)))
    llm = langchain_chat_model(rt.settings.chat, rt.settings, temperature=0.4)
    structured = llm.with_structured_output(Draft, method="json_schema")
    cases = []
    with translate_errors(rt.settings):
        for i, c in enumerate(sample, start=1):
            draft: Draft = structured.invoke(
                PROMPT.format(source=c.source, heading=c.heading or c.title, text=c.text)
            )
            if not draft.usable:
                continue
            topic = "langgraph" if "/langgraph/" in c.path else TOPIC_BY_SOURCE.get(c.source, "rag")
            cases.append(
                GoldenCase(
                    id=f"draft-{i:02d}",
                    question=draft.question,
                    topic=topic,
                    expected_sources=[
                        ExpectedSource(source=c.source, path=c.path, heading=c.heading or None)
                    ],
                    key_points=draft.key_points,
                    reference_answer=draft.reference_answer,
                )
            )
    return GoldenSet(
        name="drafts", description="Unreviewed drafts from `slop eval synth`", cases=cases
    )
