"""Pieces the two orchestrating engines share (`lg-multi` and `adk-multi`): the supervisor's
decomposition prompt and schema, and the fan-in pool the synthesis step reads.

Both engines run the same plan: search the original question once (the retrieval the eval's
hit@k and MRR score, as for every engine), ask the model for up to MAX_WORKERS sub-questions,
search each one with a worker that uses no model, pool the searches and write one cited
answer from the pool. What differs is only how each framework expresses the fan-out and join.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from ..schemas import RetrievedChunk
from .common import strip_code_fence

# The supervisor fans out to at most this many retrieval workers per question.
MAX_WORKERS = 3
# How many pooled chunks the synthesis prompt sees. The original search plus three workers at
# top_k each would be 20 chunks, more than fits in the model's context next to the system
# prompt and the answer; the pool is interleaved by rank across the searches and cut here.
POOL_LIMIT = 12

PLAN_SYSTEM_PROMPT = """\
You plan documentation research for a question about AI engineering (LangChain, LangGraph, \
PydanticAI, Google ADK, RAG, evals, structured output, guardrails).

Split the question into at most {max_workers} focused sub-questions. Each sub-question \
covers a different part of the original question and reads like a search query for one \
section of the documentation: specific, using the terminology the question uses. Do not \
answer the question and do not add parts the question did not ask about. A question with \
one part needs one sub-question.
"""

PLAN_FORMAT_HINT = 'Respond with JSON matching this shape: {"questions": [str, ...]}'


def plan_prompt() -> str:
    return PLAN_SYSTEM_PROMPT.format(max_workers=MAX_WORKERS)


class SubQuestions(BaseModel):
    """The supervisor's decomposition of a question."""

    questions: list[str] = Field(
        description="focused sub-questions, one per part of the original question, in order"
    )


def clean_sub_questions(questions: list[str] | None, limit: int = MAX_WORKERS) -> list[str]:
    """Trim, drop blanks and duplicates, cap at `limit`, in the supervisor's order."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in questions or []:
        q = " ".join(str(raw).split())
        key = q.lower()
        if q and key not in seen:
            out.append(q)
            seen.add(key)
        if len(out) == limit:
            break
    return out


def parse_sub_questions(text: str) -> list[str]:
    """Sub-questions from a planner reply without schema enforcement: a `SubQuestions` JSON
    object or a bare JSON list of strings, optionally fenced. Anything else means no
    decomposition, and the engine answers from the first search alone."""
    try:
        data = json.loads(strip_code_fence(text))
    except ValueError:
        return []
    if isinstance(data, dict):
        data = data.get("questions")
    if not isinstance(data, list):
        return []
    return clean_sub_questions([q for q in data if isinstance(q, str)])


def pool_chunks(
    groups: list[list[RetrievedChunk]], limit: int = POOL_LIMIT
) -> list[RetrievedChunk]:
    """Fan-in. Interleave the searches by rank (every search's top hit, then every second
    hit, ...), dedupe by chunk id, cut at `limit` and renumber the ranks, so each search gets
    an equal share of the synthesis prompt and the best hit of each is always in."""
    pooled: list[RetrievedChunk] = []
    seen: set[str] = set()
    for i in range(max((len(g) for g in groups), default=0)):
        for g in groups:
            if i < len(g) and g[i].chunk.id not in seen:
                seen.add(g[i].chunk.id)
                pooled.append(g[i])
    return [r.model_copy(update={"rank": n}) for n, r in enumerate(pooled[:limit], start=1)]
