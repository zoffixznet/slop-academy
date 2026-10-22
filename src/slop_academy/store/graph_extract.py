"""Entity and relation extraction for the knowledge graph, one chunk per model call.

The schema's Literal fields become an enum in the JSON schema Ollama constrains decoding with,
so the entity types and the relation vocabulary cannot drift; relations whose ends are not
among the chunk's own entities are dropped in `clean()`.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterable
from typing import Literal

from pydantic import BaseModel, Field

from ..logs import get_logger, log_event
from ..schemas import Chunk
from .graph import GraphStore, normalize

log = get_logger("graph")

MAX_ENTITIES = 12
MAX_RELATIONS = 10
MAX_CHARS = 2000

EntityType = Literal["class", "function", "parameter", "setting", "concept", "framework"]
Relation = Literal["configures", "returns", "raises", "part_of", "alternative_to"]


class ExtractedEntity(BaseModel):
    name: str = Field(description="As written in the text, without call parentheses")
    type: EntityType


class ExtractedRelation(BaseModel):
    subject: str
    relation: Relation
    object: str


class Extraction(BaseModel):
    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]


PROMPT = """Extract the named technical things this documentation passage is about, and how
they relate. Output JSON only.

Entity types, with examples:
- class: StateGraph, LlmAgent, HumanInTheLoopMiddleware
- function: interrupt, create_agent, Agent.run_sync
- parameter: checkpointer, output_type, thread_id
- setting: OLLAMA_KEEP_ALIVE, num_ctx, recursion_limit
- concept: human-in-the-loop, tool confirmation, structured output, checkpointing
- framework: LangGraph, Google ADK, PydanticAI, LangChain

Rules:
- At most {max_entities} entities: the specific ones the passage explains, not generic words
  such as "agent", "model", "tool", "user", "data" or "example".
- Write a name the way the passage does, without call parentheses.
- At most {max_relations} relations, only between entities you listed, using exactly one of:
  configures (a parameter or setting configures a class or function), returns, raises,
  part_of (belongs to a framework, module or larger concept), alternative_to (does the same
  job differently, often in another framework).

Source: {source}
Section: {heading}

Passage:
{text}
"""


def clean(extraction: Extraction) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]:
    """Deduplicate entities by normalised name, cap the counts, and keep only relations
    between two different entities of this chunk."""
    entities: list[tuple[str, str]] = []
    seen: set[str] = set()
    for e in extraction.entities:
        key = normalize(e.name)
        if not key or key in seen or len(key) > 80:
            continue
        seen.add(key)
        entities.append((e.name.strip().strip("`"), e.type))
        if len(entities) >= MAX_ENTITIES:
            break
    relations: list[tuple[str, str, str]] = []
    for r in extraction.relations:
        subj, obj = normalize(r.subject), normalize(r.object)
        if subj in seen and obj in seen and subj != obj:
            relations.append((r.subject, r.relation, r.object))
        if len(relations) >= MAX_RELATIONS:
            break
    return entities, relations


def prompt_for(chunk: Chunk) -> str:
    return PROMPT.format(
        max_entities=MAX_ENTITIES,
        max_relations=MAX_RELATIONS,
        source=f"{chunk.source} {chunk.path}",
        heading=chunk.heading or chunk.title or "-",
        text=chunk.text[:MAX_CHARS],
    )


def extract_chunks(
    llm,
    graph: GraphStore,
    chunks: Iterable[Chunk],
    *,
    model: str,
    retries: int = 1,
    progress: Callable[[int, Chunk, float], None] | None = None,
    deadline: float | None = None,
) -> int:
    """Extract each chunk and save it, one transaction per chunk so an interrupted run keeps
    what it did. `llm` is a LangChain chat model. No chunk is started after `deadline` (a
    `time.monotonic()` value). Returns how many chunks were processed."""
    structured = llm.with_structured_output(Extraction, method="json_schema", include_raw=True)
    done = 0
    for chunk in chunks:
        if deadline is not None and time.monotonic() >= deadline:
            break
        started = time.perf_counter()
        parsed: Extraction | None = None
        error = None
        for _ in range(retries + 1):
            try:
                parsed = structured.invoke(prompt_for(chunk)).get("parsed")
            except Exception as exc:  # a timeout or a dropped connection costs one chunk
                error = f"{type(exc).__name__}: {exc}"[:300]
            if parsed is not None:
                error = None
                break
        seconds = time.perf_counter() - started
        if parsed is None:
            error = error or "no parseable extraction"
            log_event(log, "graph.extract_failed", level=logging.WARNING, chunk=chunk.id)
            graph.save(chunk, [], [], model=model, seconds=seconds, error=error)
        else:
            entities, relations = clean(parsed)
            graph.save(chunk, entities, relations, model=model, seconds=seconds)
        done += 1
        if progress:
            progress(done, chunk, seconds)
    return done


# --- the free baseline: code-shaped names only, no model ------------------------------------

_CODE_NAME = re.compile(
    r"`([^`\n]{2,60})`"  # backticked spans
    r"|\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\b"  # dotted paths
    r"|\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+)\b"  # CamelCase
    r"|\b([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)\b"  # snake_case and UPPER_SNAKE
)
MAX_NAMES = 30


def identifier_entities(chunk: Chunk) -> list[tuple[str, str]]:
    """The code-shaped names in a chunk, typed by their shape: what a regular expression can
    find without a model. No relations: chunks are linked only by the names they share."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _CODE_NAME.finditer(chunk.text):
        raw = next(g for g in m.groups() if g).strip()
        if raw.count(" ") > 2:
            continue  # a backticked command line or code fragment, not a name
        key = normalize(raw)
        if len(key) < 3 or key in seen:
            continue
        seen.add(key)
        bare = re.sub(r"\(.*", "", raw)
        if bare.isupper() and "_" in bare:
            kind = "setting"
        elif bare[:1].isupper() and "_" not in bare and " " not in bare:
            kind = "class"
        elif "(" in raw or "." in bare or "_" in bare:
            kind = "function"
        else:
            kind = "concept"
        out.append((raw, kind))
        if len(out) >= MAX_NAMES:
            break
    return out
