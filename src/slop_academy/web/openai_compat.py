"""The OpenAI chat-completions wire format over an `EngineResult`.

Any OpenAI client can then talk to an engine: the model name picks the engine and the last
user message is the question. Citations have no slot in the format, so each completion (and
the last chunk of a stream) carries a `slop` object next to the standard fields with the
validated answer, its citations, the guard verdicts and the engine's steps. Clients built on
the official SDK keep unknown fields, so `completion.slop` is there to read.
"""

from __future__ import annotations

import time
from typing import Any

from ..schemas import EngineResult

OWNER = "slop-academy"


def question_from_messages(messages: list[Any]) -> str:
    """The last user message's text; content may be a string or a list of text parts."""
    for message in reversed(messages):
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", "")
        if role != "user":
            continue
        content = (
            message.get("content") if isinstance(message, dict) else getattr(message, "content", "")
        )
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content if isinstance(p, dict)]
            return "".join(parts).strip()
    return ""


def finish_reason(result: EngineResult) -> str:
    """`content_filter` when a guard blocked or rejected the answer, else `stop`."""
    if result.status == "blocked" or any(v.status == "block" for v in result.verdicts):
        return "content_filter"
    return "stop"


def extra(result: EngineResult, job_id: str, streamed_text: str | None = None) -> dict[str, Any]:
    """The `slop` object: everything the standard fields cannot carry."""
    by_id = {r.chunk.id: r.chunk for r in result.retrieved}
    citations = []
    for c in result.answer.citations if result.answer else []:
        chunk = by_id.get(c.chunk_id)
        citations.append(
            {
                "chunk_id": c.chunk_id,
                "quote": c.quote,
                "source": chunk.source if chunk else None,
                "locator": chunk.locator if chunk else None,
                "url": chunk.url if chunk else None,
            }
        )
    answer = result.answer.answer if result.answer else ""
    out = {
        "job_id": job_id,
        "engine": result.engine,
        "status": result.status,
        "answer": answer,
        "refused": bool(result.answer and result.answer.refused),
        "citations": citations,
        "verdicts": [v.model_dump() for v in result.verdicts],
        "steps": result.trace,
        "trace_id": result.trace_id,
    }
    if streamed_text is not None:
        # The text a stream delivered token by token is not always the text that passed the
        # checks: a retry starts over and the output guard can edit or refuse. Say so.
        out["superseded"] = streamed_text.strip() != answer.strip()
    return out


def usage(result: EngineResult) -> dict[str, int]:
    inp = result.usage.input_tokens or 0
    out = result.usage.output_tokens or 0
    return {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}


def completion(result: EngineResult, job_id: str, created: float | None = None) -> dict[str, Any]:
    text = result.answer.answer if result.answer else (result.error or "")
    return {
        "id": f"chatcmpl-{job_id}",
        "object": "chat.completion",
        "created": int(created or time.time()),
        "model": result.engine,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason(result),
            }
        ],
        "usage": usage(result),
        "slop": extra(result, job_id),
    }


def chunk(
    job_id: str,
    model: str,
    created: float,
    delta: dict[str, Any] | None = None,
    finish: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """One `chat.completion.chunk`. `fields` (usage, slop) are added next to the choices."""
    return {
        "id": f"chatcmpl-{job_id}",
        "object": "chat.completion.chunk",
        "created": int(created),
        "model": model,
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
        **fields,
    }


def error(message: str, type_: str = "server_error", code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": type_, "param": None, "code": code}}


def models(engines: list[str]) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": e, "object": "model", "created": 0, "owned_by": OWNER} for e in engines],
    }
