"""Framework-specific fake models for unit tests."""

from __future__ import annotations

import json

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


class FakeStructuredChat(FakeMessagesListChatModel):
    """Replays scripted AIMessages; supports with_structured_output(include_raw=True) and tools."""

    def with_structured_output(self, schema, *, method=None, include_raw=False, **kwargs):
        def parse(msg):
            try:
                parsed, err = schema.model_validate_json(msg.content), None
            except Exception as exc:  # mirrors LangChain's include_raw behaviour
                parsed, err = None, exc
            if include_raw:
                return {"raw": msg, "parsed": parsed, "parsing_error": err}
            if err:
                raise err
            return parsed

        return self | RunnableLambda(parse)

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def ai(payload) -> AIMessage:
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return AIMessage(
        content=content,
        usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
    )


def answer_json(chunk, text="An answer grounded in the docs.", quote=None, refused=False):
    words = chunk.text.split()
    q = quote if quote is not None else " ".join(words[:6])
    return {
        "answer": text,
        "citations": [] if refused else [{"chunk_id": chunk.id, "quote": q}],
        "refused": refused,
    }


class FakeTokenChat(FakeMessagesListChatModel):
    """Replays scripted AIMessages a few characters at a time, the way a model server streams
    them, with the usage on the last chunk."""

    piece: int = 7

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        msg = self.responses[self.i]
        self.i = (self.i + 1) % len(self.responses)
        text = msg.content
        pieces = [text[i : i + self.piece] for i in range(0, len(text), self.piece)] or [""]
        for n, piece in enumerate(pieces):
            last = n == len(pieces) - 1
            chunk = AIMessageChunk(
                content=piece, usage_metadata=msg.usage_metadata if last else None
            )
            yield ChatGenerationChunk(message=chunk)
