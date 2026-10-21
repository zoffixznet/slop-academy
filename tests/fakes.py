"""Framework-specific fake models for unit tests."""

from __future__ import annotations

import json
import re

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import RunnableLambda


def pieces(text: str) -> list[str]:
    """A string cut after every space, the way a model's tokens roughly arrive."""
    return [p for p in re.split(r"(?<= )", text) if p]


class FakeStructuredChat(FakeMessagesListChatModel):
    """Replays scripted AIMessages; supports with_structured_output(include_raw=True), tools
    and streaming (each reply arrives in word-sized chunks, usage on the last one)."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        message = self.responses[self.i]
        self.i = self.i + 1 if self.i < len(self.responses) - 1 else 0
        parts = pieces(message.content) or [""]
        for k, part in enumerate(parts):
            last = k == len(parts) - 1
            chunk = AIMessageChunk(
                content=part,
                id=message.id,
                usage_metadata=message.usage_metadata if last else None,
                tool_call_chunks=[
                    {
                        "name": c["name"],
                        "args": json.dumps(c["args"]),
                        "id": c.get("id"),
                        "index": i,
                    }
                    for i, c in enumerate(message.tool_calls)
                ]
                if last
                else [],
            )
            if run_manager:
                run_manager.on_llm_new_token(part, chunk=ChatGenerationChunk(message=chunk))
            yield ChatGenerationChunk(message=chunk)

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


def streamed(fn):
    """A `FunctionModel` stream function that replays `fn`'s scripted response as deltas: text
    a word at a time, a tool call's JSON arguments in two halves. The engines always stream,
    so every scripted PydanticAI model needs one."""
    from pydantic_ai.messages import TextPart, ToolCallPart
    from pydantic_ai.models.function import DeltaToolCall

    async def stream_fn(messages, info):
        response = fn(messages, info)
        for index, part in enumerate(response.parts):
            if isinstance(part, TextPart):
                for piece in pieces(part.content):
                    yield piece
            elif isinstance(part, ToolCallPart):
                args = part.args if isinstance(part.args, str) else json.dumps(part.args)
                half = len(args) // 2
                yield {index: DeltaToolCall(name=part.tool_name, json_args=args[:half])}
                yield {index: DeltaToolCall(json_args=args[half:])}

    return stream_fn
