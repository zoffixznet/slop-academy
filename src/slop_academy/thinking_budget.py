"""A thinking budget for Ollama models that have none: stop and continue.

Ollama's `think` switches thinking on or off but cannot cap it. This module does it from the
client side, in two calls:

1. Stream `/api/chat` with thinking on and count the thinking as it arrives (each streamed
   chunk is about one token). If the answer starts before the budget runs out, that one call
   is the result.
2. Otherwise close the stream at the budget, render the conversation in the model's chat
   template, append the partial thinking, a short closing sentence and `</think>`, and let
   `/api/generate` with `raw: true` continue that same assistant turn. The model now writes
   only the answer, under the original request's `format` and options.

`ThinkingBudgetTransport` does this behind the HTTP layer: installed as a LangChain model's
transport, it turns each `/api/chat` request that asks for thinking (and carries no tools)
into the budgeted calls and replies in the shape ChatOllama expects, so the engine sees the
thinking in `reasoning_content` and token counts that include it. Everything else passes
through unchanged.

The renderer covers the hybrid Qwen3 template (ChatML with a ` /think` mark), system, user,
assistant and tool messages, without tool definitions; a request with `tools` is passed
through without a budget. Another model family needs its own renderer.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .errors import LLMTimeout, ModelNotPulled, OllamaUnavailable
from .logs import get_logger, log_event

log = get_logger(__name__)

# The sentence that ends the cut thinking. Short and in the model's own voice, so the answer
# that follows reads as the natural next step.
CLOSE = "\n\nI have thought about this enough. Time to write the answer.\n"


def render_chatml(messages: list[dict[str, Any]]) -> str:
    """The prompt Ollama builds from these messages with thinking on, under the hybrid Qwen3
    template (`ollama show --template qwen3:4b-q4_K_M`), followed by the `<think>` the model
    writes first. The template marks the last user turn with ` /think` when the flag is set,
    and earlier assistant turns lose their thinking."""
    system = "\n\n".join(m.get("content") or "" for m in messages if m.get("role") == "system")
    out = f"<|im_start|>system\n\n{system}<|im_end|>\n" if system else ""
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    for i, m in enumerate(messages):
        role, content = m.get("role"), m.get("content") or ""
        if role == "user":
            mark = " /think" if i == last_user else ""
            out += f"<|im_start|>user\n{content}{mark}<|im_end|>\n"
        elif role == "assistant":
            out += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        elif role == "tool":
            out += f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
    return out + "<|im_start|>assistant\n<think>\n"


@dataclass
class BudgetedReply:
    """One budgeted answer: the reply text, the thinking the model kept (with the closing
    sentence when it was cut), and what both calls cost."""

    content: str
    thinking: str
    calls: int  # 1 when the model stopped thinking inside the budget, 2 when it was cut
    cut: bool
    thinking_tokens: int  # streamed thinking chunks of the first call
    answer_tokens: int
    prompt_tokens: int  # as Ollama reported them; a cut first call reports none
    done_reason: str = "stop"
    seconds: float = 0.0
    final: dict[str, Any] = field(default_factory=dict)  # the last call's closing object

    @property
    def output_tokens(self) -> int:
        return self.thinking_tokens + self.answer_tokens


def _check(resp: httpx.Response, model: str) -> None:
    if resp.status_code == 404:
        raise ModelNotPulled(f"model {model!r} is not pulled", hint="run `make models`")
    if resp.status_code >= 400:
        resp.read()
        raise OllamaUnavailable(f"Ollama answered {resp.status_code}: {resp.text[:200]}")


def _answer_tokens(body: dict[str, Any], final: dict[str, Any], thinking: int) -> int:
    """The answer's share of an uncut call's `eval_count`. Ollama 0.32 counts thinking and
    answer together, except under a `format`, where it counts the answer alone."""
    count = int(final.get("eval_count") or 0)
    return count if body.get("format") else max(count - thinking, 0)


def budgeted_chat(
    client: httpx.Client, body: dict[str, Any], budget: int, close: str = CLOSE
) -> BudgetedReply:
    """Answer one `/api/chat` request body with at most `budget` thinking tokens."""
    model = body.get("model", "")
    started = time.monotonic()
    first = {**body, "stream": True, "think": body.get("think") or True}
    thinking: list[str] = []
    content: list[str] = []
    final: dict[str, Any] = {}
    cut = False
    try:
        with client.stream("POST", "/api/chat", json=first) as resp:
            _check(resp, model)
            for line in resp.iter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise OllamaUnavailable(f"Ollama error: {chunk['error']}")
                msg = chunk.get("message") or {}
                if msg.get("thinking"):
                    thinking.append(msg["thinking"])
                if msg.get("content"):
                    content.append(msg["content"])
                if chunk.get("done"):
                    final = chunk
                    break
                if not content and len(thinking) >= budget:
                    cut = True  # leaving the block closes the stream; Ollama stops generating
                    break
    except httpx.TimeoutException as exc:
        raise LLMTimeout(f"Ollama did not answer within {client.timeout.read}s") from exc
    except httpx.HTTPError as exc:
        raise OllamaUnavailable(f"cannot reach Ollama: {exc}") from exc

    if not cut:
        return BudgetedReply(
            content="".join(content),
            thinking="".join(thinking),
            calls=1,
            cut=False,
            thinking_tokens=len(thinking),
            answer_tokens=_answer_tokens(body, final, len(thinking)),
            prompt_tokens=int(final.get("prompt_eval_count") or 0),
            done_reason=final.get("done_reason") or "stop",
            seconds=time.monotonic() - started,
            final=final,
        )

    kept = "".join(thinking).rstrip() + close
    second: dict[str, Any] = {
        "model": model,
        "prompt": render_chatml(body.get("messages") or []) + kept + "</think>\n\n",
        "raw": True,
        "stream": False,
    }
    for key in ("format", "options", "keep_alive"):
        if body.get(key) is not None:
            second[key] = body[key]
    try:
        resp = client.post("/api/generate", json=second)
    except httpx.TimeoutException as exc:
        raise LLMTimeout(f"Ollama did not answer within {client.timeout.read}s") from exc
    except httpx.HTTPError as exc:
        raise OllamaUnavailable(f"cannot reach Ollama: {exc}") from exc
    _check(resp, model)
    out = resp.json()
    return BudgetedReply(
        content=out.get("response") or "",
        thinking=kept,
        calls=2,
        cut=True,
        thinking_tokens=len(thinking),
        answer_tokens=int(out.get("eval_count") or 0),
        prompt_tokens=int(out.get("prompt_eval_count") or 0),
        done_reason=out.get("done_reason") or "stop",
        seconds=time.monotonic() - started,
        final=out,
    )


def chat_response(body: dict[str, Any], reply: BudgetedReply) -> list[dict[str, Any]]:
    """The `/api/chat` objects that carry `reply`: one message chunk and the closing chunk
    with the counts. Thinking and answer tokens are both in `eval_count`."""
    model = body.get("model", "")
    created = reply.final.get("created_at") or ""
    message = {"role": "assistant", "content": reply.content, "thinking": reply.thinking}
    closing = {
        "model": model,
        "created_at": created,
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": reply.done_reason,
        "total_duration": int(reply.seconds * 1e9),
        "prompt_eval_count": reply.prompt_tokens,
        "eval_count": reply.output_tokens,
    }
    return [{"model": model, "created_at": created, "message": message, "done": False}, closing]


def _chat_body(request: httpx.Request, raw: bytes) -> dict[str, Any] | None:
    if request.method != "POST" or not request.url.path.endswith("/api/chat"):
        return None
    try:
        body = json.loads(raw or b"null")
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def wants_budget(request: httpx.Request, body: dict[str, Any] | None) -> bool:
    """Only `/api/chat` requests that ask for thinking and carry no tools get a budget."""
    return (
        request.method == "POST"
        and request.url.path.endswith("/api/chat")
        and body is not None
        and body.get("think") not in (None, False)
        and not body.get("tools")
    )


class ThinkingBudgetTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    """An httpx transport for Ollama clients that caps thinking at `budget` tokens.

    `inner` sends the real requests (the network by default, a mock transport in tests). The
    async side runs the same sync code in a thread, so `ainvoke` gets the budget too."""

    def __init__(
        self,
        budget: int,
        inner: Any = None,
        timeout: float = 120.0,
        on_reply: Callable[[BudgetedReply], None] | None = None,
    ) -> None:
        if budget < 1:
            raise ValueError("a thinking budget must be at least one token")
        self.budget = budget
        self.inner = inner or httpx.HTTPTransport()
        # Pass-through on the async side needs an async transport: a sync one's response
        # stream cannot be read by an AsyncClient.
        self.ainner = (
            inner if hasattr(inner, "handle_async_request") else httpx.AsyncHTTPTransport()
        )
        self.timeout = timeout
        self.on_reply = on_reply

    def _client(self, request: httpx.Request) -> httpx.Client:
        base = f"{request.url.scheme}://{request.url.netloc.decode()}"
        return httpx.Client(transport=self.inner, base_url=base, timeout=self.timeout)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = _chat_body(request, request.read())
        if not wants_budget(request, body):
            return self.inner.handle_request(request)
        assert body is not None
        with self._client(request) as client:
            reply = budgeted_chat(client, body, self.budget)
        log_event(
            log,
            "thinking_budget.reply",
            model=body.get("model"),
            budget=self.budget,
            calls=reply.calls,
            cut=reply.cut,
            thinking_tokens=reply.thinking_tokens,
            answer_tokens=reply.answer_tokens,
        )
        if self.on_reply is not None:
            self.on_reply(reply)
        objs = chat_response(body, reply)
        if body.get("stream", True):
            data = b"".join(json.dumps(o).encode() + b"\n" for o in objs)
            ctype = "application/x-ndjson"
        else:
            final = {**objs[1], "message": objs[0]["message"]}
            data = json.dumps(final).encode()
            ctype = "application/json"
        return httpx.Response(200, headers={"content-type": ctype}, content=data)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raw = await request.aread()
        if not wants_budget(request, _chat_body(request, raw)):
            return await self.ainner.handle_async_request(request)
        return await asyncio.to_thread(self.handle_request, request)

    def close(self) -> None:
        self.inner.close()

    async def aclose(self) -> None:
        await self.ainner.aclose()
