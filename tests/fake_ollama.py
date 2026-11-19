"""A scripted Ollama server for tests of code that calls its HTTP API directly, with no
framework in between: an engine written against `/api/chat` or `/v1/responses` (lab 66).

`ScriptedOllama` is an httpx transport. Install it with `llm.model_transport(fake)` (a client
from `llm.ollama_http_client()` built inside the block sends through it) or pass it to
`httpx.Client(transport=fake)`. Each request gets the next scripted reply, and every request is
kept, parsed, for the test to check what the code sent.

The builders write replies in the shapes Ollama 0.32 sends, so code that parses them is tested
against the server's format rather than against a fake that agrees with its own mistakes:

- `/api/chat`: `chat_reply()`, with `tool_call()` entries. Tool-call arguments arrive as a
  JSON object, each call has an `id` and its `function` an `index`, and the counters are
  `prompt_eval_count` and `eval_count`. A reply cut off by `num_predict` has `done_reason`
  `"length"`, often with empty content.
- `/v1/responses`: `responses_reply()` with `function_call_item()`, `message_item()` and
  `reasoning_item()`. Arguments arrive as a JSON string, a call is matched to its result by
  `call_id`, and the usage is `input_tokens` and `output_tokens`.

`/api/chat` streams unless the request says `"stream": false`, and so does this fake: a
request without it gets the reply as newline-delimited JSON (the message, then a closing line
with `done` and the counters), which `response.json()` cannot read, as with the real server.
The fake does not stream the `/v1` routes; a request there that asks to stream fails the test.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable
from typing import Any

import httpx

MODEL = "slop-qwen3-4b-instruct"
CREATED_AT = "2026-01-01T00:00:00Z"

Reply = dict | httpx.Response | Callable[[dict], "dict | httpx.Response"]


def tool_call(name: str, arguments: Any, *, call_id: str | None = None, index: int = 0) -> dict:
    """One entry of an `/api/chat` reply's `message.tool_calls`. `arguments` is normally a dict;
    pass a string, a list or None to script a call the model got wrong."""
    return {
        "id": call_id or secrets.token_hex(8),
        "function": {"index": index, "name": name, "arguments": arguments},
    }


def chat_reply(
    content: str = "",
    *,
    tool_calls: list[dict] | None = None,
    thinking: str | None = None,
    done_reason: str = "stop",
    prompt_eval_count: int | None = 120,
    eval_count: int | None = 30,
    model: str = MODEL,
) -> dict:
    """A whole (non-streamed) `/api/chat` reply. `thinking` is the field a thinking model fills
    when the request sets `think`; leave it None for a model that did not think."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    if tool_calls:
        message["tool_calls"] = tool_calls
    reply: dict[str, Any] = {
        "model": model,
        "created_at": CREATED_AT,
        "message": message,
        "done": True,
        "done_reason": done_reason,
        "total_duration": 250_000_000,
        "load_duration": 100_000_000,
        "prompt_eval_duration": 20_000_000,
        "eval_duration": 130_000_000,
    }
    if prompt_eval_count is not None:
        reply["prompt_eval_count"] = prompt_eval_count
    if eval_count is not None:
        reply["eval_count"] = eval_count
    return reply


def function_call_item(name: str, arguments: str, *, call_id: str | None = None) -> dict:
    """A `function_call` output item of a `/v1/responses` reply. `arguments` is the JSON text
    the model wrote, a string on this API."""
    return {
        "id": f"fc_{secrets.token_hex(4)}",
        "type": "function_call",
        "status": "completed",
        "call_id": call_id or secrets.token_hex(8),
        "name": name,
        "arguments": arguments,
    }


def message_item(text: str) -> dict:
    """A `message` output item: the model's text, as one `output_text` part."""
    return {
        "id": f"msg_{secrets.token_hex(4)}",
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}],
    }


def reasoning_item(text: str) -> dict:
    """A `reasoning` output item as Ollama writes it for a thinking model: the thinking as a
    `summary_text` part, and the same text again in `encrypted_content`, which is not
    encrypted here."""
    return {
        "id": f"rs_{secrets.token_hex(4)}",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": text}],
        "encrypted_content": text,
    }


def responses_reply(
    *items: dict,
    status: str = "completed",
    input_tokens: int = 120,
    output_tokens: int = 30,
    model: str = MODEL,
) -> dict:
    """A `/v1/responses` reply with `items` as its `output`, in order."""
    return {
        "id": f"resp_{secrets.token_hex(3)}",
        "object": "response",
        "status": status,
        "model": model,
        "previous_response_id": None,
        "output": list(items),
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "store": False,
    }


def _streamed(reply: dict) -> httpx.Response:
    """An `/api/chat` reply as the server streams it: the message, then the closing line."""
    head = {k: reply[k] for k in ("model", "created_at")}
    first = {**head, "message": reply.get("message", {}), "done": False}
    last = {
        **{k: v for k, v in reply.items() if k != "message"},
        "message": {"role": "assistant", "content": ""},
    }
    lines = [json.dumps(first), json.dumps(last)]
    return httpx.Response(
        200,
        text="\n".join(lines) + "\n",
        headers={"content-type": "application/x-ndjson"},
    )


class ScriptedOllama(httpx.MockTransport):
    """An httpx transport (sync and async) that answers request N with reply N.

    A reply is a dict (the JSON body, status 200), an `httpx.Response` (sent as it is, for an
    error such as a 404 with `{"error": "model ... not found"}`), or a callable that takes the
    request's parsed body and returns either. `path`, when given, is the only path the fake
    answers: a request anywhere else fails the test, as does a request after the last reply,
    so a loop that makes one call too many fails loudly.
    """

    def __init__(self, *replies: Reply, path: str | None = None) -> None:
        self.replies = list(replies)
        self.path = path
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict] = []
        super().__init__(self._handle)

    @property
    def calls(self) -> int:
        return len(self.requests)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        request.read()
        body = json.loads(request.content) if request.content else {}
        self.requests.append(request)
        self.bodies.append(body)
        where = request.url.path
        if self.path is not None and where != self.path:
            raise AssertionError(f"request {self.calls} went to {where}, not {self.path}")
        if self.calls > len(self.replies):
            raise AssertionError(
                f"request {self.calls} to {where} has no scripted reply "
                f"({len(self.replies)} scripted)"
            )
        reply = self.replies[self.calls - 1]
        if callable(reply):
            reply = reply(body)
        if isinstance(reply, httpx.Response):
            return reply
        if where.startswith("/v1/"):
            if body.get("stream"):
                raise AssertionError(f"the fake does not stream {where}")
            return httpx.Response(200, json=reply)
        if body.get("stream", True):
            return _streamed(reply)
        return httpx.Response(200, json=reply)
