"""Thin Ollama REST client used for health checks, embeddings and single model calls.

The engines' chat paths go through each framework's own Ollama integration; this module
covers what the shared core needs, and turns connection problems into SlopErrors.
`generate()` and `chat_once()` make one call on the native API and return what the frameworks
keep out of sight: the prompt's token count, the server's timings, and per-token log
probabilities when asked.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import httpx

from .errors import LLMTimeout, ModelNotPulled, OllamaUnavailable


@dataclass(frozen=True)
class TokenLogprob:
    """One token of a reply with its log probability, as Ollama reports it: the token's text,
    its natural-log probability, its UTF-8 bytes (a token can be part of a character) and,
    when `top_logprobs` was asked for, the most likely tokens at that position, this one
    included. Ollama computes these from the model's distribution before temperature, top-k
    and top-p are applied, so they do not change with the sampling options."""

    token: str
    logprob: float
    bytes: tuple[int, ...] = ()
    top: tuple[TokenLogprob, ...] = ()

    @property
    def prob(self) -> float:
        return math.exp(self.logprob)

    @classmethod
    def from_wire(cls, item: dict[str, Any]) -> TokenLogprob:
        return cls(
            token=item.get("token", ""),
            logprob=float(item.get("logprob", 0.0)),
            bytes=tuple(item.get("bytes") or ()),
            top=tuple(cls.from_wire(t) for t in item.get("top_logprobs") or ()),
        )


@dataclass(frozen=True)
class Generation:
    """One finished call to /api/generate or /api/chat.

    `prompt_tokens` is Ollama's `prompt_eval_count`, the tokens of the prompt as the model saw
    it (after the chat template unless the call was raw), and `output_tokens` its
    `eval_count`. Either is None when the server left it out. `logprobs` has one entry per
    generated token when the call asked for them, otherwise it is empty. `tool_calls` are the
    reply's `message.tool_calls` as the server sent them, when the call offered tools.

    The timings are the server's own, converted from nanoseconds to milliseconds, and None
    when it left one out. `prompt_eval_ms` is the time spent evaluating the prompt (prefill);
    `eval_ms` the time spent generating; `load_ms` the time to load the model or find it
    loaded; `total_ms` the whole request on the server. `prompt_tokens` counts the whole
    prompt even when the server reused the KV cache of a matching prefix and evaluated only
    the rest, so reuse shows in `prompt_eval_ms`, not in the count. `total_ms` minus `eval_ms`
    is roughly the server's time to the first generated token: the load check, the prefill,
    and any work before the prefill that `prompt_eval_ms` leaves out (restoring a cached
    prompt from host memory, for one). Network time is in none of them."""

    text: str
    prompt_tokens: int | None
    output_tokens: int | None
    done_reason: str | None
    logprobs: tuple[TokenLogprob, ...] = ()
    thinking: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    load_ms: float | None = None
    total_ms: float | None = None

    @classmethod
    def from_wire(cls, data: dict[str, Any]) -> Generation:
        """A whole (non-streamed) /api/chat or /api/generate reply."""
        message = data.get("message") or {}
        return cls(
            text=message.get("content", data.get("response", "")) or "",
            prompt_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            done_reason=data.get("done_reason"),
            logprobs=tuple(TokenLogprob.from_wire(t) for t in data.get("logprobs") or ()),
            thinking=message.get("thinking", data.get("thinking", "")) or "",
            tool_calls=tuple(message.get("tool_calls") or ()),
            prompt_eval_ms=_ms(data.get("prompt_eval_duration")),
            eval_ms=_ms(data.get("eval_duration")),
            load_ms=_ms(data.get("load_duration")),
            total_ms=_ms(data.get("total_duration")),
        )


def _ms(nanoseconds: Any) -> float | None:
    """Ollama's durations are integer nanoseconds; None (or anything else) stays None."""
    if isinstance(nanoseconds, bool) or not isinstance(nanoseconds, (int, float)):
        return None
    return nanoseconds / 1_000_000


def _error_text(resp: httpx.Response) -> str:
    """The message of an Ollama error reply. The `error` field is a string, which for an
    error passed up from the model runner is itself JSON with the message inside."""
    try:
        error: Any = resp.json().get("error", "")
    except ValueError:
        return resp.text
    for _ in range(2):
        if isinstance(error, str):
            try:
                error = json.loads(error)
            except ValueError:
                return error
        if isinstance(error, dict):
            error = error.get("error", error.get("message", ""))
    return error if isinstance(error, str) else str(error)


class OllamaClient:
    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            resp = httpx.request(
                method,
                f"{self.base_url}{path}",
                timeout=kwargs.pop("timeout", self.timeout),
                **kwargs,
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"Ollama did not answer within {self.timeout:.0f}s") from exc
        except httpx.HTTPError as exc:
            raise OllamaUnavailable(
                f"cannot reach Ollama at {self.base_url}",
                hint="start it with `ollama serve` or set SLOP_OLLAMA_BASE_URL",
            ) from exc
        return resp

    def version(self) -> str:
        resp = self._request("GET", "/api/version", timeout=5.0)
        resp.raise_for_status()
        return resp.json().get("version", "?")

    def tags(self) -> list[dict[str, Any]]:
        """Every model the server holds, as `/api/tags` lists it: `name`, `size` in bytes,
        `modified_at`, `digest` (the sha256 of the model's manifest, which changes whenever
        `ollama pull` or `ollama create` makes a new version of the tag) and `details`
        (`format`, `family`, `parameter_size` and `quantization_level`). The digest is of the
        manifest, not of the weights: the weights blob is one layer of it, which the `modelfile`
        field of `show()` names in its FROM line."""
        resp = self._request("GET", "/api/tags", timeout=10.0)
        resp.raise_for_status()
        return list(resp.json().get("models") or [])

    def list_models(self) -> set[str]:
        names: set[str] = set()
        for m in self.tags():
            name = m.get("name") or m.get("model") or ""
            names.add(name)
            if name.endswith(":latest"):
                names.add(name.removesuffix(":latest"))
        return names

    def loaded(self) -> list[dict[str, Any]]:
        """Models currently in memory, with how much of each sits in VRAM (`size_vram`)."""
        resp = self._request("GET", "/api/ps", timeout=10.0)
        resp.raise_for_status()
        return list(resp.json().get("models") or [])

    def unload(self, model: str) -> bool:
        """Ask Ollama to drop a chat model from memory now (a request with `keep_alive: 0` and no
        prompt). Returns False when the model is not pulled; unloading a model that is not
        loaded is a no-op. For swapping one model out before loading another inside a VRAM
        budget; `loaded()` afterwards shows what is still resident."""
        resp = self._request("POST", "/api/generate", json={"model": model, "keep_alive": 0})
        if resp.status_code == 404:
            return False
        resp.raise_for_status()
        return True

    def show(self, model: str) -> dict[str, Any]:
        """The `/api/show` payload: `capabilities`, `model_info` (architecture, layer and head
        counts, the trained context length), `parameters`, the Modelfile's PARAMETER lines
        (`num_ctx 8192` on a derived tag), `details` (as in `tags()`), `license` (the licence
        text the model was published with, empty when it was published without one) and
        `modelfile`, the Modelfile Ollama rebuilt for the tag, whose FROM line names the
        local weights blob by its sha256."""
        resp = self._request("POST", "/api/show", json={"model": model}, timeout=10.0)
        if resp.status_code == 404:
            raise ModelNotPulled(f"model {model!r} is not pulled", hint="run `make models`")
        resp.raise_for_status()
        return resp.json()

    def capabilities(self, model: str) -> list[str]:
        return list(self.show(model).get("capabilities") or [])

    def embed(
        self, model: str, inputs: list[str], keep_alive: str | None = None
    ) -> list[list[float]]:
        body: dict[str, Any] = {"model": model, "input": inputs}
        if keep_alive:
            body["keep_alive"] = keep_alive
        resp = self._request("POST", "/api/embed", json=body)
        if resp.status_code == 404:
            raise ModelNotPulled(
                f"embedding model {model!r} is not pulled", hint="run `make models`"
            )
        resp.raise_for_status()
        return resp.json()["embeddings"]

    def _generation(self, path: str, model: str, body: dict[str, Any]) -> Generation:
        resp = self._request("POST", path, json={"model": model, "stream": False, **body})
        if resp.status_code == 404:
            raise ModelNotPulled(f"model {model!r} is not pulled", hint="run `make models`")
        resp.raise_for_status()
        return Generation.from_wire(resp.json())

    @staticmethod
    def _call_fields(
        options: dict[str, Any] | None,
        logprobs: bool,
        top_logprobs: int,
        keep_alive: str | None,
        think: bool | str | None,
    ) -> dict[str, Any]:
        if not 0 <= top_logprobs <= 20:  # Ollama's own limit
            raise ValueError(f"top_logprobs must be between 0 and 20, not {top_logprobs}")
        body: dict[str, Any] = {}
        if options:
            body["options"] = dict(options)
        if logprobs or top_logprobs:
            body["logprobs"] = True
        if top_logprobs:
            body["top_logprobs"] = top_logprobs
        if keep_alive:
            body["keep_alive"] = keep_alive
        if think is not None:
            body["think"] = think
        return body

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        raw: bool = False,
        system: str | None = None,
        options: dict[str, Any] | None = None,
        logprobs: bool = False,
        top_logprobs: int = 0,
        keep_alive: str | None = None,
        think: bool | str | None = None,
        truncate: bool | None = None,
    ) -> Generation:
        """One completion from /api/generate. With `raw=True` the prompt goes to the model
        exactly as given, with no chat template and no system prompt, so `prompt_tokens` counts
        the text's own tokens; without it Ollama wraps the prompt (and `system`) in the
        model's template first. `options` are Ollama's model options (`temperature`,
        `top_p`, `top_k`, `seed`, `num_predict`, ...), sent as given: `num_predict` 0 does not
        mean "evaluate the prompt only", it leaves the length unlimited. `top_logprobs` above
        zero implies `logprobs`. `think` is sent only when it is not None, and so is `truncate`.
        Left alone, this endpoint cuts a prompt that does not fit the context window and
        answers as if nothing happened (`prompt_tokens` is then the cut length);
        `truncate=False` makes the server refuse such a prompt with a 400 error instead.
        /api/chat always refuses one."""
        body = {
            "prompt": prompt,
            **self._call_fields(options, logprobs, top_logprobs, keep_alive, think),
        }
        if raw:
            body["raw"] = True
        if system is not None:
            body["system"] = system
        if truncate is not None:
            body["truncate"] = truncate
        return self._generation("/api/generate", model, body)

    def chat_once(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        format: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        logprobs: bool = False,
        top_logprobs: int = 0,
        keep_alive: str | None = None,
        think: bool | str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> Generation:
        """One reply from /api/chat for `messages` (`{"role": ..., "content": ...}` dicts),
        through the model's chat template. `format` is "json" or a JSON schema, as on the
        engines' structured-output paths. `tools` are function definitions in the OpenAI
        shape (`ToolSpec.openai_tool()` makes one), sent in the order given: the template
        renders them into the prompt, so their order is part of the prompt's text. A model
        that calls one answers with `tool_calls` and usually no text. The other arguments are
        as for `generate()`."""
        body: dict[str, Any] = {
            "messages": list(messages),
            **self._call_fields(options, logprobs, top_logprobs, keep_alive, think),
        }
        if format is not None:
            body["format"] = format
        if tools:
            body["tools"] = list(tools)
        return self._generation("/api/chat", model, body)

    def count_tokens(self, model: str, text: str) -> int:
        """How many tokens `model`'s tokenizer makes of `text`, as `prompt_eval_count` of a raw
        /api/generate call that stops after one generated token. Ollama has no tokenize
        endpoint, so this loads the model and runs the prompt through it. The count includes
        any token the model's tokenizer adds in front of every input (a BOS token on some
        families). An empty text returns 0 without a call: Ollama reads an empty prompt as a
        request to load the model. The text has to fit the model's context window, because
        the server evaluates it: one that does not is a ValueError carrying the server's
        message (which names the real count), where a plain /api/generate call would cut the
        text and report the length of what was left."""
        if not text:
            return 0
        try:
            g = self.generate(model, text, raw=True, options={"num_predict": 1}, truncate=False)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 400:
                raise
            raise ValueError(
                f"Ollama cannot count this text with {model!r}: {_error_text(exc.response)}"
            ) from exc
        if g.prompt_tokens is None:
            raise ValueError(f"Ollama returned no prompt_eval_count for {model!r}")
        return g.prompt_tokens

    def require_model(self, model: str) -> None:
        if model not in self.list_models():
            raise ModelNotPulled(f"model {model!r} is not pulled", hint="run `make models`")
