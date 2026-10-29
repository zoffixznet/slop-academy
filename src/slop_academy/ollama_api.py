"""Thin Ollama REST client used for health checks and embeddings.

The chat paths go through each framework's own Ollama integration; this module only
covers what the shared core needs, and turns connection problems into SlopErrors.
"""

from __future__ import annotations

from typing import Any

import httpx

from .errors import LLMTimeout, ModelNotPulled, OllamaUnavailable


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

    def list_models(self) -> set[str]:
        resp = self._request("GET", "/api/tags", timeout=10.0)
        resp.raise_for_status()
        names: set[str] = set()
        for m in resp.json().get("models", []):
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

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> dict[str, Any]:
        """One non-streaming `/api/chat` call; returns Ollama's whole response (the reply is in
        `message.content`, the prompt size in `prompt_eval_count`). A message may carry
        `images`, a list of base64 strings, for a vision model."""
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        if options:
            body["options"] = options
        if keep_alive:
            body["keep_alive"] = keep_alive
        resp = self._request("POST", "/api/chat", json=body)
        if resp.status_code == 404:
            raise ModelNotPulled(
                f"model {model!r} is not pulled", hint=f"run `ollama pull {model}`"
            )
        resp.raise_for_status()
        return resp.json()

    def capabilities(self, model: str) -> list[str]:
        resp = self._request("POST", "/api/show", json={"model": model}, timeout=10.0)
        if resp.status_code == 404:
            raise ModelNotPulled(f"model {model!r} is not pulled", hint="run `make models`")
        resp.raise_for_status()
        return list(resp.json().get("capabilities") or [])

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

    def require_model(self, model: str) -> None:
        if model not in self.list_models():
            raise ModelNotPulled(f"model {model!r} is not pulled", hint="run `make models`")
