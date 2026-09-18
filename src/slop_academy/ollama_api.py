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
