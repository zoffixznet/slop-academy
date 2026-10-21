"""Model factories per framework. Ollama by default; cloud providers only when configured.

Qwen3 is a hybrid thinking model. Thinking is switched off on every path because it slows
each call and its output can break JSON parsing:
  - LangChain: ChatOllama(reasoning=False) sends `think: false` to Ollama.
  - PydanticAI: the OpenAI-compatible endpoint gets reasoning_effort "none".
  - ADK: LiteLlm(..., think=False) is passed through to Ollama's chat API.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from typing import Any

from .config import ModelSpec, Settings
from .errors import (
    ConfigError,
    LLMServerError,
    LLMTimeout,
    ModelNotPulled,
    OllamaUnavailable,
    ProviderUnavailable,
)
from .resilience import RETRY_STATUSES, retrying_async_transport, retrying_transport

KEY_ENV = {"google": "GOOGLE_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def _require_key(spec: ModelSpec) -> None:
    env = KEY_ENV.get(spec.provider)
    if env and not os.environ.get(env):
        raise ProviderUnavailable(f"{spec} needs {env} to be set")


# --- LangChain ---------------------------------------------------------------------


def langchain_chat_model(spec: ModelSpec, settings: Settings, temperature: float | None = None):
    temp = settings.temperature if temperature is None else temperature
    if spec.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_tag(spec.name),
            keep_alive=settings.ollama_keep_alive,
            base_url=settings.ollama_base_url,
            temperature=temp,
            num_ctx=settings.num_ctx,
            num_predict=2048,
            reasoning=False,
            client_kwargs={"timeout": settings.llm_timeout_s},
            # The retry and rate-limit transport, one for each of the two httpx clients.
            sync_client_kwargs={"transport": retrying_transport(settings, str(spec))},
            async_client_kwargs={"transport": retrying_async_transport(settings, str(spec))},
        )
    _require_key(spec)
    package = {
        "google": "langchain-google-genai",
        "anthropic": "langchain-anthropic",
        "openai": "langchain-openai",
    }[spec.provider]
    try:
        from langchain.chat_models import init_chat_model

        provider = {"google": "google_genai"}.get(spec.provider, spec.provider)
        return init_chat_model(
            spec.name, model_provider=provider, temperature=temp, timeout=settings.llm_timeout_s
        )
    except ImportError as exc:
        raise ProviderUnavailable(f"{spec} needs the {package} package (uv add {package})") from exc


# --- PydanticAI --------------------------------------------------------------------


def pydantic_ai_model(spec: ModelSpec, settings: Settings):
    if spec.provider == "ollama":
        import httpx
        from openai import AsyncOpenAI
        from pydantic_ai.models.ollama import OllamaModel
        from pydantic_ai.models.openai import OpenAIChatModelSettings
        from pydantic_ai.providers.ollama import OllamaProvider

        # The retry transport goes under the OpenAI client, whose own max_retries (2 by
        # default) is switched off: two retry layers multiply into a dozen attempts.
        http_client = httpx.AsyncClient(
            transport=retrying_async_transport(settings, str(spec)),
            timeout=settings.llm_timeout_s,
        )
        provider = OllamaProvider(
            openai_client=AsyncOpenAI(
                base_url=settings.ollama_base_url.rstrip("/") + "/v1",
                api_key=os.environ.get("OLLAMA_API_KEY") or "api-key-not-set",
                http_client=http_client,
                max_retries=0,
            )
        )
        # `thinking=False` is silently dropped for Ollama profiles; reasoning_effort "none" is
        # forwarded as-is and Ollama honours it.
        model_settings = OpenAIChatModelSettings(
            temperature=settings.temperature,
            timeout=settings.llm_timeout_s,
            openai_reasoning_effort="none",
        )
        return OllamaModel(
            settings.ollama_tag(spec.name), provider=provider, settings=model_settings
        )
    _require_key(spec)
    from pydantic_ai.exceptions import UserError
    from pydantic_ai.models import infer_model

    try:
        return infer_model(f"{spec.provider}:{spec.name}")  # pydantic-ai 2.x calls Gemini "google"
    except ImportError as exc:
        raise ProviderUnavailable(
            f"{spec} needs pydantic-ai-slim[{spec.provider}] installed"
        ) from exc
    except (ValueError, UserError) as exc:
        raise ConfigError(f"cannot build {spec}: {exc}") from exc


# --- Google ADK ---------------------------------------------------------------------


def adk_model(spec: ModelSpec, settings: Settings):
    if spec.provider == "google":
        _require_key(spec)
        return spec.name  # ADK talks to Gemini natively
    from google.adk.models.lite_llm import LiteLlm

    if spec.provider == "ollama":
        os.environ.setdefault("OLLAMA_API_BASE", settings.ollama_base_url)
        extra: dict[str, Any] = {"num_ctx": settings.num_ctx} if settings.num_ctx else {}
        return LiteLlm(
            model=f"ollama_chat/{settings.ollama_tag(spec.name)}",
            api_base=settings.ollama_base_url,
            think=False,
            temperature=settings.temperature,
            timeout=settings.llm_timeout_s,
            keep_alive=settings.ollama_keep_alive,
            num_retries=settings.llm_retries,  # LiteLLM's own retry layer, same count
            **extra,
        )
    _require_key(spec)
    return LiteLlm(model=f"{spec.provider}/{spec.name}", timeout=settings.llm_timeout_s)


def quiet_litellm() -> None:
    """Stop LiteLLM printing its "Give Feedback / Get Help" banner to stdout when it maps an
    error. ADK imports LiteLLM lazily (its import fetches data), so call this just before a
    run rather than when the model object is built."""
    os.environ.setdefault("LITELLM_MODE", "PRODUCTION")  # as ADK does: no implicit .env load
    import litellm

    litellm.suppress_debug_info = True


# --- error translation -------------------------------------------------------------


def _chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def classify_error(exc: BaseException, settings: Settings) -> Exception | None:
    """Map framework/HTTP exceptions to user-facing SlopErrors, or None if unrecognised."""
    for e in _chain(exc):
        name = type(e).__name__
        msg = str(e).lower()
        if "timeout" in name.lower() or isinstance(e, TimeoutError) or "timed out" in msg:
            return LLMTimeout(f"the model did not answer within {settings.llm_timeout_s:.0f}s")
        if ("not found" in msg and "model" in msg) or "try pulling it first" in msg:
            return ModelNotPulled(
                f"model {settings.ollama_tag(settings.chat.name)!r} is not available in Ollama",
                hint="run `make models`"
                + (" and `make models-cpu`" if settings.ollama_device == "cpu" else ""),
            )
        if name in (
            "ConnectError",
            "ConnectionError",
            "APIConnectionError",
            "ConnectionRefusedError",
        ) or ("connection refused" in msg or "all connection attempts failed" in msg):
            return OllamaUnavailable(
                f"cannot reach Ollama at {settings.ollama_base_url}",
                hint="start it with `ollama serve` or set SLOP_OLLAMA_BASE_URL",
            )
        code = getattr(e, "status_code", None)
        if isinstance(code, int) and code in RETRY_STATUSES:
            tries = settings.llm_retries
            return LLMServerError(
                f"the model server answered HTTP {code}"
                + (f" on every one of {tries + 1} attempts" if tries else ""),
                hint=None if tries else "set SLOP_LLM_RETRIES to retry transient failures",
            )
    return None


@contextlib.contextmanager
def translate_errors(settings: Settings) -> Iterator[None]:
    try:
        yield
    except Exception as exc:
        mapped = classify_error(exc, settings)
        if mapped is not None:
            raise mapped from exc
        raise


def usage_from_langchain(msg: Any) -> tuple[int | None, int | None]:
    meta = getattr(msg, "usage_metadata", None) or {}
    return meta.get("input_tokens"), meta.get("output_tokens")
