"""Model factories per framework. Ollama by default; cloud providers only when configured.

Qwen3 is a hybrid thinking model. Thinking is switched off on every path because it slows
each call and its output can break JSON parsing:
  - LangChain: ChatOllama(reasoning=False) sends `think: false` to Ollama.
  - PydanticAI: the OpenAI-compatible endpoint gets reasoning_effort "none".
  - ADK: LiteLlm(..., think=False) is passed through to Ollama's chat API.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator
from typing import Any

from .config import ModelSpec, Settings, cpu_base
from .errors import (
    ConfigError,
    LLMTimeout,
    ModelNotPulled,
    OllamaUnavailable,
    ProviderUnavailable,
)
from .logs import get_logger, log_event

log = get_logger("llm")

# Settings.ollama_keep_alive's default, which is also the Ollama server's own default.
DEFAULT_KEEP_ALIVE = "5m"

KEY_ENV = {"google": "GOOGLE_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def _require_key(spec: ModelSpec, settings: Settings | None = None) -> None:
    if spec.provider == "openai" and settings is not None and settings.openai_base_url:
        return  # a local OpenAI-compatible server (vLLM, llama.cpp) usually wants no key
    env = KEY_ENV.get(spec.provider)
    if env and not os.environ.get(env):
        raise ProviderUnavailable(f"{spec} needs {env} to be set")


def _local_openai_key() -> str:
    """The key sent to an OpenAI-compatible server at Settings.openai_base_url: OPENAI_API_KEY
    when it is set (a server started with an API key wants it), a placeholder otherwise."""
    return os.environ.get("OPENAI_API_KEY") or "unused"


# --- model HTTP transport ------------------------------------------------------------

# Where the LangChain and PydanticAI model clients send their HTTP requests. None (the
# default) leaves each framework's own client talking to the network. Installed with
# `model_transport()`, a transport sees every request those Ollama and OpenAI-compatible
# paths make and can answer it itself: an `httpx.MockTransport` in a test, or a recorder that
# writes requests and responses to a file and replays them later. The object must handle
# both sync and async requests (`handle_request` and `handle_async_request`), since ChatOllama
# uses a sync client for `invoke` and an async one for `ainvoke`. ADK models on Ollama get it
# through the LiteLLM client they are handed (`_litellm_client`); cloud providers, ADK on an
# OpenAI-compatible server and the embedder do not use it.
_transport: Any = None


@contextlib.contextmanager
def model_transport(transport: Any) -> Iterator[None]:
    """Send the model HTTP of every LangChain and PydanticAI model built inside the block
    through `transport`. Models built before the block keep the clients they were built with."""
    global _transport
    previous, _transport = _transport, transport
    try:
        yield
    finally:
        _transport = previous


def _http_client(settings: Settings):
    """An httpx.Client on the installed transport, or None for the provider's default."""
    if _transport is None:
        return None
    import httpx

    return httpx.Client(transport=_transport, timeout=settings.llm_timeout_s)


def _async_http_client(settings: Settings):
    """An httpx.AsyncClient on the installed transport, or None for the provider's default."""
    if _transport is None:
        return None
    import httpx

    return httpx.AsyncClient(transport=_transport, timeout=settings.llm_timeout_s)


def _litellm_client(settings: Settings) -> dict[str, Any]:
    """`client=` for an ADK LiteLlm model on the installed transport, or nothing. LiteLLM's
    Ollama handler sends through the AsyncHTTPHandler it is given instead of building its
    own (an aiohttp-based one), and ADK passes extra LiteLlm arguments on to `acompletion`."""
    if _transport is None:
        return {}
    import httpx

    quiet_litellm()  # before the import below, which would otherwise fetch the price table
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    handler = AsyncHTTPHandler(timeout=settings.llm_timeout_s)
    handler.client = httpx.AsyncClient(transport=_transport, timeout=settings.llm_timeout_s)
    return {"client": handler}


# --- LangChain ---------------------------------------------------------------------


def langchain_chat_model(spec: ModelSpec, settings: Settings, temperature: float | None = None):
    temp = settings.temperature if temperature is None else temperature
    if spec.provider == "ollama":
        from langchain_ollama import ChatOllama

        through = {"transport": _transport} if _transport is not None else {}
        return ChatOllama(
            model=settings.ollama_tag(spec.name),
            keep_alive=settings.ollama_keep_alive,
            base_url=settings.ollama_base_url,
            temperature=temp,
            num_ctx=settings.num_ctx,
            num_predict=2048,
            reasoning=False,
            client_kwargs={"timeout": settings.llm_timeout_s},
            sync_client_kwargs=dict(through),
            async_client_kwargs=dict(through),
        )
    _require_key(spec, settings)
    package = {
        "google": "langchain-google-genai",
        "anthropic": "langchain-anthropic",
        "openai": "langchain-openai",
    }[spec.provider]
    try:
        from langchain.chat_models import init_chat_model

        provider = {"google": "google_genai"}.get(spec.provider, spec.provider)
        local: dict[str, Any] = {}
        if spec.provider == "openai" and settings.openai_base_url:
            local = {"base_url": settings.openai_base_url, "api_key": _local_openai_key()}
            if _transport is not None:  # ChatOpenAI's own clients, sync and async
                local["http_client"] = _http_client(settings)
                local["http_async_client"] = _async_http_client(settings)
        return init_chat_model(
            spec.name,
            model_provider=provider,
            temperature=temp,
            timeout=settings.llm_timeout_s,
            **local,
        )
    except ImportError as exc:
        raise ProviderUnavailable(f"{spec} needs the {package} package (uv add {package})") from exc


# --- PydanticAI --------------------------------------------------------------------

# The base model behind each derived tag in ollama/*.Modelfile (their FROM lines; a test keeps
# the two in step). PydanticAI's Ollama provider picks a model profile from the name's prefix
# ("qwen", "llama", ...), so a derived tag such as `slop-qwen3-4b-instruct` would otherwise get
# no family profile at all.
DERIVED_TAG_BASES: dict[str, str] = {
    "slop-qwen3-4b-instruct": "qwen3:4b-instruct",
    "slop-nomic-embed-text": "nomic-embed-text",
    "slop-llama-guard3": "llama-guard3:1b",
}


def profile_model_name(tag: str) -> str:
    """The name PydanticAI should pick a model profile for: the base model of a derived tag
    (its CPU variant included), otherwise the tag itself."""
    name = cpu_base(tag).split(":")[0]
    return DERIVED_TAG_BASES.get(name, tag)


def pydantic_ai_model(spec: ModelSpec, settings: Settings):
    if spec.provider == "ollama":
        from pydantic_ai.models.ollama import OllamaModel
        from pydantic_ai.models.openai import OpenAIChatModelSettings
        from pydantic_ai.providers.ollama import OllamaProvider

        provider = OllamaProvider(
            base_url=settings.ollama_base_url.rstrip("/") + "/v1",
            http_client=_async_http_client(settings),
        )
        # The OpenAI SDK retries timeouts, connection errors and 5xx twice by default, which
        # would make one hung call take three times llm_timeout_s. No other Ollama path retries
        # at the transport level, so this one does not either.
        provider.client.max_retries = 0
        # The OpenAI-compatible endpoint has no num_ctx or keep_alive: the Modelfile's context
        # and the server's OLLAMA_KEEP_ALIVE apply. Say so instead of dropping them silently.
        ignored = {
            "num_ctx": settings.num_ctx,
            "keep_alive": settings.ollama_keep_alive
            if settings.ollama_keep_alive != DEFAULT_KEEP_ALIVE
            else None,
        }
        ignored = {k: v for k, v in ignored.items() if v is not None}
        if ignored:
            log_event(
                log,
                "llm.settings_ignored",
                level=logging.WARNING,
                path="pydantic-ai /v1",
                model=spec.name,
                **ignored,
            )
        # `thinking=False` is silently dropped for Ollama profiles; reasoning_effort "none" is
        # forwarded as-is and Ollama honours it.
        model_settings = OpenAIChatModelSettings(
            temperature=settings.temperature,
            timeout=settings.llm_timeout_s,
            openai_reasoning_effort="none",
        )
        tag = settings.ollama_tag(spec.name)
        base = profile_model_name(tag)
        # A derived tag needs its base model's profile. Any other tag is left to OllamaModel,
        # which picks the profile itself and, for Ollama Cloud, turns off JSON-schema output
        # (Cloud accepts the schema without enforcing it).
        profile = provider.model_profile(base) if base != tag else None
        return OllamaModel(tag, provider=provider, profile=profile, settings=model_settings)
    if spec.provider == "openai" and settings.openai_base_url:
        return _openai_compatible_model(spec, settings)
    _require_key(spec)
    from pydantic_ai.exceptions import UserError
    from pydantic_ai.settings import ModelSettings

    try:
        model_class = _cloud_model_class(spec.provider)
        from pydantic_ai import providers

        provider = providers.infer_provider(spec.provider)  # 2.x calls Gemini "google"
    except ImportError as exc:
        raise ProviderUnavailable(
            f"{spec} needs pydantic-ai-slim[{spec.provider}] installed"
        ) from exc
    except (ValueError, UserError) as exc:
        raise ConfigError(f"cannot build {spec}: {exc}") from exc
    # The same temperature and timeout every other path sends, as the model's default settings
    # (the constructor's `settings`), so the engine and the judge both pick them up.
    return model_class(
        spec.name,
        provider=provider,
        settings=ModelSettings(temperature=settings.temperature, timeout=settings.llm_timeout_s),
    )


def _openai_compatible_model(spec: ModelSpec, settings: Settings):
    """A model on a local OpenAI-compatible server (vLLM, llama.cpp's llama-server, or Ollama's
    own /v1) at Settings.openai_base_url. Chat Completions rather than the Responses API the
    cloud path uses, since that is the endpoint every such server implements, and no retries
    at the transport level, as on the Ollama path."""
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.settings import ModelSettings

    provider = OpenAIProvider(
        base_url=settings.openai_base_url,
        api_key=_local_openai_key(),
        http_client=_async_http_client(settings),
    )
    provider.client.max_retries = 0
    return OpenAIChatModel(
        spec.name,
        provider=provider,
        settings=ModelSettings(temperature=settings.temperature, timeout=settings.llm_timeout_s),
    )


def _cloud_model_class(provider: str) -> type:
    """The PydanticAI model class for a cloud provider: the one `infer_model()` picks for
    `provider:name`, imported here so it can be built with default settings. Importing it
    raises ImportError when the provider's extra is not installed."""
    if provider == "openai":
        from pydantic_ai.models.openai import OpenAIResponsesModel

        return OpenAIResponsesModel
    if provider == "anthropic":
        from pydantic_ai.models.anthropic import AnthropicModel

        return AnthropicModel
    if provider == "google":
        from pydantic_ai.models.google import GoogleModel

        return GoogleModel
    raise ValueError(f"no PydanticAI model class for provider {provider!r}")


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
            **extra,
            **_litellm_client(settings),
        )
    _require_key(spec, settings)
    local: dict[str, Any] = {}
    if spec.provider == "openai" and settings.openai_base_url:
        local = {"api_base": settings.openai_base_url, "api_key": _local_openai_key()}
    return LiteLlm(
        model=f"{spec.provider}/{spec.name}",
        timeout=settings.llm_timeout_s,
        temperature=settings.temperature,
        **local,
    )


def quiet_litellm() -> None:
    """Stop LiteLLM printing its "Give Feedback / Get Help" banner to stdout when it maps an
    error. ADK imports LiteLLM lazily (its import fetches data), so call this just before a
    run rather than when the model object is built."""
    os.environ.setdefault("LITELLM_MODE", "PRODUCTION")  # as ADK does: no implicit .env load
    # Importing litellm otherwise downloads its model price table; use the bundled copy, so
    # an Ollama-backed run opens no connection besides the one to Ollama.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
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
            if settings.chat.provider == "openai" and settings.openai_base_url:
                return ProviderUnavailable(
                    f"cannot reach the OpenAI-compatible server at {settings.openai_base_url}",
                    hint="start the server, or unset SLOP_OPENAI_BASE_URL",
                )
            return OllamaUnavailable(
                f"cannot reach Ollama at {settings.ollama_base_url}",
                hint="start it with `ollama serve` or set SLOP_OLLAMA_BASE_URL",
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
