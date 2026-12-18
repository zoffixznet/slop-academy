"""Model factories per framework. Ollama by default; cloud providers only when configured.

Qwen3 is a hybrid thinking model. Every factory takes a `reasoning` mode (config.Reasoning)
and turns it into its path's own option; it is "off" unless the caller passes another, and
the engines pass Settings.reasoning (SLOP_REASONING):
  - LangChain: ChatOllama(reasoning=...) sends Ollama's `think` (false, true or a level).
  - PydanticAI: the OpenAI-compatible endpoint gets `reasoning_effort` ("none" for off).
  - ADK: LiteLlm(..., think=...) is passed through to Ollama's chat API.
"unset" sends nothing on any path. Thinking slows each call and spends output tokens, and
its text can break JSON parsing on a path that does not separate it, so off is the default.

The factories also take a `sampling` (Sampling: top-p, top-k and a seed on top of the
temperature), None unless the caller passes one; the engines pass
`Sampling.from_settings(settings)` (SLOP_SAMPLING_TOP_P, SLOP_SAMPLING_TOP_K,
SLOP_SAMPLING_SEED). Ollama's native API takes all three as options; its OpenAI-compatible
endpoint, which PydanticAI uses, takes top_p and seed and has no top_k.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from .config import ModelSpec, Reasoning, Settings, cpu_base
from .errors import (
    ConfigError,
    LLMTimeout,
    ModelNotPulled,
    OllamaUnavailable,
    ProviderUnavailable,
    SlopError,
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


def _local_openai_key(settings: Settings) -> str:
    """The key sent to an OpenAI-compatible server at Settings.openai_base_url:
    Settings.openai_base_url_api_key (SLOP_OPENAI_BASE_URL_API_KEY), a placeholder unless a
    server started with an API key wants one. Never OPENAI_API_KEY, which belongs to OpenAI's
    cloud API and would otherwise reach whatever server the base URL names."""
    return settings.openai_base_url_api_key or "unused"


# --- reasoning (thinking) mode ------------------------------------------------------


def ollama_think(reasoning: Reasoning) -> bool | str | None:
    """Ollama's `think` value for a reasoning mode: False, True, a level ("low", "medium",
    "high"), or None for "unset", which leaves the field out of the request. A model without
    levels treats any level as True."""
    return {"off": False, "on": True, "unset": None}.get(reasoning, reasoning)


def openai_reasoning_effort(reasoning: Reasoning) -> str | None:
    """`reasoning_effort` for an OpenAI-compatible endpoint: "none" for off, the level as it
    is, and "medium" for on, since the field has no plain "on" (Ollama's /v1 maps any level to
    `think`). None for "unset": the field is not sent."""
    return {"off": "none", "on": "medium", "unset": None}.get(reasoning, reasoning)


def _reasoning_ignored(spec: ModelSpec, reasoning: Reasoning, path: str) -> None:
    """Say that a reasoning mode other than off does not reach a non-Ollama model."""
    if reasoning != "off":
        log_event(
            log,
            "llm.settings_ignored",
            level=logging.WARNING,
            path=path,
            model=str(spec),
            reasoning=reasoning,
        )


def thinking_from_langchain(msg: Any) -> str:
    """The thinking text ChatOllama separated from a reply (`reasoning_content`), or "".
    ChatOllama keeps it only when its `reasoning` is set (on or a level): with "unset" the
    model may still think, and the tokens are counted, but the text is dropped."""
    extra = getattr(msg, "additional_kwargs", None) or {}
    text = extra.get("reasoning_content")
    return text if isinstance(text, str) else ""


# --- sampling -----------------------------------------------------------------------


@dataclass(frozen=True)
class Sampling:
    """The sampler options a model gets on top of its temperature. None leaves an option out
    of the request, so that path's default applies (the model's own parameters on Ollama's
    native API). `top_k` is the sampler's: how many of the most likely next tokens stay in the
    draw, nothing to do with retrieval's top-k."""

    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> Sampling:
        """The engines' sampling: SLOP_SAMPLING_TOP_P, SLOP_SAMPLING_TOP_K, SLOP_SAMPLING_SEED."""
        return cls(settings.sampling_top_p, settings.sampling_top_k, settings.sampling_seed)

    def options(self) -> dict[str, Any]:
        """The options that are set, by their Ollama names (`top_p`, `top_k`, `seed`)."""
        values = {"top_p": self.top_p, "top_k": self.top_k, "seed": self.seed}
        return {k: v for k, v in values.items() if v is not None}


def _sampling_ignored(spec: ModelSpec, sampling: Sampling | None, path: str, *names: str) -> None:
    """Say that sampling options (all that are set, or only `names`) do not reach a model."""
    dropped = {
        f"sampling_{k}": v
        for k, v in (sampling.options() if sampling else {}).items()
        if not names or k in names
    }
    if dropped:
        log_event(
            log,
            "llm.settings_ignored",
            level=logging.WARNING,
            path=path,
            model=str(spec),
            **dropped,
        )


# --- model HTTP transport ------------------------------------------------------------

# Where the LangChain and PydanticAI model clients send their HTTP requests. None (the
# default) leaves each framework's own client talking to the network. Installed with
# `model_transport()`, a transport sees every request those Ollama and OpenAI-compatible
# paths make and can answer it itself: an `httpx.MockTransport` in a test, or a recorder that
# writes requests and responses to a file and replays them later. The object must handle
# both sync and async requests (`handle_request` and `handle_async_request`), since ChatOllama
# uses a sync client for `invoke` and an async one for `ainvoke`. A client from
# `ollama_http_client()` uses it too. ADK models go through LiteLLM's own clients and do not
# use it; neither do cloud providers or the embedder.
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


def ollama_http_client(settings: Settings):
    """An httpx.Client for code that calls the Ollama server's HTTP API itself, with no
    framework in between (lab 66): native `/api/chat`, or the OpenAI-shaped
    `/v1/chat/completions` and `/v1/responses` the same server answers.

    The base URL is Settings.ollama_base_url, so request paths are relative
    (`client.post("/api/chat", json=body)`); the timeout is Settings.llm_timeout_s, as on every
    other path; and the transport is the one `model_transport()` installed, if any, so a test's
    MockTransport or a recorder sees these requests the way it sees the LangChain and
    PydanticAI ones. A client built outside the block keeps httpx's own transport. Nothing is
    retried and no status is checked: an HTTP error comes back as a response. Close the client
    when done, or keep one per engine."""
    import httpx

    through = {"transport": _transport} if _transport is not None else {}
    return httpx.Client(
        base_url=settings.ollama_base_url, timeout=settings.llm_timeout_s, **through
    )


# --- LangChain ---------------------------------------------------------------------


def langchain_chat_model(
    spec: ModelSpec,
    settings: Settings,
    temperature: float | None = None,
    reasoning: Reasoning = "off",
    sampling: Sampling | None = None,
):
    temp = settings.temperature if temperature is None else temperature
    if spec.provider == "ollama":
        from langchain_ollama import ChatOllama

        through = {"transport": _transport} if _transport is not None else {}
        # ChatOllama leaves out of the request every option that is None.
        return ChatOllama(
            model=settings.ollama_tag(spec.name),
            keep_alive=settings.ollama_keep_alive,
            base_url=settings.ollama_base_url,
            temperature=temp,
            num_ctx=settings.num_ctx,
            num_predict=2048,
            reasoning=ollama_think(reasoning),
            client_kwargs={"timeout": settings.llm_timeout_s},
            sync_client_kwargs=dict(through),
            async_client_kwargs=dict(through),
            **(sampling or Sampling()).options(),
        )
    _require_key(spec, settings)
    _reasoning_ignored(spec, reasoning, "langchain")
    _sampling_ignored(spec, sampling, "langchain")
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
            local = {"base_url": settings.openai_base_url, "api_key": _local_openai_key(settings)}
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


def pydantic_ai_model(
    spec: ModelSpec,
    settings: Settings,
    reasoning: Reasoning = "off",
    sampling: Sampling | None = None,
):
    import pydantic_ai

    # Since 2.43 PydanticAI prints a banner (version, agent, a Logfire invitation) to stderr on a
    # process's first agent run when stderr is a terminal or a coding agent runs the process.
    # Every agent here gets its model from this function, and the CLI and the web app own their
    # output, so it is switched off before any run can show it.
    pydantic_ai.BANNER_ENABLED = False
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
        # max_tokens is the same output cap as num_predict in langchain_chat_model(): without
        # it /v1 has no limit and a reply that never ends runs until llm_timeout_s. The Ollama
        # profile sends it as `max_tokens`, the field Ollama reads, not `max_completion_tokens`.
        model_settings = OpenAIChatModelSettings(
            temperature=settings.temperature, timeout=settings.llm_timeout_s, max_tokens=2048
        )
        # `thinking=False` is silently dropped for Ollama profiles; reasoning_effort is
        # forwarded as-is and Ollama turns it into `think` ("none" is false).
        effort = openai_reasoning_effort(reasoning)
        if effort is not None:
            model_settings["openai_reasoning_effort"] = effort
        # /v1 takes top_p and seed; it has no top_k and ignores one sent as an extra field.
        chosen = (sampling or Sampling()).options()
        if "top_p" in chosen:
            model_settings["top_p"] = chosen["top_p"]
        if "seed" in chosen:
            model_settings["seed"] = chosen["seed"]
        _sampling_ignored(spec, sampling, "pydantic-ai /v1", "top_k")
        tag = settings.ollama_tag(spec.name)
        base = profile_model_name(tag)
        # A derived tag needs its base model's profile. Any other tag is left to OllamaModel,
        # which picks the profile itself and, for Ollama Cloud, turns off JSON-schema output
        # (Cloud accepts the schema without enforcing it).
        profile = provider.model_profile(base) if base != tag else None
        return OllamaModel(tag, provider=provider, profile=profile, settings=model_settings)
    _reasoning_ignored(spec, reasoning, "pydantic-ai")
    _sampling_ignored(spec, sampling, "pydantic-ai")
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
        api_key=_local_openai_key(settings),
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


def adk_model(
    spec: ModelSpec,
    settings: Settings,
    reasoning: Reasoning = "off",
    sampling: Sampling | None = None,
):
    if spec.provider != "ollama":
        _reasoning_ignored(spec, reasoning, "adk")
        _sampling_ignored(spec, sampling, "adk")
    if spec.provider == "google":
        _require_key(spec)
        return spec.name  # ADK talks to Gemini natively
    from google.adk.models.lite_llm import LiteLlm

    if spec.provider == "ollama":
        os.environ.setdefault("OLLAMA_API_BASE", settings.ollama_base_url)
        extra: dict[str, Any] = {"num_ctx": settings.num_ctx} if settings.num_ctx else {}
        think = ollama_think(reasoning)
        if think is not None:  # LiteLLM passes it through to /api/chat as it is
            extra["think"] = think
        # LiteLLM's ollama_chat provider puts top_p, top_k and seed in the request's options.
        extra.update((sampling or Sampling()).options())
        return LiteLlm(
            model=f"ollama_chat/{settings.ollama_tag(spec.name)}",
            api_base=settings.ollama_base_url,
            temperature=settings.temperature,
            timeout=settings.llm_timeout_s,
            keep_alive=settings.ollama_keep_alive,
            **extra,
        )
    _require_key(spec, settings)
    local: dict[str, Any] = {}
    if spec.provider == "openai" and settings.openai_base_url:
        local = {"api_base": settings.openai_base_url, "api_key": _local_openai_key(settings)}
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


def classify_error(
    exc: BaseException, settings: Settings, spec: ModelSpec | None = None
) -> Exception | None:
    """Map framework/HTTP exceptions to user-facing SlopErrors, or None if unrecognised.
    `spec` is the model whose call failed (the chat model unless the caller says otherwise),
    which decides the server an unreachable connection is blamed on."""
    spec = spec or settings.chat
    for e in _chain(exc):
        name = type(e).__name__
        msg = str(e).lower()
        if "timeout" in name.lower() or isinstance(e, TimeoutError) or "timed out" in msg:
            return LLMTimeout(f"the model did not answer within {settings.llm_timeout_s:.0f}s")
        if ("not found" in msg and "model" in msg) or "try pulling it first" in msg:
            return ModelNotPulled(
                f"model {settings.ollama_tag(spec.name)!r} is not available in Ollama",
                hint="run `make models`"
                + (" and `make models-cpu`" if settings.ollama_device == "cpu" else ""),
            )
        if "does not support thinking" in msg:
            return ConfigError(
                f"model {settings.ollama_tag(spec.name)!r} does not support thinking",
                hint="set SLOP_REASONING=off, or pick a chat model with the thinking capability",
            )
        if name in (
            "ConnectError",
            "ConnectionError",
            "APIConnectionError",
            "ConnectionRefusedError",
        ) or ("connection refused" in msg or "all connection attempts failed" in msg):
            if spec.provider == "openai" and settings.openai_base_url:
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
def translate_errors(settings: Settings, spec: ModelSpec | None = None) -> Iterator[None]:
    """Re-raise framework/HTTP exceptions from a call to `spec` (default: the chat model) as
    SlopErrors. One that already is a SlopError (the embedder's own OllamaUnavailable, say)
    passes through as it is, since it already names what failed."""
    try:
        yield
    except SlopError:
        raise
    except Exception as exc:
        mapped = classify_error(exc, settings, spec)
        if mapped is not None:
            raise mapped from exc
        raise


def usage_from_langchain(msg: Any) -> tuple[int | None, int | None]:
    meta = getattr(msg, "usage_metadata", None) or {}
    return meta.get("input_tokens"), meta.get("output_tokens")
