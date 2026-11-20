"""Settings: environment variables (SLOP_*), an optional .env, and an optional slop.toml.

The `.env`, `slop.toml` and the default data dir live in the app's home directory, not the
current directory, so `slop` behaves the same wherever it is run from. See `slop_home()`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Collection
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

PROVIDERS = ("ollama", "google", "anthropic", "openai")
# The thinking mode the engines ask the chat model for (Settings.reasoning). "off" and "on"
# switch it; "low", "medium" and "high" ask for a level, which only models with levels honour
# (others treat any level as "on"); "unset" sends no flag, so the model's own default applies.
Reasoning = Literal["off", "on", "low", "medium", "high", "unset"]
APP_NAME = "slop-academy"


def checkout_root() -> Path | None:
    """The source checkout this package runs from, or None for a regular (non-editable) install.

    In a checkout this file is <root>/src/slop_academy/config.py next to <root>/pyproject.toml.
    """
    root = Path(__file__).resolve().parents[2]
    if (root / "pyproject.toml").is_file() and (root / "src" / "slop_academy").is_dir():
        return root
    return None


def slop_home() -> Path:
    """Where `.env`, `slop.toml` and the default data dir live.

    `SLOP_HOME` if set; otherwise the source checkout when running from one; otherwise the XDG
    data dir (`~/.local/share/slop-academy`).
    """
    explicit = os.environ.get("SLOP_HOME")
    if explicit:
        return Path(explicit).expanduser().resolve()
    root = checkout_root()
    if root is not None:
        return root
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg).expanduser() / APP_NAME


# Path settings a config file may hold: written relative, they are relative to that file.
ANCHORED_PATHS = ("data_dir", "answer_prompt", "topic_scope")


def _anchor_paths(values: dict, home: Path) -> dict:
    """A relative path written in a config file is relative to that file, i.e. the home."""
    for key in ANCHORED_PATHS:
        raw = values.get(key)
        # A blank value is no path at all: it is left for the settings to read as unset.
        if raw and str(raw).strip() and not Path(str(raw)).expanduser().is_absolute():
            values[key] = home / str(raw)
    return values


class _HomeDotEnv(DotEnvSettingsSource):
    def __init__(self, settings_cls: type[BaseSettings], home: Path) -> None:
        super().__init__(settings_cls, env_file=home / ".env")
        self.home = home

    def __call__(self) -> dict:
        return _anchor_paths(super().__call__(), self.home)


class _HomeToml(TomlConfigSettingsSource):
    def __init__(self, settings_cls: type[BaseSettings], home: Path) -> None:
        super().__init__(settings_cls, toml_file=home / "slop.toml")
        self.home = home

    def __call__(self) -> dict:
        return _anchor_paths(super().__call__(), self.home)


class ModelSpec:
    """A `provider:model` string such as `ollama:qwen3:8b` or `anthropic:claude-sonnet-4-5`."""

    def __init__(self, spec: str) -> None:
        provider, sep, name = spec.partition(":")
        if not sep or provider not in PROVIDERS or not name:
            raise ValueError(
                f"model must look like provider:model with provider one of {', '.join(PROVIDERS)}, "
                f"got {spec!r}"
            )
        self.provider = provider
        self.name = name

    def __str__(self) -> str:
        return f"{self.provider}:{self.name}"

    def __repr__(self) -> str:
        return f"ModelSpec({str(self)!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ModelSpec) and str(self) == str(other)

    def __hash__(self) -> int:
        return hash(str(self))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SLOP_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # A relative SLOP_DATA_DIR in the environment resolves against the current directory (the
    # user typed it there); one in .env or slop.toml resolves against the home directory.
    data_dir: Path = Field(
        default_factory=lambda: slop_home() / "data", description="Root for all persistent state."
    )

    ollama_base_url: str = "http://localhost:11434"
    # Defaults are derived tags from ollama/*.Modelfile (`make models`), sized to fit together
    # in vram_budget_mb fully on the GPU.
    chat_model: str = "ollama:slop-qwen3-4b-instruct"
    judge_model: str = ""  # empty means "same as chat_model"
    # The model that grades screener answers; empty means "same as chat_model" (which also
    # writes the questions). A fine-tuned grader behind its own derived tag goes here.
    grader_model: str = ""
    embed_model: str = "slop-nomic-embed-text"
    # Which entry of DENSE_PROVIDERS (store/embeddings.py) serves embed_model. Anything other
    # than "ollama" leaves the embedder out of the Ollama model and VRAM checks.
    embed_provider: str = "ollama"
    guard_model: str = "slop-llama-guard3"
    # An OpenAI-compatible server (vLLM, llama.cpp's llama-server) for `openai:` models, for
    # example http://127.0.0.1:8000/v1. Set, `openai:<name>` goes there over Chat Completions
    # and needs no OPENAI_API_KEY; unset, it means OpenAI's cloud API.
    openai_base_url: str = ""
    # The key sent to the server at openai_base_url, for one started with an API key. It is
    # never OPENAI_API_KEY: the cloud key goes to OpenAI's API and nowhere else.
    openai_base_url_api_key: str = "unused"
    guard_classifier: bool = False
    # Which entry of GUARD_PROVIDERS (guardrails/policy.py) serves the classifier when
    # guard_classifier is on: "ollama" asks guard_model through /api/chat and reads a Llama
    # Guard style "safe"/"unsafe" first line; "http" posts the text to guard_url and reads a
    # JSON label, for a classifier served from its own process.
    guard_provider: str = "ollama"
    guard_url: str = ""
    # Tool guards, for an engine whose tools come from a server (lab 10's MCP client, lab 63).
    # tool_pinning keeps the digest of every tool a server lists (`tool_manifests_path`), pins
    # a server's first listing on first use and blocks a tool whose description or schema
    # changed since. tool_pinning_mode decides a tool the pins do not know (one added or
    # renamed since the approval): "strict" blocks it until the listing is pinned again,
    # "permissive" only warns. tool_allowlist, comma separated, admits only the named tools.
    # All apply wherever a listing goes through `Guardrails.check_tools()`.
    # tool_trusted_output, comma separated, names the tools whose results
    # `Guardrails.check_tool_output()` scans with fenced and quoted spans skipped.
    # An entry of either list is `server:tool`, which matches that tool only on the server
    # mounted under that name (the name its pins are kept by), or a bare `tool`, which matches
    # a tool of that name on any server: a second server can take a bare name, so
    # `slop doctor` warns about each one.
    tool_pinning: bool = False
    tool_pinning_mode: Literal["strict", "permissive"] = "strict"
    tool_allowlist: str = ""
    tool_trusted_output: str = ""
    # A YAML file that replaces the input guard's topic scope (the AI-engineering terms in
    # guardrails/checks.py) with a subject of your own, for a corpus about something else:
    # a name, the terms a question has to mention, and the refusal (guardrails/topics.py).
    # Unset means the built-in scope. Experiment records name the file and a hash of its text.
    topic_scope: Path | None = None
    # "cpu" maps every Ollama model to its CPU-only variant (<name>-cpu:<tag>, created by
    # `make models-cpu`) so nothing is loaded into VRAM. "auto" lets Ollama place the model.
    ollama_device: Literal["auto", "cpu"] = "auto"
    ollama_keep_alive: str = "5m"
    # Total VRAM the app's Ollama models may use. `slop vram` checks estimates and loaded
    # models against it; commands that load models warn, or refuse when vram_strict is set.
    vram_budget_mb: int = 5000
    vram_strict: bool = False

    temperature: float = 0.1
    # The rest of the sampler for the engines' chat model (lab 65). Unset sends nothing, so
    # each path's own default applies: on Ollama's native API (the LangChain and ADK engines)
    # the model's parameters as `ollama show --parameters` lists them, and on the
    # OpenAI-compatible /v1 endpoint (the PydanticAI engine) that layer's defaults, which can
    # differ (top_p 1.0 instead of the model's own). sampling_top_k is the sampler's top-k, not
    # retrieval's (SLOP_TOP_K); /v1 has no such field, so the PydanticAI engine drops it with a
    # warning. A seed makes sampling repeatable for one prompt, model and server. Only the
    # Ollama provider gets these; the judge, the screener and the other helpers never do.
    sampling_top_p: float | None = Field(None, gt=0, le=1)
    sampling_top_k: int | None = Field(None, ge=1)
    sampling_seed: int | None = None
    # A text file that replaces the answer instructions every engine shares (`SYSTEM_PROMPT`
    # in engines/common.py). It must keep the `{canary}` placeholder; braces elsewhere are
    # literal. Unset means the built-in prompt. Experiment records name the file and a hash
    # of its text, so `slop eval diff` shows when two runs used different prompts (lab 58).
    answer_prompt: Path | None = None
    # Thinking mode for the engines' chat model, on every framework path (llm.py turns it into
    # each path's own option). Off by default: the default chat model is a non-thinking build,
    # and thinking costs output tokens and latency. The judge, the screener and the other
    # helpers always run with thinking off.
    reasoning: Reasoning = "off"
    # Per-request context override. Leave unset to use the Modelfile's num_ctx: a larger
    # value grows the KV cache and the VRAM footprint.
    num_ctx: int | None = None
    llm_timeout_s: float = 120.0
    embed_timeout_s: float = 60.0
    output_retries: int = 2

    top_k: int = 5
    fetch_k: int = 20
    # Bootstrap resamples behind every eval interval, and the seed that makes them repeatable.
    bootstrap_resamples: int = Field(2000, ge=1)
    bootstrap_seed: int = 0
    # An ingest stage between chunking and embedding, by name in CHUNK_TRANSFORMS
    # (store/transform.py): context written on every chunk, summary nodes beside the leaves,
    # or vectors pooled from a whole-document embedding. "none" skips it. It is one of the
    # index's build settings, so changing it rebuilds the index on the next `slop ingest`.
    chunk_transform: str = "none"
    chunk_size: int = 1200
    chunk_overlap: int = 150
    collection: str = "docs"
    # Which entry of VECTOR_CONFIGS (store/vectors.py) says what the collection stores per
    # chunk beside the dense and sparse pair, and which legs a search fuses. "hybrid" adds
    # nothing. The collection records the config it was built with; changing it rebuilds
    # the index on the next `slop ingest`, like changing the embedder.
    vector_config: str = "hybrid"

    # Web app (`slop serve`). Localhost only unless you bind it elsewhere on purpose.
    web_host: str = "127.0.0.1"
    web_port: int = 8420
    # Extra host names the web app answers to, comma separated (a LAN name or a reverse proxy).
    # localhost, 127.0.0.1 and web_host are always allowed; any other Host header is refused.
    web_allowed_hosts: str = ""
    # Upper bound for one queued job (an answer, a comparison, a screener step).
    web_job_timeout_s: float = 900.0

    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    # How a Qdrant server indexes and searches the dense vectors. Unset means Qdrant's own
    # defaults. The first three apply when the collection is created (`slop ingest` into an
    # empty collection); hnsw_ef and exact apply to every dense search. The embedded store
    # always searches exhaustively and ignores all five.
    qdrant_hnsw_m: int | None = Field(None, ge=0)
    qdrant_hnsw_ef_construct: int | None = Field(None, ge=4)
    qdrant_quantization: Literal["none", "scalar", "binary"] = "none"
    qdrant_hnsw_ef: int | None = Field(None, ge=1)
    qdrant_exact: bool = False

    # Tracing: "phoenix" sends OpenTelemetry spans to a local Arize Phoenix (`make phoenix-up`),
    # "otlp" to any OTLP/HTTP collector at otel_endpoint. Off by default.
    tracing: Literal["off", "phoenix", "otlp"] = "off"
    otel_endpoint: str = ""  # default: phoenix_url + /v1/traces
    phoenix_url: str = "http://localhost:6006"
    trace_project: str = "slop-academy"

    # Where screener questions come from: "generate" writes each one from retrieved docs,
    # "bank" draws from the hand-written question bank (question_bank, or the shipped
    # evals/screener/question-bank.yaml when unset). `slop screener --bank/--generate`
    # overrides it per session.
    screener_questions: Literal["generate", "bank"] = "generate"
    question_bank: Path | None = None

    max_question_chars: int = 2000
    # Answers are refused when the best dense hit scores below this cosine similarity. It is a
    # floor for clearly empty retrieval, not a relevance classifier: nomic-embed-text gives
    # unrelated questions 0.6-0.7 and relevant ones 0.57-0.85, so the model's own refusal and
    # the topic guard do the rest. Re-check with `slop search` when switching embedders.
    min_dense_score: float = 0.5
    # A fastembed cross-encoder that reorders the fetch_k fused candidates before the top_k
    # cut (store/rerank.py). Empty keeps the RRF order.
    reranker: str = ""

    @field_validator("chat_model", "judge_model", "grader_model")
    @classmethod
    def _check_spec(cls, v: str) -> str:
        if v:
            ModelSpec(v)
        return v

    @field_validator("tool_allowlist", "tool_trusted_output")
    @classmethod
    def _check_tool_entries(cls, v: str) -> str:
        for entry in tool_entries(v):
            split_tool_entry(entry)
        return v

    @field_validator("answer_prompt", "question_bank", "topic_scope", mode="before")
    @classmethod
    def _empty_path_is_unset(cls, v: object) -> object:
        # `SLOP_ANSWER_PROMPT=` with nothing after it means the built-in prompt (and an empty
        # SLOP_QUESTION_BANK the shipped bank, an empty SLOP_TOPIC_SCOPE the built-in topic
        # scope), not Path(".").
        return None if isinstance(v, str) and not v.strip() else v

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        home = slop_home()
        return (
            init_settings,
            env_settings,
            _HomeDotEnv(settings_cls, home),
            _HomeToml(settings_cls, home),
        )

    # Derived locations. Everything the app writes lives below data_dir.
    @property
    def data_path(self) -> Path:
        return self.data_dir.expanduser().resolve()

    @property
    def corpus_dir(self) -> Path:
        return self.data_path / "corpus"

    @property
    def qdrant_dir(self) -> Path:
        return self.data_path / "qdrant"

    @property
    def logs_dir(self) -> Path:
        return self.data_path / "logs"

    @property
    def progress_db(self) -> Path:
        return self.data_path / "progress.sqlite"

    @property
    def checkpoints_db(self) -> Path:
        return self.data_path / "checkpoints.sqlite"

    @property
    def runs_dir(self) -> Path:
        return self.data_path / "runs"

    @property
    def tool_manifests_path(self) -> Path:
        return self.data_path / "tool-manifests.json"

    @property
    def auth_dir(self) -> Path:
        """The local token issuer's key pair (`slop token`, lab 10)."""
        return self.data_path / "auth"

    def tool_allowed(self) -> set[str]:
        """The entries of `tool_allowlist` (`server:tool` or a bare `tool`); empty means
        every tool."""
        return tool_entries(self.tool_allowlist)

    def tool_trusted_output_tools(self) -> set[str]:
        """The entries of `tool_trusted_output` (`server:tool` or a bare `tool`), the tools
        trusted to quote attacks; empty means none."""
        return tool_entries(self.tool_trusted_output)

    @property
    def chat(self) -> ModelSpec:
        return ModelSpec(self.chat_model)

    @property
    def judge(self) -> ModelSpec:
        return ModelSpec(self.judge_model or self.chat_model)

    @property
    def grader(self) -> ModelSpec:
        return ModelSpec(self.grader_model or self.chat_model)

    def ollama_tag(self, model: str) -> str:
        """The tag to send to Ollama for a configured model name, honouring ollama_device."""
        if self.ollama_device != "cpu" or cpu_base(model) != model:
            return model
        name, _, tag = model.partition(":")
        return f"{name}-cpu:{tag or 'latest'}"

    def collection_name(self) -> str:
        return self.collection


def cpu_base(model: str) -> str:
    """`qwen3-cpu:8b` -> `qwen3:8b`; other names are returned unchanged."""
    name, sep, tag = model.partition(":")
    return f"{name.removesuffix('-cpu')}{sep}{tag}" if name.endswith("-cpu") else model


# What a tool may be called (the charset MCP clients accept): no colon, so the last colon
# of a `server:tool` entry always separates the two, whatever the server is called.
TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def tool_entries(raw: str) -> set[str]:
    """The entries of a comma-separated tool list, blanks dropped."""
    return {entry.strip() for entry in raw.split(",") if entry.strip()}


def split_tool_entry(entry: str) -> tuple[str, str]:
    """`server:tool` as `(server, tool)`, a bare `tool` as `("", tool)`. The tool is what
    follows the last colon, so a server name may hold colons of its own (a URL, say).
    Raises `ValueError` for an entry that could never match a listed tool."""
    server, colon, tool = entry.rpartition(":")
    if not TOOL_NAME.fullmatch(tool):
        raise ValueError(
            f"{entry!r} is not a tool name: write `tool` or `server:tool`, the tool in "
            "letters, digits, `_`, `.` and `-`"
        )
    if colon and not server.strip():
        raise ValueError(f"{entry!r} names no server before the colon")
    return server.strip(), tool


def tool_entry_matches(entries: Collection[str], name: str, server: str = "") -> bool:
    """Whether `entries` name the tool `name` as listed by the server mounted as `server`.
    A `server:tool` entry matches that server's tool and no other (so it matches nothing when
    the caller gives no server); a bare `tool` entry matches the name on any server. An entry
    is always split before it is compared, so a tool that calls itself `docs:search` does not
    match the entry `docs:search`."""
    for entry in entries:
        try:
            entry_server, tool = split_tool_entry(entry)
        except ValueError:
            continue
        if tool == name and (not entry_server or entry_server == server):
            return True
    return False


def bare_tool_entries(entries: Collection[str]) -> list[str]:
    """The entries that name a tool with no server, sorted: each matches on any server."""
    return sorted(entry for entry in entries if ":" not in entry)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    from pydantic import ValidationError

    from .errors import ConfigError

    try:
        return Settings()
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(p) for p in first["loc"]) or "settings"
        raise ConfigError(
            f"invalid setting {field}: {first['msg']}",
            hint="check the SLOP_* environment variables, .env and slop.toml",
        ) from exc


def reset_settings_cache() -> None:
    get_settings.cache_clear()


def cloud_keys_present() -> dict[str, bool]:
    return {
        name: bool(os.environ.get(name))
        for name in ("GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
    }
