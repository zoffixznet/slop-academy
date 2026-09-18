"""Settings: environment variables (SLOP_*), an optional .env, and an optional slop.toml."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

PROVIDERS = ("ollama", "google", "anthropic", "openai")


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
        env_file=".env",
        env_file_encoding="utf-8",
        toml_file="slop.toml",
        extra="ignore",
    )

    data_dir: Path = Field(default=Path("data"), description="Root for all persistent state.")

    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "ollama:qwen3:8b"
    judge_model: str = ""  # empty means "same as chat_model"
    embed_model: str = "qwen3-embedding:0.6b"
    guard_model: str = "llama-guard3:1b"
    guard_classifier: bool = False

    temperature: float = 0.1
    num_ctx: int = 8192
    llm_timeout_s: float = 120.0
    embed_timeout_s: float = 60.0
    output_retries: int = 2

    top_k: int = 5
    fetch_k: int = 20
    chunk_size: int = 1200
    chunk_overlap: int = 150
    collection: str = "docs"

    qdrant_url: str | None = None
    qdrant_api_key: str | None = None

    max_question_chars: int = 2000
    # Answers are refused when the best dense hit scores below this cosine similarity.
    # Calibrated for qwen3-embedding (unrelated questions land around 0.40-0.49, relevant
    # ones 0.7-0.9); re-check it with `slop search` when switching embedding models.
    min_dense_score: float = 0.45

    @field_validator("chat_model", "judge_model")
    @classmethod
    def _check_spec(cls, v: str) -> str:
        if v:
            ModelSpec(v)
        return v

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls),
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
    def chat(self) -> ModelSpec:
        return ModelSpec(self.chat_model)

    @property
    def judge(self) -> ModelSpec:
        return ModelSpec(self.judge_model or self.chat_model)

    def collection_name(self) -> str:
        """Collection per embedding model, so switching models never mixes vector spaces."""
        slug = "".join(c if c.isalnum() else "-" for c in self.embed_model.lower()).strip("-")
        return f"{self.collection}__{slug}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()


def cloud_keys_present() -> dict[str, bool]:
    return {
        name: bool(os.environ.get(name))
        for name in ("GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
    }
