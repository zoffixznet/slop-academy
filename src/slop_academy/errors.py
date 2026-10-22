"""User-facing error types. The CLI turns these into one-line messages and exit codes."""

from __future__ import annotations


class SlopError(Exception):
    """Base for predictable failures. `str(err)` is the one-line message shown to the user."""

    exit_code = 1

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        return f"{self.message} ({self.hint})" if self.hint else self.message


class ConfigError(SlopError):
    exit_code = 2


class OllamaUnavailable(SlopError):
    exit_code = 3


class ModelNotPulled(SlopError):
    exit_code = 3


class ProviderUnavailable(SlopError):
    """A cloud provider was configured but its API key or package is missing."""

    exit_code = 3


class StoreNotBuilt(SlopError):
    exit_code = 4


class StoreLocked(SlopError):
    exit_code = 4


class StoreMismatch(SlopError):
    """The collection was built with a different embedding model than the one configured."""

    exit_code = 4


class VramBudgetExceeded(SlopError):
    exit_code = 9


class CorpusError(SlopError):
    exit_code = 5


class LLMError(SlopError):
    exit_code = 6


class LLMTimeout(LLMError):
    pass


class LLMOutputError(LLMError):
    """The model kept producing output that failed validation after all retries."""


class EvalError(SlopError):
    exit_code = 7


class SessionNotFound(SlopError):
    exit_code = 8


class BudgetExceeded(SlopError):
    """An eval run's projected or actual cost is over its budget (`--budget`)."""

    exit_code = 10
