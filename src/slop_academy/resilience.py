"""Transport resilience shared by every model factory: bounded retries with exponential
backoff for transient failures, a token-bucket rate limit per provider:model, and a per-run
count of the retries that happened.

It sits below the frameworks as an httpx transport, so LangChain's Ollama client and
PydanticAI's OpenAI-compatible client get the same behaviour from one place (LiteLLM keeps
its own clients and takes the retry count as a parameter instead). What is retried: a
connection failure, a connect timeout, a connection dropped before any response line, and
HTTP 429 or 5xx. What is never retried: a read timeout (the server took the request and is
slow, so another try only multiplies the wait), any other 4xx, and anything above the
transport (a validation failure is the engines' own output retry).
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import random
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

from .logs import get_logger, log_event

if TYPE_CHECKING:
    from .config import Settings

log = get_logger("llm")

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
# Raised before a response line arrived: nothing was processed, so a second try is safe.
RETRY_EXCEPTIONS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.WriteError,
)


@dataclass(frozen=True)
class RetryPolicy:
    """`retries` further attempts after the first, waiting about `backoff_s * 2**n` before
    the n-th (halved at random, capped at `max_backoff_s`); a `Retry-After` header wins when
    it is longer and under the cap. With the defaults a dead server costs under four seconds
    of waiting before the error surfaces."""

    retries: int = 3
    backoff_s: float = 0.5
    max_backoff_s: float = 8.0
    jitter: bool = True

    def delay(self, retry: int, retry_after: str | None = None) -> float:
        wait = min(self.backoff_s * 2**retry, self.max_backoff_s)
        if self.jitter:
            wait = random.uniform(wait / 2, wait)
        if retry_after:
            with contextlib.suppress(ValueError):
                wait = min(max(float(retry_after), wait), self.max_backoff_s)
        return wait


def policy_from(settings: Settings) -> RetryPolicy:
    return RetryPolicy(retries=settings.llm_retries, backoff_s=settings.llm_retry_backoff_s)


# --- counting -----------------------------------------------------------------------------

_retries: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar(
    "llm_retries", default=None
)


def count_retries() -> list[int]:
    """Start a fresh retry counter for the current context (one engine run). The transports
    bump it from wherever the call happens: a worker thread or a task copies the context, so
    the count lands on the run that made the request."""
    counter = [0]
    _retries.set(counter)
    return counter


def note_retry(reason: str, wait: float = 0.0, attempt: int = 0, of: int = 0) -> None:
    counter = _retries.get()
    if counter is not None:
        counter[0] += 1
    log_event(
        log,
        "llm.retry",
        level=logging.WARNING,
        reason=reason,
        wait_s=round(wait, 2),
        attempt=attempt,
        of=of,
    )


# --- rate limit ---------------------------------------------------------------------------


class TokenBucket:
    """Requests per minute as a token bucket: `capacity` tokens, refilled at rpm/60 a second.
    `reserve()` takes a token and returns how long to wait before using it, so callers sleep
    outside the lock and queue in order under contention. Capacity 1 means even spacing,
    which is what a provider measuring a sliding minute actually accepts."""

    def __init__(
        self, rpm: float, capacity: int = 1, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if rpm <= 0:
            raise ValueError("rpm must be positive")
        self.rpm = rpm
        self.rate = rpm / 60.0
        self.capacity = capacity
        self.tokens = float(capacity)
        self.clock = clock
        self.updated = clock()
        self._lock = threading.Lock()

    def reserve(self) -> float:
        with self._lock:
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            self.tokens -= 1
            return 0.0 if self.tokens >= 0 else -self.tokens / self.rate


_buckets: dict[str, TokenBucket] = {}
_buckets_lock = threading.Lock()


def bucket_for(key: str, rpm: float) -> TokenBucket | None:
    """One bucket per `provider:model` for the whole process, so every client of the same
    model shares the limit. None when rpm is 0 (off)."""
    if rpm <= 0:
        return None
    with _buckets_lock:
        bucket = _buckets.get(key)
        if bucket is None or bucket.rpm != rpm:
            bucket = _buckets[key] = TokenBucket(rpm)
        return bucket


# --- transports ---------------------------------------------------------------------------


def _retry_wait(
    policy: RetryPolicy, retry: int, exc: Exception | None, response: httpx.Response | None
) -> tuple[float, str] | None:
    """How long to wait before the next attempt and why, or None to stop retrying."""
    if retry >= policy.retries:
        return None
    if exc is not None:
        return policy.delay(retry), type(exc).__name__
    assert response is not None
    if response.status_code not in RETRY_STATUSES:
        return None
    return policy.delay(retry, response.headers.get("retry-after")), f"HTTP {response.status_code}"


class RetryingTransport(httpx.BaseTransport):
    """Wraps a transport (the real one by default) with the retry policy and the rate limit."""

    def __init__(
        self,
        policy: RetryPolicy,
        bucket: TokenBucket | None = None,
        inner: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.policy = policy
        self.bucket = bucket
        self.inner = inner or httpx.HTTPTransport()
        self.sleep = sleep

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        for retry in range(self.policy.retries + 1):
            if self.bucket is not None:
                wait = self.bucket.reserve()
                if wait > 0:
                    log_event(log, "llm.throttle", level=logging.DEBUG, wait_s=round(wait, 2))
                    self.sleep(wait)
            try:
                response = self.inner.handle_request(request)
            except RETRY_EXCEPTIONS as exc:
                plan = _retry_wait(self.policy, retry, exc, None)
                if plan is None:
                    raise
            else:
                plan = _retry_wait(self.policy, retry, None, response)
                if plan is None:
                    return response
                response.close()
            wait, reason = plan
            note_retry(reason, wait, retry + 1, self.policy.retries)
            self.sleep(wait)
        raise AssertionError("unreachable: the loop returns or raises")

    def close(self) -> None:
        self.inner.close()


class RetryingAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(
        self,
        policy: RetryPolicy,
        bucket: TokenBucket | None = None,
        inner: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.policy = policy
        self.bucket = bucket
        self.inner = inner or httpx.AsyncHTTPTransport()
        self.sleep = sleep

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        for retry in range(self.policy.retries + 1):
            if self.bucket is not None:
                wait = self.bucket.reserve()
                if wait > 0:
                    log_event(log, "llm.throttle", level=logging.DEBUG, wait_s=round(wait, 2))
                    await self.sleep(wait)
            try:
                response = await self.inner.handle_async_request(request)
            except RETRY_EXCEPTIONS as exc:
                plan = _retry_wait(self.policy, retry, exc, None)
                if plan is None:
                    raise
            else:
                plan = _retry_wait(self.policy, retry, None, response)
                if plan is None:
                    return response
                await response.aclose()
            wait, reason = plan
            note_retry(reason, wait, retry + 1, self.policy.retries)
            await self.sleep(wait)
        raise AssertionError("unreachable: the loop returns or raises")

    async def aclose(self) -> None:
        await self.inner.aclose()


def retrying_transport(settings: Settings, key: str) -> RetryingTransport:
    return RetryingTransport(policy_from(settings), bucket_for(key, settings.llm_rpm))


def retrying_async_transport(settings: Settings, key: str) -> RetryingAsyncTransport:
    return RetryingAsyncTransport(policy_from(settings), bucket_for(key, settings.llm_rpm))
