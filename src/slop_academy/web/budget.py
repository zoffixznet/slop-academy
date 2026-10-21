"""Per-session limits on the work one client may submit to the job queue.

The queue keeps the models inside the VRAM budget; it says nothing about how much of the
worker's time one client may take. The ledger adds two limits per session, checked when a
job is submitted: jobs per minute, and output tokens over the session's life (charged from
each finished job's usage). A session is the browser's cookie, or the API key an OpenAI
client sends as its bearer token. Both limits are settings and 0 switches one off.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..errors import SlopError


class OverBudget(SlopError):
    """A submission the ledger refused. The web layer answers 429 with the message."""

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


@dataclass
class _Session:
    output_tokens: int = 0
    submitted: deque[float] = field(default_factory=deque)  # submit times, last minute


class SessionLedger:
    def __init__(
        self,
        token_budget: int = 0,
        jobs_per_minute: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.token_budget = token_budget
        self.jobs_per_minute = jobs_per_minute
        self._clock = clock
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    def admit(self, session_id: str) -> None:
        """Record one submission for the session, or raise `OverBudget` saying why not."""
        with self._lock:
            s = self._sessions.setdefault(session_id, _Session())
            now = self._clock()
            if self.token_budget and s.output_tokens >= self.token_budget:
                raise OverBudget(
                    f"this session has used its budget of {self.token_budget} output tokens "
                    f"({s.output_tokens} so far); start a new session (a new browser session "
                    "or another API key) or raise SLOP_WEB_TOKEN_BUDGET"
                )
            if self.jobs_per_minute:
                self._expire(s, now)
                if len(s.submitted) >= self.jobs_per_minute:
                    wait = 60.0 - (now - s.submitted[0])
                    raise OverBudget(
                        f"rate limit: {self.jobs_per_minute} jobs per minute per session; "
                        f"try again in {max(wait, 1):.0f} s",
                        retry_after_s=max(wait, 1.0),
                    )
                s.submitted.append(now)

    def charge(self, session_id: str, output_tokens: int | None) -> None:
        if not output_tokens:
            return
        with self._lock:
            self._sessions.setdefault(session_id, _Session()).output_tokens += output_tokens

    def status(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            s = self._sessions.get(session_id) or _Session()
            self._expire(s, self._clock())
            return {
                "output_tokens": s.output_tokens,
                "token_budget": self.token_budget,
                "jobs_last_minute": len(s.submitted),
                "jobs_per_minute": self.jobs_per_minute,
            }

    @staticmethod
    def _expire(s: _Session, now: float) -> None:
        while s.submitted and now - s.submitted[0] >= 60.0:
            s.submitted.popleft()
