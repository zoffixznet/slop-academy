"""Record and replay the HTTP the model clients send, as cassettes reviewable in a diff.

A cassette is a JSON file: the interactions a test's model clients had with the server (each
a request and the response that came back) and the outcome the engine reached on them. A
`CassetteTransport` plugs into `llm.model_transport()`:

- mode "none" (what `make test` runs) answers every request from the file and raises
  `CassetteMiss` when a request has no recording, naming what differs from the closest one;
- mode "new_episodes" replays what the file has and records the rest from the server;
- mode "all" re-records everything.

A request's identity is its method, its path and its JSON body with the fields in
`VOLATILE_FIELDS` dropped, keys sorted, and every string passed through `redact_pii()`. The
same redaction runs over everything written, and no request headers are stored at all, so a
cassette never holds a key, a cookie or a user agent, and a live request that carried PII
still matches the redacted recording.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from slop_academy.guardrails.checks import redact_pii

MODES = ("none", "new_episodes", "all")

# Top-level request fields that do not change what the model answers: how long the server
# keeps the model loaded. Everything else (model, messages, tools, format, options) does.
VOLATILE_FIELDS = frozenset({"keep_alive"})

# Response headers worth keeping: the clients read the content type, nothing else.
KEPT_RESPONSE_HEADERS = ("content-type",)

# Transport errors a cassette can hold, recorded from the server or written by hand.
ERRORS: dict[str, type[httpx.TransportError]] = {
    "ReadTimeout": httpx.ReadTimeout,
    "ConnectTimeout": httpx.ConnectTimeout,
    "ConnectError": httpx.ConnectError,
    "RemoteProtocolError": httpx.RemoteProtocolError,
}


class CassetteMiss(AssertionError):
    """A request with no recording left for it, in replay-only mode."""


# --- request identity ------------------------------------------------------------------


def redact(value: Any) -> Any:
    """`redact_pii()` over every string in a JSON value, keys included."""
    if isinstance(value, str):
        return redact_pii(value)[0]
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, dict):
        return {redact(k): redact(v) for k, v in value.items()}
    return value


def request_body(content: bytes) -> Any:
    """The part of a request body that identifies it: parsed JSON without the volatile
    fields, redacted. A body that is not JSON is kept as (redacted) text."""
    if not content:
        return None
    text = content.decode("utf-8", errors="replace")
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        return redact(text)
    if isinstance(body, dict):
        body = {k: v for k, v in body.items() if k not in VOLATILE_FIELDS}
    return redact(body)


def request_key(method: str, path: str, body: Any) -> str:
    canonical = json.dumps([method, path, body], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


@dataclass
class RecordedRequest:
    method: str
    path: str
    body: Any

    @classmethod
    def of(cls, request: httpx.Request) -> RecordedRequest:
        return cls(request.method, request.url.path, request_body(request.content))

    @property
    def key(self) -> str:
        return request_key(self.method, self.path, self.body)

    def to_json(self) -> dict[str, Any]:
        return {"method": self.method, "path": self.path, "body": self.body}


# --- responses -------------------------------------------------------------------------


def _ndjson(text: str) -> list[Any] | None:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    try:
        return [json.loads(line) for line in lines]
    except json.JSONDecodeError:
        return None


def compact_stream(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold an Ollama /api/chat stream (one line per token) into one line carrying the
    whole message, plus the final `done` line. ChatOllama concatenates the chunks it reads,
    so it builds the same message from either; the cassette is a few hundred bytes instead
    of tens of kilobytes."""
    body, final = lines[:-1], lines[-1]
    if (
        not body
        or not final.get("done")
        or any(line.get("done") or not isinstance(line.get("message"), dict) for line in body)
    ):
        return lines
    merged = copy.deepcopy(body[0])
    merged["message"]["content"] = "".join(line["message"].get("content") or "" for line in body)
    calls = [c for line in body for c in line["message"].get("tool_calls") or []]
    if calls:
        merged["message"]["tool_calls"] = calls
    return [merged, final]


def response_to_json(response: httpx.Response, compact: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"status": response.status_code}
    for name in KEPT_RESPONSE_HEADERS:
        if name in response.headers:
            out[name] = response.headers[name]
    text = response.content.decode("utf-8", errors="replace")
    lines = _ndjson(text)
    if lines is not None:
        out["ndjson"] = redact(compact_stream(lines) if compact else lines)
        return out
    try:
        out["json"] = redact(json.loads(text))
    except json.JSONDecodeError:
        out["text"] = redact(text)
    return out


def response_from_json(data: dict[str, Any], request: httpx.Request) -> httpx.Response:
    if "error" in data:
        raise ERRORS[data["error"]](f"replayed {data['error']}", request=request)
    if "ndjson" in data:
        content = "".join(json.dumps(line) + "\n" for line in data["ndjson"])
    elif "json" in data:
        content = json.dumps(data["json"])
    else:
        content = data.get("text", "")
    headers = {name: data[name] for name in KEPT_RESPONSE_HEADERS if name in data}
    return httpx.Response(
        data["status"], headers=headers, content=content.encode(), request=request
    )


# --- the cassette ----------------------------------------------------------------------


@dataclass
class Cassette:
    path: Path
    interactions: list[dict[str, Any]] = field(default_factory=list)
    outcome: dict[str, Any] | None = None

    @classmethod
    def load(cls, path: Path) -> Cassette:
        if not path.exists():
            return cls(path)
        data = json.loads(path.read_text())
        return cls(path, data.get("interactions", []), data.get("outcome"))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"interactions": self.interactions, "outcome": self.outcome}
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(value, list):
        out = {}
        for i, v in enumerate(value):
            out.update(_flatten(v, f"{prefix}[{i}]"))
        return out
    return {prefix: value}


def _word_change(old: str, new: str) -> str:
    """The first changed stretch of words between two strings, with a little context."""
    a, b = old.split(), new.split()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag != "equal":
            before = " ".join(a[max(0, i1 - 4) : i1])
            return f"...{before} [{' '.join(a[i1:i2])} -> {' '.join(b[j1:j2])}]..."
    return "(whitespace only)"


def body_differences(old: Any, new: Any, limit: int = 5) -> list[str]:
    """What differs between two request bodies, field by field, for a miss message."""
    a, b = _flatten(old), _flatten(new)
    out = []
    for path in sorted(set(a) | set(b)):
        if path not in a:
            out.append(f"{path}: added {b[path]!r:.80}")
        elif path not in b:
            out.append(f"{path}: removed (was {a[path]!r:.80})")
        elif a[path] != b[path]:
            if isinstance(a[path], str) and isinstance(b[path], str):
                out.append(f"{path}: {_word_change(a[path], b[path])}")
            else:
                out.append(f"{path}: {a[path]!r:.60} -> {b[path]!r:.60}")
    if len(out) > limit:
        out = [*out[:limit], f"... and {len(out) - limit} more"]
    return out


class CassetteTransport:
    """An httpx transport (sync and async) that replays a cassette and, outside mode "none",
    records what it cannot replay from the real server."""

    def __init__(self, cassette: Cassette, mode: str = "none", compact: bool = True) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown record mode {mode!r}; choose from {', '.join(MODES)}")
        self.cassette = cassette
        self.mode = mode
        self.compact = compact
        recorded = [] if mode == "all" else cassette.interactions
        self._pending: dict[str, deque[dict[str, Any]]] = {}
        for interaction in recorded:
            key = request_key(**interaction["request"])
            self._pending.setdefault(key, deque()).append(interaction)
        # The interactions of this run, in order: replayed or recorded. What a re-recording
        # keeps, so a recording the run no longer asks for drops out.
        self._log: list[dict[str, Any]] = []
        # Every miss, kept because the clients wrap what a transport raises: the OpenAI SDK
        # turns it into a connection error, which the app reports as "cannot reach Ollama".
        self.misses: list[str] = []

    # -- replay ------------------------------------------------------------------------

    def _replay(self, request: httpx.Request) -> tuple[RecordedRequest, httpx.Response | None]:
        seen = RecordedRequest.of(request)
        queue = self._pending.get(seen.key)
        if queue:
            interaction = queue.popleft()
            self._log.append(interaction)
            return seen, response_from_json(interaction["response"], request)
        if self.mode == "none":
            self.misses.append(self.describe_miss(seen))
            raise CassetteMiss(self.misses[-1])
        return seen, None

    def describe_miss(self, seen: RecordedRequest) -> str:
        lines = [
            f"no recording for {seen.method} {seen.path} (key {seen.key}) in {self.cassette.path}"
        ]
        candidates = [
            i["request"]
            for i in self.cassette.interactions
            if (i["request"]["method"], i["request"]["path"]) == (seen.method, seen.path)
        ]
        if not candidates:
            lines.append("the cassette has no request to that path")
        else:
            nearest = min(candidates, key=lambda r: len(body_differences(r["body"], seen.body, 99)))
            lines.append(f"closest recording (key {request_key(**nearest)}) differs in:")
            lines += [f"  {d}" for d in body_differences(nearest["body"], seen.body)]
        lines.append("re-record it on purpose (`make cassettes`) if the change is intended")
        return "\n".join(lines)

    def unplayed(self) -> int:
        """Recorded interactions the run never asked for."""
        return sum(len(q) for q in self._pending.values())

    # -- record ------------------------------------------------------------------------

    def _store(self, seen: RecordedRequest, response: httpx.Response | None, error=None) -> None:
        data = (
            {"error": type(error).__name__}
            if error is not None
            else response_to_json(response, self.compact)
        )
        self._log.append({"request": seen.to_json(), "response": data})

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        request.read()
        seen, replayed = self._replay(request)
        if replayed is not None:
            return replayed
        with httpx.HTTPTransport() as real:
            try:
                response = real.handle_request(request)
                response.read()
            except httpx.TransportError as exc:
                self._store(seen, None, exc)
                raise
        self._store(seen, response)
        return response

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        seen, replayed = self._replay(request)
        if replayed is not None:
            return replayed
        # A transport per request: engines that run asyncio.run() per call close the loop
        # a pooled connection would belong to.
        async with httpx.AsyncHTTPTransport() as real:
            try:
                response = await real.handle_async_request(request)
                await response.aread()
            except httpx.TransportError as exc:
                self._store(seen, None, exc)
                raise
        self._store(seen, response)
        return response

    def recording(
        self, path: Path | None = None, outcome: dict[str, Any] | None = None
    ) -> Cassette:
        """What this transport replayed and recorded, as a cassette (at `path`, or where the
        one it was given lives)."""
        return Cassette(path or self.cassette.path, list(self._log), outcome)


# --- drift -----------------------------------------------------------------------------


def _without_model(request: dict[str, Any]) -> dict[str, Any]:
    body = request["body"]
    if isinstance(body, dict):
        body = {k: v for k, v in body.items() if k != "model"}
    return {**request, "body": body}


def response_meaning(response: dict[str, Any]) -> Any:
    """What a recorded response said: its status and the messages in it (content and tool
    calls), without the timestamps and durations that differ on every recording."""
    if "error" in response:
        return ("error", response["error"])
    body = response.get("ndjson", response.get("json", response.get("text")))
    messages = []
    for line in body if isinstance(body, list) else [body]:
        if not isinstance(line, dict):
            messages.append(line)
            continue
        if "message" in line:
            messages.append(line["message"])
        messages += [c.get("message") for c in line.get("choices") or []]
        if "error" in line:
            messages.append(line["error"])
    return (response.get("status"), messages)


@dataclass
class Drift:
    """How a fresh recording differs from the committed one."""

    name: str
    # Code drift: a request differs although every answer before it was the same, so the
    # code built it differently.
    request_changes: list[str] = field(default_factory=list)
    model_changed: bool = False  # the requests name another model and differ in nothing else
    # The first response whose content changed (1-based). Requests after it carry that
    # answer back to the model, so they differ too; that is model drift, not code drift.
    diverged_at: int | None = None
    answer_changes: list[str] = field(default_factory=list)  # the outcome, field by field
    responses_changed: int = 0  # responses whose content differs, whatever the outcome

    @property
    def clean(self) -> bool:
        return not (self.request_changes or self.model_changed or self.answer_changes)


def compare(old: Cassette, new: Cassette) -> Drift:
    """Tell a code change (the code sent a different request for the same history) from a
    model change (the same request got another answer). Answers are compared on the outcome
    the engine reached (status, refusal, cited chunks, number of model calls), not byte for
    byte; the wording is counted, not judged."""
    drift = Drift(old.path.stem)
    pairs = list(zip(old.interactions, new.interactions, strict=False))
    if pairs:
        first_a, first_b = pairs[0][0]["request"], pairs[0][1]["request"]
        drift.model_changed = request_key(**first_a) != request_key(**first_b) and request_key(
            **_without_model(first_a)
        ) == request_key(**_without_model(first_b))
    same = _without_model if drift.model_changed else (lambda r: r)
    for n, (ia, ib) in enumerate(pairs):
        ra, rb = same(ia["request"]), same(ib["request"])
        if request_key(**ra) != request_key(**rb):
            if drift.diverged_at is None:
                drift.request_changes += [f"request {n + 1}: {d}" for d in body_differences(ra, rb)]
            break  # every later request follows from this one
        if drift.diverged_at is None and response_meaning(ia["response"]) != response_meaning(
            ib["response"]
        ):
            drift.diverged_at = n + 1
    same_length = len(old.interactions) == len(new.interactions)
    if not same_length and not drift.request_changes and drift.diverged_at is None:
        drift.request_changes.append(
            f"{len(old.interactions)} requests recorded, {len(new.interactions)} now"
        )
    drift.responses_changed = sum(
        response_meaning(ia["response"]) != response_meaning(ib["response"]) for ia, ib in pairs
    )
    for key in sorted(set(old.outcome or {}) | set(new.outcome or {})):
        before, after = (old.outcome or {}).get(key), (new.outcome or {}).get(key)
        if before != after:
            drift.answer_changes.append(f"{key}: {before!r} -> {after!r}")
    return drift


def report(drifts: Iterable[Drift]) -> str:
    lines = []
    for d in drifts:
        notes = []
        if d.responses_changed:
            notes.append(f"{d.responses_changed} responses worded differently")
        if d.diverged_at is not None:
            notes.append(f"the conversation diverged at answer {d.diverged_at}")
        note = f" ({'; '.join(notes)})" if notes else ""
        if d.clean:
            lines.append(f"{d.name}: no drift{note}")
            continue
        lines.append(f"{d.name}:{note}")
        lines += [f"  code drift: {c}" for c in d.request_changes]
        if d.model_changed:
            lines.append("  model changed: the requests name another model")
        lines += [f"  answer drift: {c}" for c in d.answer_changes]
    return "\n".join(lines)
