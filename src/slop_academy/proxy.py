"""A round-robin HTTP reverse proxy with no session affinity, for putting server replicas behind
one address.

Lab 10's remote part runs two replicas of the MCP server and needs a front door that sends each
request to the next replica in turn, whatever headers it carries: a session id, a token, a
protocol version. That is the worst case for a server that keeps state between requests and the
normal case for one that does not, which is what the lab measures. Production load balancers
(nginx, HAProxy, a cloud load balancer) do the same job with more care; this one is small enough
to read and counts what it did.

Every request is forwarded once, to the next upstream, with its method, path, query, body and
end-to-end headers. The response streams back as it arrives (a Server-Sent Events reply is not
buffered) with an `X-Upstream` header naming the replica that answered. Nothing is retried: a
POST that may have reached a replica is not safe to send twice, so an unreachable or failing
upstream is a 502 for that request and the next request goes to the next replica. A body is
read whole before it is forwarded, so one over `max_body_bytes` (1 MiB unless set) is refused
with a 413 and reaches no replica: a declared length over the cap before anything is read, an
undeclared one as soon as the bytes read pass it. `GET /_proxy/stats` reports how many
requests each upstream took and how many failed.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .errors import ConfigError

log = logging.getLogger(__name__)

STATS_PATH = "/_proxy/stats"
UPSTREAM_HEADER = "x-upstream"
DEFAULT_PORT = 8430
DEFAULT_TIMEOUT_S = 60.0
# The proxy holds each request body in memory before forwarding it, so the cap is what one
# request can make it hold. A tool call's JSON-RPC body is a few hundred bytes.
DEFAULT_MAX_BODY_BYTES = 1024 * 1024
# Hop-by-hop headers (RFC 9110 section 7.6.1) belong to one connection and are never forwarded.
# `host` is set from the upstream URL; `content-length` is recomputed from the body.
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
_NOT_FORWARDED = HOP_BY_HOP | {"host", "content-length"}
_SET_HERE = frozenset({"x-forwarded-for", "x-forwarded-host", "x-forwarded-proto"})
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]


@dataclass
class UpstreamStats:
    url: str
    requests: int = 0
    failures: int = 0
    statuses: dict[int, int] = field(default_factory=dict)


def parse_upstreams(urls: Sequence[str]) -> list[str]:
    """Validated upstream base URLs, without a trailing slash. At least one, each http(s) with a
    host, no query or fragment, none twice."""
    if not urls:
        raise ConfigError("give at least one upstream URL, for example http://127.0.0.1:8431")
    seen: list[str] = []
    for raw in urls:
        url = raw.strip().rstrip("/")
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ConfigError(f"not an http(s) URL with a host: {raw!r}")
        if parts.query or parts.fragment:
            raise ConfigError(f"an upstream URL takes no query or fragment: {raw!r}")
        if url in seen:
            raise ConfigError(f"upstream listed twice: {raw!r}")
        seen.append(url)
    return seen


class RoundRobinProxy:
    """An ASGI app that forwards each request to the next upstream in turn.

    `client` is the HTTP client used for every upstream call; pass one with mounted transports
    to test without sockets. When none is given, the proxy makes its own and closes it on
    shutdown."""

    def __init__(
        self,
        upstreams: Sequence[str],
        *,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        self.upstreams = parse_upstreams(upstreams)
        self.max_body_bytes = max_body_bytes
        self.stats = {u: UpstreamStats(u) for u in self.upstreams}
        self._next = itertools.cycle(self.upstreams)
        self._own_client = client is None
        self.client = client or httpx.AsyncClient(timeout=timeout_s)
        self.app = Starlette(
            routes=[
                Route(STATS_PATH, self._stats, methods=["GET"]),
                Route("/{path:path}", self._forward, methods=METHODS),
            ],
            lifespan=self._lifespan,
        )

    @asynccontextmanager
    async def _lifespan(self, app: Starlette) -> AsyncIterator[None]:
        yield
        await self.aclose()

    async def __call__(self, scope, receive, send) -> None:
        await self.app(scope, receive, send)

    async def aclose(self) -> None:
        if self._own_client:
            await self.client.aclose()

    def snapshot(self) -> dict:
        """The counters, as `GET /_proxy/stats` returns them."""
        return {
            "upstreams": [
                {
                    "url": s.url,
                    "requests": s.requests,
                    "failures": s.failures,
                    "statuses": {str(k): v for k, v in sorted(s.statuses.items())},
                }
                for s in self.stats.values()
            ],
            "requests": sum(s.requests for s in self.stats.values()),
        }

    async def _stats(self, request: Request) -> Response:
        return JSONResponse(self.snapshot())

    async def _body(self, request: Request) -> bytes | None:
        """The request body, or None when it is over `max_body_bytes`: a declared length is
        checked before anything is read, and the bytes are counted as they arrive, since a
        chunked request declares no length."""
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > self.max_body_bytes:
            return None
        chunks: list[bytes] = []
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > self.max_body_bytes:
                return None
            chunks.append(chunk)
        return b"".join(chunks)

    async def _forward(self, request: Request) -> Response:
        # Read before picking a replica: a refused request takes nobody's turn.
        body = await self._body(request)
        if body is None:
            return JSONResponse(
                {"error": "request_too_large", "limit_bytes": self.max_body_bytes},
                status_code=413,
            )
        upstream = next(self._next)
        stats = self.stats[upstream]
        stats.requests += 1
        url = upstream + request.url.path
        if request.url.query:
            url += "?" + request.url.query
        # Headers the Connection header names are hop-by-hop too (RFC 9110 section 7.6.1).
        named = {t.strip().lower() for t in request.headers.get("connection", "").split(",")}
        dropped = _NOT_FORWARDED | _SET_HERE | named
        headers = [(k, v) for k, v in request.headers.items() if k.lower() not in dropped]
        client_host = request.client.host if request.client else None
        if client_host:
            prior = request.headers.get("x-forwarded-for")
            headers.append(("x-forwarded-for", f"{prior}, {client_host}" if prior else client_host))
        if "host" in request.headers:
            headers.append(("x-forwarded-host", request.headers["host"]))
        headers.append(("x-forwarded-proto", request.url.scheme))
        outgoing = self.client.build_request(request.method, url, headers=headers, content=body)
        try:
            reply = await self.client.send(outgoing, stream=True)
        except httpx.HTTPError as exc:
            stats.failures += 1
            log.warning("upstream %s failed: %s", upstream, exc)
            return JSONResponse(
                {"error": "upstream unreachable", "upstream": upstream, "detail": str(exc)},
                status_code=502,
                headers={UPSTREAM_HEADER: upstream},
            )
        stats.statuses[reply.status_code] = stats.statuses.get(reply.status_code, 0) + 1
        back = [(k, v) for k, v in reply.headers.multi_items() if k.lower() not in HOP_BY_HOP]
        response = StreamingResponse(
            reply.aiter_raw(),
            status_code=reply.status_code,
            background=BackgroundTask(reply.aclose),
        )
        # Keep repeated headers (Set-Cookie, a second WWW-Authenticate) as they came.
        response.raw_headers = [
            (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in back
        ] + [(UPSTREAM_HEADER.encode(), upstream.encode("latin-1"))]
        return response
