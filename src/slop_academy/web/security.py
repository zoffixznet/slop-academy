"""Request checks that keep other web pages from driving the local app.

The app has no login: anything that can reach the port can use it. Two things narrow "anything"
down to the user's own browser tabs on this app:

- Host check (Starlette's TrustedHostMiddleware). A page on another site can point its own
  domain name at 127.0.0.1 (DNS rebinding) and then read responses as same-origin. The browser
  still sends that domain in the Host header, so refusing unknown hosts stops it.
- Origin check (`OriginCheck`). A page on another site can submit a form or a `fetch()` POST to
  http://127.0.0.1:8420 without reading the answer (cross-site request forgery). Browsers
  attach an Origin header (or at least a Referer) to those, so every state-changing request
  whose origin is not the app's own host is refused.

`safe_next()` keeps a form's return address on this site (no open redirect).
"""

from __future__ import annotations

import json
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Receive, Scope, Send

from ..config import Settings

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})
_WILDCARD_BINDS = {"", "0.0.0.0", "::", "[::]"}


def allowed_hosts(settings: Settings) -> list[str]:
    """Host names the app answers to: loopback, the configured host and any extras."""
    hosts = ["localhost", "127.0.0.1"]
    if settings.web_host not in _WILDCARD_BINDS:
        hosts.append(settings.web_host)
    hosts += [h.strip() for h in settings.web_allowed_hosts.split(",") if h.strip()]
    return list(dict.fromkeys(h.lower() for h in hosts))


def safe_next(url: str, fallback: str) -> str:
    """`url` when it is a path on this site, otherwise `fallback`.

    Only a relative reference with no scheme and no host, whose path starts with exactly one
    slash, passes. Backslashes and control characters are refused outright because browsers
    rewrite them (`/\\evil.example` and `/<tab>/evil.example` both become `//evil.example`).
    """
    if not url or "\\" in url or any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        return fallback
    parts = urlsplit(url)
    if parts.scheme or parts.netloc:
        return fallback
    # `///host` parses as an empty netloc, but browsers read any leading `//` as a host.
    if url.startswith("//") or not parts.path.startswith("/") or parts.path.startswith("//"):
        return fallback
    return url


def same_origin(source: str, host_header: str) -> bool:
    """Whether an Origin or Referer value names the host this request was sent to.

    Browsers write the host the same way in both headers (default ports left out), so the
    host-and-port parts compare as strings.
    """
    if not source or not host_header:
        return False
    parts = urlsplit(source)
    if parts.scheme not in ("http", "https"):
        return False
    return parts.netloc.lower() == host_header.lower()


class OriginCheck:
    """Refuse state-changing requests that come from another site.

    The request's Origin header, or its Referer when there is no Origin, must name the host the
    request was sent to (already vetted by the host check). A request with neither header did
    not come from a web page (browsers send Origin with every cross-site POST), so it passes:
    that is `curl`, a script or a test client, which could call the API directly anyway.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in SAFE_METHODS:
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        source = headers.get("origin") or headers.get("referer")
        if source is None or same_origin(source, headers.get("host", "")):
            await self.app(scope, receive, send)
            return
        await _refuse(scope, send)


async def _refuse(scope: Scope, send: Send) -> None:
    message = "cross-site request refused: open the app itself and try again"
    if scope["path"].startswith("/api/"):
        body = json.dumps({"error": message, "fix": None}).encode()
        ctype = b"application/json"
    else:
        body = message.encode()
        ctype = b"text/plain; charset=utf-8"
    await send(
        {
            "type": "http.response.start",
            "status": 403,
            "headers": [(b"content-type", ctype), (b"content-length", str(len(body)).encode())],
        }
    )
    await send({"type": "http.response.body", "body": body})
