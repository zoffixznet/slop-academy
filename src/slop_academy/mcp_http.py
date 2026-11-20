"""The `search_docs` MCP server over Streamable HTTP, as an OAuth resource server.

`build_http_app()` puts part 1's server (`mcp_server.build_server`) behind a guard that does
what the MCP authorization spec asks of a resource server, in this order:

1. `Host` must be one this server answers to (421 otherwise), and a request that carries an
   `Origin` must come from an allowed one (403 otherwise). Requests without `Origin` (every
   non-browser client) pass.
2. `GET /.well-known/oauth-protected-resource<path>` serves the Protected Resource Metadata
   (RFC 9728) without a token.
3. Every request to the MCP endpoint needs `Authorization: Bearer <JWT>`. The token's
   signature is checked with the algorithm pinned here (never the header's `alg`) against the
   issuer's key set, then `typ` (`at+jwt`, RFC 9068), `iss` exactly, `aud` containing the
   canonical URI, and `exp`/`nbf` with a small leeway. No token is a 401 with a
   `resource_metadata` challenge; a token that fails a check is a 401 `invalid_token`. Both
   come before the body is read, so a caller without a valid token cannot make the server
   buffer anything.
4. The body, read only now and capped at `MAX_BODY_BYTES` (413 above it, or for a
   `Content-Length` above it).
5. The scope the operation needs, read from the JSON-RPC body (not from `Mcp-Name`, which a
   handshake-era client does not send): `tools/call` needs the tool's scope from
   `TOOL_SCOPES`; everything else needs a valid token only. A token without it is a 403
   `insufficient_scope` naming the scope, so a client can step up.

An accepted request carries its principal to the MCP app as `scope["user"]` (the SDK's
`AuthenticatedUser`), which is what the SDK compares when a handshake-era client comes back
with an `Mcp-Session-Id`: a session answers only the issuer, client and subject that opened
it, and anyone else gets the same 404 as for a session that does not exist.

A second scope check runs inside the protocol (`ScopeMiddleware`), on the claims the guard
attached to the request, so a request that somehow reached the MCP app without passing the
guard still cannot call a tool its token does not cover. Refused requests never reach the
retriever; `ServerStats` counts both, served at `/_mcp/stats` for a measurement script.

Tokens are never logged: a refusal logs which check failed and the token's `sub`,
`client_id` and `jti` when the signature held.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_request
from fastmcp.server.middleware import Middleware, MiddlewareContext
from joserfc import jwt
from joserfc.errors import BadSignatureError, JoseError
from joserfc.jwk import KeySet
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from starlette.datastructures import Headers
from starlette.responses import JSONResponse, Response

from .errors import ConfigError
from .issuer import ALGORITHM, DEFAULT_ISSUER
from .mcp_server import TOOL_NAME, TOOL_SCOPES, ServerStats, build_server

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

    from .runtime import Runtime

log = logging.getLogger(__name__)

PRM_PREFIX = "/.well-known/oauth-protected-resource"
STATS_PATH = "/_mcp/stats"
TOKEN_TYPES = frozenset({"at+jwt", "application/at+jwt"})
DEFAULT_LEEWAY_S = 60
CLAIMS_STATE_KEY = "access_token_claims"
MAX_BODY_BYTES = 1024 * 1024
# The scope a 401 suggests. The body is not read before the token holds, so the challenge
# names the scope of the server's main tool; a call to another tool steps up from the 403.
CHALLENGE_SCOPES = frozenset({TOOL_SCOPES[TOOL_NAME]})


@dataclass(frozen=True)
class HttpConfig:
    """What a replica needs to know about itself.

    `resource` is the canonical URI clients use and tokens must carry in `aud`: behind a
    proxy, the proxy's URL with the endpoint path, the same string for every replica.
    `allowed_hosts` are the `Host` values this process answers to (host:port);
    `allowed_origins` the browser origins it serves (none by default)."""

    resource: str
    issuer: str = DEFAULT_ISSUER
    stateless: bool = False
    allowed_hosts: frozenset[str] = frozenset()
    allowed_origins: frozenset[str] = frozenset()
    leeway_s: int = DEFAULT_LEEWAY_S

    def __post_init__(self) -> None:
        parts = urlsplit(self.resource)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ConfigError(f"the resource URI must be an absolute http(s) URL: {self.resource}")
        if parts.query or parts.fragment:
            raise ConfigError(f"the resource URI must have no query or fragment: {self.resource}")
        if not parts.path or parts.path == "/":
            raise ConfigError(
                f"the resource URI needs the endpoint path (for example /mcp): {self.resource}"
            )

    @property
    def path(self) -> str:
        return urlsplit(self.resource).path

    @property
    def metadata_path(self) -> str:
        return PRM_PREFIX + self.path

    @property
    def metadata_url(self) -> str:
        parts = urlsplit(self.resource)
        return f"{parts.scheme}://{parts.netloc}{self.metadata_path}"

    def metadata(self) -> dict[str, Any]:
        """The Protected Resource Metadata document (RFC 9728)."""
        return {
            "resource": self.resource,
            "authorization_servers": [self.issuer],
            "scopes_supported": sorted(set(TOOL_SCOPES.values())),
            "bearer_methods_supported": ["header"],
            "resource_name": "slop-academy search_docs",
        }


def default_hosts(host: str, port: int, resource: str) -> frozenset[str]:
    """The `Host` values a replica bound to host:port answers: its own address (direct calls,
    and the proxy, which addresses the replica), the resource's authority, and `localhost`
    for a loopback bind."""
    hosts = {f"{host}:{port}", urlsplit(resource).netloc}
    if host in ("127.0.0.1", "::1", "localhost"):
        hosts |= {f"localhost:{port}", f"127.0.0.1:{port}"}
    return frozenset(hosts)


@dataclass(frozen=True)
class TokenCheck:
    """The outcome of verifying one token: the claims when it passed, otherwise which check
    failed (`malformed`, `signature`, `type`, `issuer`, `audience`, `expired`,
    `not_yet_valid`) and a description safe to send back."""

    claims: dict[str, Any] | None = None
    failed: str | None = None
    description: str = ""

    @property
    def ok(self) -> bool:
        return self.failed is None

    @property
    def scopes(self) -> frozenset[str]:
        raw = (self.claims or {}).get("scope", "")
        return frozenset(raw.split()) if isinstance(raw, str) else frozenset()


class TokenVerifier:
    """Checks an access token's signature, type, issuer, audience and lifetime, in that
    order, stopping at the first failure."""

    def __init__(
        self,
        keys: KeySet,
        *,
        issuer: str,
        audience: str,
        leeway_s: int = DEFAULT_LEEWAY_S,
        algorithm: str = ALGORITHM,
    ) -> None:
        self.keys = keys
        self.issuer = issuer
        self.audience = audience
        self.leeway_s = leeway_s
        self.algorithm = algorithm

    def verify(self, token: str, now: float | None = None) -> TokenCheck:
        try:
            decoded = jwt.decode(token, self.keys, algorithms=[self.algorithm])
        except BadSignatureError:
            return TokenCheck(failed="signature", description="the signature does not verify")
        except (JoseError, ValueError, TypeError) as exc:
            # not a JWT, an algorithm other than the pinned one, an unknown key id
            kind = getattr(exc, "error", "") or type(exc).__name__
            return TokenCheck(failed="malformed", description=f"not a usable token ({kind})")
        if str(decoded.header.get("typ", "")).lower() not in TOKEN_TYPES:
            return TokenCheck(failed="type", description="not an access token (typ)")
        claims = dict(decoded.claims)
        if claims.get("iss") != self.issuer:
            return TokenCheck(failed="issuer", description="the token is from another issuer")
        aud = claims.get("aud")
        audiences = [aud] if isinstance(aud, str) else aud if isinstance(aud, list) else []
        if self.audience not in audiences:
            return TokenCheck(failed="audience", description="the token is not for this resource")
        t = time.time() if now is None else now
        exp = claims.get("exp")
        if not isinstance(exp, int | float) or t > exp + self.leeway_s:
            return TokenCheck(failed="expired", description="the token has expired")
        nbf = claims.get("nbf")
        if isinstance(nbf, int | float) and t + self.leeway_s < nbf:
            return TokenCheck(failed="not_yet_valid", description="the token is not valid yet")
        return TokenCheck(claims=claims)


def load_key_set(path) -> KeySet:
    """The issuer's public key set from a JWKS file (`<data dir>/auth/jwks.json`)."""
    try:
        return KeySet.import_key_set(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise ConfigError(
            f"no issuer key set at {path}",
            "run `slop token --public-key` once to create the issuer's key pair",
        ) from exc
    except (ValueError, KeyError) as exc:
        raise ConfigError(f"{path} is not a readable JWKS document") from exc


def required_scopes(body: bytes) -> frozenset[str]:
    """The scopes a JSON-RPC request body needs: a tool's scope for `tools/call`, none for
    anything else. A batch needs every member's. An unparsable body needs none here; the MCP
    app answers it with a parse error, still behind the token check."""
    try:
        message = json.loads(body) if body else None
    except ValueError:
        return frozenset()
    members = message if isinstance(message, list) else [message]
    needed: set[str] = set()
    for m in members:
        if not isinstance(m, dict) or m.get("method") != "tools/call":
            continue
        params = m.get("params")
        name = params.get("name") if isinstance(params, dict) else None
        if isinstance(name, str) and name in TOOL_SCOPES:
            needed.add(TOOL_SCOPES[name])
    return frozenset(needed)


def _quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


@dataclass
class ResourceGuard:
    """ASGI middleware in front of the MCP app: Host and Origin, the metadata route, the
    bearer token and the per-tool scope. See the module docstring for the order."""

    app: ASGIApp
    config: HttpConfig
    verifier: TokenVerifier
    stats: ServerStats = field(default_factory=ServerStats)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        if self.config.allowed_hosts and headers.get("host", "") not in self.config.allowed_hosts:
            await self._refuse("host", Response("Misdirected Request", 421), scope, receive, send)
            return
        origin = headers.get("origin")
        if origin is not None and origin not in self.config.allowed_origins:
            await self._refuse("origin", Response("Forbidden Origin", 403), scope, receive, send)
            return
        path, method = scope["path"], scope["method"]
        if path == self.config.metadata_path and method in ("GET", "HEAD"):
            await JSONResponse(self.config.metadata())(scope, receive, send)
            return
        if path == STATS_PATH and method == "GET":
            await JSONResponse(self.stats.snapshot())(scope, receive, send)
            return
        if path != self.config.path:
            await self.app(scope, receive, send)
            return

        auth = headers.get("authorization", "")
        scheme, _, token = auth.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            challenge = self._challenge(scope_hint=CHALLENGE_SCOPES)
            await self._refuse(
                "no_token", _unauthorized(challenge, "missing bearer token"), scope, receive, send
            )
            return
        check = self.verifier.verify(token.strip())
        if not check.ok:
            self._log_refusal(check.failed or "token", check.claims)
            challenge = self._challenge(
                error="invalid_token", description=check.description, scope_hint=CHALLENGE_SCOPES
            )
            await self._refuse(
                check.failed or "token",
                _unauthorized(challenge, check.description),
                scope,
                receive,
                send,
                logged=True,
            )
            return
        try:
            body = await _read_body(receive, headers, MAX_BODY_BYTES)
        except BodyTooLarge:
            response = JSONResponse(
                {"error": "request_too_large", "limit_bytes": MAX_BODY_BYTES}, status_code=413
            )
            await self._refuse("too_large", response, scope, receive, send)
            return
        needed = required_scopes(body)
        missing = needed - check.scopes
        if missing:
            self._log_refusal("scope", check.claims)
            challenge = self._challenge(
                error="insufficient_scope",
                description="the token does not grant the scope this call needs",
                scope_hint=needed,
            )
            response = JSONResponse(
                {"error": "insufficient_scope", "scope": " ".join(sorted(needed))},
                status_code=403,
                headers={"WWW-Authenticate": challenge},
            )
            await self._refuse("scope", response, scope, receive, send, logged=True)
            return

        self.stats.accepted += 1
        scope.setdefault("state", {})[CLAIMS_STATE_KEY] = check.claims
        scope["user"] = AuthenticatedUser(self._access_token(token.strip(), check))
        await self.app(scope, _replay(body, receive), send)

    def _access_token(self, token: str, check: TokenCheck) -> AccessToken:
        """The verified token in the SDK's terms. The SDK binds a handshake-era session to
        its (client_id, iss, sub) and refuses the session to any other principal."""
        claims = check.claims or {}
        exp = claims.get("exp")
        return AccessToken(
            token=token,
            client_id=str(claims.get("client_id") or claims.get("sub") or ""),
            scopes=sorted(check.scopes),
            expires_at=int(exp) if isinstance(exp, int | float) else None,
            resource=self.config.resource,
            subject=str(claims["sub"]) if "sub" in claims else None,
            claims=claims,
        )

    def _challenge(
        self, *, error: str | None = None, description: str = "", scope_hint=frozenset()
    ) -> str:
        parts = []
        if error:
            parts.append(f"error={_quote(error)}")
        if description:
            parts.append(f"error_description={_quote(description)}")
        if scope_hint:
            parts.append(f"scope={_quote(' '.join(sorted(scope_hint)))}")
        parts.append(f"resource_metadata={_quote(self.config.metadata_url)}")
        return "Bearer " + ", ".join(parts)

    async def _refuse(
        self, check: str, response: Response, scope, receive, send, *, logged: bool = False
    ) -> None:
        self.stats.refuse(check)
        if not logged:
            log.info("refused %s %s: %s", scope["method"], scope["path"], check)
        await response(scope, receive, send)

    def _log_refusal(self, check: str, claims: dict[str, Any] | None) -> None:
        c = claims or {}
        log.info(
            "refused token: %s failed (sub=%s client_id=%s jti=%s)",
            check,
            c.get("sub", "-"),
            c.get("client_id", "-"),
            c.get("jti", "-"),
        )


def _unauthorized(challenge: str, message: str) -> Response:
    return JSONResponse(
        {"error": "unauthorized", "detail": message},
        status_code=401,
        headers={"WWW-Authenticate": challenge},
    )


class BodyTooLarge(Exception):
    """The request body (or its declared length) is over the cap."""


async def _read_body(receive: Receive, headers: Headers, limit: int) -> bytes:
    """The whole request body, refusing a declared length over `limit` before reading and
    stopping as soon as what arrived passes it."""
    declared = headers.get("content-length")
    if declared is not None and declared.strip().isdigit() and int(declared) > limit:
        raise BodyTooLarge
    chunks: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            break
        chunk = message.get("body", b"")
        size += len(chunk)
        if size > limit:
            raise BodyTooLarge
        chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _replay(body: bytes, receive: Receive) -> Receive:
    """A receive that hands the app the body already read, then the connection's own
    messages (so a client going away still reaches a streaming response)."""
    sent = False

    async def replay():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return replay


class ScopeMiddleware(Middleware):
    """The scope check inside the protocol: a tool call over HTTP needs the claims the guard
    attached, and those claims need the tool's scope. An `isError` result, not a 403, because
    by now the HTTP response is the protocol's; the guard in front is what answers 403."""

    async def on_call_tool(self, context: MiddlewareContext, call_next):
        try:
            request = get_http_request()
        except RuntimeError:
            return await call_next(context)  # in-memory or stdio: no tokens on these
        claims = request.scope.get("state", {}).get(CLAIMS_STATE_KEY)
        name = context.message.name
        needed = TOOL_SCOPES.get(name)
        granted = set(str((claims or {}).get("scope", "")).split())
        if claims is None or (needed is not None and needed not in granted):
            raise ToolError(f"insufficient scope: {name} needs {needed}")
        return await call_next(context)


def build_http_app(
    rt: Runtime,
    config: HttpConfig,
    keys: KeySet,
    stats: ServerStats | None = None,
) -> ResourceGuard:
    """Part 1's server over Streamable HTTP behind the resource-server guard."""
    stats = stats or ServerStats()
    server = build_server(rt, stats)
    server.add_middleware(ScopeMiddleware())
    mcp_app = server.http_app(path=config.path, stateless_http=config.stateless)
    verifier = TokenVerifier(
        keys, issuer=config.issuer, audience=config.resource, leeway_s=config.leeway_s
    )
    return ResourceGuard(mcp_app, config, verifier, stats)
