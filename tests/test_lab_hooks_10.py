"""Lab 10's remote part: the local token issuer (`slop_academy.issuer`, `slop token`) and the
round-robin proxy (`slop_academy.proxy`, `slop proxy`). Both are the lab's test bench, not its
solution: the issuer plays the authorization server, the proxy plays the load balancer, and the
MCP server that validates the tokens and runs as two replicas is what the lab builds.

The issuer's tokens are checked with joserfc against the key files it publishes, the way a
resource server would check them. The proxy is driven with httpx's ASGI transport on both
sides, so no socket is opened."""

from __future__ import annotations

import asyncio
import json
import os
import re
import stat
from pathlib import Path

import httpx
import pytest
from joserfc import jwt
from joserfc.errors import BadSignatureError
from joserfc.jwk import KeySet, RSAKey
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from typer.main import get_command
from typer.testing import CliRunner

from slop_academy import cli
from slop_academy.cli import app
from slop_academy.config import Settings
from slop_academy.errors import ConfigError
from slop_academy.issuer import (
    ALGORITHM,
    DEFAULT_CLIENT_ID,
    DEFAULT_ISSUER,
    DEFAULT_SUBJECT,
    DEFAULT_TTL_S,
    EXPIRED_BY_S,
    JWKS_FILE,
    PRIVATE_KEY_FILE,
    PUBLIC_KEY_FILE,
    TOKEN_TYPE,
    LocalIssuer,
)
from slop_academy.proxy import (
    DEFAULT_MAX_BODY_BYTES,
    STATS_PATH,
    UPSTREAM_HEADER,
    RoundRobinProxy,
    parse_upstreams,
)

MCP_URL = "http://127.0.0.1:8430/mcp"
NOW = 1_800_000_000


def verify(token: str, keys) -> jwt.Token:
    return jwt.decode(token, keys, algorithms=[ALGORITHM])


# --- the issuer -------------------------------------------------------------------------------


def test_the_key_pair_is_created_once_and_the_private_key_is_owner_only(tmp_path):
    first, created = LocalIssuer.load_or_create(tmp_path / "auth")
    again, created_again = LocalIssuer.load_or_create(tmp_path / "auth")
    assert (created, created_again) == (True, False)
    assert again.key_id == first.key_id
    private = tmp_path / "auth" / PRIVATE_KEY_FILE
    assert stat.S_IMODE(os.stat(private).st_mode) == 0o600
    public = (tmp_path / "auth" / PUBLIC_KEY_FILE).read_text()
    assert public == first.public_key_pem() and "PRIVATE" not in public
    published = json.loads((tmp_path / "auth" / JWKS_FILE).read_text())
    assert published == first.jwks()
    assert "d" not in published["keys"][0]  # no private parameters in the key set


def test_the_public_files_are_rewritten_from_the_private_key(tmp_path):
    issuer, _ = LocalIssuer.load_or_create(tmp_path)
    (tmp_path / PUBLIC_KEY_FILE).unlink()
    (tmp_path / JWKS_FILE).write_text("{}")
    LocalIssuer.load_or_create(tmp_path)
    assert (tmp_path / PUBLIC_KEY_FILE).read_text() == issuer.public_key_pem()
    assert json.loads((tmp_path / JWKS_FILE).read_text()) == issuer.jwks()


def test_deleting_the_private_key_rotates_it(tmp_path):
    old, _ = LocalIssuer.load_or_create(tmp_path)
    token = old.mint(audience=MCP_URL).token
    (tmp_path / PRIVATE_KEY_FILE).unlink()
    new, created = LocalIssuer.load_or_create(tmp_path)
    assert created and new.key_id != old.key_id
    with pytest.raises(BadSignatureError):
        verify(token, RSAKey.import_key(new.public_key_pem()))


def test_an_unreadable_private_key_is_a_config_error(tmp_path):
    (tmp_path / PRIVATE_KEY_FILE).write_text("not a key")
    with pytest.raises(ConfigError, match="delete it"):
        LocalIssuer.load_or_create(tmp_path)


def test_a_token_carries_the_access_token_profile_claims():
    issuer = LocalIssuer.generate()
    minted = issuer.mint(audience=MCP_URL, scopes=["docs:search", "docs:check"], now=NOW)
    assert minted.header == {"alg": ALGORITHM, "typ": TOKEN_TYPE, "kid": issuer.key_id}
    claims = minted.claims
    assert claims["iss"] == DEFAULT_ISSUER
    assert claims["aud"] == MCP_URL
    assert claims["sub"] == DEFAULT_SUBJECT and claims["client_id"] == DEFAULT_CLIENT_ID
    assert claims["iat"] == NOW and claims["exp"] == NOW + DEFAULT_TTL_S
    assert claims["scope"] == "docs:search docs:check"
    assert len(claims["jti"]) >= 16
    decoded = verify(minted.token, KeySet.import_key_set(issuer.jwks()))
    assert decoded.claims == claims and decoded.header["typ"] == TOKEN_TYPE


def test_every_token_gets_its_own_id():
    issuer = LocalIssuer.generate()
    ids = {issuer.mint(audience=MCP_URL, now=NOW).claims["jti"] for _ in range(5)}
    assert len(ids) == 5


def test_scopes_keep_their_order_and_lose_duplicates_and_blanks():
    claims = LocalIssuer.generate().mint(audience=MCP_URL, scopes=["b", "a", "b", ""]).claims
    assert claims["scope"] == "b a"


def test_no_scopes_and_no_audience_leave_the_claims_out():
    claims = LocalIssuer.generate().mint(audience=None).claims
    assert "scope" not in claims and "aud" not in claims
    assert "aud" not in LocalIssuer.generate().mint(audience="").claims


def test_several_audiences_are_a_list_and_one_is_a_string():
    issuer = LocalIssuer.generate()
    assert issuer.mint(audience=["https://a.test", "https://b.test"]).claims["aud"] == [
        "https://a.test",
        "https://b.test",
    ]
    assert issuer.mint(audience=["https://a.test", "https://a.test"]).claims["aud"] == (
        "https://a.test"
    )


def test_an_expired_token_ran_out_past_any_leeway():
    claims = LocalIssuer.generate().mint(audience=MCP_URL, ttl_s=60, expired=True, now=NOW).claims
    assert claims["exp"] == NOW - EXPIRED_BY_S
    assert claims["exp"] - claims["iat"] == 60
    assert EXPIRED_BY_S >= 300  # beyond the minutes of clock skew a verifier may allow


def test_the_issuer_can_be_overridden_for_one_token():
    issuer = LocalIssuer.generate(issuer="https://as.example.com")
    assert issuer.mint(audience=MCP_URL).claims["iss"] == "https://as.example.com"
    assert issuer.mint(audience=MCP_URL, issuer="https://evil.example").claims["iss"] == (
        "https://evil.example"
    )


def test_an_untrusted_key_keeps_the_key_id_and_fails_only_the_signature():
    issuer = LocalIssuer.generate()
    forged = issuer.mint(audience=MCP_URL, scopes=["docs:search"], untrusted_key=True)
    assert forged.header["kid"] == issuer.key_id
    with pytest.raises(BadSignatureError):
        verify(forged.token, KeySet.import_key_set(issuer.jwks()))
    verify(issuer.mint(audience=MCP_URL).token, RSAKey.import_key(issuer.public_key_pem()))


@pytest.mark.parametrize("ttl", [0, -5])
def test_a_lifetime_must_be_positive(ttl):
    with pytest.raises(ConfigError, match="positive"):
        LocalIssuer.generate().mint(audience=MCP_URL, ttl_s=ttl)


def test_the_issuer_needs_a_private_key_and_a_name():
    key = LocalIssuer.generate().key
    with pytest.raises(ValueError, match="private"):
        LocalIssuer(RSAKey.import_key(key.as_pem(private=False)))
    with pytest.raises(ConfigError):
        LocalIssuer(key, issuer="")


# --- slop token -------------------------------------------------------------------------------


def invoke(*args: str):
    return CliRunner().invoke(app, list(args))


def test_slop_token_prints_a_token_the_published_key_verifies():
    res = invoke("token", "--audience", MCP_URL, "--scope", "docs:search")
    assert res.exit_code == 0, res.output
    token = res.stdout.strip().splitlines()[-1]
    auth = Settings().auth_dir
    assert (auth / PRIVATE_KEY_FILE).exists()
    claims = verify(token, KeySet.import_key_set(json.loads((auth / JWKS_FILE).read_text()))).claims
    assert claims["aud"] == MCP_URL and claims["scope"] == "docs:search"


def test_slop_token_json_shows_the_header_and_claims_of_a_bad_token():
    res = invoke(
        "token",
        "-a",
        MCP_URL,
        "--issuer",
        "https://evil.example",
        "--expired",
        "--ttl",
        "60",
        "--subject",
        "jane",
        "--client-id",
        "other-app",
        "--json",
    )
    assert res.exit_code == 0, res.output
    body = json.loads(res.stdout)
    assert body["header"]["typ"] == TOKEN_TYPE
    claims = body["claims"]
    assert claims["iss"] == "https://evil.example"
    assert claims["exp"] - claims["iat"] == 60 and "scope" not in claims
    assert (claims["sub"], claims["client_id"]) == ("jane", "other-app")


def test_slop_token_signs_with_a_throwaway_key_on_request():
    first = invoke("token", "-a", MCP_URL)
    forged = invoke("token", "-a", MCP_URL, "--untrusted-key")
    keys = KeySet.import_key_set(json.loads(invoke("token", "--jwks").stdout))
    verify(first.stdout.strip().splitlines()[-1], keys)
    with pytest.raises(BadSignatureError):
        verify(forged.stdout.strip().splitlines()[-1], keys)


def test_slop_token_notes_a_missing_audience_and_a_new_key(monkeypatch):
    from rich.console import Console

    monkeypatch.setattr(cli, "err", Console(stderr=True, width=250))
    res = invoke("token")
    assert res.exit_code == 0
    assert "created a signing key pair" in res.stderr
    assert "no --audience" in res.stderr
    assert "created a signing key pair" not in invoke("token", "-a", MCP_URL).stderr


def test_slop_token_prints_the_public_key_and_refuses_both_prints():
    res = invoke("token", "--public-key")
    assert res.stdout.startswith("-----BEGIN PUBLIC KEY-----")
    assert "PRIVATE" not in res.stdout
    both = invoke("token", "--public-key", "--jwks")
    assert isinstance(both.exception, ConfigError)


def test_slop_token_rejects_a_lifetime_of_zero():
    res = invoke("token", "-a", MCP_URL, "--ttl", "0")
    assert isinstance(res.exception, ConfigError)


# --- the proxy --------------------------------------------------------------------------------


def echo_app(name: str) -> Starlette:
    """An upstream that answers with what it received, and a challenge with two headers."""

    async def echo(request: Request) -> Response:
        body = await request.body()
        if request.url.path == "/stream":

            async def events():
                for i in range(3):
                    yield f"data: {name}-{i}\n\n".encode()

            return StreamingResponse(events(), media_type="text/event-stream")
        response = JSONResponse(
            {
                "upstream": name,
                "method": request.method,
                "path": request.url.path,
                "query": request.url.query,
                "body": body.decode(),
                "headers": dict(request.headers),
            },
            status_code=401 if request.url.path == "/denied" else 200,
        )
        if request.url.path == "/denied":
            response.headers.append("www-authenticate", 'Bearer resource_metadata="x"')
            response.headers.append("www-authenticate", 'DPoP algs="ES256"')
        return response

    return Starlette(routes=[Route("/{path:path}", echo, methods=["GET", "POST", "DELETE"])])


UPSTREAMS = ["http://replica-a.test:8431", "http://replica-b.test:8432"]


def make_proxy(upstreams=UPSTREAMS, apps=None) -> RoundRobinProxy:
    apps = apps if apps is not None else [echo_app("a"), echo_app("b")]
    mounts = {u: httpx.ASGITransport(app=a) for u, a in zip(upstreams, apps, strict=False)}
    return RoundRobinProxy(upstreams, client=httpx.AsyncClient(mounts=mounts))


def front(rr: RoundRobinProxy) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=rr), base_url="http://front.test")


async def test_requests_alternate_between_replicas_whatever_they_carry():
    rr = make_proxy()
    async with front(rr) as c:
        seen = []
        for i in range(4):
            r = await c.post("/mcp", json={"n": i}, headers={"mcp-session-id": "same-session"})
            seen.append((r.json()["upstream"], r.headers[UPSTREAM_HEADER]))
    assert seen == [
        ("a", UPSTREAMS[0]),
        ("b", UPSTREAMS[1]),
        ("a", UPSTREAMS[0]),
        ("b", UPSTREAMS[1]),
    ]
    assert [u["requests"] for u in rr.snapshot()["upstreams"]] == [2, 2]


async def test_the_request_arrives_whole_with_end_to_end_headers_only():
    rr = make_proxy()
    async with front(rr) as c:
        r = await c.post(
            "/mcp?x=1",
            content=b'{"jsonrpc":"2.0"}',
            headers={
                "authorization": "Bearer abc",
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": "tools/call",
                "mcp-name": "search_docs",
                "origin": "http://front.test",
                "connection": "x-hop",
                "x-hop": "for the next hop only",
                "proxy-authorization": "Basic secret",
                "x-forwarded-for": "10.0.0.9",
            },
        )
    got = r.json()
    assert (got["method"], got["path"], got["query"], got["body"]) == (
        "POST",
        "/mcp",
        "x=1",
        '{"jsonrpc":"2.0"}',
    )
    h = got["headers"]
    assert h["authorization"] == "Bearer abc"
    assert (h["mcp-protocol-version"], h["mcp-method"], h["mcp-name"]) == (
        "2026-07-28",
        "tools/call",
        "search_docs",
    )
    assert h["origin"] == "http://front.test"  # left for the server to validate
    assert "proxy-authorization" not in h and "x-hop" not in h
    assert h["host"] == "replica-a.test:8431"
    assert h["x-forwarded-host"] == "front.test"
    assert h["x-forwarded-for"] == "10.0.0.9, 127.0.0.1"
    assert h["x-forwarded-proto"] == "http"


async def test_status_and_repeated_headers_come_back_as_the_replica_sent_them():
    rr = make_proxy()
    async with front(rr) as c:
        r = await c.get("/denied")
    assert r.status_code == 401
    assert r.headers.get_list("www-authenticate") == [
        'Bearer resource_metadata="x"',
        'DPoP algs="ES256"',
    ]
    assert rr.snapshot()["upstreams"][0]["statuses"] == {"401": 1}


async def test_an_event_stream_passes_through():
    rr = make_proxy()
    async with front(rr) as c:
        r = await c.get("/stream")
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.text == "data: a-0\n\ndata: a-1\n\ndata: a-2\n\n"


class _GatedStream(httpx.AsyncByteStream):
    """An upstream body that holds its second event until the first one has left the proxy."""

    def __init__(self, first_forwarded: asyncio.Event) -> None:
        self.first_forwarded = first_forwarded

    async def __aiter__(self):
        yield b"data: 0\n\n"
        await asyncio.wait_for(self.first_forwarded.wait(), timeout=5)
        yield b"data: 1\n\n"


async def test_an_event_stream_is_forwarded_as_it_arrives_not_when_it_ends():
    """A progress event must reach the client while the call is still running: the upstream
    here does not finish until the proxy has passed its first event on."""
    first_forwarded = asyncio.Event()

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_GatedStream(first_forwarded),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    rr = RoundRobinProxy(UPSTREAMS[:1], client=client)
    sent: list[bytes] = []

    body_read = False

    async def receive():
        nonlocal body_read
        if body_read:
            await asyncio.Event().wait()  # the client stays connected
        body_read = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            sent.append(message["body"])
            first_forwarded.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"front.test")],
        "client": ("127.0.0.1", 1),
        "server": ("front.test", 80),
    }
    await rr(scope, receive, send)
    await client.aclose()
    assert sent == [b"data: 0\n\n", b"data: 1\n\n"]


class _Body(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"ok"


async def test_a_replys_hop_by_hop_headers_stay_on_the_upstream_connection():
    def upstream(request: httpx.Request) -> httpx.Response:
        headers = {"connection": "keep-alive", "keep-alive": "timeout=5", "x-kept": "yes"}
        return httpx.Response(200, headers=headers, stream=_Body())

    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    rr = RoundRobinProxy(UPSTREAMS[:1], client=client)
    async with front(rr) as c:
        r = await c.get("/")
    await client.aclose()
    assert r.text == "ok" and r.headers["x-kept"] == "yes"
    assert "keep-alive" not in r.headers and "connection" not in r.headers


async def test_a_dead_replica_is_a_502_and_is_not_retried():
    async def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    rr = RoundRobinProxy(
        UPSTREAMS,
        client=httpx.AsyncClient(
            mounts={
                UPSTREAMS[0]: httpx.MockTransport(refuse),
                UPSTREAMS[1]: httpx.ASGITransport(app=echo_app("b")),
            }
        ),
    )
    async with front(rr) as c:
        statuses = [(await c.post("/mcp", json={})).status_code for _ in range(4)]
        stats = (await c.get(STATS_PATH)).json()
    assert statuses == [502, 200, 502, 200]
    a, b = stats["upstreams"]
    assert (a["requests"], a["failures"], b["requests"], b["failures"]) == (2, 2, 2, 0)
    assert stats["requests"] == 4


async def test_the_stats_request_is_not_forwarded():
    rr = make_proxy()
    async with front(rr) as c:
        await c.get(STATS_PATH)
        await c.get(STATS_PATH)
    assert rr.snapshot()["requests"] == 0


async def test_a_body_over_the_cap_is_refused_and_takes_no_replicas_turn():
    """The proxy holds a body whole before forwarding it, so the cap bounds what one request
    can make it hold: a declared length over it, or a chunked body that grows past it."""
    mounts = {u: httpx.ASGITransport(app=echo_app(n)) for u, n in zip(UPSTREAMS, "ab", strict=True)}
    client = httpx.AsyncClient(mounts=mounts)
    rr = RoundRobinProxy(UPSTREAMS, client=client, max_body_bytes=16)

    async def chunked():
        for _ in range(5):
            yield b"x" * 5

    async with front(rr) as c:
        declared = await c.post("/mcp", content=b"x" * 17)
        streamed = await c.post("/mcp", content=chunked())
        at_cap = await c.post("/mcp", content=b"y" * 16)
    assert "content-length" not in streamed.request.headers
    assert declared.status_code == streamed.status_code == 413
    assert declared.json() == {"error": "request_too_large", "limit_bytes": 16}
    assert UPSTREAM_HEADER not in declared.headers
    assert at_cap.status_code == 200
    assert (at_cap.json()["upstream"], at_cap.json()["body"]) == ("a", "y" * 16)
    assert rr.snapshot()["requests"] == 1


async def test_the_default_cap_is_a_mebibyte():
    rr = RoundRobinProxy(UPSTREAMS)
    await rr.aclose()
    assert rr.max_body_bytes == DEFAULT_MAX_BODY_BYTES == 1024 * 1024


def test_upstream_urls_are_checked():
    assert parse_upstreams(["http://127.0.0.1:8431/ ", "https://b.test"]) == [
        "http://127.0.0.1:8431",
        "https://b.test",
    ]
    for bad in ([], ["127.0.0.1:8431"], ["ftp://a.test"], ["http://a.test?x=1"], ["http://"]):
        with pytest.raises(ConfigError):
            parse_upstreams(bad)
    with pytest.raises(ConfigError, match="twice"):
        parse_upstreams(["http://a.test", "http://a.test/"])


async def test_the_proxy_closes_only_a_client_it_made():
    given = httpx.AsyncClient()
    await RoundRobinProxy(UPSTREAMS, client=given).aclose()
    assert not given.is_closed
    await given.aclose()
    own = RoundRobinProxy(UPSTREAMS)
    await own.aclose()
    assert own.client.is_closed


def test_slop_proxy_serves_the_proxy_and_reports_its_counts(monkeypatch):
    import uvicorn
    from rich.console import Console

    monkeypatch.setattr(cli, "err", Console(stderr=True, width=250))
    runs = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: runs.append((app, kw)))
    res = invoke("proxy", "http://127.0.0.1:8431", "http://127.0.0.1:8432", "-p", "9001")
    assert res.exit_code == 0, res.output
    proxy, kw = runs[-1]
    assert isinstance(proxy, RoundRobinProxy)
    assert proxy.upstreams == ["http://127.0.0.1:8431", "http://127.0.0.1:8432"]
    assert kw == {"host": "127.0.0.1", "port": 9001, "log_level": "warning"}
    assert "over 2 upstreams" in res.stderr
    assert "http://127.0.0.1:8432: 0 requests, 0 failed" in res.stderr
    bad = invoke("proxy", "localhost:8431")
    assert isinstance(bad.exception, ConfigError)


def test_the_auth_dir_lives_in_the_data_dir(tmp_path):
    assert Settings(data_dir=tmp_path / "d").auth_dir == (tmp_path / "d" / "auth").resolve()


def test_the_key_files_never_land_in_the_checkout():
    ignored = (Path(__file__).resolve().parents[1] / ".gitignore").read_text()
    assert "data/" in ignored.split() or "/data/" in ignored.split()


# --- the pages --------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "docs" / "labs" / "10-mcp-search-docs.md"
GUIDE = ROOT / "docs" / "field-guide" / "tool-protocols.md"
PART_2 = "## Part 2: Remote MCP: Streamable HTTP transport and authorization with scoped, audience-bound tokens"


def between(text: str, start: str, end: str = "\n## ") -> str:
    return text.partition(start)[2].partition(end)[0]


def test_the_field_guide_section_covers_the_revision_and_the_checks():
    body = " ".join(
        between(GUIDE.read_text(), "\n## Remote MCP: Streamable HTTP and authorization\n").split()
    )
    assert len(body.split()) >= 1200
    for term in (
        "2026-07-28",
        "Mcp-Session-Id",
        "Mcp-Name",
        "-32020",
        "input_required",
        "RFC 9728",
        "RFC 8707",
        "RFC 9207",
        "insufficient_scope",
        "resource_metadata",
        "confused-deputy",
        "Origin",
        "stateless_http",
        "host_origin_protection",
        "src/slop_academy/issuer.py:LocalIssuer",
        "src/slop_academy/proxy.py:RoundRobinProxy",
    ):
        assert term in body, term


def test_the_lab_part_keeps_the_layout_and_names_what_exists():
    text = LAB.read_text()
    part = text.partition(PART_2)[2].partition("\n---\n")[0]
    headings = [h for h in part.splitlines() if h.startswith("### ")]
    assert headings == [
        "### Goal",
        "### Background",
        "### Where to work",
        "### Extension points that exist",
        "### Hints",
        "### Measurement",
        "### Stretch goal",
        "### Checkpoint questions",
    ]
    numbers = re.findall(r"^(\d+)\. ", between(part, "### Checkpoint questions\n", "\n#"), re.M)
    assert numbers == ["1", "2", "3"]
    flat = " ".join(part.split())
    for name in ("LocalIssuer", "RoundRobinProxy", "Settings.auth_dir", "make qdrant-up"):
        assert name in flat, name
    assert "## Time and requirements" in text


def test_the_hints_point_at_the_check_order_and_session_binding():
    """Two holes a server that passes every other row can still have: a replica that reads (and
    holds) the whole body before the token check, and a session another principal's valid
    token can use."""
    part = LAB.read_text().partition(PART_2)[2]
    hints = " ".join(between(part, "### Hints\n", "\n### ").split())
    assert "the token is checked before the body is read" in hints
    assert "the most one request can make it hold" in hints
    # The proxy has a cap of its own, so a large body sent through it never reaches a replica.
    assert "to a replica directly: `./slop proxy` refuses a body over 1 MiB itself" in hints
    assert "A session belongs to the principal that opened it" in hints
    assert "another principal opened" in hints


def test_the_token_flags_the_pages_use_exist():
    flags = {p.opts[0] for p in get_command(app).commands["token"].params if p.opts}
    for page in (LAB, GUIDE, ROOT / "docs" / "cli.md"):
        used = set(re.findall(r"slop token[^`\n]*", page.read_text()))
        named = {f for u in used for f in re.findall(r"(--[a-z-]+)", u)}
        assert named <= flags | {"--help", "-a", "-s"}, (page.name, named - flags)


def test_master_neither_verifies_tokens_nor_serves_mcp():
    """The issuer signs and the proxy forwards; validating a token, publishing resource
    metadata and serving MCP over HTTP are the lab's work, so none of it is in `src/`."""
    source = "\n".join(p.read_text() for p in (ROOT / "src").rglob("*.py"))
    for name in ("jwt.decode", "oauth-protected-resource", "FastMCP", "insufficient_scope"):
        assert name not in source, name
