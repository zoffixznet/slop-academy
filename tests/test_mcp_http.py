"""`search_docs` over Streamable HTTP as an OAuth resource server: one test per row of lab
10's rejection table, the good token, the metadata document, the per-tool scopes and the check
inside the protocol. Everything runs in-process (Starlette's TestClient runs the app's
lifespan); tokens come from an in-memory `LocalIssuer`."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastmcp import Client
from joserfc.jwk import KeySet
from starlette.testclient import TestClient

from slop_academy.issuer import LocalIssuer
from slop_academy.mcp_http import (
    MAX_BODY_BYTES,
    HttpConfig,
    TokenVerifier,
    build_http_app,
    default_hosts,
    required_scopes,
)
from slop_academy.mcp_server import (
    CHECK_TOOL_NAME,
    SCOPES_META_KEY,
    TOOL_NAME,
    TOOL_SCOPES,
    ServerStats,
    build_server,
)

RESOURCE = "http://127.0.0.1:8430/mcp"
REPLICA = "http://127.0.0.1:8431/mcp"
HOST = "127.0.0.1:8431"
VERSION = "2026-07-28"
META = {
    "io.modelcontextprotocol/protocolVersion": VERSION,
    "io.modelcontextprotocol/clientInfo": {"name": "test", "version": "0"},
    "io.modelcontextprotocol/clientCapabilities": {},
}


@pytest.fixture
def issuer() -> LocalIssuer:
    return LocalIssuer.generate()


@pytest.fixture
def served(runtime, issuer):
    stats = ServerStats()
    config = HttpConfig(resource=RESOURCE, allowed_hosts=default_hosts("127.0.0.1", 8431, RESOURCE))
    app = build_http_app(runtime, config, KeySet.import_key_set(issuer.jwks()), stats)
    with TestClient(app, base_url=f"http://{HOST}") as client:
        yield client, stats


def call_body(tool: str = TOOL_NAME, query: str = "output validators") -> dict:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": {"query": query}, "_meta": META},
    }


def post(client, body: dict, token: str | None, **extra_headers):
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": VERSION,
        "Mcp-Method": body["method"],
    }
    if body["method"] == "tools/call":
        headers["Mcp-Name"] = body["params"]["name"]
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    headers.update(extra_headers)
    return client.post("/mcp", content=json.dumps(body), headers=headers)


def good(local, **kw):
    args = {"audience": RESOURCE, "scopes": ["docs:search"]} | kw
    return local.mint(**args).token


def challenge(response) -> str:
    return response.headers.get("www-authenticate", "")


def test_a_good_token_reaches_the_retriever(served, issuer, runtime):
    client, stats = served
    r = post(client, call_body(), good(issuer))
    assert r.status_code == 200
    result = r.json()["result"]
    assert not result.get("isError")
    ids = [h["chunk"]["id"] for h in result["structuredContent"]["hits"]]
    kept, _ = runtime.guardrails.check_context(runtime.retriever.search("output validators"))
    assert ids == [h.chunk.id for h in kept]
    assert stats.searches == 1


def test_no_token_is_a_401_that_points_at_the_metadata(served):
    client, stats = served
    r = post(client, call_body(), None)
    assert r.status_code == 401
    c = challenge(r)
    assert c.startswith("Bearer ")
    assert "error=" not in c
    assert 'resource_metadata="http://127.0.0.1:8430/.well-known/oauth-protected-resource/mcp"' in c
    assert 'scope="docs:search"' in c
    assert stats.searches == 0


@pytest.mark.parametrize(
    ("row", "mint", "check"),
    [
        ("not a JWT", lambda i: "not-a-jwt", "malformed"),
        ("untrusted key", lambda i: good(i, untrusted_key=True), "signature"),
        ("wrong issuer", lambda i: good(i, issuer="https://other-issuer.example"), "issuer"),
        ("no audience", lambda i: good(i, audience=None), "audience"),
        ("another server", lambda i: good(i, audience="http://127.0.0.1:9000/mcp"), "audience"),
        ("a replica's own URL", lambda i: good(i, audience=REPLICA), "audience"),
        ("expired", lambda i: good(i, expired=True), "expired"),
    ],
)
def test_each_bad_token_is_a_401_invalid_token(served, issuer, row, mint, check):
    client, stats = served
    r = post(client, call_body(), mint(issuer))
    assert r.status_code == 401, row
    assert 'error="invalid_token"' in challenge(r)
    assert "resource_metadata=" in challenge(r)
    assert stats.refused == {check: 1}
    assert stats.searches == 0


@pytest.mark.parametrize("scopes", [[], ["guard:check"]], ids=["no scope", "another tool's"])
def test_a_token_without_the_tools_scope_is_a_403_naming_it(served, issuer, scopes):
    client, stats = served
    r = post(client, call_body(), good(issuer, scopes=scopes))
    assert r.status_code == 403
    c = challenge(r)
    assert 'error="insufficient_scope"' in c and 'scope="docs:search"' in c
    assert "resource_metadata=" in c
    assert stats.refused == {"scope": 1}
    assert stats.searches == 0


def test_each_tool_needs_its_own_scope_not_any_scope(served, issuer):
    client, _ = served
    token = good(issuer, scopes=["guard:check"])
    assert post(client, call_body(CHECK_TOOL_NAME), token).status_code == 200
    assert post(client, call_body(TOOL_NAME), token).status_code == 403


def test_listing_needs_a_valid_token_but_no_scope(served, issuer):
    client, _ = served
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": META}}
    assert post(client, body, None).status_code == 401
    r = post(client, body, good(issuer, scopes=[]))
    assert r.status_code == 200
    assert {t["name"] for t in r.json()["result"]["tools"]} == set(TOOL_SCOPES)


def test_a_foreign_origin_is_refused_and_no_origin_is_not(served, issuer):
    client, stats = served
    r = post(client, call_body(), good(issuer), Origin="http://evil.example")
    assert r.status_code == 403
    assert stats.refused == {"origin": 1}
    assert post(client, call_body(), good(issuer)).status_code == 200


def test_a_foreign_host_is_misdirected(served, issuer):
    client, stats = served
    r = post(client, call_body(), good(issuer), Host="rebound.example:8431")
    assert r.status_code == 421
    assert stats.searches == 0


def test_a_name_header_that_disagrees_with_the_body_is_refused(served, issuer):
    client, stats = served
    r = post(client, call_body(), good(issuer), **{"Mcp-Name": CHECK_TOOL_NAME})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == -32020
    assert stats.searches == 0


def test_the_scope_comes_from_the_body_not_the_header(issuer):
    # a handshake-era request carries no Mcp-Name; a lying header must not pick the scope
    assert required_scopes(json.dumps(call_body()).encode()) == {"docs:search"}
    batch = [call_body(TOOL_NAME), call_body(CHECK_TOOL_NAME)]
    assert required_scopes(json.dumps(batch).encode()) == {"docs:search", "guard:check"}
    assert required_scopes(b"not json") == frozenset()


def test_the_metadata_document(served):
    client, _ = served
    r = client.get("/.well-known/oauth-protected-resource/mcp")
    assert r.status_code == 200
    doc = r.json()
    assert doc["resource"] == RESOURCE
    assert doc["authorization_servers"] == ["https://issuer.slop.localhost"]
    assert doc["scopes_supported"] == sorted(set(TOOL_SCOPES.values()))


def test_every_tool_declares_the_scope_the_guard_enforces(runtime):
    async def go():
        async with Client(build_server(runtime)) as c:
            return await c.list_tools()

    tools = asyncio.run(go())
    assert {t.name: t.meta[SCOPES_META_KEY] for t in tools} == {
        n: [s] for n, s in TOOL_SCOPES.items()
    }


def test_the_check_inside_the_protocol_holds_without_the_guard(runtime, issuer):
    # the MCP app on its own, as if a request slipped past the guard: no claims, no tool call
    config = HttpConfig(resource=RESOURCE)
    guard = build_http_app(runtime, config, KeySet.import_key_set(issuer.jwks()))
    stats_before = guard.stats.searches
    with TestClient(guard.app, base_url=f"http://{HOST}") as client:
        r = post(client, call_body(), None)
    assert r.status_code == 200
    result = r.json()["result"]
    assert result["isError"] is True
    assert "insufficient scope" in result["content"][0]["text"]
    assert guard.stats.searches == stats_before


def test_the_verifier_pins_the_algorithm_and_allows_only_a_small_leeway(issuer):
    keys = KeySet.import_key_set(issuer.jwks())
    v = TokenVerifier(keys, issuer=issuer.issuer, audience=RESOURCE, leeway_s=60)
    minted = issuer.mint(audience=RESOURCE, ttl_s=300)
    exp = minted.claims["exp"]
    assert v.verify(minted.token, now=exp + 59).ok
    assert v.verify(minted.token, now=exp + 61).failed == "expired"
    unsigned = minted.token.rsplit(".", 1)[0] + "."
    header = '{"alg":"none"}'
    import base64

    none_alg = base64.urlsafe_b64encode(header.encode()).rstrip(b"=").decode()
    forged = none_alg + "." + unsigned.split(".")[1] + "."
    assert v.verify(forged).failed == "malformed"


def test_the_verifier_wants_an_access_token_that_is_already_valid(issuer):
    """A correctly signed JWT of another kind (an ID token, say) is not an access token, and
    a token dated in the future is not valid yet, leeway aside."""
    from joserfc import jwt

    verifier = TokenVerifier(
        KeySet.import_key_set(issuer.jwks()), issuer=issuer.issuer, audience=RESOURCE, leeway_s=30
    )
    minted = issuer.mint(audience=RESOURCE, scopes=["docs:search"])
    assert verifier.verify(minted.token).ok
    for typ in ("JWT", None):
        header = {k: v for k, v in {**minted.header, "typ": typ}.items() if v is not None}
        other_kind = jwt.encode(header, minted.claims, issuer.key)
        assert verifier.verify(other_kind).failed == "type"
    now = minted.claims["iat"]
    early = jwt.encode(minted.header, {**minted.claims, "nbf": now + 120}, issuer.key)
    assert verifier.verify(early, now=now).failed == "not_yet_valid"
    assert verifier.verify(early, now=now + 91).ok


def test_the_resource_uri_must_name_the_endpoint():
    from slop_academy.errors import ConfigError

    with pytest.raises(ConfigError):
        HttpConfig(resource="http://127.0.0.1:8430")
    with pytest.raises(ConfigError):
        HttpConfig(resource="127.0.0.1:8430/mcp")


def test_a_body_over_the_cap_is_413_but_only_for_a_valid_token(served, issuer):
    client, stats = served
    big = call_body(query="x" * (MAX_BODY_BYTES + 1))
    assert post(client, big, None).status_code == 401
    assert post(client, big, "not-a-jwt").status_code == 401
    r = post(client, big, good(issuer))
    assert r.status_code == 413
    assert stats.refused == {"no_token": 1, "malformed": 1, "too_large": 1}
    assert stats.searches == 0


def _scope(headers: dict[str, str], method: str = "POST", path: str = "/mcp") -> dict:
    return {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "state": {},
    }


def _drive(guard, scope: dict, messages: list[dict]) -> tuple[int, int]:
    """Run the guard on one request; the status it answered and how many body messages it
    asked for."""
    reads = 0
    sent: list[dict] = []

    async def receive():
        nonlocal reads
        reads += 1
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(guard(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    return status, reads


def test_the_body_is_not_read_before_the_token_holds(runtime, issuer):
    guard = build_http_app(
        runtime, HttpConfig(resource=RESOURCE), KeySet.import_key_set(issuer.jwks())
    )
    endless = [{"type": "http.request", "body": b"x" * 65536, "more_body": True}] * 64
    for headers in ({}, {"Authorization": "Bearer not-a-jwt"}):
        status, reads = _drive(guard, _scope(headers), list(endless))
        assert (status, reads) == (401, 0)
    token = {"Authorization": f"Bearer {good(issuer)}"}
    status, reads = _drive(guard, _scope(token | {"Content-Length": str(10**9)}), list(endless))
    assert (status, reads) == (413, 0)
    # no declared length: reading stops at the first chunk past the cap, not at the end
    status, reads = _drive(guard, _scope(token), list(endless))
    assert status == 413
    assert reads == MAX_BODY_BYTES // 65536 + 1


def _handshake(client, token: str) -> str:
    """Open a handshake-era session (protocol 2025-11-25) and return its id."""
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    init = {
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    r = client.post("/mcp", content=json.dumps(init), headers=headers)
    assert r.status_code == 200, r.text
    session = r.headers["mcp-session-id"]
    note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    headers |= {"Mcp-Session-Id": session, "MCP-Protocol-Version": "2025-11-25"}
    assert client.post("/mcp", content=json.dumps(note), headers=headers).status_code == 202
    return session


def test_a_session_answers_only_the_principal_that_opened_it(served, issuer):
    client, stats = served
    alice = good(issuer, subject="alice", client_id="client-a")
    session = _handshake(client, alice)
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": TOOL_NAME, "arguments": {"query": "output validators"}},
    }
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "Mcp-Session-Id": session,
        "MCP-Protocol-Version": "2025-11-25",
    }

    def as_(token):
        h = headers | {"Authorization": f"Bearer {token}"}
        return client.post("/mcp", content=json.dumps(call), headers=h)

    # a valid token with the right scope, for another principal, cannot ride the session
    for other in (
        good(issuer, subject="bob", client_id="client-a"),
        good(issuer, subject="alice", client_id="client-b"),
    ):
        r = as_(other)
        assert r.status_code == 404
        assert r.json()["error"]["message"] == "Session not found"
    assert stats.searches == 0
    assert as_(alice).status_code == 200
    assert stats.searches == 1
