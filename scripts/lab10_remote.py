"""Lab 10 part 2: measure search_docs over Streamable HTTP with scoped tokens and two replicas.

Needs a Qdrant server with the corpus ingested (`make qdrant-up`, `SLOP_QDRANT_URL`, `slop
ingest`) and the issuer's key pair (`slop token --public-key`). Starts its own replicas
(`slop mcp --http`) on ports 8431 and 8432 and `slop proxy` on 8430, and writes three tables
as JSON:

1. parity and latency: every golden question through the in-process retriever (guarded, as the
   native tools see it), the server in memory, over stdio, over HTTP to one replica and over
   HTTP through the proxy; plus the cost of verifying one token;
2. rejections: each kind of bad request, sent through the proxy, refused n of n, with the
   status and the challenge, then the good token, and the replicas' search counters;
3. sessions: a handshake-era session opened on each replica, then called with another
   principal's valid token, an unknown session id and the opener's own token (direct to the
   replica, since round robin would scatter a session's requests);
4. replicas: client era (modern, handshake) by server mode (stateful, stateless).

    uv run python scripts/lab10_remote.py --out lab10-remote.json
    uv run python scripts/lab10_remote.py --out lab10-remote.json --parts rejections,sessions
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
from fastmcp import Client
from fastmcp.client.transports import StdioTransport, StreamableHttpTransport
from joserfc.jwk import KeySet

from slop_academy.config import get_settings
from slop_academy.evals.datasets import load_dataset
from slop_academy.issuer import JWKS_FILE, LocalIssuer
from slop_academy.mcp_http import MAX_BODY_BYTES, STATS_PATH, TokenVerifier
from slop_academy.mcp_server import CHECK_TOOL_NAME, TOOL_NAME, build_server
from slop_academy.runtime import build_runtime

PROXY = "http://127.0.0.1:8430"
REPLICAS = ["http://127.0.0.1:8431", "http://127.0.0.1:8432"]
RESOURCE = PROXY + "/mcp"
SLOP = str(Path(sys.executable).with_name("slop"))
VERSION = "2026-07-28"
HANDSHAKE_VERSION = "2025-11-25"
PARTS = ("parity", "rejections", "sessions", "replicas")


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))]


def timing(ms: list[float]) -> dict:
    return {"median_ms": round(statistics.median(ms), 1), "p95_ms": round(pct(ms, 0.95), 1)}


def wait_up(url: str, timeout_s: float = 120) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            httpx.get(url, timeout=2)
            return
        except httpx.HTTPError:
            time.sleep(0.5)
    raise RuntimeError(f"{url} did not come up")


class Fleet:
    """Two replicas and the proxy, as subprocesses."""

    def __init__(self, stateless: bool) -> None:
        self.procs = []
        for url in REPLICAS:
            port = url.rsplit(":", 1)[1]
            cmd = [SLOP, "mcp", "--http", "--port", port, "--resource", RESOURCE]
            if stateless:
                cmd.append("--stateless")
            self.procs.append(subprocess.Popen(cmd, stderr=subprocess.DEVNULL))
        for url in REPLICAS:
            wait_up(url + STATS_PATH)
        self.procs.append(subprocess.Popen([SLOP, "proxy", *REPLICAS], stderr=subprocess.DEVNULL))
        wait_up(PROXY + "/_proxy/stats")

    def counters(self) -> dict:
        return {
            "proxy": httpx.get(PROXY + "/_proxy/stats").json(),
            "replicas": {u: httpx.get(u + STATS_PATH).json() for u in REPLICAS},
        }

    def stop(self) -> None:
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            p.wait(timeout=30)


async def rankings(client: Client, questions) -> tuple[dict, list[float]]:
    out, ms = {}, []
    async with client:
        await client.call_tool(TOOL_NAME, {"query": "warm-up query about tool calling"})
        for cid, q in questions:
            t0 = time.perf_counter()
            r = await client.call_tool(TOOL_NAME, {"query": q})
            ms.append((time.perf_counter() - t0) * 1000)
            out[cid] = [h["chunk"]["id"] for h in r.structured_content["hits"]]
    return out, ms


def http_client(url: str, token: str, mode: str = "auto") -> Client:
    transport = StreamableHttpTransport(url, headers={"Authorization": f"Bearer {token}"})
    return Client(transport, mode=mode, timeout=60)


def parity(rt, issuer: LocalIssuer, questions, limit: int | None) -> dict:
    questions = questions[:limit] if limit else questions
    token = issuer.mint(audience=RESOURCE, scopes=["docs:search"], ttl_s=3600).token
    native, ms = {}, []
    rt.retriever.search("warm-up query about tool calling")
    for cid, q in questions:
        t0 = time.perf_counter()
        kept, _ = rt.guardrails.check_context(rt.retriever.search(q))
        ms.append((time.perf_counter() - t0) * 1000)
        native[cid] = [h.chunk.id for h in kept]
    rows = [{"path": "retriever in the process (guarded)", "match": len(native), **timing(ms)}]
    env = dict(os.environ)
    paths = [
        ("server in memory", lambda: Client(build_server(rt))),
        ("server over stdio", lambda: Client(StdioTransport(SLOP, ["mcp"], env=env))),
        ("HTTP, one replica", lambda: http_client(REPLICAS[0] + "/mcp", token)),
        ("HTTP through the proxy", lambda: http_client(RESOURCE, token)),
    ]
    differing: dict[str, list[str]] = {}
    for name, make in paths:
        got, ms = asyncio.run(rankings(make(), questions))
        diff = [cid for cid in native if got.get(cid) != native[cid]]
        differing[name] = diff
        rows.append({"path": name, "match": len(native) - len(diff), **timing(ms)})
        print(name, rows[-1], flush=True)
    keys = KeySet.import_key_set(issuer.jwks())
    verifier = TokenVerifier(keys, issuer=issuer.issuer, audience=RESOURCE)
    n = 3000
    t0 = time.perf_counter()
    for _ in range(n):
        assert verifier.verify(token).ok
    verify_ms = (time.perf_counter() - t0) * 1000 / n
    return {
        "questions": len(questions),
        "rows": rows,
        "differing": differing,
        "verify_ms": round(verify_ms, 3),
    }


def call_body(tool: str = TOOL_NAME, query: str = "what is MCP") -> dict:
    meta = {
        "io.modelcontextprotocol/protocolVersion": VERSION,
        "io.modelcontextprotocol/clientInfo": {"name": "lab10", "version": "0"},
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": {"query": query}, "_meta": meta},
    }


def rejections(issuer: LocalIssuer, fleet: Fleet, n: int) -> dict:
    def mint(**kw):
        args = {"audience": RESOURCE, "scopes": ["docs:search"]} | kw
        return issuer.mint(**args).token

    rows = [
        ("no token", lambda: None, {}),
        ("not a JWT", lambda: "not-a-jwt", {}),
        ("untrusted key", lambda: mint(untrusted_key=True), {}),
        ("wrong issuer", lambda: mint(issuer="https://other-issuer.example"), {}),
        ("no audience", lambda: mint(audience=None), {}),
        ("another server's audience", lambda: mint(audience="http://127.0.0.1:9000/mcp"), {}),
        ("a replica's own URL as audience", lambda: mint(audience=REPLICAS[0] + "/mcp"), {}),
        ("expired", lambda: mint(expired=True), {}),
        ("no scope", lambda: mint(scopes=[]), {}),
        ("another tool's scope", lambda: mint(scopes=["guard:check"]), {}),
        ("foreign Origin", lambda: mint(), {"Origin": "http://evil.example"}),
        ("Mcp-Name disagrees with the body", lambda: mint(), {"Mcp-Name": CHECK_TOOL_NAME}),
        ("body over the cap", lambda: mint(), {}),
    ]
    oversized = json.dumps(call_body(query="x" * (MAX_BODY_BYTES + 1)))
    before = fleet.counters()
    table = []
    with httpx.Client(timeout=30) as http:
        for label, make, extra in [*rows, ("good token", lambda: mint(), {})]:
            statuses, challenges, upstreams, errors = {}, set(), {}, set()
            for _ in range(n):
                headers = {
                    "Accept": "application/json, text/event-stream",
                    "Content-Type": "application/json",
                    "MCP-Protocol-Version": VERSION,
                    "Mcp-Method": "tools/call",
                    "Mcp-Name": TOOL_NAME,
                }
                token = make()
                if token is not None:
                    headers["Authorization"] = f"Bearer {token}"
                headers.update(extra)
                body = oversized if label == "body over the cap" else json.dumps(call_body())
                r = http.post(RESOURCE, content=body, headers=headers)
                statuses[r.status_code] = statuses.get(r.status_code, 0) + 1
                up = r.headers.get("x-upstream", "?")
                upstreams[up] = upstreams.get(up, 0) + 1
                c = r.headers.get("www-authenticate", "")
                challenges.add(c.split(", resource_metadata")[0] if c else "")
                if r.status_code == 400:
                    errors.add(r.json().get("error", {}).get("code"))
                if r.status_code == 200:
                    is_error = r.json().get("result", {}).get("isError")
                    errors.add("isError" if is_error else "ok")
            table.append(
                {
                    "row": label,
                    "statuses": statuses,
                    "challenge": sorted(challenges),
                    "per_replica": upstreams,
                    "detail": sorted(map(str, errors)),
                }
            )
            print(table[-1], flush=True)
    after = fleet.counters()
    searches = {
        u: after["replicas"][u]["searches"] - before["replicas"][u]["searches"] for u in REPLICAS
    }
    return {
        "n": n,
        "rows": table,
        "searches_during_table": searches,
        "replica_counters": after["replicas"],
    }


def sessions(issuer: LocalIssuer, fleet: Fleet, n: int) -> dict:
    """Session binding on stateful replicas, sent to each replica directly."""
    alice = issuer.mint(audience=RESOURCE, scopes=["docs:search"], subject="alice").token
    others = {
        "another subject's token": issuer.mint(
            audience=RESOURCE, scopes=["docs:search"], subject="bob"
        ).token,
        "another client's token": issuer.mint(
            audience=RESOURCE, scopes=["docs:search"], subject="alice", client_id="other-client"
        ).token,
    }
    base = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": TOOL_NAME, "arguments": {"query": "what is MCP"}},
    }
    init = {
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {
            "protocolVersion": HANDSHAKE_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "lab10", "version": "0"},
        },
    }
    rows = {label: {} for label in [*others, "unknown session id", "the opener's own token"]}
    before = fleet.counters()
    with httpx.Client(timeout=30) as http:
        for replica in REPLICAS:
            url = replica + "/mcp"
            auth = {"Authorization": f"Bearer {alice}"}
            r = http.post(url, content=json.dumps(init), headers=base | auth)
            sid = r.headers["mcp-session-id"]
            in_session = {"Mcp-Session-Id": sid, "MCP-Protocol-Version": HANDSHAKE_VERSION}
            note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
            http.post(url, content=json.dumps(note), headers=base | auth | in_session)
            tokens = {**others, "unknown session id": alice, "the opener's own token": alice}
            for label, token in tokens.items():
                headers = base | in_session | {"Authorization": f"Bearer {token}"}
                if label == "unknown session id":
                    headers["Mcp-Session-Id"] = "0" * 32
                for _ in range(n // len(REPLICAS)):
                    r = http.post(url, content=json.dumps(call), headers=headers)
                    rows[label][r.status_code] = rows[label].get(r.status_code, 0) + 1
    after = fleet.counters()
    searches = {
        u: after["replicas"][u]["searches"] - before["replicas"][u]["searches"] for u in REPLICAS
    }
    out = {"n": n, "rows": [{"row": k, "statuses": v} for k, v in rows.items()]}
    out["searches"] = searches
    print(out, flush=True)
    return out


async def era_run(token: str, mode: str, n: int) -> dict:
    ok, errors = 0, {}
    client = None
    for _ in range(n):
        try:
            if client is None:
                client = http_client(RESOURCE, token, mode)
                await client.__aenter__()
            r = await client.call_tool(TOOL_NAME, {"query": "how does MCP authorization work"})
            if r.structured_content and r.structured_content.get("hits"):
                ok += 1
        except Exception as exc:  # every failure is a data point
            key = f"{type(exc).__name__}: {str(exc)[:120]}"
            errors[key] = errors.get(key, 0) + 1
            if client is not None:
                with contextlib.suppress(Exception):
                    await client.__aexit__(None, None, None)
            client = None
    if client is not None:
        with contextlib.suppress(Exception):
            await client.__aexit__(None, None, None)
    return {"succeeded": ok, "attempts": n, "errors": errors}


def replicas(issuer: LocalIssuer, n: int) -> list[dict]:
    token = issuer.mint(audience=RESOURCE, scopes=["docs:search"], ttl_s=3600).token
    cells = []
    for stateless in (False, True):
        fleet = Fleet(stateless)
        try:
            for era, mode in (("modern", "auto"), ("handshake", "legacy")):
                before = fleet.counters()
                result = asyncio.run(era_run(token, mode, n))
                after = fleet.counters()
                proxy = {
                    row["url"]: row["requests"]
                    - next(
                        b["requests"]
                        for b in before["proxy"]["upstreams"]
                        if b["url"] == row["url"]
                    )
                    for row in after["proxy"]["upstreams"]
                }
                searches = {
                    u: after["replicas"][u]["searches"] - before["replicas"][u]["searches"]
                    for u in REPLICAS
                }
                cell = {
                    "server": "stateless" if stateless else "stateful",
                    "client": era,
                    **result,
                    "requests_per_replica": proxy,
                    "searches_per_replica": searches,
                    "statuses": {
                        row["url"]: row["statuses"] for row in after["proxy"]["upstreams"]
                    },
                }
                cells.append(cell)
                print(cell, flush=True)
        finally:
            fleet.stop()
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="Only the first N golden questions.")
    ap.add_argument("--reject-n", type=int, default=20)
    ap.add_argument("--replica-n", type=int, default=50)
    ap.add_argument(
        "--parts", default=",".join(PARTS), help=f"Comma-separated, from {', '.join(PARTS)}."
    )
    args = ap.parse_args()
    parts = set(args.parts.split(","))
    if parts - set(PARTS):
        ap.error(f"unknown parts: {', '.join(sorted(parts - set(PARTS)))}")
    s = get_settings()
    if not s.qdrant_url:
        print("set SLOP_QDRANT_URL: two replicas need the Qdrant server", file=sys.stderr)
        return 2
    issuer, _ = LocalIssuer.load_or_create(s.auth_dir)
    assert (s.auth_dir / JWKS_FILE).exists()
    questions = [(c.id, c.question) for c in load_dataset("golden").cases]
    out: dict = {}
    if parts & {"parity", "rejections", "sessions"}:
        fleet = Fleet(stateless=False)
        try:
            if "parity" in parts:
                with build_runtime(s) as rt:
                    out["parity"] = parity(rt, issuer, questions, args.limit)
            if "rejections" in parts:
                out["rejections"] = rejections(issuer, fleet, args.reject_n)
            if "sessions" in parts:
                out["sessions"] = sessions(issuer, fleet, args.reject_n)
        finally:
            fleet.stop()
    if "replicas" in parts:
        out["replicas"] = replicas(issuer, args.replica_n)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
