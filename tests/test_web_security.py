"""The web app refuses other sites: unknown Host headers, cross-site posts, off-site redirects."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from slop_academy.config import Settings
from slop_academy.web.app import create_app
from slop_academy.web.jobs import JobManager
from slop_academy.web.security import allowed_hosts, safe_next, same_origin

LAB = "/curriculum#lab-01"


@pytest.mark.parametrize(
    "url",
    [
        "/docs/labs/01-tune-chunking-and-recall.md",
        "/curriculum#lab-02",
        "/evals/run-1?case=3",
        "/",
    ],
)
def test_safe_next_keeps_local_paths(url):
    assert safe_next(url, LAB) == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        "//example.com/",
        "///example.com/",
        "/\\example.com",
        "\\\\example.com",
        "/\t/example.com",
        "/\n/example.com",
        "/x\x00",
        "/x\x7f",
        "https://example.com/",
        "http:/example.com",
        "javascript:alert(1)",
        "example.com/path",
        "docs/labs/01.md",
        "?next=/",
        "#lab-01",
    ],
)
def test_safe_next_refuses_everything_else(url):
    assert safe_next(url, LAB) == LAB


def test_same_origin_compares_host_and_port():
    assert same_origin("http://127.0.0.1:8420", "127.0.0.1:8420")
    assert same_origin("http://LOCALHOST:8420/curriculum?x=1", "localhost:8420")
    assert same_origin("https://slop.example", "slop.example")
    assert not same_origin("http://127.0.0.1:9999", "127.0.0.1:8420")
    assert not same_origin("http://evil.example", "127.0.0.1:8420")
    assert not same_origin("null", "127.0.0.1:8420")
    assert not same_origin("file:///home/user/x.html", "127.0.0.1:8420")
    assert not same_origin("http://127.0.0.1:8420", "")


def test_allowed_hosts_cover_loopback_the_bind_host_and_extras():
    s = Settings(web_host="slop.lan", web_allowed_hosts=" box.example , Other.Example")
    assert allowed_hosts(s) == [
        "localhost",
        "127.0.0.1",
        "slop.lan",
        "box.example",
        "other.example",
    ]
    assert allowed_hosts(Settings(web_host="0.0.0.0", web_allowed_hosts="")) == [
        "localhost",
        "127.0.0.1",
    ]


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, JobManager(timeout_s=5))) as c:
        yield c


def test_status_form_redirect_stays_on_site(client):
    for bad in ("//example.com/", "/\\example.com", "https://example.com/", "/\t/example.com"):
        res = client.post(
            "/curriculum/labs/1/status",
            data={"status": "attempted", "next": bad},
            follow_redirects=False,
        )
        assert res.status_code == 303
        assert res.headers["location"] == LAB, bad


POSTS = [
    ("post", "/curriculum/labs/1/status", {"data": {"status": "done"}}),
    ("put", "/api/curriculum/labs/1", {"json": {"status": "done"}}),
    ("post", "/api/ask", {"json": {"question": "What is RAG?"}}),
    ("post", "/api/compare", {"json": {"question": "What is RAG?"}}),
    ("post", "/api/screener/sessions", {"json": {}}),
    ("post", "/api/jobs/nope/cancel", {}),
]


@pytest.mark.parametrize(("method", "path", "body"), POSTS)
@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "http://evil.example"},
        {"Origin": "null"},
        {"Origin": "http://testserver:8421"},
        {"Referer": "http://evil.example/page.html"},
        # Origin wins over a forged-looking same-site Referer
        {"Origin": "http://evil.example", "Referer": "http://testserver/"},
    ],
)
def test_cross_site_writes_are_refused(client, settings, method, path, body, headers):
    res = getattr(client, method)(path, headers=headers, **body)
    assert res.status_code == 403
    assert "cross-site request refused" in res.text
    if path.startswith("/api/"):
        assert res.json()["error"].startswith("cross-site request refused")
    # nothing was written
    assert client.get("/api/curriculum").json()["counts"]["done"] == 0


def test_same_site_writes_pass(client):
    for headers in (
        {"Origin": "http://testserver"},
        {"Referer": "http://testserver/docs/labs/01-tune-chunking-and-recall.md"},
        {},  # not a browser: no Origin and no Referer
    ):
        res = client.put("/api/curriculum/labs/1", json={"status": "done"}, headers=headers)
        assert res.status_code == 200, headers


def test_reads_ignore_the_origin(client):
    res = client.get("/api/curriculum", headers={"Origin": "http://evil.example"})
    assert res.status_code == 200


def test_unknown_hosts_are_refused(settings):
    app = create_app(settings, JobManager(timeout_s=5))
    with TestClient(app, base_url="http://rebound.example:8420") as c:
        assert c.get("/curriculum").status_code == 400
        assert c.get("/api/curriculum").status_code == 400
    for host in ("http://127.0.0.1:8420", "http://localhost:8420"):
        with TestClient(app, base_url=host) as c:
            assert c.get("/api/curriculum").status_code == 200, host
            res = c.put("/api/curriculum/labs/2", json={"status": "done"}, headers={"Origin": host})
            assert res.status_code == 200, host
