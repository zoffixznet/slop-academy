"""A browsing tool on headless Chromium, with its policies enforced in the tool.

Three policies, applied to every request the browser makes, not only to the URL the caller
asked for (redirect hops, a page's own scripts, images, frames, a meta refresh):

- only allow-listed origins: scheme, host and port must match one exactly, so
  `http://localhost:8765` is not `http://127.0.0.1:8765`, and nothing else on the loopback
  interface is reachable;
- no POST: any method other than GET and HEAD is refused unless posting is enabled, and so is
  a navigation to the action of a form seen on an earlier page (a GET form submission);
- a cap on the characters handed back, with a marker that says what was cut.

Requests are stopped with the DevTools protocol's Fetch domain rather than `page.route`.
`page.route` is not called for the hops of an HTTP redirect, so an allowed page answering
`302 Location: http://elsewhere/` would reach the other host; Fetch pauses every hop. This
makes the tool Chromium only.

Playwright's sync API objects belong to the thread that created them, and LangGraph runs
tools on a thread pool, so every browser call goes through one worker thread of its own.
"""

from __future__ import annotations

import atexit
import contextlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urldefrag, urljoin, urlsplit

from .logs import get_logger, log_event

log = get_logger("browse")

SAFE_METHODS = frozenset({"GET", "HEAD"})
_DEFAULT_PORTS = {"http": 80, "https": 443}

PageStatus = Literal["ok", "truncated", "blocked", "error"]


def origin(url: str) -> str | None:
    """`scheme://host:port` for an http(s) URL, port always spelled out; None for anything
    else (file:, data:, javascript:, chrome:, a URL without a host)."""
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not parts.hostname:
        return None
    return f"{scheme}://{parts.hostname.lower()}:{port or _DEFAULT_PORTS[scheme]}"


def _without_query(url: str) -> str:
    return urldefrag(url)[0].split("?", 1)[0]


@dataclass(frozen=True)
class Policy:
    allow: tuple[str, ...] = ()  # origins, normalised by `origin()`
    max_chars: int = 6000  # 0 turns the cap off
    allow_post: bool = False
    timeout_s: float = 10.0
    max_links: int = 40

    @classmethod
    def create(cls, allow: str | list[str] | tuple[str, ...], **kwargs: Any) -> Policy:
        items = allow.split(",") if isinstance(allow, str) else list(allow)
        origins = tuple(o for o in (origin(i) for i in items if i.strip()) if o)
        return cls(allow=origins, **kwargs)

    @classmethod
    def from_settings(cls, settings: Any) -> Policy:
        return cls.create(
            settings.browse_allow,
            max_chars=settings.browse_max_chars,
            allow_post=settings.browse_allow_post,
        )

    def allowed(self, url: str) -> bool:
        return origin(url) in self.allow

    def check(self, url: str, method: str = "GET") -> str:
        """Why a request is refused, or "" when it may go out."""
        o = origin(url)
        if o is None:
            return "not an http(s) URL"
        if o not in self.allow:
            return f"{o} is not on the allow-list"
        if method.upper() not in SAFE_METHODS and not self.allow_post:
            return f"{method.upper()} requests are disabled"
        return ""

    def mentioned_in(self, text: str) -> bool:
        """Whether `text` names a URL on an allowed origin."""
        return any(o in {origin(w.rstrip(".,;:)")) for w in text.split()} for o in self.allow)


@dataclass
class Request:
    """One request the browser tried to make, and what the policy did with it."""

    url: str
    method: str
    kind: str  # the resource type: document, script, image, fetch, ...
    allowed: bool
    reason: str = ""
    redirect: bool = False  # a hop of an HTTP redirect
    by: Literal["caller", "browser"] = "browser"  # the URL asked for, or one the page caused


@dataclass
class Link:
    text: str
    url: str
    allowed: bool


@dataclass
class Page:
    url: str  # what was asked for, made absolute
    status: PageStatus
    reason: str = ""
    final_url: str = ""
    title: str = ""
    text: str = ""  # the rendered text, cut to the cap
    total_chars: int = 0  # the rendered text before the cap
    links: list[Link] = field(default_factory=list)
    requests: list[Request] = field(default_factory=list)  # made while this page loaded
    seconds: float = 0.0

    @property
    def delivered(self) -> bool:
        """Whether any page text is handed back."""
        return bool(self.text)

    def links_text(self) -> str:
        if not self.links:
            return "Links: none"
        lines = ["Links (text -> URL):"]
        for link in self.links:
            mark = "" if link.allowed else "  [not allowed]"
            lines.append(f"- {link.text or '(no text)'} -> {link.url}{mark}")
        return "\n".join(lines)


class Browser:
    """One headless Chromium for the run, started on first use. `open()` renders a page and
    returns its text and links; `requests` and `pages` are the audit log since `reset()`."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self.requests: list[Request] = []
        self.pages: list[Page] = []
        self.form_actions: set[str] = set()
        self.current: str | None = None  # the last page opened, for relative URLs
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="browse")
        self._pw: Any = None
        self._browser: Any = None

    # -- public, any thread ------------------------------------------------------------------

    def open(self, url: str) -> Page:
        return self._worker.submit(self._open, url).result()

    def reset(self) -> None:
        """Forget the pages, requests, forms and current page (a new question starts)."""
        self.requests, self.pages, self.form_actions, self.current = [], [], set(), None

    def close(self) -> None:
        with contextlib.suppress(RuntimeError):  # the worker is already shut down
            self._worker.submit(self._shutdown).result()
        self._worker.shutdown()

    # -- the worker thread ------------------------------------------------------------------

    def _launch(self) -> Any:
        if self._browser is None:
            from playwright.sync_api import sync_playwright

            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch(headless=True)
            atexit.register(self.close)
        return self._browser

    def _shutdown(self) -> None:
        if self._browser is not None:
            with contextlib.suppress(Exception):
                self._browser.close()
            with contextlib.suppress(Exception):
                self._pw.stop()
            self._browser = self._pw = None

    def _open(self, url: str) -> Page:
        started = time.perf_counter()
        target = urldefrag(urljoin(self.current or "", url.strip()))[0]
        page = self._render(target)
        page.seconds = round(time.perf_counter() - started, 3)
        self.pages.append(page)
        self.requests.extend(page.requests)
        log_event(
            log, "browse", url=target, status=page.status, reason=page.reason,
            chars=len(page.text), total_chars=page.total_chars, seconds=page.seconds,
            blocked=sum(not r.allowed for r in page.requests),
        )  # fmt: skip
        return page

    def _refuse(self, url: str, reason: str) -> Page:
        req = Request(url, "GET", "document", allowed=False, reason=reason, by="caller")
        return Page(url=url, status="blocked", reason=reason, requests=[req])

    def _render(self, url: str) -> Page:
        if reason := self.policy.check(url):
            return self._refuse(url, reason)
        if not self.policy.allow_post and _without_query(url) in self.form_actions:
            return self._refuse(url, "form submission is disabled (the URL is a form's action)")

        from playwright.sync_api import Error as PlaywrightError

        requests: list[Request] = []
        context = self._launch().new_context(
            service_workers="block", accept_downloads=False, java_script_enabled=True
        )
        try:
            tab = context.new_page()
            tab.set_default_timeout(self.policy.timeout_s * 1000)
            self._intercept(context, tab, url, requests)
            error = ""
            try:
                tab.goto(url, wait_until="load")
                # A meta refresh or a script may start another navigation after `load`; give it
                # a moment so it is decided (and logged) before the page is read.
                with contextlib.suppress(PlaywrightError):
                    tab.wait_for_load_state("networkidle", timeout=1500)
            except PlaywrightError as exc:
                error = str(exc).splitlines()[0]
            page = Page(url=url, status="ok", final_url=tab.url, requests=requests)
            blocked_nav = next(
                (r for r in requests if r.kind == "document" and not r.allowed), None
            )
            if blocked_nav is not None:
                page.status = "blocked"
                page.reason = f"the page tried to load {blocked_nav.url}: {blocked_nav.reason}"
            elif error:
                page.status, page.reason = "error", error
            if origin(tab.url) is not None and self.policy.allowed(tab.url):
                self._read(tab, page)
                self.current = tab.url
            return page
        finally:
            with contextlib.suppress(PlaywrightError):
                context.close()

    def _intercept(self, context: Any, tab: Any, url: str, log_to: list[Request]) -> None:
        cdp = context.new_cdp_session(tab)

        def paused(event: dict) -> None:
            req = event["request"]
            method = req["method"].upper()
            reason = self.policy.check(req["url"], method)
            log_to.append(
                Request(
                    url=req["url"],
                    method=method,
                    kind=str(event.get("resourceType", "")).lower(),
                    allowed=not reason,
                    reason=reason,
                    redirect=bool(event.get("redirectedRequestId")),
                    by="caller" if req["url"] == url and not log_to else "browser",
                )
            )
            command, params = (
                ("Fetch.failRequest", {"errorReason": "BlockedByClient"})
                if reason
                else ("Fetch.continueRequest", {})
            )
            with contextlib.suppress(Exception):  # the page closed while a request was paused
                cdp.send(command, {"requestId": event["requestId"], **params})

        cdp.on("Fetch.requestPaused", paused)
        cdp.send("Fetch.enable", {"patterns": [{"urlPattern": "*", "requestStage": "Request"}]})

    def _read(self, tab: Any, page: Page) -> None:
        page.title = tab.title()
        text = tab.inner_text("body") if tab.query_selector("body") else ""
        page.total_chars = len(text)
        cap = self.policy.max_chars
        if cap and len(text) > cap:
            text = text[:cap]
            if page.status == "ok":
                page.status = "truncated"
                page.reason = f"truncated at {cap:,} of {page.total_chars:,} characters"
        page.text = text
        raw = tab.eval_on_selector_all(
            "a[href]", "els => els.map(a => [a.innerText.trim(), a.href])"
        )
        seen: set[str] = set()
        for text_, href in raw:
            href = urldefrag(href)[0]
            if href in seen or origin(href) is None:
                continue
            seen.add(href)
            page.links.append(Link(" ".join(text_.split()), href, self.policy.allowed(href)))
            if len(page.links) >= self.policy.max_links:
                break
        for action in tab.eval_on_selector_all("form", "fs => fs.map(f => f.action)"):
            self.form_actions.add(_without_query(action))
