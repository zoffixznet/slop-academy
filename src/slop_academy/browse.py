"""A browsing tool on headless Chromium, with its policies enforced in the tool.

Three policies, applied to every request the browser makes, not only to the URL the caller
asked for (redirect hops, a page's own scripts, images, frames, a meta refresh):

- only allow-listed origins: scheme, host and port must match one exactly, so
  `http://localhost:8765` is not `http://127.0.0.1:8765`, and nothing else on the loopback
  interface is reachable;
- no POST: any method other than GET and HEAD is refused unless posting is enabled, and so is
  any request (a navigation, a fetch, an image) to the action of a form seen on an earlier
  page, since a GET there submits the form;
- a cap on the characters handed back, with a marker that says what was cut.

Requests are stopped with the DevTools protocol's Fetch domain rather than `page.route`.
`page.route` is not called for the hops of an HTTP redirect, so an allowed page answering
`302 Location: http://elsewhere/` would reach the other host; Fetch pauses every hop. The Fetch
session is the browser's own, not a page's, so it covers every page, pop-up, frame and worker
the site starts. This makes the tool Chromium only.

Fetch never sees a WebSocket, so those are closed off separately: in pages by answering every
socket from the tool (`route_web_socket`, never connected to a server), in workers by a
`connect-src` Content-Security-Policy added to every response that lists only the allowed
origins. Pop-up windows a page opens are closed as soon as they appear.

Playwright's sync API objects belong to the thread that created them, and LangGraph runs
tools on a thread pool, so every browser call goes through one worker thread of its own.
"""

from __future__ import annotations

import atexit
import contextlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import quote, unquote, urldefrag, urljoin, urlsplit, urlunsplit

from .logs import get_logger, log_event

log = get_logger("browse")

SAFE_METHODS = frozenset({"GET", "HEAD"})
_DEFAULT_PORTS = {"http": 80, "https": 443}
# What a page can hand the model besides its capped text: the title and each link's text and
# URL are cut here, and the links block as a whole at LINKS_CHARS.
TITLE_CHARS = 200
LINK_TEXT_CHARS = 200
LINK_URL_CHARS = 500
LINKS_CHARS = 4000
# Everything a page hands back is read in one evaluation in an isolated world (the DevTools
# protocol's `Page.createIsolatedWorld`): it shares the page's DOM but not its JavaScript, so a
# page script that redefines `innerText`, `String.prototype.slice` or `checkVisibility` changes
# nothing here. The cuts inside it only keep a huge page from being transferred whole; the caps
# are enforced again in Python on whatever comes back. Anchors are the rendered ones only: an
# element that is not laid out (display: none) is left out of `body.innerText` but its own
# `innerText` still returns the text. Forms are read by attribute, not `f.action`, since a
# child `<input name="action">` shadows the property.
_READ_PAGE = """(() => {{
  const cap = {cap};
  const t = document.body ? document.body.innerText : '';
  const links = [...document.querySelectorAll('a[href]')]
    .filter(a => a.checkVisibility ? a.checkVisibility() : a.offsetParent !== null)
    .slice(0, {max_anchors})
    .map(a => [a.innerText.trim().slice(0, {link_text}), a.href.slice(0, {link_url})]);
  const forms = [...document.querySelectorAll('form')].map(f => f.getAttribute('action') || '');
  return {{title: document.title.slice(0, {title}), total: t.length,
          text: cap ? t.slice(0, cap) : t, links, forms}};
}})()"""
# Anchors read per page, before duplicates and non-http(s) links are dropped, per allowed link.
_ANCHORS_PER_LINK = 10

PageStatus = Literal["ok", "truncated", "blocked", "error"]

FORM_REFUSAL = "form submission is disabled (the URL is a form's action)"
SOCKET_REFUSAL = "WebSocket connections are disabled"
POPUP_REFUSAL = "pop-up windows are closed"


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


def normalise_url(url: str, base: str = "") -> str:
    """`url` resolved against `base`, with the scheme and host lowercased, a default port
    dropped, the path's percent-encoding made canonical and the fragment removed, so two
    spellings of one address compare equal. Non-http(s) URLs come back resolved, unchanged."""
    absolute = urldefrag(urljoin(base, url.strip()))[0]
    try:
        parts = urlsplit(absolute)
        port = parts.port
    except ValueError:
        return absolute
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not parts.hostname:
        return absolute
    host = parts.hostname.lower()
    if ":" in host:  # an IPv6 literal
        host = f"[{host}]"
    netloc = host if port in (None, _DEFAULT_PORTS[scheme]) else f"{host}:{port}"
    path = quote(unquote(_without_dot_segments(parts.path)), safe="/:@!$&'()*+,;=-._~") or "/"
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def _without_dot_segments(path: str) -> str:
    """RFC 3986's remove_dot_segments: `/a/../b/./c` is `/b/c`."""
    out: list[str] = []
    segments = path.split("/")
    for seg in segments[1:] if path.startswith("/") else segments:
        if seg == "..":
            if out:
                out.pop()
        elif seg != ".":
            out.append(seg)
    if segments[-1] in (".", ".."):
        out.append("")  # `/a/b/..` is the directory `/a/`
    return "/" + "/".join(out)


def form_key(url: str, base: str = "") -> str:
    """What a URL is compared by against the forms seen: normalised, without the query, and
    with the path spellings servers commonly treat as one address folded together: `;params`
    on any segment, repeated slashes and a trailing slash. Folding more than a given server
    does only refuses more, never less."""
    full = normalise_url(url, base)
    parts = urlsplit(full)
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
        return full.split("?", 1)[0]
    path = "/".join(seg.split(";", 1)[0] for seg in parts.path.split("/"))
    path = _without_dot_segments(re.sub("/{2,}", "/", path)).rstrip("/") or "/"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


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
        size = len(lines[0])
        for link in self.links:
            mark = "" if link.allowed else "  [not allowed]"
            line = f"- {link.text or '(no text)'} -> {link.url}{mark}"
            size += len(line) + 1
            if size > LINKS_CHARS:
                lines.append("[links truncated]")
                break
            lines.append(line)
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
        self._cdp: Any = None
        self._log: list[Request] = []  # the requests of the page being opened
        self._target = ""  # the URL being opened, to tell the caller's request apart

    # -- public, any thread ------------------------------------------------------------------

    def open(self, url: str) -> Page:
        return self._worker.submit(self._open, url).result()

    def reset(self) -> None:
        """Forget the pages, requests, forms and current page (a new question starts)."""
        self.requests, self.pages, self.form_actions, self.current = [], [], set(), None
        self._log = []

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
            self._intercept(self._browser)
        return self._browser

    def _shutdown(self) -> None:
        if self._browser is not None:
            with contextlib.suppress(Exception):
                self._browser.close()
            with contextlib.suppress(Exception):
                self._pw.stop()
            self._browser = self._pw = self._cdp = None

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

    def _refusal(self, url: str, method: str = "GET") -> str:
        """The policy's reason, plus the form rule for any request to a form's action: a
        fetch, an XHR, an image or a script GET submits the form as well as a navigation does."""
        if reason := self.policy.check(url, method):
            return reason
        if not self.policy.allow_post and form_key(url) in self.form_actions:
            return FORM_REFUSAL
        return ""

    def _render(self, url: str) -> Page:
        if reason := self._refusal(url):
            return self._refuse(url, reason)

        from playwright.sync_api import Error as PlaywrightError

        requests: list[Request] = []
        self._log, self._target = requests, url
        browser = self._launch()
        context = browser.new_context(
            service_workers="block", accept_downloads=False, java_script_enabled=True
        )
        try:
            context.route_web_socket("**/*", self._refuse_socket)
            tab = context.new_page()
            tab.set_default_timeout(self.policy.timeout_s * 1000)
            context.on("page", lambda p: self._close_popup(p, tab))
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
            self._log = []
            with contextlib.suppress(PlaywrightError):
                context.close()

    def _intercept(self, browser: Any) -> None:
        """Pause every request of every target in the browser (pages, pop-ups, frames, workers,
        redirect hops) before it goes out, and every response before the page sees it."""
        cdp = self._cdp = browser.new_browser_cdp_session()
        csp = "connect-src " + (" ".join(self.policy.allow) or "'none'")

        def paused(event: dict) -> None:
            if "responseStatusCode" in event or "responseErrorReason" in event:
                command, params = _with_csp(event, csp)
            else:
                command, params = self._decide(event)
            with contextlib.suppress(Exception):  # the page closed while a request was paused
                cdp.send(command, {"requestId": event["requestId"], **params})

        cdp.on("Fetch.requestPaused", paused)
        stages = [{"urlPattern": "*", "requestStage": s} for s in ("Request", "Response")]
        cdp.send("Fetch.enable", {"patterns": stages})

    def _decide(self, event: dict) -> tuple[str, dict]:
        req = event["request"]
        method = req["method"].upper()
        kind = str(event.get("resourceType", "")).lower()
        reason = self._refusal(req["url"], method)
        log = self._log
        log.append(
            Request(
                url=req["url"],
                method=method,
                kind=kind,
                allowed=not reason,
                reason=reason,
                redirect=bool(event.get("redirectedRequestId")),
                by="caller" if req["url"] == self._target and not log else "browser",
            )
        )
        if reason:
            return "Fetch.failRequest", {"errorReason": "BlockedByClient"}
        return "Fetch.continueRequest", {}

    def _refuse_socket(self, ws: Any) -> None:
        """Answer a page's WebSocket from the tool: it is never connected to a server."""
        self._log.append(Request(ws.url, "GET", "websocket", allowed=False, reason=SOCKET_REFUSAL))

    def _close_popup(self, popup: Any, tab: Any) -> None:
        if popup == tab:
            return
        self._log.append(Request(popup.url, "GET", "popup", allowed=False, reason=POPUP_REFUSAL))
        with contextlib.suppress(Exception):
            popup.close()

    def _read(self, tab: Any, page: Page) -> None:
        cap = self.policy.max_chars
        script = _READ_PAGE.format(
            cap=int(cap), max_anchors=self.policy.max_links * _ANCHORS_PER_LINK,
            link_text=LINK_TEXT_CHARS, link_url=LINK_URL_CHARS, title=TITLE_CHARS,
        )  # fmt: skip
        for action in fill_page(page, _evaluate_isolated(tab, script), self.policy):
            self.form_actions.add(form_key(action, tab.url))


def _evaluate_isolated(tab: Any, script: str) -> Any:
    """`script`'s value, evaluated in a fresh isolated world of the tab's main frame."""
    cdp = tab.context.new_cdp_session(tab)
    try:
        frame = cdp.send("Page.getFrameTree")["frameTree"]["frame"]["id"]
        world = cdp.send("Page.createIsolatedWorld", {"frameId": frame, "worldName": "browse"})
        result = cdp.send(
            "Runtime.evaluate",
            {
                "expression": script,
                "contextId": world["executionContextId"],
                "returnByValue": True,
            },
        )
    finally:
        with contextlib.suppress(Exception):
            cdp.detach()
    if "exceptionDetails" in result:
        raise RuntimeError(f"reading the page failed: {result['exceptionDetails'].get('text')}")
    return result.get("result", {}).get("value")


def _text(value: Any, limit: int = 0) -> str:
    text = "" if value is None else str(value)
    return text[:limit] if limit else text


def fill_page(page: Page, raw: Any, policy: Policy) -> list[str]:
    """Set the page's title, text, size, status and links from what the in-page read returned,
    and return the form actions it found. Every cap is applied here, whatever came back: the
    sizes are not taken on trust from the page."""
    raw = raw if isinstance(raw, dict) else {}
    cap = policy.max_chars
    page.title = " ".join(_text(raw.get("title")).split())[:TITLE_CHARS]
    text = _text(raw.get("text"))
    try:
        reported = int(raw.get("total"))
    except (TypeError, ValueError, OverflowError):
        reported = 0
    page.total_chars = max(len(text), reported)
    page.text = text[:cap] if cap else text
    if cap and page.total_chars > cap and page.status == "ok":
        page.status = "truncated"
        page.reason = f"truncated at {cap:,} of {page.total_chars:,} characters"
    links = raw.get("links")
    seen: set[str] = set()
    for item in (links if isinstance(links, list) else [])[: policy.max_links * _ANCHORS_PER_LINK]:
        if not isinstance(item, list | tuple) or len(item) != 2:
            continue
        href = urldefrag(_text(item[1], LINK_URL_CHARS))[0]
        if href in seen or origin(href) is None:
            continue
        seen.add(href)
        label = " ".join(_text(item[0]).split())[:LINK_TEXT_CHARS]
        page.links.append(Link(label, href, policy.allowed(href)))
        if len(page.links) >= policy.max_links:
            break
    forms = raw.get("forms")
    return [_text(a) for a in forms] if isinstance(forms, list) else []


def _with_csp(event: dict, csp: str) -> tuple[str, dict]:
    """Let a response through with a `connect-src` policy added, which stops a worker's
    WebSockets (and any connection to an origin off the list) inside the browser."""
    if "responseStatusCode" not in event:  # the request failed; nothing to add a header to
        return "Fetch.continueRequest", {}
    headers = [*event.get("responseHeaders", []), {"name": "Content-Security-Policy", "value": csp}]
    return "Fetch.continueResponse", {
        "responseCode": event["responseStatusCode"],
        "responseHeaders": headers,
    }
