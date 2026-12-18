# Review 06 solution: Make the web app reachable from other devices by default

Diff: [`scripts/exercises/review/06-serve-on-the-lan.diff`](../../../../scripts/exercises/review/06-serve-on-the-lan.diff).
Line numbers are lines of that file ("diff line 57").

The use case is fine, and the friction is real. The PR solves it by changing the default for
everyone and by switching off the check that the other check depends on.

## Planted problems

### 1. Every user's app is now open to their whole network

Kind: security.

The default bind changes from `127.0.0.1` to `0.0.0.0` (diff lines 33-37). The app has no login:
"anything that can reach the port can use it" (module docstring of
`src/slop_academy/web/security.py`). With the new default, anyone on the same network (a café,
an office, a conference) can queue model jobs on the user's GPU, change their curriculum and
read their screener history and progress, without the user ever having asked for LAN access.
Opt-in becomes opt-out, and the people who need the protection most are the ones who never read
the settings.

Fix: keep `127.0.0.1`. Make LAN access easy without making it the default: for example a
`--lan` flag that binds every interface and prints the addresses to use and the
`SLOP_WEB_ALLOWED_HOSTS` line to add.

### 2. `["*"]` turns off the host check, and the Origin check falls with it

Kind: security.

With a wildcard bind and no extra names, `allowed_hosts` now returns `["*"]` (diff lines 52-57),
and `TrustedHostMiddleware` accepts any Host header. That check is the DNS-rebinding defence: a
page on `http://attacker.example:8420` re-resolves its own name to `127.0.0.1`, and from then on
its scripts talk to the user's local app as same-origin and can read the responses.

The description says the Origin check still refuses cross-site writes. It does not, in this
scenario. `OriginCheck` compares the Origin header with the request's own Host header
(`same_origin(source, headers.get("host", ""))`), and its docstring says that Host has "already
[been] vetted by the host check". Under rebinding both headers say `attacker.example:8420`, so
they match and every write passes too.

This does not need the LAN at all: the attacking page runs in the user's own browser, on the
same computer, so it reaches the app over loopback. With the new default (wildcard bind, no
allowed hosts), any web page the user visits while `./slop serve` runs can drive the app. With the
diff applied, a test client sending `Host: attacker.example:8420` gets 200 on
`GET /api/curriculum` and on a `PUT` with a matching Origin; before, both were 400.

Fix: never `*`. On a wildcard bind, allow loopback plus the computer's own interface addresses
(`socket.getaddrinfo(socket.gethostname(), None)` or similar), and require names to be listed in
`SLOP_WEB_ALLOWED_HOSTS`. A `.local` name or a router-assigned name is a one-line setting, printed
by the startup message.

### 3. The test that pinned the protection was edited to pin its removal

Kind: missing test.

The existing assertion that a wildcard bind with no extra names allows only loopback is rewritten
to expect `["*"]` (diff lines 69-70). That is the moment a reviewer should stop: a security test
changed to agree with new code. The end-to-end test `test_unknown_hosts_are_refused` keeps passing
only because the autouse fixture in `tests/conftest.py` sets `SLOP_WEB_ALLOWED_HOSTS=testserver`
for every test, so the "no extra names" branch never runs in any app-level test. No test runs the
web app in its shipped default configuration.

Two texts the diff leaves alone are now false: the startup warning printed for a wildcard bind
(diff lines 22-24; the sentence continues past the hunk) still says requests are only answered for localhost,
127.0.0.1 and the names in `SLOP_WEB_ALLOWED_HOSTS`, and the comment on `web_allowed_hosts`
(diff lines 39-40) still says any other Host header is refused.

Ask for: the original assertion back; an app-level test with `SLOP_WEB_ALLOWED_HOSTS` unset that
sends a foreign Host header (read and write) and expects 400; a test of the default bind address.

## A review comment that would do the job

> Requesting changes. Two security regressions: the default bind exposes every user's app, which
> has no login, to their network; and `["*"]` disables the host check, which is what stops DNS
> rebinding. The Origin check doesn't cover for it, because it compares Origin with the Host
> header, and under rebinding both are the attacker's name. That makes this exploitable from any
> web page the user visits, not just from the LAN. Please keep the 127.0.0.1 default, add an
> explicit `--lan` option that allows the host's own addresses plus configured names, and
> restore the allowed-hosts assertion with an app-level test that runs without
> `SLOP_WEB_ALLOWED_HOSTS` set. The startup warning and the `web_allowed_hosts` comment also need
> updating.
