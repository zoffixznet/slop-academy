# Review 06: Make the web app reachable from other devices by default

Diff: `scripts/exercises/review/06-serve-on-the-lan.diff` (`src/slop_academy/config.py`,
`src/slop_academy/web/security.py`, `src/slop_academy/cli.py`, `tests/test_web_security.py`).

## The pull request

> **Make the web app reachable from other devices by default**
>
> I study from a tablet while the models run on my desktop, and every time I forget
> `--host 0.0.0.0`, then have to work out which name the tablet uses and add it to
> `SLOP_WEB_ALLOWED_HOSTS`.
>
> This makes every interface the default. When `SLOP_WEB_ALLOWED_HOSTS` is empty, the host
> check accepts any name, because there is no way to know in advance whether a device will use
> the IP address, a `.local` name or something from the router's DNS. The Origin check still
> refuses cross-site writes, so a random web page cannot drive the app. To keep it local, set
> `SLOP_WEB_HOST=127.0.0.1`.
>
> The startup line now shows `localhost` instead of `0.0.0.0`, so the link is clickable.
> Updated the allowed-hosts test.

## Check it out

```bash
git switch -c review-06
git apply --index scripts/exercises/review/06-serve-on-the-lan.diff
git commit -qm "Review 06"
uv run pytest -q tests/test_web_security.py
```

The tests pass. Read the description, then the diff, then the code around it.

## Reviewer worksheet

Do a first pass on your own and note what you find. Then, if you want them, the prompts below
point at places to look (not at answers; not every one of them leads to a problem).

<details><summary>Prompts</summary>

1. Read the module docstring of `src/slop_academy/web/security.py`. What does each of the two checks defend against, and which one depends on the other?
2. What does `OriginCheck` compare the Origin header with? Under DNS rebinding, what are the Host and Origin headers of the attacker's requests?
3. Who is affected by the new default: only people who want LAN access, or everyone? Does the bind address matter for an attack that runs in the user's own browser?
4. What did the edited test assert before, and what does it assert now?
5. `test_unknown_hosts_are_refused` still passes. Read `tests/conftest.py` and explain why.
6. Which messages and comments that the diff leaves alone are no longer true?

</details>

Your findings:

| # | File and line | Blocking, should-fix or nit | What goes wrong, and for whom | Suggested fix |
| --- | --- | --- | --- | --- |
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |

Then the verdict (approve, or request changes) and the summary comment you would post on the
pull request, in a short paragraph the author can act on.

The [solution note](solutions/06-serve-on-the-lan.md) lists the planted problems. Open it after
you have written your review.