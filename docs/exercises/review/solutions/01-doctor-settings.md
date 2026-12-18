# Review 01 solution: Show the effective settings in `slop doctor`

Diff: [`scripts/exercises/review/01-doctor-settings.diff`](../../../../scripts/exercises/review/01-doctor-settings.diff).
Line numbers below are lines of that file ("diff line 29") and, where it helps, of the code
with the diff applied.

The idea is good and worth keeping: settings merged from three sources are a real support cost.
The problem is that "every setting" includes a secret, and the PR sends all of them to the two
places most likely to end up in public.

## Planted problems

### 1. The Qdrant API key is printed, in the output people are told to paste publicly

Kind: security.

`effective_settings` returns `settings.model_dump()` as strings (diff lines 88-93). `Settings`
has a `qdrant_api_key: str | None` field (`src/slop_academy/config.py`), a plain string, so
`./slop doctor --json` (diff line 60) and `./slop doctor --settings` (diff lines 70-76) print it in
clear text. The description's stated follow-up is an issue template that says "paste the output
of `./slop doctor --json`", which turns this into a routine way of publishing a credential. URLs
can carry credentials too: `qdrant_url`, `otel_endpoint` and `phoenix_url` all accept
`https://user:token@host` forms.

Fix: list what is safe rather than dumping everything. Either an allow-list (the keys in
`SETTING_KEYS` in `src/slop_academy/evals/experiments.py` plus a few paths and URLs), or a
redaction pass that masks any field whose name ends in `_key`, `_token`, `_secret` or
`password` and strips the user-info part of URLs. Making the field a `pydantic.SecretStr`
also works (it dumps as `**********`), but then `open_client` in
`src/slop_academy/store/qdrant.py` needs `.get_secret_value()`.

### 2. Every command writes the same dump, key included, to the log file

Kind: security.

The new `log_event` call in the root callback (diff line 29) runs for every `slop` command. Its
level is DEBUG, which reads as "only with --debug", but `setup_logging` in
`src/slop_academy/logs.py` attaches the file handler at DEBUG unconditionally: the line lands in
`<data dir>/logs/slop.log` on every invocation, and with `--debug` it is also printed to stderr.
That file is never rotated, so the key accumulates once per command, and log excerpts are the
other thing people attach to bug reports. The line also adds a long record to every command's log
for information that rarely changes.

Fix: the same redaction as above, and log the settings only where they explain a result (an eval
run already records them in its experiment record), not on every command.

### 3. The tests pin the leak in place instead of guarding against it

Kind: missing test.

The new tests check that values are present (diff lines 115-131), and nothing checks that a
secret is absent from the JSON, the table or the log. Worse, diff line 117 asserts
`set(out) == set(Settings.model_fields)`: every field must be listed, so a correct fix that drops
or masks `qdrant_api_key` fails this test. Ask for a test that sets `SLOP_QDRANT_API_KEY` to a
sentinel value, runs `doctor --json`, `doctor --settings` and any command that logs, and asserts
the sentinel appears in none of the outputs or in `slop.log`.

## Fine as it is

- Turning `Path` and `None` into strings is reasonable for a listing meant for humans.
- Importing `doctor` in the root callback costs little; it already imports nothing heavy.

## A review comment that would do the job

> Requesting changes. `model_dump()` includes `qdrant_api_key`, so `doctor --json` and
> `--settings` print it, and the new debug line writes it to `slop.log` on every command (the
> file handler is always at DEBUG). Since the plan is to ask people to paste this output into
> issues, please list only safe fields (or mask anything key-, token- or password-shaped and
> strip credentials from URLs), drop the per-command log line, and add a test with a sentinel
> key that checks it never appears in the output or the log. The `set(out) ==
> set(Settings.model_fields)` assertion will need to go with it.
