# Exercise 04: a new screener session opens on an old one

## The report

> I finished a one-question screener session yesterday. Today `./slop screener` printed
> yesterday's summary, with yesterday's session id, instead of asking me anything.
> `./slop screener --list` shows today's session as active with 0 questions asked, and
> `./slop screener --resume` on today's id prints the same old summary. Starting a session in
> the web app does the same thing.

## Reproduce

```bash
git switch -c hunt-04
git apply scripts/exercises/04-screener-thread-id.patch
git commit -qam "Exercise 04"
```

Use a copy of your data dir (see the [README](README.md#keep-your-real-data-out-of-it)), then,
with the chat model available, run two scripted sessions back to back:

```bash
printf 'An answer to whatever you ask.\n' > one-answer.txt
./slop screener -q 1 --answers-file one-answer.txt
./slop screener -q 1 --answers-file one-answer.txt
./slop screener --list
```

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_invariants.py::test_two_screener_sessions_do_not_share_a_checkpoint
```

## Hints

<details><summary>Hint 1</summary>

Sessions live in two places: the progress database (`progress.sqlite`) and the graph's
checkpoints (`checkpoints.sqlite`), both under the data dir. `--list` reads one of them; the
summary comes from the other. Open both with `sqlite3` and compare.

</details>

<details><summary>Hint 2</summary>

What does a LangGraph checkpointer use as the key for "this conversation"? Find where the
screener builds the config it passes to `invoke` and `get_state`.

</details>

## Done when

- the offline check and `make test` pass;
- two scripted sessions in a row each ask and grade their own question;
- you can say what happens to sessions that were started while the defect was in place.
