# Solution 04: every screener session checkpointed to the same thread

## Diagnosis path

1. **Compare the two stores.** `progress.sqlite` has one row per session in `sessions`, each
   with its own id, which is why `--list` looks right. `checkpoints.sqlite` is the LangGraph
   `SqliteSaver`:

   ```bash
   sqlite3 "$SLOP_DATA_DIR/checkpoints.sqlite" \
     "select thread_id, count(*) from checkpoints group by thread_id"
   ```

   On a clean checkout there is one thread per session id. With the defect there is a single
   thread, `screener`, holding every session's checkpoints.
2. **Follow the config.** `ScreenerSession.pending()` and `answer()` in
   `src/slop_academy/screener/session.py` read and advance the graph with
   `session_config(session_id)` from `src/slop_academy/screener/graph.py`. That function now
   returns `{"configurable": {"thread_id": "screener"}, "metadata": {"session_id": ...}}`.
3. **Connect it to the symptom.** `pending()` decides whether a session is new by asking for the
   checkpoint state of its config. For the second session the `screener` thread already holds
   the first session's finished state, so the graph is never started for the new id:
   `pending()` returns the stored summary, which carries the first session's id.

## Root cause

A LangGraph checkpointer keys saved state by `configurable.thread_id` (plus `checkpoint_ns` for
subgraphs). Run `metadata` is stored alongside checkpoints and is useful for filtering, but it is
not part of the key. Moving the session id from `thread_id` into metadata made every session the
same conversation.

## Fix

```python
def session_config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}
```

Keep the metadata if you want it (`"metadata": {"session_id": session_id}` next to
`configurable` is harmless), but the thread id must be unique per session. Session ids are
`uuid4` hex, which is what a thread id should be: never a user name, a date, a constant, or
anything else that two conversations can share.

Sessions started while the defect was in place never got a checkpoint of their own: their
`sessions` rows point at a thread that belongs to someone else. They cannot be resumed; leave
them, or mark them done in `progress.sqlite`.

## Why the suite missed it

Every screener test runs in a fresh data dir and starts one session, and a single session works
perfectly with a constant thread id. The regression test,
`test_two_screener_sessions_do_not_share_a_checkpoint` in `tests/test_invariants.py`, runs two
sessions against the same data dir and checks that the second one generates and grades its own
question.

## Takeaways

- Persistence bugs show up on the second record, not the first. Test stores with two of
  everything.
- Know exactly which config keys a framework uses as identity; everything else is metadata.
