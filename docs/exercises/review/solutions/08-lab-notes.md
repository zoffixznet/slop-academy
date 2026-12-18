# Review 08 solution: Keep a note with each lab's status

Diff: [`scripts/exercises/review/08-lab-notes.diff`](../../../../scripts/exercises/review/08-lab-notes.diff).
Line numbers are lines of that file ("diff line 90").

Notes on labs are a reasonable feature and most of the plumbing is right: `None` keeps the
current note and `""` clears it (diff lines 124-131), the API caps its length, and the template
escapes the note. The problems are in the upgrade, in the new link, and in one sentence of the
docstring.

## Planted problems

### 1. The "automatic upgrade" deletes every status the user has set

Kind: silent behaviour change.

`_connect` looks for the `my_note` column and, when the table exists without it, drops the
table and recreates it empty (diff lines 86-90). Every existing user has that table: it is
created the first time anyone marks a lab. So the first `./slop curriculum`, the first visit to
the Curriculum screen, or opening any lab page in the docs viewer after upgrading (anything
that calls `read_statuses`) wipes the user's whole record of which labs are attempted and done. The
comment calls the data "quick to set again", which is true for one lab and not for a month of
work across thirty, and the description calls it an upgrade.

The test that is supposed to cover this (diff lines 226-240) creates the old table, never puts
a row in it, and asserts the statuses come back empty, which is exactly what dropping the table
produces. It passes for the wrong reason, and it pins the data loss: a correct migration would
fail it only if it lost rows.

Fix: migrate in place, `ALTER TABLE lab_status ADD COLUMN my_note TEXT NOT NULL DEFAULT ''`
when the column is missing (SQLite supports adding a column with a constant default). Test it
with an old table that holds two statuses and check both survive with an empty note.

### 2. A plain GET link now changes state, which the cross-site protection does not cover

Kind: security.

The new `GET /curriculum/labs/{number}/mark/{status}` route (diff lines 160-170) sets a status.
`OriginCheck` in `web/security.py` deliberately skips GET, HEAD, OPTIONS and TRACE: those are
supposed to be safe, which is what lets the app serve its pages without checking where the
request came from. A state change behind GET is outside that protection. Any web page the user
visits can mark labs with `<img src="http://127.0.0.1:8420/curriculum/labs/7/mark/not-started">`
(no click, no JavaScript, and the status argument can be any of the three). Browsers and
extensions that prefetch links can trigger it without the user meaning to either, and the link
is printed on every lab page that is not done.

The existing form posts to `/curriculum/labs/{number}/status`, which goes through the Origin
check; the link reimplements the same action without it.

Fix: keep state changes on POST. At the end of a lab page, render the same `status_form` macro
the top of the page uses (with `htmx=false` and `next` pointing back), styled as a link if
that is the point. Add a test that every route which changes state rejects GET, so the next
convenience link has to pass it.

### 3. The docstring says a note survives going back to not started; it does not

Kind: docs claim the code does not keep.

The module docstring (diff lines 50-52) and the description promise that "a note stays when
the lab goes back to not started". `set_status` still handles `not-started` by deleting the
row (the unchanged `DELETE FROM lab_status` on diff line 120), and the note lives in that row. Resetting a lab deletes its note, the opposite of the promise, and the user finds out
only when the note is gone. No test resets a lab with a note on it.

Fix: either store not-started as a row (and teach `read_statuses`, `counts` and `next_lab` to
treat it like a missing row), or delete the row only when the note is empty, or drop the
sentence. Whichever is chosen, add the test the sentence implies.

## Fine as it is

- `COALESCE(?, lab_status.my_note)` keeps the note when none is given, and the test checks it.
- The note is autoescaped in `_curriculum.html`, so a note with markup is shown as text.
- The API caps a note at 2,000 characters.

## A review comment that would do the job

> Requesting changes. (1) The upgrade drops `lab_status` and recreates it, which deletes every
> existing user's lab statuses on first use; please `ALTER TABLE ... ADD COLUMN` instead, and
> make the upgrade test put rows in the old table (as written it asserts the data loss). (2)
> The new mark link changes state on GET, which the Origin check deliberately skips, so any
> page can mark labs through an image tag; please reuse the POST form at the end of the page.
> (3) The docstring says a note survives going back to not started, but `not-started` still
> deletes the row; fix the code or the sentence, and add the test.
