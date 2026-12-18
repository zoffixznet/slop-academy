# Exercise 10: the web app keeps asking the question I fixed

## The report

> I keep my own copy of the question bank (`SLOP_QUESTION_BANK` points at it) and leave
> `./slop serve` running all day. I spotted a typo in one question's prompt, fixed it, saved, and
> started a new bank session in the web app: the typo was still there. Then I changed another
> question's difficulty from basic to advanced, and that change showed up straight away. The
> typo did not, not even after a few more sessions. After restarting `./slop serve` it was gone.
> `./slop screener --bank` in a terminal always shows the latest text.

## Reproduce

```bash
git switch -c hunt-10
git apply scripts/exercises/10-question-bank-reload.patch
git commit -qam "Exercise 10"
```

Live, with the web app and your index: copy `evals/screener/question-bank.yaml` somewhere and
cut the copy down to a single question, so every session asks it. Start
`SLOP_SCREENER_QUESTIONS=bank SLOP_QUESTION_BANK=<your copy> ./slop serve`, start a session on
the Screener screen, then edit the question's prompt in the copy without changing its length
(swap two letters, change the case of a word) and start another session.

Offline, the same thing in one process:

```bash
export BANK=$(mktemp --suffix=.yaml)
cp evals/screener/question-bank.yaml "$BANK"
uv run python -c 'import os, time
from pathlib import Path
from slop_academy.screener.bank import cached_bank
path = Path(os.environ["BANK"])
print(cached_bank(path).questions[0].prompt[:40])
time.sleep(1)  # an edit made a moment later
path.write_text(path.read_text().replace("Tell me", "TELL ME", 1))
print(cached_bank(path).questions[0].prompt[:40])'
```

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_question_bank.py::test_an_edited_bank_is_reread_by_a_long_running_process
```

## Hints

<details><summary>Hint 1</summary>

Every CLI command is a fresh process; the web app is one process that lives for hours. What
does the long-lived one keep between sessions, and how does it decide the file changed?

</details>

<details><summary>Hint 2</summary>

Write down what the cache key is made of. Which of the two edits in the report changes it, and
which does not?

</details>

## Done when

- the offline check and `make test` pass;
- the snippet prints the edited prompt the second time;
- you can name an edit that would still slip past your fix, or say why none can.
