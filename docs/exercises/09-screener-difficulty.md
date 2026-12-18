# Exercise 09: two bad advanced answers sent my topic back to basic

## The report

> LangGraph had been sitting at intermediate in `./slop progress` for a while. Yesterday I ran a
> stretch session with `--difficulty advanced`, two design questions, and scored 1 and 0, which
> is fair. This morning the screener in auto mode asks me basic LangGraph questions, and
> `./slop progress` lists the topic as basic. I thought answers to questions above my level could
> not pull it down. A colleague saw the mirror image on RAG: she was at basic, tried two advanced
> questions to see where she stood, scored 5 on both, and her level did not move at all.

## Reproduce

```bash
git switch -c hunt-09
git apply scripts/exercises/09-screener-difficulty.patch
git commit -qam "Exercise 09"
```

No model is needed: write the history into an empty data dir, so your real progress stays
untouched, and read the level back the way the screener does.

```bash
export SLOP_DATA_DIR=$(mktemp -d)
uv run python -c 'from slop_academy.config import get_settings
from slop_academy.screener.progress import record_answer
db = get_settings().progress_db
for score in (3, 4, 3):
    record_answer(db, "a", "langgraph", "technical", "q", score, 1, 9, difficulty="intermediate")
for score in (1, 0):
    record_answer(db, "b", "langgraph", "design", "q", score, 1, 9, difficulty="advanced")'
./slop progress
```

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_screener_styles.py::test_answers_below_the_level_do_not_promote_and_old_answers_count_as_intermediate
```

## Hints

<details><summary>Hint 1</summary>

The level is not stored anywhere: it is recomputed from the topic's answers, oldest first, by
one pure function. Find it from `./slop progress` and call it on the two histories in the report.

</details>

<details><summary>Hint 2</summary>

Print the two values compared on each step, and their types. In which order do `advanced`,
`basic` and `intermediate` sort?

</details>

## Done when

- the offline check and `make test` pass;
- the scripted history above leaves LangGraph at intermediate, and two strong advanced answers
  move a basic topic up;
- you can say why sessions in auto mode never showed the problem, and what kind of value the
  difficulty should have been all along.
