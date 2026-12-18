# Exercise 11: marking a lab done does nothing

## The report

> I finished lab 04 and ran `./slop curriculum 4 --set done`. It answered "lab 04 marked
> attempted". The Curriculum screen still shows Attempted, and its "next lab" keeps pointing at
> 04. Marking a lab I had never touched as done works fine. Setting 04 back to not-started and
> then to done also works, so I have a workaround, but I'd rather not need one.

## Reproduce

```bash
git switch -c hunt-11
git apply scripts/exercises/11-curriculum-status.patch
git commit -qam "Exercise 11"
```

No model and no index: the status lives in the progress database, so use an empty data dir.

```bash
export SLOP_DATA_DIR=$(mktemp -d)
./slop curriculum 4 --set attempted
./slop curriculum 4 --set done
./slop curriculum 4
```

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_curriculum.py::test_a_status_moves_forward_and_back
```

## Hints

<details><summary>Hint 1</summary>

The command reads the status back after writing it, and it reads back the old one. Look at the
table before and after the second command:
`sqlite3 "$SLOP_DATA_DIR/progress.sqlite" 'SELECT * FROM lab_status'`.

</details>

<details><summary>Hint 2</summary>

Read the write's SQL statement, and look up what SQLite does with its conflict clause when the
row already exists.

</details>

## Done when

- the offline check and `make test` pass;
- the commands above end with lab 04 done, and setting the same status twice still leaves its
  `updated_at` alone if that is what you decide it should do;
- you can say why the existing round-trip test kept passing.
