# Exercise 16: search results from cli.py are filed under module

## The report

> After re-ingesting the repo source, `./slop search "slop eval run --check" -s repo` returns a
> hit from `src/slop_academy/cli.py` whose section is `module` and whose excerpt is nothing but
> the `@eval_app.command(...)` decorator with its examples. The `eval_run` hit now starts at the
> `def` line. `./slop explain src/slop_academy/cli.py:eval_list` lists a separate `module` excerpt
> before the function. Short decorators such as `@dataclass(frozen=True)` seem to have vanished
> from the index entirely. Before the re-ingest, searching for a command's example landed on the
> function that implements it.

## Reproduce

```bash
git switch -c hunt-16
git apply scripts/exercises/16-code-chunk-line-ranges.patch
git commit -qam "Exercise 16"
```

Offline, list the chunks the repo source gets for the eval commands:

```bash
uv run python -c 'from pathlib import Path
from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.load import Document
path = "src/slop_academy/cli.py"
doc = Document(source="repo", path=path, title="cli", url=None, text=Path(path).read_text())
for c in chunk_document(doc):
    if "eval_app.command(" in c.text or c.heading.startswith("eval_"):
        print(c.heading, c.locator)'
```

With the embedding model, in a copy of your data dir (see the
[README](README.md#keep-your-real-data-out-of-it)):

```bash
./slop ingest -s repo
./slop search "slop eval run --check" -s repo
```

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_corpus.py::test_python_chunks_follow_definitions_with_line_ranges
```

## Hints

<details><summary>Hint 1</summary>

Every misplaced line is a decorator. Where does a chunk's first line come from, and what does
`ast` report as the line of a decorated function?

</details>

<details><summary>Hint 2</summary>

`./slop explain` finds a symbol's lines with code of its own, and it still includes the
decorator. Compare the two.

</details>

## Done when

- the offline check and `make test` pass;
- the snippet prints no `module` chunk among the eval commands, and each `eval_*` chunk starts
  on its decorator;
- you can say which property test should have caught this and what it would need to assert.
