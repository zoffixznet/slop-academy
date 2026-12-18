# Solution 16: code chunks started at the `def`, not at the decorator

## Diagnosis path

1. **Look at the stray chunks.** Every `module` chunk in the middle of `cli.py` holds the
   decorator (and the blank lines above it) of the definition right after it, and that
   definition's chunk now starts on its `def` line. Decorators short enough to fall under
   `MIN_CHUNK_CHARS` (`@dataclass(frozen=True)`, `@contextlib.contextmanager`) form a piece
   too small to keep, so they disappear from the index altogether.
2. **Find where a chunk's start comes from.** `chunk_python()` in
   `src/slop_academy/corpus/chunk.py` cuts the file with `_segments()`, which starts each
   definition at `_first_line(node)`. Everything between the previous definition's end and that
   line becomes a loose segment under the `module` heading.
3. **Check what `ast` reports.** Since Python 3.8, `FunctionDef.lineno` and `ClassDef.lineno`
   are the line of `def` or `class`, not of the first decorator; the decorators carry their own
   line numbers in `decorator_list`. `_first_line()` now returns `node.lineno` alone.
4. **Compare with `./slop explain`.** `src/slop_academy/explain.py` has its own `_first_line()`,
   which still takes the decorators into account. That is why explain finds the right range for
   `eval_list` and then picks up two chunks for it, the `module` piece and the function.

With history, `git log -L '/def _first_line/,+4:src/slop_academy/corpus/chunk.py'`.

## Root cause

A decorated definition starts at its first decorator. The helper that encoded this was reduced
to `node.lineno`, which looks equivalent and is for every undecorated definition. Decorators
carry meaning a search depends on: command names, examples, routes, `frozen=True`. Cut away
from the function, that text is filed under the wrong heading or dropped.

## Fix

Restore the decorator-aware start:

```python
def _first_line(node: ast.stmt) -> int:
    decorators = getattr(node, "decorator_list", None) or []
    return min([node.lineno, *[d.lineno for d in decorators]])
```

Then remove the duplicate: let `./slop explain` import the chunker's helper (or move one shared
version next to `source_lines()`), so the index and explain cannot disagree about where a
definition starts. Re-ingest the repo source afterwards; the chunk ids of every decorated
definition change back.

## Why the suite missed it (partly)

`test_python_chunks_follow_definitions_with_line_ranges` caught it: its fixture has a decorated
function and asserts that the chunk starts on the decorator. The property test
`test_python_chunks_are_named_after_the_definition_they_sit_in` in
`tests/test_property_chunker.py` did not, because it only checks that a chunk named after a
definition lies inside that definition's lines; a chunk that starts too late still does. The
missing property is the converse: every line of a definition, decorators included, is covered
by chunks carrying its name (or dropped only as part of a piece below the minimum size).

## Takeaways

- Containment properties miss truncation. Test coverage in both directions.
- Two copies of one rule drift; when the index and a reader of the index compute the same
  boundaries, give them one function.
