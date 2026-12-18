# Explaining the code: `slop explain`

`./slop explain` explains a piece of this repository's own code, or answers a question about
it, with citations down to the line. It reads from the `repo` corpus source, so run
`./slop ingest -s repo` once first.

```bash
./slop explain src/slop_academy/store/retriever.py:rrf_fuse
./slop explain src/slop_academy/engines/chain.py:ChainEngine.answer -q "When does it stop retrying?"
./slop explain src/slop_academy/corpus/chunk.py:L120-L160 --context
./slop explain src/slop_academy/citations.py --json
```

## What you can point it at

| Target | Meaning |
|---|---|
| `path` | The whole file. A long file is trimmed to its first definitions; the rest are listed in a note |
| `path:name` | A function, class, method (`Class.method`) or module-level name. A unique short name works too: `retriever.py:search` finds `Retriever.search` |
| `path:L10-L40` | The definitions overlapping those lines (`10-40`, `L12` and `12` work too) |
| `README.md:Heading` | A markdown section, matched on its heading |

Paths are relative to the checkout root, the working directory, or absolute. `--source`
picks another corpus source that holds code (the test fixtures, for example).

## What the model sees

1. **The target**, read from the file on disk and chunked exactly the way ingest chunks it.
   Explanations follow your edits without a re-ingest; when the file differs from the index,
   the output says so, since the related code below still comes from the index.
2. **Definitions**: chunks that define what the target calls, found by name. A name defined
   in more than two places (`answer`, `run`) is skipped rather than guessed.
3. **Callers**: chunks that use the target's name, other files first.
4. **Related**: a hybrid search (the same retriever every engine uses) over the source, with
   your question as the query when you ask one, filling up to five related chunks.

Related chunks go through the indirect-injection guard like any retrieval; the target does
not, because you chose it. The question goes through the input guards except the topic check
(the topic is the code). The answer is the same structured, cited `Answer` the engines
produce, with the same citation checks and retries.

`--context` lists every excerpt with its role and the reason it was picked. It is the first
thing to look at when an explanation misses something: either the right code was not in the
context, or it was and the model ignored it.

## Citations

Each citation quotes a short span of an excerpt. The command finds those lines in the file
and prints `path:Lx-Ly` for the quote itself, not for the whole chunk. When the quote cannot be
found (the model paraphrased, or the file changed), it falls back to the chunk's range.

## Things to try

- Compare `--context` for a function name used in one place with one used in many: the
  definition lookup is exact-name matching, the simplest thing that could work.
- Ask the same question with and without `-q` and see how the search part of the context
  changes.
- The budgets (`TARGET_CHARS`, `CONTEXT_CHARS`, `MAX_RELATED` in
  `src/slop_academy/explain.py`) are sized for an 8K context; with a larger model you can
  raise them and measure whether the answers get better.
