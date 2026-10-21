# Solution 07: the markdown chunker read the header markers instead of the header names

## Diagnosis path

1. **Narrow it to one chunker.** Python chunks still have headings, markdown chunks have none,
   so the problem is in `chunk_markdown()` in `src/slop_academy/corpus/chunk.py`, not in
   storage or display. The offline snippet confirms it: `['', '']` for a document with two
   sections.
2. **Look at the splitter's output.** `MarkdownHeaderTextSplitter` returns each section with
   metadata keyed by the names it was configured with:
   `{"h1": "Top", "h2": "Sub"}`. Those values are correct.
3. **Read the join.** `HEADERS` became a dict, `{"#": "h1", "##": "h2", "###": "h3"}`, which
   reads well and feeds the splitter correctly through `list(HEADERS.items())`. The heading is
   then built with `for k in HEADERS`, and iterating a dict yields its keys: `#`, `##`, `###`.
   None of those is a metadata key, the `if k in section.metadata` filter drops all three, and
   the heading is the empty string. Before the refactor it was a list of pairs unpacked as
   `for _, k in HEADERS`, which picked the names.
4. **Explain the side effects.** The chunk id is a hash of source, path, heading and text
   (`chunk_id()`), so every markdown chunk got a new id, and incremental ingest saw an entirely
   new corpus and re-embedded all of it. Eval cases match expected sources by source, path and
   heading prefix (`ExpectedSource.matches()` in `src/slop_academy/evals/datasets.py`), so every
   case that names a section stopped matching anything, which is the retrieval eval drop. And
   `format_context()` falls back to the page title when the heading is empty, so the model lost
   the section context too.

## Root cause

A refactor from a list of pairs to a dict kept the loop body but changed what iteration yields.
Nothing fails: an empty heading is a valid heading.

## Fix

```python
heading = " > ".join(section.metadata[k] for k in HEADERS.values() if k in section.metadata)
```

(or go back to the list of pairs). Then re-ingest: ids change back, so the ingest re-embeds the
markdown again, and the eval returns to the baseline.

## Why the suite caught it

`test_chunking_keeps_heading_path_and_stable_ids` in `tests/test_corpus.py` asserts that a
nested section gets the heading path `Top > Sub`. Without that assertion, the rest of the suite
would have passed: retrieval tests check that the right chunk comes back, and an empty heading
does not change which chunk that is.

## Takeaways

- Metadata that does not change retrieval directly (headings, URLs, line ranges) still drives
  citations, eval matching and ids. Test it explicitly.
- An ingest that re-embeds an unchanged corpus is a symptom: ids changed, so something in their
  inputs changed.
