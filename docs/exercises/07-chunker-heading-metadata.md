# Exercise 07: after a re-ingest, every result lost its section

## The report

> I re-ingested after updating, and now every documentation result has a blank section.
> `./slop search` prints the source and path but no heading, the excerpts the model sees carry the
> page title where the section used to be, and the retrieval eval fell well below the baseline.
> Results from this repository's own code still show their `Class.method` headings. The ingest
> also re-embedded the whole corpus, though the docs had not changed.

## Reproduce

```bash
git switch -c hunt-07
git apply scripts/exercises/07-chunker-heading-metadata.patch
git commit -qam "Exercise 07"
```

Offline, on a two-section document:

```bash
uv run python -c 'from slop_academy.corpus.chunk import chunk_document
from slop_academy.corpus.load import Document
text = "# Top\n\n" + "words " * 30 + "\n\n## Sub\n\n" + "more words " * 30
doc = Document(source="s", path="a.md", title="T", url=None, text=text)
print([c.heading for c in chunk_document(doc)])'
```

With the embedding model, in a copy of your data dir (see the
[README](README.md#keep-your-real-data-out-of-it); the ingest rewrites the index and takes as
long as a first ingest):

```bash
./slop ingest
./slop search "interrupt and Command resume"
./slop eval run --retrieval-only -d golden -x hunt-07
```

Offline check (fails until fixed):

```bash
uv run pytest -q tests/test_corpus.py::test_chunking_keeps_heading_path_and_stable_ids
```

## Hints

<details><summary>Hint 1</summary>

Code chunks keep their headings and markdown chunks lose them, so the two chunkers part ways
somewhere. Find where a markdown chunk's heading is built.

</details>

<details><summary>Hint 2</summary>

Print what the header splitter returns for one section, metadata included, before anything
else touches it.

</details>

## Done when

- the offline check and `make test` pass;
- the snippet prints `['Top', 'Top > Sub']`;
- after another re-ingest, the retrieval eval is back at the baseline, and you can explain why
  the defect made the ingest re-embed everything.
