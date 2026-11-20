# Models: what the app loads, where it comes from, and what it is

Every model the app loads, with its source, version, format, digest and licence. Digests are
shortened to 12 characters; Ollama prints the same prefixes in `ollama list`. Checked on
2026-11-19.

## Ollama tags

`make models` pulls each base by tag and builds the app's tags from `ollama/*.Modelfile`. A tag
can move on the registry, so the digests below are the record: after every `make models`, run

```sh
uv run python scripts/model_table.py --check docs/models.md
```

which exits 1 when a tag's digest differs from this table. `uv run python scripts/model_table.py`
prints the rows afresh from the server (`/api/tags` and `/api/show`, which load nothing). The
tag digest is of Ollama's manifest; the weights blob is the GGUF file the manifest's FROM line
names. Each experiment record carries the tag digests of the run (`weights` in
`experiment.json`), and `slop eval diff` lists a changed digest as a setting that differs.

| tag | built from | source | tag digest | base digest | weights blob (sha256) | format | parameters | quantization | licence |
|---|---|---|---|---|---|---|---|---|---|
| `slop-llama-guard3` | `llama-guard3:1b` | registry.ollama.ai, `ollama pull llama-guard3:1b` | `ffdc20446ecd` | `494147e06bf9` | `f2380ab40b82` | gguf | 1.5B | Q8_0 | Llama 3.2 Community License |
| `slop-nomic-embed-text` | `nomic-embed-text` | registry.ollama.ai, `ollama pull nomic-embed-text` | `638fefc709dc` | `0a109f422b47` | `970aa74c0a90` | gguf | 136.73M | F16 | Apache-2.0 |
| `slop-qwen3-4b-instruct` | `qwen3:4b-instruct` | registry.ollama.ai, `ollama pull qwen3:4b-instruct` | `73cb33de900a` | `0edcdef34593` | `85e4a5b7b8ef` | gguf | 4.0B | Q4_K_M | Apache-2.0 |

Licences, read rather than named: Qwen3 and nomic-embed-text are Apache-2.0, which allows use,
modification and redistribution with the notice kept. Llama Guard 3 is under the Llama 3.2
Community License: redistribution must include the licence and a "Built with Llama" notice,
use must follow Meta's acceptable use policy, and products with more than 700 million monthly
users need a separate licence from Meta.

## Hugging Face

| model | used by | source and revision | files | format | licence |
|---|---|---|---|---|---|
| `Qdrant/bm25` | hybrid search (`vector_config=hybrid`, the default), through fastembed | huggingface.co/Qdrant/bm25 at `22b8d2af71a7` | `config.json` and a stopword list per language | text: no weights, BM25 is a formula | Apache-2.0 |

fastembed downloads `Qdrant/bm25` once, into the fastembed cache, from the repository's main
branch: the app does not pin the revision. The files carry no code and no weights, so the
risk is a changed stopword list, which would show up as a change in hybrid retrieval scores.

## Format policy

safetensors, GGUF and ONNX load; pickle formats do not. `slop_academy.supply_chain.check_weights()`
decides by the file's first bytes and refuses pickle without unpickling it. The labs that pull
more models (rerankers, sparse and late-interaction encoders, base models for fine-tuning)
add their rows here when you do them.
