# Instructions for coding agents

This file is read by AI coding assistants working in this repository, and is short on purpose:
it is loaded into every session. People start at [README.md](README.md). The contributor guide,
[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md), has the details; read its section on the task
before adding a lab, an exercise or an eval dataset.

## The project

A local-first course built around one RAG study agent. Five engines share one interface
(`src/slop_academy/engines/`), guardrails (`src/slop_academy/guardrails/`), hybrid retrieval
over Qdrant (`src/slop_academy/store/`) and an eval harness (`src/slop_academy/evals/`). The
`slop` CLI is `src/slop_academy/cli.py`; the web app is `src/slop_academy/web/`. Python, with
dependencies managed by uv.

## Commands

- One test file while you work: `uv run pytest -q tests/test_store.py`.
- Before you report a change as done: `make lint` and `make test`. Both must pass.
- Formatting: `make fmt`.
- After changing a CLI command, option or help text: `uv run python scripts/cli_reference.py`
  regenerates docs/cli.md.
- Docs only: `make docs-check`.

## Rules

- Unit tests never call a real model or the network. Use the fakes in `tests/fakes.py`, the
  in-memory Qdrant and the fixture corpus in `tests/fixtures/corpus/`.
- A failing test is information. Do not edit an existing test's input or expectation to make it
  pass unless the change is meant to change that behaviour, and then say so in the pull request
  with the reason.
- The patches and diffs under `scripts/exercises/` are deliberately broken: debugging exercises
  and review pull requests with planted problems. Never apply one to the code. When a change of yours stops one
  applying, regenerate it with its problems intact, as `docs/exercises/README.md` and
  `docs/exercises/review/README.md` describe.
- Local models share one GPU within a budget (`SLOP_VRAM_BUDGET_MB`, checked by `./slop vram`).
  Never add a default that loads a larger model, a second copy or parallel requests.
- Nothing personal in code, tests, docs or commits: placeholders such as jane.doe@example.com.

## Changes that can move answer quality

A green suite does not show that answers are still good. A change to retrieval, chunking,
prompts, guardrails or an engine needs an eval run before and after on the same index, with
both run names and the diff in the pull request:

```bash
./slop eval run --retrieval-only -x before  # on the base branch
./slop eval run --retrieval-only -x after   # on yours
./slop eval list                            # the two run names
./slop eval diff RUN_A RUN_B
```

Answer quality needs the model: `./slop eval run -n 20` before and after. If you cannot run them
(no Ollama, no index), say so in the pull request instead of claiming the change is safe.

## Writing

Docs, commit messages and pull requests: plain and specific, no emoji, no em-dashes. Commit
subjects are imperative and sentence case, without a type prefix. Cite code as backticked
paths, as the docs tests check them.
