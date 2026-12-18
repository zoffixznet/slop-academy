# Contributing

How to set the project up for development, which checks a change has to pass, how to add a lab
or an exercise, and how commits are written. For what the project is and how to use it, start
with the [README](../README.md).

## Setting up

You need Python 3.12, [uv](https://docs.astral.sh/uv/), git and make. Ollama is needed to use
the app and for the smoke and browser suites, but not for the unit tests or lint.

```bash
make deps       # checks git, curl, make, uv and Ollama (DRY_RUN=1: only print the apt-get line)
make install    # uv sync: the virtualenv with the pinned dependencies
make test       # unit and API tests: no network, no Ollama
make lint
```

To run the app itself, add the models, the docs and the index:

```bash
cp .env.example .env    # optional: every setting has a working default
make setup              # install, models, ./slop corpus fetch, ./slop ingest, ./slop doctor
```

`./slop doctor` says what is still missing. Keep experiments away from your study data with a
separate data dir: `SLOP_DATA_DIR=./data-scratch` (any `data-*` directory is git-ignored).

## Checks

| Command | What it runs | Needs |
|---|---|---|
| `make test` | The unit and API suite, property tests and docs tests included, in parallel | nothing (a guard fails any network connection) |
| `make test-fast` | The same suite minus the tests marked `slow` (worktrees, subprocesses, property tests) | nothing |
| `make lint` | `ruff check` and `ruff format --check` over `src`, `tests` and `scripts` | nothing |
| `make fmt` | Formats and applies the safe ruff fixes | nothing |
| `make coverage` | The unit suite with line and branch coverage per module | nothing |
| `make mutate` | Mutation testing of the framework-neutral core, one module at a time ([mutation-testing.md](mutation-testing.md)) | nothing, but it takes a while |
| `make docs-check` | The docs scan and the docs tests only, in about half a minute | nothing |
| `make release-check` | Lint, the docs scan with commit messages, the docs tests, then the rest of the unit suite | nothing |
| `make smoke` | The CLI end to end against a real Ollama on the fixture corpus | Ollama with the models from `make models` |
| `make e2e` | The web app in headless Chromium against a real server and Ollama | the same, plus `make browser` (run for you) |
| `make a11y` | The accessibility audit of every web screen in headless Chromium, with fake engines | `make browser` (run for you) |
| `make screenshots` | Recaptures `docs/assets/` | the same as `make e2e` |

While working, run the test file you touched (`uv run pytest -q tests/test_explain.py`) and
ruff; run `make test` once a change is complete. The smoke and browser suites use a temporary
data dir, so they never touch your index or progress. They skip with a message when Ollama is
not reachable. Run them before merging anything that changes the engines, the guardrails, the
screener or the web app, since CI cannot. CI ([deploying.md](deploying.md#continuous-integration))
runs lint and the unit suite on every push and pull request, and builds the container image.

Unit tests never call a real model. Use the fakes in `tests/fakes.py` and the frameworks' own
test models (PydanticAI `FunctionModel` and `TestModel`, scripted LangChain chat models, a
scripted ADK `BaseLlm`), in-memory Qdrant and the fixture corpus in `tests/fixtures/corpus/`.
A test that changes behaviour covers the failure path as well as the success path.

### The release check

`make release-check` is the full offline gate: run it before tagging anything or opening the
repository to others. Its scan, `scripts/release_check.py`, reads every Markdown file at the
root, under `docs/` and under `evals/` and fails on:

- wording that only makes sense on the computer the text was written on, absolute home or
  `/tmp` paths, and graphics-card model names. Docs are written for any reader on any
  computer: say "the GPU" or give the size in GB, and use `$(mktemp -d)` or a `data-*`
  directory for scratch space;
- em-dashes, in the docs and (with `--commits`) in any commit message;
- a relative link to a file that does not exist, or an `#anchor` that is not a heading of the
  page it points at.

It does not run `make smoke` or `make e2e`; run those separately with Ollama up.

## The docs tests

The docs describe real code, and these tests keep them honest. They run in `make test`, and on
their own in `make docs-check`. When one fails after a code change, fix the page in the same
change.

| Test | What it holds the docs to |
|---|---|
| `tests/test_docs.py` | Every backticked `src/`, `tests/`, `docs/`, `evals/`, `scripts/` and `ollama/` path exists; the README's table of contents resolves; relative links resolve |
| `tests/test_docs_commands.py` | Every `slop` command in a shell block parses against the current CLI, and every `make` target named anywhere exists. A lab that asks for a command or engine that does not exist yet lists it in `ADDS` |
| `tests/test_docs_pages.py` | The screener, container, concepts-map and dataset-changelog pages match the code: topic tables, counts, compose services, settings, case ids |
| `tests/test_release_check.py` | The scan above, over the committed docs |
| `tests/test_field_guide_*.py` | Field-guide pages keep their sections and cite symbols that exist |
| `tests/test_reading_guides.py` | The source reading guides point at files in the installed packages, at the versions they name |
| `tests/test_walkthroughs.py` | The engine walkthroughs cite real files and symbols |
| `tests/test_lab_pages_27_38.py` | Labs 27 to 38 keep the section layout, and their reading lists point at headings and phrases that exist |
| `tests/test_learning_path.py` | The learning path covers every lab and exercise once, in the curriculum's order, with the same hours and prerequisites, and its totals add up; START-HERE.md quotes the same totals |
| `tests/test_solution_notes.py` | Solution notes cite code that exists; what a solution adds is listed in `ADDED` and must not exist yet |
| `tests/test_design_rationale.py`, `tests/test_failure_modes.py`, `tests/test_framework_comparison.py`, `tests/test_design_exercises.py`, `tests/test_first_hour.py` | Those pages keep their structure and every code pointer resolves |
| `tests/test_cli_reference.py` | `docs/cli.md` matches the live CLI: the generated blocks render byte for byte, every command has a section, and the exit codes and settings it names are real |
| `tests/test_cookbook.py` | Every cookbook recipe has its five parts, names code that exists, and its example still applies and passes its tests |
| `tests/test_framework_verdicts.py` | Every claim on the framework verdicts page has a footnote whose evidence still says what the page claims |
| `tests/test_glossary.py` | Glossary entries are short, in order, and point at pages, anchors and symbols that exist |
| `tests/test_agents_md.py` | AGENTS.md, the instruction file coding assistants load, stays short, and its commands, Make targets, paths and links are real |

Five more run in `make test` but not in `make docs-check`: `tests/test_cli_reference.py` (the
generated blocks in [cli.md](cli.md) match the CLI's help; `uv run python
scripts/cli_reference.py` rewrites them), `tests/test_cookbook.py` (every
[cookbook](cookbook.md) recipe applies, in order, to a copy of the repository and its tests
pass), `tests/test_glossary.py` (every [glossary](glossary.md) entry points at a page, heading
or symbol that exists), `tests/test_framework_verdicts.py` (every footnote on the [framework
verdicts](field-guide/framework-verdicts.md) page still matches its evidence: a quote, a
baseline metric, a commit or a symbol) and `tests/test_question_bank.py` (the screener bank
covers every topic, style and level, and every field-guide page and lab from 13 on grounds a
question).

The debugging and code-review exercises are held by `tests/test_exercises.py` and
`tests/test_review_exercises.py`, which apply every patch in a temporary worktree; they are
part of the main suite.

## Adding a lab

A lab is a task the reader does, not a solved feature: the code gets the extension point, never
the solution.

1. Write `docs/labs/<NN>-<short-name>.md` with the sections every lab has, in this order: Goal,
   Before you start (a reading list of field-guide sections, the walkthrough, the source
   reading guide and the design-rationale section it builds on), Background, Where to work,
   Hints, Eval command, Stretch goal, Checkpoint questions. Copy the layout of a recent lab.
2. If the lab needs a hook that does not exist, add it in a separate commit: small, off by
   default, with tests next to the existing ones (`tests/test_lab_hooks*.py`).
3. Place the lab in a level (and, after Level 1, a track) of `docs/labs/curriculum.yaml` with
   its hours, the labs it builds on, its field-guide pages and reading guides. An unplaced lab
   still shows up in `./slop curriculum`, but the tests fail.
4. Add it to the section of `docs/learning-path.md` for its level and track, with the same
   hours, to the numbered lab lists in `docs/labs/README.md` and `README.md`, in lab number
   order (Markdown shows a list's numbers counting up from its first item), and to the rows of
   `docs/field-guide/concepts-map.md` it deepens.
5. If its eval command names an option, command or engine the reader is asked to add, list
   it under the lab in `ADDS` in `tests/test_docs_commands.py`.
6. Have readers name their runs `labNN-...` (`./slop eval run -x labNN-first-try`), so the
   Curriculum and Experiments screens group them under the lab.

Solution notes live apart from the labs, in `docs/labs/solutions/`, and are kept out of the
repository corpus so `./slop ask` cannot hand them out. A note lists what its solution adds in
`ADDED` in `tests/test_solution_notes.py`.

## Adding an exercise

- **Debugging exercise.** A patch in `scripts/exercises/` that introduces one realistic defect,
  an entry in `scripts/exercises/exercises.toml` naming an offline check that passes without
  the patch and fails with it, a page in `docs/exercises/` written as the user's bug report,
  and a solution note in `docs/exercises/solutions/`. See
  [keeping the patches honest](exercises/README.md#keeping-the-patches-honest).
- **Code-review exercise.** A diff in `scripts/exercises/review/` with its planted problems, an
  entry in `review.toml` with the tests its author would cite as CI (they must pass with the
  diff applied) and the number of problems, the pull request's description in
  `docs/exercises/review/`, and a solution note that covers every planted problem with a line
  reference into the diff. See
  [keeping the diffs honest](exercises/review/README.md#keeping-the-diffs-honest).
- **System-design exercise.** A page and a solution note in `docs/exercises/design/` with the
  sections the existing ones have, added to `EXERCISES` in `tests/test_design_exercises.py`
  and to the index.

## Eval datasets and baselines

Cases live in `evals/datasets/`. A case id is never changed or reused. Changing an existing
case changes what a score on it means, so record every such change, with its reason, in
[the dataset changelog](evals/dataset-changelog.md); appending cases needs no entry. A new kind
of case goes in a new dataset file, so the existing files and their baselines stay comparable.
Re-recording `evals/baseline.json` (`make rebaseline`, `make rebaseline-hard`) needs Ollama and
time, and goes in its own commit that says what was run.

## Writing docs

Plain and specific, for a reader who has the repository and nothing else. Cite code as a
backticked path (`src/slop_academy/web/security.py`) or `path:Symbol`, link other pages
relatively, and show commands in fenced `bash` blocks, so the docs tests can check all three.
No emoji, no marketing words, no em-dashes.

## Commits

The history follows a few conventions:

- **Subject:** imperative mood, sentence case, no trailing period, no type or scope prefix. It
  says what the change does for someone reading the log: "Keep a resumed screener session from
  recording an answer twice", "Add labs 27 to 30: semantic caching, GraphRAG-lite, grader
  consistency and judge robustness".
- **Body:** when the reason is not obvious, a short body wrapped at about 72 columns says what
  was wrong and what happens now.
- **Scope:** one coherent change per commit, with its tests. Hooks, labs, index and README
  updates, and recorded baselines usually land as separate commits.
- **Text:** no em-dashes (the release check looks), and nothing about the computer the change
  was made on.

## Security

Report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md).
