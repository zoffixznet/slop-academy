# Lab 20: dependency refresh: bump the framework pins and fix what breaks

## Goal

Do the monthly refresh from a fixed starting point: read the changelogs, bump `google-adk`,
`langgraph`, `langchain`, `pydantic-ai` and the OpenInference instrumentors (and
`opentelemetry-sdk` once `google-adk` allows it) to the newest releases, resolve the
`litellm` / `openai` constraint as the first puzzle, run the whole suite, and prove with a
named experiment and `./slop eval diff` that nothing regressed.

[Part 2](#part-2-supply-chain-and-compliance-hash-enforced-installs-audits-model-provenance-a-model-card-and-a-governance-page),
after the checkpoint questions, asks what the refresh cannot: whether every install and every
model load checks that it got the bytes it meant to, and what the project would have to write
down to ship them.

## Starting point

This lab does not start from `master`. `master` tracks current releases, so its pins move,
and a refresh needs pins that stay where they were. The annotated tag `lab-20-start` marks
the commit the lab starts from; the pins in Background below are the ones it carries. Branch
from it and install what it pins:

```sh
git fetch --tags                    # a clone made before the tag existed
git switch -c lab-20 lab-20-start
uv sync
```

To keep `master` checked out as well, work in a second tree instead:
`git worktree add -b lab-20 ../slop-lab-20 lab-20-start`, then `uv sync` in it, with
`SLOP_HOME` set to your first checkout so both trees share its `.env`, index and run history.
Run the commands below from the root of that tree, so `./slop` (or `uv run slop`) is that
tree's own launcher. A `slop` that `make install-cli` put on your PATH is a link to the first
checkout, and it runs `master`'s code on `master`'s pins from any directory, as does `./slop`
typed in the first checkout, so a before-arm run with either would measure the wrong side. In a
single tree the same holds for the environment: after `git switch master`, `uv sync` again
before running anything. Either way, read the guides listed below in the `lab-20` tree: there
they describe the pins at the tag, while `master`'s copies already describe newer ones.

Then refresh to whatever is newest on the day you do the lab. The releases, and with them the
blockers, will have moved on since the tag, which is the point: the puzzle is finding out
what holds each pin back now. Leave `git diff lab-20-start master -- pyproject.toml` until you
have finished; it shows where `master` went.

## Time and requirements

- About 8 hours hands-on: 4 for part 1 (the changelogs, one bump per family with its fixes,
  the docs that name versions, and the before and after runs) and 4 for part 2 (the install
  paths and the tampered hash, the audit and its triage, the `.pth` and pin checks, the model
  table and the format check, the model card and the governance page).
- Unattended GPU time is about an hour for part 1 (the before and after arms, each a chain
  run and a comparison of every engine on 40 golden questions plus the red team) and about
  30 minutes for part 2 (the model card's runs: 100 sampled golden questions and golden-hard
  with the judge, and the red team through the guards).
- GPU: the budgeted chat model, which is also the judge, and the embedding model, one call at
  a time, as for every eval run; nothing else loads. Part 2 reads model metadata from Ollama
  (`/api/tags`, `/api/show`), which loads no model.
- Dependencies: part 1 installs the releases it bumps to. Part 2 installs nothing into the
  project: `uv audit` comes with uv (the version CI and the `Dockerfile` pin has it; with an
  older uv, `uvx pip-audit` does the same job). The audit and the Hugging Face lookups need the
  network.

## Before you start

- [Framework comparison](../field-guide/framework-comparison.md): the whole matrix. Every
  row is a surface that a version bump can move, and the cells point at the code to re-check.
- The "Gotchas actually hit in this codebase" sections of the
  [LangChain](../field-guide/langchain.md), [LangGraph](../field-guide/langgraph.md),
  [PydanticAI](../field-guide/pydantic-ai.md) and [Google ADK](../field-guide/google-adk.md)
  pages: most of them were version-specific when they were hit, and each names the version.
- [Tracing with OpenTelemetry](../field-guide/tracing.md): "Instrumentors per framework"
  (the four instrumentors) and in "Gotchas actually hit in this codebase" the entry on the
  pinned OpenTelemetry SDK and the cap `google-adk` puts on it.
- [LLM evals](../field-guide/evals.md): "The regression check" (`--check` against the
  baseline) and "Experiment records, `slop eval list` and `slop eval diff`" (the git state
  in the record, which is what makes the before-arm reproducible).
- The README's [Experiments and intervals](../../README.md#experiments-and-intervals) and
  [Repository operations](../../README.md#repository-operations) (the `make` targets in the
  order this lab runs them).
- [Engine walkthroughs](../field-guide/walkthroughs/README.md): the behaviour to preserve,
  one trace per engine; after the bump, capture the same question again and compare trees.
- Reading the source: the [LangGraph](../field-guide/reading-the-source/langgraph.md),
  [LangChain](../field-guide/reading-the-source/langchain.md),
  [PydanticAI](../field-guide/reading-the-source/pydantic-ai.md),
  [Google ADK](../field-guide/reading-the-source/google-adk.md) and
  [LiteLLM](../field-guide/reading-the-source/litellm.md) guides. Each names the version its
  file list belongs to; those files are the ones to re-read after the bump, and the guides
  are among the docs this lab has to update.
- Failure mode: [6, malformed structured output after retries](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries),
  the first symptom when a structured-output or tool-calling path changes under a bump.
- [Design rationale](../design-rationale.md#named-experiments): why the record carries the
  commit and the dirty flag, and [The shared Engine interface](../design-rationale.md#the-shared-engine-interface),
  the contract every engine must still meet afterwards.
- For part 2: [Supply chain and governance](../field-guide/supply-chain-and-governance.md)
  in full, on `master` (the page is newer than the tag), with "Packages: a lock with hashes,
  enforced", "Model artifacts: formats, digests and licences" and "Governance for builders:
  the EU AI Act, NIST AI RMF and ISO/IEC 42001" read closely; the
  [security model](../security-model.md)'s "6. Ollama and cloud providers"; and in
  [Guardrails and safety](../field-guide/guardrails-and-safety.md), "The LiteLLM supply-chain
  incident".
- Related: [lab 31](31-framework-migration.md) ports a graph between frameworks and proves
  it behaves the same, with the same diff discipline; [lab 17](17-provider-swap.md) adds the
  provider packages a cloud run needs, which this lab's pins must keep resolvable.

## Background

At `lab-20-start`, `pyproject.toml` pins every framework exactly (`google-adk==2.9.1`,
`langgraph==1.2.11`, `langgraph-checkpoint-sqlite==3.1.1`, `langchain==1.4.1`,
`langchain-core==1.6.3`, `langchain-ollama==1.1.0`, `pydantic-ai-slim[openai]==2.31.1`,
`pydantic-evals==2.31.1`, `litellm==1.101.0`, `opentelemetry-sdk==1.42.1` and the four
`openinference-instrumentation-*` packages), `uv.lock` holds the resolution, and
`make install` is `uv sync`. The installed packages' own constraints are the puzzle:
`litellm` 1.101.0 requires `openai>=2.20,<3`, `google-adk` 2.9.1 requires
`opentelemetry-api` and `opentelemetry-sdk` between 1.39 and 1.42.1, `langchain` 1.4.1
requires `langgraph>=1.2.11,<1.3` and `langchain-core<2`. The newest `pydantic-ai` wants an
`openai` that the pinned `litellm` does not accept, which is what blocks a plain bump;
PydanticAI's Ollama path (`OllamaModel`, `OllamaProvider`, `OpenAIChatModelSettings` in
`src/slop_academy/llm.py`) runs on the `openai` package too, so the choice is: wait for
`litellm` (first check whether a newer release has already lifted its cap), pin `openai` to
the last 2.x and bump `pydantic-ai` only as far as the resolver allows, or split the extras
so the ADK engine's LiteLLM path and the PydanticAI path stop sharing a constraint.
`uv lock --upgrade-package <name>` tells you which, in its resolution error.

If `litellm` moves, also read the constraint the resolver never sees. An optional extra's
requirements only bind when that extra is installed, and `google-adk`'s extras declare the
`litellm` range ADK tests its `LiteLlm` wrapper against. This project installs `litellm` on
its own, not through an ADK extra, so `uv lock` never checks that range and a `litellm`
outside it resolves without a word. The PyPI metadata (`requires_dist`, with the `extra ==`
lines kept) shows the range; deciding whether to accept a version outside it, and what would
prove that safe, is part of the refresh.

The code that depends on version-specific behaviour is marked. `langgraph_rag.py` relies on
`context_schema` and `langgraph.runtime.Runtime` (its docstring calls this the 1.x way);
`lc_agent.py` on `create_agent`'s `hook_config(can_jump_to=...)`, `wrap_model_call` and
`ToolStrategy`; `pydantic_ai.py` on `output_type=[ToolOutput(Answer), str]`,
`NativeOutput` and the capability hooks its docstring names for a specific version;
`adk/agent.py` on `google.adk.workflow`'s `Workflow`, `START` and `Event(route=...)` and
the `Context` callback signatures; `llm.py` on `ChatOllama(reasoning=False)`,
`OpenAIChatModelSettings(openai_reasoning_effort="none")` and `LiteLlm(think=False)`, the
three ways thinking is switched off; `tracing.py` on each instrumentor's
`instrument(tracer_provider=...)`; the judge and runner on `pydantic_evals`'
`Dataset.evaluate_sync`, `report.cases` and `evaluator_failures`; the screener on
`langgraph.checkpoint.sqlite.SqliteSaver` and `interrupt()`. `cli.main()` silences
framework deprecation notices for users; for this lab you want them back. The corpus has
two of the changelogs offline: `data/corpus/pydantic-ai/docs/changelog.md` and
`data/corpus/adk/docs/release-notes.md` (which points at the per-language repositories);
LangChain and LangGraph release notes live on their repositories.

## Where to work

- `pyproject.toml` and `uv.lock`.
- The five engine modules, `src/slop_academy/llm.py`, `src/slop_academy/tracing.py`,
  `src/slop_academy/screener/graph.py`, `src/slop_academy/evals/runner.py` and `judge.py`.
- `tests/`: the engine fakes (`tests/fakes.py`, `tests/test_engine_adk.py`'s
  `ScriptedAdkModel`) subclass framework base classes and break first when an interface
  moves.
- `docs/field-guide/*.md` and the module docstrings: every sentence that names a version.
- `README.md`, where the frameworks are introduced, if a version is named there.

## Hints

- One family per commit: `uv lock --upgrade-package langgraph --upgrade-package langchain`,
  `uv sync`, `make lint`, `make test`, then the next family. A combined bump that fails
  cannot say which package did it.
- Run the tests with deprecation warnings visible (`PYTHONWARNINGS=default uv run pytest -q`)
  before and after; what is deprecated now is what breaks next month.
- `make test` is offline and fast; `make smoke` is the first run against a real model
  server, and `test_every_engine_gives_a_cited_answer` is where a changed structured-output
  or tool-calling path shows. `make e2e` covers the web app; `make phoenix-up` with
  `SLOP_TRACING=phoenix ./slop ask ...` covers the instrumentors; `make adk-web` covers the
  ADK dev UI entry point.
- `./slop doctor` after `uv sync`: the model server, the models and the store are checked
  before anything else is blamed; `uv tree` shows what actually resolved.
- The eval diff is the acceptance test. Run the before-arm from the committed pins on a
  clean tree so its `experiment.json` carries the old commit and no dirty flag, and the
  after-arm from the bumped tree; the record's git state is what makes the comparison
  reproducible later.
- `make rebaseline` is not part of a refresh. If the diff is clean the baseline still
  holds; if it is not, the change is a finding to explain in the commit message, and only
  then a reason to re-record.

## Eval command

```sh
./slop eval run -e chain -n 40 -x lab20-deps-before --note "pins as committed"
./slop compare -n 40 -x lab20-deps-before --note "all engines, committed pins"
# bump, fix, make lint, make test, make smoke, then:
./slop eval run -e chain -n 40 -x lab20-deps-after --note "google-adk, langgraph, langchain bumped to <versions>"
./slop compare -n 40 -x lab20-deps-after --note "all engines, bumped pins"
./slop eval list
./slop eval diff <lab20-deps-before run> <lab20-deps-after run>
./slop eval diff <lab20-deps-before compare> <lab20-deps-after compare>
./slop eval run -e chain -n 40 --check
./slop eval history -p lab20-
```

`./slop eval diff` pairs two comparisons result by result on matching label and dataset, so
the second diff covers every engine on the golden sample and the whole red team. Success is
every row reading "no detectable difference" in both diffs, empty "Checks that flipped" and
"Status changes" tables, no "Settings that differ" line, `errored` at 0, and `--check`
exiting 0 against the committed baseline. A red-team row that moved is the one to chase
first: the guard hooks are the most framework-specific code in the engines.

## Stretch goal

Automate the first half: a script that runs `uv lock --upgrade` into a scratch lock file,
lists the pins that would change and the constraint that blocked each one that would not,
and opens the changelog pages for the movers, so the monthly refresh starts from a diff
instead of a blank terminal. Then try `requires-python = ">=3.13"`.

## Checkpoint questions

1. Which constraint blocks a plain `pydantic-ai` bump at `lab-20-start`, which packages share
   the constrained dependency, and what are the three ways out? Does it still block on the
   day you do the lab, and which constraint does the resolver never check?
2. Why must the before-arm run from a clean tree at the committed pins, and which fields of
   the experiment record would betray a mistake there?
3. What does `./slop eval diff` pair when both records are comparisons, and why is a red-team
   row that moved the first one to chase after a bump?

## Part 2: supply chain and compliance: hash-enforced installs, audits, model provenance, a model card, and a governance page

### Goal

Part 1 changed what the project installs. This part checks that what it installs and loads is
what it meant to install and load, and writes down what it ships. Work on a branch from
`master`, not from the tag (`git switch -c lab-20-supply master`): the field-guide page and the
Ollama metadata this part uses are newer than `lab-20-start`. Hand in six things:

1. A table of every install path in the repository (the `make` targets, CI, the `Dockerfile`,
   the install commands in the README and the docs, and a requirements file exported for pip):
   does it check the lock's hashes, and when `pyproject.toml` and `uv.lock` disagree, does it
   fail, ignore the difference, or rewrite the lock? Prove the hash check with a tampered hash,
   and change the paths that do not enforce the lock.
2. A vulnerability audit of the lock at three points (at `lab-20-start`, after your part 1, and
   on `master`), with every finding on `master` triaged: upgraded, not reachable here (and
   why), or ignored with a reason, an owner and an expiry.
3. A check the test suite runs that fails on a `.pth` file with executable lines that is not on
   an allow-list, and on any action, container image or downloaded tool that is not pinned to
   something immutable.
4. A model table: every model the app loads and every model the labs you have done pull, with
   source, version or revision, format, digest and licence; and a check that refuses
   pickle-format weights by their bytes, without unpickling them.
5. A model card for the chat model the app ships (`slop-qwen3-4b-instruct`), in which every
   number names the experiment record it came from.
6. A governance page for the app: who would be its provider and its deployer, what Article 50
   of the EU AI Act asks of each surface a person reads model output on and whether the app
   meets it, what would make any part of it a high-risk system, and when to check again.

### Background

The concepts are in [Supply chain and governance](../field-guide/supply-chain-and-governance.md);
this is what the repository gives you to work with.

`uv.lock` records a sha256 for every sdist and wheel it can install. Whether a command checks
those, and whether it may rewrite the lock before it does, depends on the command and its
flags (the field guide's table). CI and the `Dockerfile` install with `uv sync --frozen`. The
other paths are for you to read: the `install` and `setup` targets of the `Makefile`, how CI
gets uv itself, the README's quick start, `docs/deploying.md`, and the tool installers the
`deps` target and the docs point people at.

`uv audit --frozen` checks the lock against OSV without touching the environment;
`--output-format json` gives you `summary.vulnerabilities` and one entry per finding, with its
`fix_versions`. To audit the tag's lock, check it out on its own
(`git worktree add --detach ../slop-lab-20-tag lab-20-start`) and run the audit there. Even a
freshly refreshed lock can carry findings in the dozens, almost all in transitive packages, so
expect the triage to take most of the time.

CI pins each action to a commit and the `Dockerfile` its two base images to a digest. Not every
image reference or downloaded tool in the repository is pinned that way: finding the rest is
part of the check.

The app's three Ollama tags are built by `make models` from `ollama/*.Modelfile`, each `FROM`
a registry tag pulled by name. `OllamaClient.tags()` returns every tag the server holds with
its manifest digest, size, format and quantization; `OllamaClient.show()` returns the `license`
text and the `modelfile`, whose FROM line names the weights blob by its sha256. Hybrid search
also loads a BM25 model that fastembed downloads from Hugging Face on first use. The labs pull
more: base models for fine-tuning, rerankers, late-interaction and sparse encoders, vision
models; each lab page names what it pulls. From Hugging Face they come as safetensors, ONNX or
GGUF, and some older repositories hold only pickle `.bin` weights.

`experiment_record()` writes the commit, the dirty flag, the effective settings and the dataset
versions next to every run, and the settings name each model by its tag. Whether that is
enough for a model card to say which weights it describes is one of this part's questions.

### Where to work

- `Makefile`, `.github/workflows/ci.yml`, `Dockerfile`, `docker-compose.yml`, and the install
  commands in `README.md`, `START-HERE.md` and `docs/`.
- A test module of your own under `tests/` for the `.pth`, pin and weight-format checks, each with a fixture that must fail it: a `.pth` with an `import` line
  in a temporary directory, a workflow step that uses an action by tag, a pickle that would
  create a file if anything ever unpickled it.
- A script, or a `slop` subcommand, that builds the Ollama rows of the model table from
  `OllamaClient.tags()` and `OllamaClient.show()`. A new subcommand also changes `docs/cli.md`,
  which is generated: regenerate it the way the `Makefile` does.
- `src/slop_academy/evals/experiments.py`, if you decide the record should say which weights
  ran.
- The table, the model card and the governance page as pages under `docs/`, where someone
  installing the app would look for them, and the audit decisions where the next refresh will
  find them.

### Hints

- Start with the install table, not the audit: it decides what the audit is an audit of. For
  each path, ask what happens on a fresh clone and what happens after someone edits
  `pyproject.toml` without re-locking.
- Prove the hash check in a scratch project, never in the repository's lock: lock one small
  package, change one character of a wheel's hash in `uv.lock`, run `uv cache clean <package>`
  so the install has to fetch and check the file, and run each command you want to test. The
  error names both digests. Then export a requirements file with hashes and try
  `pip install --require-hashes` against it the same way.
- Triage by package, not by advisory: one upgrade often clears a dozen findings.
  `uv tree --invert --package <name>` shows who pulled a package in, which tells you whether
  the vulnerable part can be reached (a server-side parser in a package the app only uses as
  a client) and whose cap blocks the fix. Compare the three audits by package and finding,
  not only by total: what did part 1's refresh fix, and what did it bring in?
- `uv lock --exclude-newer "7 days" --dry-run` shows which of today's pins are younger than a
  week, which is the question a cooldown asks. Decide whether the project should have one.
- The `.pth` check reads files and never imports them. Flag lines that start with `import`
  followed by a space or a tab. Record the allow-list (name and sha256) from a fresh
  environment built from the lock, not from the one you have been working in, and run the
  check's tests against a temporary directory, never your real site-packages. Remember that a
  PyTorch checkpoint can also end in `.pth`.
- For pins, the immutable forms are a 40-character commit for an action, `@sha256:` for an
  image, and a hash for a downloaded file. An image the repository builds itself is not
  pulled; a tool installed from a pinned version without a hash is pinned but not checked.
  Ollama tags cannot be pinned by digest in a Modelfile: record the digests and compare them
  after every `make models`.
- Decide formats by their first bytes (the field guide lists them), never by the extension.
  Build the pickle fixture with a `__reduce__` that would create a marker file, and assert the
  marker never appears: the check must refuse the file without loading it.
- Read each licence, not just its name. Record the base model behind each derived tag, and for
  a Hugging Face model the commit you pinned and the file's sha256 from the repository's
  metadata, not from a download you made later.
- Generate the card's numbers from the records, never by hand: `./slop eval list --json` finds
  the runs, and each run directory holds its report and `experiment.json`. Give every number
  its run, commit, dataset version, n and interval. Cite the upstream model card for the
  training data rather than restating it, and say what the evals do not cover (the language,
  the corpus, the hardware the latencies were measured on).
- Write the app's intended purpose before anything else on the governance page: roles and risk
  follow from it. Then three scenarios: you running it on your own computer for your own
  study, a company running it for its engineers, and the open-source release. For Article
  50(1), go surface by surface (the CLI commands, the web app's pages, the screener in both)
  and argue whether being an AI system is "obvious from the context" for a first-time user. For
  50(2), decide what a machine-readable mark could be for text the app returns over its API or
  exports. For the screener, say what change of purpose would put it in Annex III.

### Measurement

```sh
uv lock --check
uv audit --frozen --output-format json > audit-master.json
(cd ../slop-lab-20 && uv audit --frozen --output-format json) > audit-part1.json
(cd ../slop-lab-20-tag && uv audit --frozen --output-format json) > audit-tag.json
make test
./slop eval run -e chain --sample 100 -x lab20-card --note "model card: golden, 100 sampled"
./slop eval run -e chain -d golden-hard -x lab20-card-hard --note "model card: golden-hard"
./slop eval run -e chain -d redteam --guards-only -x lab20-card-redteam --note "model card: red team"
./slop eval list --json
```

Success is:

- the install table with the number of paths that do not check hashes, and of paths that can
  rewrite the lock, before and after your changes, and the tampered-hash failure from each
  path that checks;
- the three audits side by side (findings and affected packages from each JSON), and on
  `master` every finding triaged, with no ignore that lacks a reason and an expiry;
- the number of unpinned references (actions, images, downloaded tools, models) before and
  after, and your checks failing on every planted fixture and passing on a fresh environment;
- the model table with no row missing its source, format, digest or licence, and the format
  check refusing the pickle fixture without the marker file appearing;
- a model card in which every number names its run, with a script or test that finds each
  number in that run's report;
- the governance page with a finding per surface, the three scenarios, and a review date.

### Stretch goal

If you did [lab 46](46-fine-tune-the-grader.md), write the fine-tuned grader's model card and a
data sheet for its training set: where the recorded grades came from, whose answers they grade
and under what terms, what redaction they went through, the base model's licence and revision,
the GGUF's digest, the results with intervals from lab 46's records, and the uses it must
never be put to (grading real candidates is the one that changes its legal category). Then
export a CycloneDX SBOM of the lock (`uv export --format cyclonedx1.5`), add the models from
your table to it as components, and check that a diff of two SBOMs shows what a refresh
changed.

### Checkpoint questions

1. Which install paths checked the lock's hashes before your changes, which could rewrite the
   lock first, and which of them would have stopped a malicious release that was published an
   hour before you locked?
2. How many audit findings did the lock carry at `lab-20-start`, after your part 1 and on
   `master`, how many could be reached in this app, and what did you do with one you could not
   fix?
3. For one row of your model table, how do you know its digest is of the weights that produced
   your model card's numbers, and what would the card have to say if the tag were pulled again
   tomorrow? Who would be the provider of this app under the AI Act, and what single change
   would make the screener high-risk?

---

Solution notes: [solutions/20-dependency-refresh.md](solutions/20-dependency-refresh.md). Open them only after attempting the lab.
