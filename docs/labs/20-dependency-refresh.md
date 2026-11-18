# Lab 20: dependency refresh: bump the framework pins and fix what breaks

## Goal

Do the monthly refresh: read the changelogs, bump `google-adk`, `langgraph`, `langchain`,
`pydantic-ai`, `litellm` and the OpenInference instrumentors (and `opentelemetry-sdk` as far
as `google-adk` allows it), find the constraints that hold a pin back, including the one the
resolver never checks, run the whole suite, and prove with a named experiment and
`slop eval diff` that nothing regressed.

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
- Related: [lab 31](31-framework-migration.md) ports a graph between frameworks and proves
  it behaves the same, with the same diff discipline; [lab 17](17-provider-swap.md) adds the
  provider packages a cloud run needs, which this lab's pins must keep resolvable.

## Background

`pyproject.toml` pins every framework exactly (`google-adk==2.14.1`, `langgraph==1.2.22`,
`langgraph-checkpoint-sqlite==3.1.3`, `langchain==1.5.1`, `langchain-core==1.8.3`,
`langchain-ollama==1.1.0`, `pydantic-ai-slim[openai]==2.70.0`, `pydantic-evals==2.70.0`,
`litellm==1.110.0`, `opentelemetry-sdk==1.45.2` and the four
`openinference-instrumentation-*` packages), `uv.lock` holds the resolution, and
`make install` is `uv sync`. The installed packages' own constraints are the puzzle.
`google-adk` 2.14.1 requires `opentelemetry-api` and `opentelemetry-sdk` between 1.39 and
1.45.2 and `google-genai<3`; `langchain` 1.5.1 requires `langgraph>=1.2.12,<1.3` and
`langchain-core>=1.8,<2`; `litellm` 1.110.0 requires `openai>=2.20,<4` and
`pydantic-ai-slim[openai]` 2.70.0 requires `openai>=3.31,<4`. Those two overlap now. Until
`litellm` 1.108 they did not: every `litellm` release capped `openai` below 3 while every
`pydantic-ai` from 2.32 on required 3 or newer, which held `pydantic-ai` at 2.31.1, because
PydanticAI's Ollama path (`OllamaModel`, `OllamaProvider`, `OpenAIChatModelSettings` in
`src/slop_academy/llm.py`) runs on the `openai` package and the ADK engine's runs on
`litellm`. Re-check that pair first; it is the one that has blocked a refresh before.

Then read the constraint the resolver never sees. `google-adk`'s optional extras (`extensions`,
`all`, `test`) declare `litellm>=1.84,<1.106.3`, the range ADK's `LiteLlm` wrapper is tested
against, but this project installs `litellm` on its own, not through an ADK extra, so `uv lock`
never checks that range and a `litellm` outside it resolves without a word. Decide whether that
is acceptable and what would prove it: the offline tool-carrying test in
`tests/test_adk_idioms.py` and `make smoke`'s ADK case are the two checks that run `LiteLlm`
itself. `uv lock --upgrade-package <name>` tells you what blocks a move, in its resolution
error, and the PyPI metadata (`requires_dist`, with the `extra ==` lines kept) tells you what
it never will.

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
  `SLOP_TRACING=phoenix slop ask ...` covers the instrumentors; `make adk-web` covers the
  ADK dev UI entry point.
- `slop doctor` after `uv sync`: the model server, the models and the store are checked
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
slop eval run -e chain -n 40 -x lab20-deps-before --note "pins as committed"
slop compare -n 40 -x lab20-deps-before --note "all engines, committed pins"
# bump, fix, make lint, make test, make smoke, then:
slop eval run -e chain -n 40 -x lab20-deps-after --note "google-adk, langgraph, langchain bumped to <versions>"
slop compare -n 40 -x lab20-deps-after --note "all engines, bumped pins"
slop eval list
slop eval diff <lab20-deps-before run> <lab20-deps-after run>
slop eval diff <lab20-deps-before compare> <lab20-deps-after compare>
slop eval run -e chain -n 40 --check
slop eval history -p lab20-
```

`slop eval diff` pairs two comparisons result by result on matching label and dataset, so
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

1. Which constraint held `pydantic-ai` back until `litellm` 1.108, which packages share the
   constrained dependency, and what were the three ways out? Which constraint in the current
   set does the resolver never check, and how would you know it had been broken?
2. Why must the before-arm run from a clean tree at the committed pins, and which fields of
   the experiment record would betray a mistake there?
3. What does `slop eval diff` pair when both records are comparisons, and why is a red-team
   row that moved the first one to chase after a bump?

---

Solution notes: [solutions/20-dependency-refresh.md](solutions/20-dependency-refresh.md). Open them only after attempting the lab.
