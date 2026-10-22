# Lab 20: dependency refresh: bump the framework pins and fix what breaks

## Goal

Do the monthly refresh: read the changelogs, bump `google-adk`, `langgraph`, `langchain`,
`pydantic-ai` and the OpenInference instrumentors (and `opentelemetry-sdk` once
`google-adk` allows it), resolve the `litellm` / `openai` constraint as the first puzzle,
run the whole suite, and prove with a named experiment and `slop eval diff` that nothing
regressed.

## Background

`pyproject.toml` pins every framework exactly (`google-adk==2.9.1`, `langgraph==1.2.11`,
`langgraph-checkpoint-sqlite==3.1.1`, `langchain==1.4.1`, `langchain-core==1.6.3`,
`langchain-ollama==1.1.0`, `pydantic-ai-slim[openai]==2.31.1`, `pydantic-evals==2.31.1`,
`litellm==1.101.0`, `opentelemetry-sdk==1.42.1` and the four
`openinference-instrumentation-*` packages), `uv.lock` holds the resolution, and
`make install` is `uv sync`. The installed packages' own constraints are the puzzle:
`litellm` 1.101.0 requires `openai>=2.20,<3` (1.106.2 still does), `google-adk` 2.9.1
requires `opentelemetry-api` and `opentelemetry-sdk` between 1.39 and 1.42.1, `langchain`
1.4.1 requires `langgraph>=1.2.11,<1.3` and `langchain-core<2`. The newest `pydantic-ai`
wants an `openai` that `litellm` does not accept yet, which is what blocks a plain bump;
PydanticAI's Ollama path (`OllamaModel`, `OllamaProvider`, `OpenAIChatModelSettings` in
`src/slop_academy/llm.py`) runs on the `openai` package too, so the choice is: wait for
`litellm`, pin `openai` to the last 2.x and bump `pydantic-ai` only as far as the resolver
allows, or split the extras so the ADK engine's LiteLLM path and the PydanticAI path stop
sharing a constraint. `uv lock --upgrade-package <name>` tells you which, in its
resolution error.

The code that depends on version-specific behaviour is marked. `langgraph_rag.py` relies on
`context_schema` and `langgraph.runtime.Runtime` (its docstring calls this the 1.x way);
`lc_agent.py` on `create_agent`'s `hook_config(can_jump_to=...)`, `wrap_model_call` and
`ToolStrategy`; `pydantic_ai.py` on `output_type=[ToolOutput(Answer), str]`,
`NativeOutput`, `openai_reasoning_effort="none"` and the capability hooks its docstring
names for a specific version; `adk/agent.py` on `google.adk.workflow`'s `Workflow`,
`START` and `Event(route=...)`, the `Context` callback signatures and
`LiteLlm(think=False)`; `tracing.py` on each instrumentor's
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
slop eval run -e chain -n 40 -x deps-before --note "pins as committed"
slop compare -n 40 -x deps-before --note "all engines, committed pins"
# bump, fix, make lint, make test, make smoke, then:
slop eval run -e chain -n 40 -x deps-after --note "google-adk 2.12, langgraph 1.2.16, langchain 1.4.6"
slop compare -n 40 -x deps-after --note "all engines, bumped pins"
slop eval list
slop eval diff <deps-before run> <deps-after run>
slop eval diff <deps-before compare> <deps-after compare>
slop eval run -e chain -n 40 --check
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

---

Solution notes: [solutions/20-dependency-refresh.md](solutions/20-dependency-refresh.md). Open them only after attempting the lab.
