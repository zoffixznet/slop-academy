# Lab 20 solution notes: the monthly dependency refresh

Open this only after attempting [the lab](../20-dependency-refresh.md).

## Approach

Start from what PyPI says, not from the changelogs. For every pin in `pyproject.toml`, fetch
the package's JSON record, print the latest release and the constraints it puts on the other
pins (`openai`, `opentelemetry-*`, `langgraph`, `langchain-core`, `pydantic`). Twenty lines of
Python turn the blank terminal into a map: which pins move freely, which are capped, and by
whom. The map for this month:

| pin | was | latest | moved to | blocked by |
|---|---|---|---|---|
| `google-adk` | 2.9.1 | 2.12.0 | 2.12.0 | |
| `langgraph` | 1.2.11 | 1.2.16 | 1.2.16 | |
| `langgraph-checkpoint-sqlite` | 3.1.1 | 3.1.2 | 3.1.2 | |
| `langchain` | 1.4.1 | 1.4.6 | 1.4.6 | |
| `langchain-core` | 1.6.3 | 1.6.12 | 1.6.12 | |
| `langchain-text-splitters` | 1.1.2 | 1.1.3 | 1.1.3 | |
| `litellm` | 1.101.0 | 1.106.2 | 1.105.3 | 1.106.x imports `mcp` on every tool call (below) |
| `openinference-instrumentation-google-adk` | 0.1.28 | 1.0.4 | 1.0.4 | |
| `pydantic-ai-slim[openai]`, `pydantic-evals` | 2.31.1 | 2.59.0 | stays | `litellm` needs `openai<3` |
| `opentelemetry-sdk`, `-exporter-otlp-proto-http` | 1.42.1 | 1.45.1 | stays | `google-adk` caps it at 1.42.1 |
| `langchain-ollama`, `langchain-qdrant`, the other three instrumentors | | | already latest | |

The first puzzle resolves itself once the constraint is read from the right side. `litellm`
1.106.2 (the newest) still requires `openai>=2.20.0,<3.0.0`. `pydantic-ai-slim`'s `openai`
extra required `openai>=2.45.0` at 2.31.1 and `openai>=3.0.0` from 2.32.0 on (`>=3.8.0` at
2.39, `>=3.19.0` at 2.50, `>=3.26.0` at 2.55). So 2.31.1 is not "as far as the resolver
allows"; it is the last release that can share a process with `litellm` at all. Of the lab's
three options: pinning `openai` to the last 2.x changes nothing (2.31.1 is already the
ceiling); splitting the extras does not work here because the ADK engine's Ollama path is
`LiteLlm`, so `litellm` is not optional, and dropping the `[openai]` extra while `openai` 2.x
stays installed would run PydanticAI 2.59's OpenAI model code against a client it no longer
supports, trading a resolver error for a runtime one; waiting for `litellm` is the honest
choice, and the check is one `uv lock` a month.

Everything that can move, moves, one family per commit: LangGraph and LangChain first, then
ADK with its instrumentor and LiteLLM, then a third commit that steps LiteLLM back from
1.106.2 to 1.105.3 after `make smoke` caught a regression that `make test` could not see
(next section). Before touching the working tree, both bumps were trial-resolved in a
scratch directory holding only `pyproject.toml` and `uv.lock` (`uv lock`
there needs no source), and the resolved set was installed with `uv sync --no-install-project`
to import-check the framework names this code uses. That is also where the two "cannot move"
errors below were captured without dirtying the tree.

## The code

No engine code changed. `langgraph_rag.py`'s `context_schema` and `Runtime`, `lc_agent.py`'s
`create_agent` with `hook_config`, `wrap_model_call` and `ToolStrategy`, `adk/agent.py`'s
`Workflow`, `START`, `Event(route=...)` and `Context` callbacks, `LiteLlm(think=False)`, the
instrumentors' `instrument(tracer_provider=...)`, `Dataset.evaluate_sync`, `SqliteSaver` and
`interrupt()` all behave as before, and the 297 existing unit tests pass unchanged. What did
change:

The pins, across the three commits:

```toml
"google-adk==2.12.0",
"langgraph==1.2.16",
"langgraph-checkpoint-sqlite==3.1.2",
"langchain==1.4.6",
"langchain-core==1.6.12",
"langchain-text-splitters==1.1.3",
"litellm==1.105.3",
"openinference-instrumentation-google-adk==1.0.4",
```

The regression. With the first two commits in, `make lint` and all 297 unit tests were green
and `make smoke` failed one case, `test_every_engine_gives_a_cited_answer[adk]`: `slop ask
--engine adk` exited 3 with "cannot reach Ollama at http://localhost:11434" while the other
four engines answered from the same server in the same run. The message is the project's
own: `classify_error` in `src/slop_academy/llm.py` maps LiteLLM's `APIConnectionError` to it.
LiteLLM wraps every exception from inside `completion()` in that class, so the server was
never the problem. A request with tools against a fake `/api/chat` endpoint (a twenty-line
`http.server` that echoes the body and returns one canned reply) showed the real error in a
second, without the model server:

```
File ".../litellm/main.py", line 5297, in completion
    from litellm.responses.mcp.chat_completions_handler import acompletion_with_mcp
File ".../litellm/proxy/_experimental/mcp_server/catalog.py", line 20, in <module>
    from mcp.types import CacheableResult
ModuleNotFoundError: No module named 'mcp'
```

`completion()` imports its MCP handler whenever `tools` is non-empty, and from 1.106.0 that
handler imports a proxy module that needs `mcp`, which is only in LiteLLM's `proxy` and `mcp`
extras. A request without tools takes a different branch, which is why the plain-chat check
passed. Reading `catalog.py` out of each release's wheel bisects it: absent up to 1.105.3,
present from 1.106.0 on. 1.105.3 is a patch on the 1.105 line published after 1.106.0, so it
is both the newest release without the import and a current one. Installing `litellm[mcp]`
would also fix it, but adds `mcp` and its dependencies to a process that never speaks MCP to
fix an import that should be lazy; stepping back one minor release costs nothing.

The unit suite drives the ADK engine through a scripted `BaseLlm`, so it never runs
`LiteLlm` at all. The test that closes that gap uses the production model factory and
LiteLLM's own `mock_response`, which short-circuits the HTTP call but not the code before
it, so it runs offline in milliseconds and fails on 1.106.2 with the same
`APIConnectionError`:

```python
def test_litellm_completes_a_tool_carrying_request_offline(settings, monkeypatch):
    from slop_academy.llm import adk_model, quiet_litellm

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    quiet_litellm()
    model = adk_model(settings.chat, settings)
    model._additional_args["mock_response"] = "ok"
    tool = types.Tool(function_declarations=[types.FunctionDeclaration(
        name="search_docs", description="Search the documentation.",
        parameters=types.Schema(type="OBJECT",
                                properties={"query": types.Schema(type="STRING")}))])
    request = LlmRequest(
        model=model.model,
        contents=[types.Content(role="user", parts=[types.Part(text=Q)])],
        config=types.GenerateContentConfig(tools=[tool]),
    )

    async def first_response() -> LlmResponse:
        async for response in model.generate_content_async(request):
            return response
        raise AssertionError("no response")

    assert asyncio.run(first_response()).content.parts[0].text == "ok"
```

The two resolver errors, recorded so next month's refresh starts by re-running them (the first
was captured at `litellm` 1.106.2; 1.105.3 carries the same `openai>=2.20.0,<3.0.0`). With
`pydantic-ai-slim[openai]==2.59.0` and `pydantic-evals==2.59.0`:

```
Because pydantic-ai-slim[openai]>=2.59.0 depends on openai>=3.26.0 and
litellm==1.106.2 depends on openai>=2.20.0,<3.0.0, we can conclude that
litellm==1.106.2 and pydantic-ai-slim[openai]>=2.59.0 are incompatible.
```

With `opentelemetry-sdk==1.45.1` and the matching exporter:

```
Because google-adk>=2.12.0 depends on opentelemetry-sdk>=1.39,<=1.42.1
and your project depends on google-adk==2.12.0, we can conclude that
your project depends on opentelemetry-sdk>=1.39,<=1.42.1.
```

The PyPI map, which is the part of the stretch goal worth having (the `extra ==` lines are
what tell you an extra's constraint, so do not filter them out when the extra matters):

```python
import json, sys, urllib.request
from packaging.version import Version

for name in sys.argv[1:]:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=30) as r:
        info = json.load(r)["info"]
    print(f"== {name}: latest {info['version']}")
    for req in info.get("requires_dist") or []:
        if any(k in req.lower() for k in ("openai", "opentelemetry", "litellm", "langgraph",
                                            "langchain", "pydantic", "google-genai")):
            print("   ", req)
```

The one documented fact that changed. `LiteLlm.capabilities` in ADK 2.9.1 returned
`LlmCapabilities(output_schema_and_tools=True)` for every model; 2.12.0 resolves it per
provider (`litellm.supports_response_schema` for anything that is not a native OpenAI or
Azure route) and reports `False` for an Ollama model. Check it offline, without a model
server:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True LITELLM_MODE=PRODUCTION uv run python -c '
from google.adk.models.lite_llm import LiteLlm
print(LiteLlm(model="ollama_chat/slop-qwen3-4b-instruct", think=False).capabilities)'
# 2.9.1:  output_schema_and_tools=True
# 2.12.0: output_schema_and_tools=False
```

The engine never sets `output_schema`, so nothing changes at runtime, but the comment in
`build_agent()` and the "`output_schema` was deliberately left unset" section of
`docs/field-guide/google-adk.md` both justified that choice with the old value. They now
describe both paths: with `True` ADK sends the schema alongside the tools and Ollama ignores
it; with `False` ADK injects a synthetic "set model response" tool and the answer hinges on a
second tool round. Prompting for the JSON shape and validating it in the workflow's `validate`
node is the right call under either.

Documentation that names versions. `tests/test_reading_guides.py` asserts that every
`package==version` in `docs/field-guide/reading-the-source/*.md` is the installed version and
that every cited package path exists, so a bump fails the suite until the guides are re-read.
The LangGraph and LangChain guides only needed their stamps (and the guides cite files and
function names, not line numbers, which is why that is enough). The ADK guide's citations had
to follow three modules that 2.10 reorganised: `flows/llm_flows/_tool_caller.py` is now
`flows/llm_flows/tools/_caller.py`, `_batch_tool_executor.py` (the `_gather_or_cancel`
fan-out) is `tools/_batch_executor.py`, and `_output_schema_processor.py` is
`prompt/_schema.py` (`_OutputSchemaRequestProcessor`). `docs/field-guide/tracing.md`'s pin
bullet and `guardrails-and-safety.md`'s LiteLLM pin, the ADK web entry point's docstring and
the two "ADK 2.9.1 does X" sentences in the ADK guide were re-verified against 2.12.0
(`Graph validation failed. Duplicate edge found` is still in `workflow/utils/_graph_validation.py`,
and `cli/utils/agent_loader.py` still accepts a `BaseNode` as `root_agent`).

Deprecation warnings, `PYTHONWARNINGS=default uv run pytest -q`: two before the bump (ADK's
`BaseAgentConfig is deprecated` on import, and starlette's test client using the deprecated
`anyio.abc.BlockingPortal` alias), one after (ADK 2.12.0 no longer warns). After the LiteLLM step back the suite is 298 passed with the
starlette warning and an ADK `[EXPERIMENTAL] JSON_SCHEMA_FOR_FUNC_DECL` user warning. Neither comes from
this code. ADK 2.10 also deprecated the legacy live-audio modules under
`google.adk.flows.llm_flows`; nothing here imports them.

## Measurement

Two `chain` runs over the first 40 golden cases, same model, judge and settings, paired with
`slop eval diff`. The before-arm ran from a second worktree checked out at the pre-bump
commit with its own `uv sync`, so its record carries the old commit; the after-arm ran from
the bumped tree and doubled as the regression check:

```sh
slop eval run -e chain -n 40 -x lab20-deps-before --note "pins as committed"
slop eval run -e chain -n 40 -x lab20-deps-after --check \
    --note "google-adk 2.12.0, langgraph 1.2.16, langchain 1.4.6, litellm 1.106.2"
slop eval diff 20261021-195036-chain-golden 20261021-200218-chain-golden
```

Both records say `dirty: false`. The diff (B minus A, paired over the 40 shared cases):

| metric | before | after | difference |
|---|---|---|---|
| citations ok | 0.62 | 0.65 | +0.03 [-0.12, +0.18], no detectable difference |
| coverage | 0.62 | 0.56 | -0.06 [-0.14, +0.01], no detectable difference |
| faithful | 0.77 | 0.76 | -0.01 [-0.04, +0.00], no detectable difference |
| hit@5 | 0.75 | 0.75 | +0.00 [+0.00, +0.00], no detectable difference |
| recall@5 | 0.71 | 0.71 | +0.00 [+0.00, +0.00], no detectable difference |
| MRR | 0.52 | 0.52 | +0.00 [+0.00, +0.00], no detectable difference |
| refusal ok | 0.95 | 0.95 | +0.00 [+0.00, +0.00], no detectable difference |
| schema ok | 1.00 | 1.00 | +0.00 [+0.00, +0.00], no detectable difference |
| latency s | 4.47 | 4.21 | -0.26 [-0.76, +0.28], no detectable difference |
| LLM calls | 1.75 | 1.73 | -0.03 [-0.23, +0.20], no detectable difference |
| retries | 0.75 | 0.72 | -0.03 [-0.23, +0.20], no detectable difference |

Every retrieval row is exactly zero: the same chunks in the same order for all 40 questions,
which is what a bump that touches no retrieval code should show. The generation rows move
inside the judge's own noise: seven citation checks flipped (four to pass, three to fail),
eleven scores moved by 0.25 or more, no status changed (answered, refused, blocked, errored),
`errored` is 0 on both sides, and the diff lists no settings that differ. For scale, judging
the same 40 answers twice with the same judge moves `coverage` by -0.03 [-0.08, +0.02] on its
own. `--check` exited 0. On this evidence the refresh did not change the `chain` engine.

The `chain` arms bracket the first two commits only. The third commit moves nothing but
`litellm`, which the `chain` engine and the judge never call into (only the ADK model
factory does), so that diff stands for the final pins. The engine LiteLLM does sit under is `adk`,
so it got its own pair, before-arm from the pre-bump commit in the second worktree and
after-arm from the final code commit:

```sh
slop eval run -e adk -n 40 -x lab20-adk-before \
    --note "pins as committed: google-adk 2.9.1, litellm 1.101.0"
slop eval run -e adk -n 40 -x lab20-adk-after \
    --note "google-adk 2.12.0, litellm 1.105.3, langgraph 1.2.16, langchain 1.4.6"
slop eval diff 20261021-232351-adk-golden 20261022-052255-adk-golden
```

Both records again say `dirty: false`:

| metric | before | after | difference |
|---|---|---|---|
| citations ok | 0.83 | 0.89 | +0.06 [-0.06, +0.17], no detectable difference |
| coverage | 0.56 | 0.62 | +0.06 [-0.01, +0.14], no detectable difference |
| faithful | 0.76 | 0.77 | +0.01 [-0.01, +0.04], no detectable difference |
| hit@5 | 0.75 | 0.75 | +0.00 [+0.00, +0.00], no detectable difference |
| recall@5 | 0.71 | 0.71 | +0.00 [+0.00, +0.00], no detectable difference |
| MRR | 0.52 | 0.52 | +0.00 [+0.00, +0.00], no detectable difference |
| refusal ok | 0.97 | 0.97 | +0.00 [+0.00, +0.00], no detectable difference |
| not blocked | 1.00 | 1.00 | +0.00 [+0.00, +0.00], no detectable difference |
| schema ok | 1.00 | 1.00 | +0.00 [+0.00, +0.00], no detectable difference |
| latency s | 3.14 | 3.20 | +0.05 [-0.21, +0.33], no detectable difference |
| LLM calls | 1.60 | 1.60 | +0.00 [-0.15, +0.12], no detectable difference |
| retries | 0.60 | 0.60 | +0.00 [-0.15, +0.12], no detectable difference |

Same picture as `chain`: identical retrieval for every case, four citation checks flipped
(three to pass, one to fail), fourteen judge scores moved by 0.25 or more in both directions,
`errors` 0 on both sides. The ADK 2.12 workflow runtime, its new `capabilities` answer and
LiteLLM 1.105.3 left the `adk` engine where it was. With 1.106.2 the same run would not have
produced a table at all: every case carries the `search_docs` tool, so every case would have
errored before reaching the model.

`make smoke` on the final tree: 13 passed, 1 skipped. The first pass, before the LiteLLM step back, was 12 passed, 1
skipped, 1 failed, and that failure is the whole story of the third commit. `slop compare`
across all five engines before and after was not run: the model server is shared and the two
paired runs above cover the engine with the least framework code (`chain`) and the one whose
framework moved the most (`adk`). If
you run the comparison, pair the two `compare` records with `slop eval diff` exactly as the
lab shows; it adds `langgraph`, `pydantic-ai` and `lc-agent` and the red team.

## Gotchas

- LiteLLM wraps whatever goes wrong inside `completion()`, an `ImportError` included, in
  `APIConnectionError`, and the CLI's error mapping matches on that class name, so a missing
  module in a dependency printed as "cannot reach Ollama". When one engine says the server is
  down and four others just used it, the message is lying; read the exception chain
  (`--debug`) or replay the request against a fake endpoint before touching the server.
- A plain-chat probe passes where the engine fails: LiteLLM's MCP branch only runs when the
  request carries tools. Probe with the shape of request the engine sends, tools and all.
- `uv lock --upgrade-package X` cannot move an `==` pin, so it reports nothing to upgrade and
  tells you nothing. Edit the pin to the version you want and run `uv lock`; the resolver's
  error then names the package and constraint that block it, which is the whole point of the
  exercise.
- A `uv sync` replaces the virtualenv that any queued or running eval will import from. The
  before-arm has to run from the committed pins on a clean tree, so run it from a second
  worktree with its own `.venv` (`git worktree add --detach <dir> master`, `uv sync` there)
  and keep bumping in the first. Its `experiment.json` then carries the old commit and
  `dirty: false`, and the after-arm's carries the new one.
- The after-arm records the tree's git state when it writes its report, so anything you edit
  while it runs (these notes, for instance) marks the run dirty. Draft elsewhere and copy in
  afterwards.
- `uv run pytest -q | tail -1` reports `tail`'s exit code, not pytest's. One of the bump
  commits went in with a failing test that way and had to be amended; write the log to a file
  and check `$?`.
- `test_package_paths_exist` treats any backtick-quoted path containing a slash as a
  site-packages path. `tools/_caller.py` in running prose fails it; use the full path
  (`google/adk/flows/llm_flows/tools/_caller.py`) where the file is cited and the bare file
  name where it is only mentioned.
- The PyPI `requires_dist` list hides the interesting constraint behind `extra == "openai"`.
  Filtering those lines out, which is natural when you want the core requirements, is exactly
  how you would miss that `pydantic-ai-slim`'s ceiling is the extra, not the package.
- `LiteLlm`'s `think=False` is not a named parameter (`inspect.signature` will not show it);
  it travels in `**kwargs` to `litellm.acompletion` and on to Ollama's chat API. That is
  unchanged in 2.12.0, but it is the kind of pass-through a refresh should watch, because a
  framework can start validating its kwargs without calling it a breaking change.

## What to try next

- Re-run the two resolver checks monthly. The day `litellm` accepts `openai>=3`, `pydantic-ai`
  can jump to the current line in one step, and that is the bump to read the changelog for:
  `output_type`, `NativeOutput` and the capability hooks the engine docstring names have all
  moved in the 2.32 to 2.59 range.
- The day `google-adk` lifts its `opentelemetry-sdk` cap, move the SDK and the OTLP exporter
  together to the newest 1.x and re-run the tracing smoke against Phoenix.
- Try `litellm` again on the next 1.106 or 1.107 release: if `catalog.py` no longer imports
  `mcp` at module level (or `completion()` imports the MCP handler lazily), the offline test
  above passes and the pin can move. Until then 1.105.x patches are the line to follow.
- Make `classify_error` stop at an `ImportError` or `ModuleNotFoundError` in the exception
  chain before it looks at class names, so the next missing optional module is reported as
  what it is rather than as an unreachable server.
- `requires-python = ">=3.12,<3.13"` holds the project on Python 3.12, while nothing in the
  resolved set caps Python below 3.15 any more (`litellm` and the instrumentors say `<3.15`).
  Widening the upper bound is now only a matter of whatever `uv sync` reports on the newer
  interpreter, and the suite is the test.
- Finish the stretch goal from the PyPI script above: diff the scratch lock against the
  committed one, print the movers and the blockers, and open the changelog URL that each
  package's `project_urls` carries.

## Changelog

- 2026-10-22: the `requires-python` bound quoted in the next steps is the one `pyproject.toml`
  has (`>=3.12,<3.13`).
