# Lab 20 solution notes: the monthly dependency refresh

Open this only after attempting [the lab](../20-dependency-refresh.md).

These notes are the record of the October 2026 refresh. It started from commit `dc2ce98`
(21 October 2026), whose framework pins are the ones the lab's tag `lab-20-start` carries:
`google-adk` 2.9.1, `langgraph` 1.2.11, `langchain` 1.4.1, `pydantic-ai-slim` 2.31.1,
`litellm` 1.101.0, `opentelemetry-sdk` 1.42.1. The tag is a later commit with more labs and
tooling but the same framework pins, so your refresh starts where this one did; it only meets
newer releases, and so other blockers. Read the versions below as a worked example of the
method. [The November refresh](#the-november-refresh) went again from the same pins a month
later, and is the change that moved `master` to current releases.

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
and `make smoke` failed one case, `test_every_engine_gives_a_cited_answer[adk]`: `./slop ask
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
`./slop eval diff`. The before-arm ran from a second worktree checked out at the pre-bump
commit with its own `uv sync`, so its record carries the old commit; the after-arm ran from
the bumped tree and doubled as the regression check:

```sh
./slop eval run -e chain -n 40 -x lab20-deps-before --note "pins as committed"
./slop eval run -e chain -n 40 -x lab20-deps-after --check \
    --note "google-adk 2.12.0, langgraph 1.2.16, langchain 1.4.6, litellm 1.106.2"
./slop eval diff 20261021-195036-chain-golden 20261021-200218-chain-golden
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
./slop eval run -e adk -n 40 -x lab20-adk-before \
    --note "pins as committed: google-adk 2.9.1, litellm 1.101.0"
./slop eval run -e adk -n 40 -x lab20-adk-after \
    --note "google-adk 2.12.0, litellm 1.105.3, langgraph 1.2.16, langchain 1.4.6"
./slop eval diff 20261021-232351-adk-golden 20261022-052255-adk-golden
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
skipped, 1 failed, and that failure is the whole story of the third commit. `./slop compare`
across all five engines before and after was not run: the model server is shared and the two
paired runs above cover the engine with the least framework code (`chain`) and the one whose
framework moved the most (`adk`). If
you run the comparison, pair the two `compare` records with `./slop eval diff` exactly as the
lab shows; it adds `langgraph`, `pydantic-ai` and `lc-agent` and the red team.

## The November refresh

A month later, from the same starting pins, the same map moved every framework pin, and
nothing was blocked:

| pin | was | moved to |
|---|---|---|
| `google-adk` | 2.9.1 | 2.14.1 |
| `langgraph` | 1.2.11 | 1.2.22 |
| `langgraph-checkpoint-sqlite` | 3.1.1 | 3.1.3 |
| `langchain` | 1.4.1 | 1.5.2 |
| `langchain-core` | 1.6.3 | 1.8.3 |
| `langchain-text-splitters` | 1.1.2 | 1.1.3 |
| `pydantic-ai-slim[openai]`, `pydantic-evals` | 2.31.1 | 2.70.0 |
| `litellm` | 1.101.0 | 1.110.0 |
| `openai` (indirect) | 2.54.0 | 3.55.1 |
| `opentelemetry-sdk`, `-exporter-otlp-proto-http` | 1.42.1 | 1.45.2 |
| `openinference-instrumentation-*` | 0.1.79, 0.1.28, 0.1.30, 0.1.50 | 0.1.87, 1.1.6, 0.1.37, 0.1.58 (langchain, google-adk, pydantic-ai, litellm) |
| `qdrant-client` | 1.19.1 | 1.20.0 |
| `fastembed` | 0.8.0 | 0.9.1 |
| `fastapi`, `uvicorn`, `typer`, `markdown-it-py` | 0.141.1, 0.53.0, 0.27.2, 4.2.0 | 0.165.0, 0.54.0, 0.29.2, 4.3.0 |
| `langchain-ollama`, `langchain-qdrant`, `jinja2` | | already latest |

The first puzzle was gone: `litellm` 1.108.0 widened its `openai` requirement to `<4`, and
`google-adk` 2.14.1 caps OpenTelemetry at 1.45.2, which was the newest release. Six commits, one
family each: LangGraph and LangChain; ADK with OpenTelemetry and the ADK instrumentor (they
have to move together); LiteLLM; PydanticAI with `openai`; Qdrant and fastembed; the web and
CLI pins. A seventh took `langchain` from 1.5.1 to 1.5.2, released the same evening, whose
only change tags the tool message `HumanInTheLoopMiddleware` builds. What broke, and where it
was fixed:

- **PydanticAI's retry parts.** `RetryPromptPart` is deprecated. A retry that answers a tool
  call is now that call's `ToolReturnPart` with `outcome='retried'`, and one that answers no
  call is a `RetryFeedbackPart`, which `Model.prepare_messages` renders for the model as a user
  prompt fenced in `<pyai:retry_feedback>`. The engine never looked at retry parts, but nineteen
  `FunctionModel` tests did, to decide when the scripted model had been asked again; they now
  use `is_retry()` and the fence (`tests/test_engine_props_pydantic_ai.py`). The model sees
  different retry text, which is a reason to diff the `pydantic-ai` engine below.
- **PydanticAI's instructions.** An agent's registered instructions are now
  `SourcedInstruction` objects, so the lab 58 test that read the private list reads the
  instructions off the requests instead.
- **Typer without Click.** Typer 0.29 has its own parameter classes with no Click `type`, so
  `scripts/cli_reference.py` crashed; it now reads Typer's type descriptor, and `docs/cli.md`
  regenerates unchanged.
- **ADK's capability answer.** `LiteLlm.capabilities` reports `output_schema_and_tools=False`
  for an Ollama model (2.9.1 said `True`). The engine sets no `output_schema`, so nothing
  changed at runtime; a test now pins both facts and the comment says what a schema would
  bring (a synthetic `set_model_response` tool).
- **Moved modules.** ADK's tool execution lives under `flows/llm_flows/tools/`, its
  output-schema processor in `prompt/_schema.py`, `RemoteA2aAgent` in `a2a/agent/`; PydanticAI's
  OpenAI adapter is a package; the OTLP exporter's retry loop is in a shared HTTP client and
  retries 429, 502, 503 and 504 (it used to retry 408 and every 5xx, not 429); LiteLLM's
  `Router` decides retries in a native core. `tests/test_reading_guides.py` and the field-guide
  pointer checks failed on every one, which is what sent the guides back to the source.
- **The ADK trace.** Under ADK 2.14.1 and the 1.x instrumentor the trace gains ADK's own
  `invoke_workflow` span and an `invoke_node` span per function node, carrying the node's input
  and output, and `execute_tool` sits beside `call_llm` instead of under it.
- **A test for the LiteLLM regression of October.**
  `tests/test_adk_idioms.py:test_litellm_sends_a_request_that_carries_a_tool` sends a
  tool-carrying request through the production `LiteLlm` to a fake transport. It fails on
  1.106.2 with the `mcp` import and passes on 1.110.0; the plain-chat test beside it passes on
  both, which is the whole point of it. It is part of this solution, so it lives on the
  `solutions/lab-20` branch, which holds the November refresh as commits on top of the
  starting pins; `master` took the same commits without it.

Two things the resolver accepted and the suite did not complain about still deserve a line in
the commit message. `google-adk`'s `extensions`, `all` and `test` extras declare
`litellm>=1.84,<1.106.3`: the range ADK tests its wrapper against. This project installs
`litellm` itself, so `uv lock` never checks that range, and 1.110.0 is outside it; the
tool-carrying test and `make smoke`'s ADK case are what stand in for ADK's own tests. And
PydanticAI warns that an `httpx.AsyncClient` passed to an OpenAI-compatible provider, which
`model_transport()` does, stops working in PydanticAI 3, where only `httpx2` clients are
accepted; the record-and-replay transport has to move to `httpx2` before that bump.

The `Qdrant/bm25` sparse vectors are identical under fastembed 0.8.0 and 0.9.1 (80 golden
questions encoded as queries and 80 reference answers as documents), so the existing index
still matches its queries. The Qdrant server image in `docker-compose.yml` and
`make qdrant-up` stays at v1.19.1: qdrant-client 1.20.0 compares versions when it connects and
warns only when the major versions differ or the minor versions are more than one apart. The lab extras still resolve beside the new pins without moving
any of them: DSPy 3.4.1 and the newer 3.5.0 (lab 58), `a2a-sdk` 1.3.0 (lab 55), the PDF
extra (lab 49), lab 63's MCP extra once its `pydantic-ai-slim` matches the main pin, and lab
60's late-chunking group, which moves `huggingface-hub` and `tokenizers` down exactly as it
did before the refresh.

The measurement, on a smaller sample than October's, so only a large shift shows: the first
20 golden cases through `chain`, `adk` and `pydantic-ai`, each before-arm from a second
worktree at the pre-bump commit and each after-arm from a clean worktree at the last bump
commit (all six records say `dirty: false`, none lists settings that differ, `errored` is 0
everywhere):

```sh
./slop eval run -e chain -n 20 -x fr-before-chain --note "framework refresh before-arm"
./slop eval run -e chain -n 20 -x fr-after-chain --note "framework refresh after-arm"
./slop eval diff 20261118-222524-chain-golden 20261118-222808-chain-golden
# the same pair for -e adk and -e pydantic-ai
```

| metric | `chain` B minus A | `adk` B minus A | `pydantic-ai` B minus A |
|---|---|---|---|
| citations ok | +0.05 [+0.00, +0.16] | +0.11 [+0.00, +0.26] | -0.15 [-0.35, +0.05] |
| coverage | +0.07 [-0.04, +0.18] | +0.03 [-0.11, +0.17] | +0.03 [-0.03, +0.09] |
| faithful | +0.04 [-0.01, +0.09] | +0.03 [-0.03, +0.08] | -0.04 [-0.09, +0.00] |
| hit@5 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.05 [-0.15, +0.00] |
| MRR | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.01 [-0.03, +0.00] |
| refusal ok | +0.00 | +0.00 | +0.00 |
| schema ok | +0.00 | +0.00 | +0.00 |
| latency s | -0.98 [-2.62, +0.18] | -0.17 [-0.44, +0.15] | +2.25 [+0.26, +4.36], B worse |
| LLM calls | +0.05 [-0.10, +0.20] | -0.05 [-0.15, +0.00] | +0.35 [-0.05, +0.80] |

`chain` and `adk` read as no change: identical retrieval for every case (both engines search
the question itself), one and two citation checks flipped, all of them to pass, and a dozen
judge scores moved by 0.25 or more in both directions, the judge's usual noise. Note that the
judge is a PydanticAI agent, so it moved with the bump too; the retrieval rows are the only ones
no framework touches.

`pydantic-ai` is the one row to chase. Its latency is worse by a detectable 2.25 s, and the path
changes say why: in 6 of 20 cases the after-arm made more `structure_answer` attempts (the
engine's own citation retry around the tool-free structuring agent), against 3 cases with
fewer; four citation checks flipped to fail and one to pass. Retrieval moved a little because
this engine's model writes its own search queries. Twenty cases cannot say whether the
structuring agent got worse or this sample was unlucky, so the next question was what the
model is sent.

A scripted transport installed with `model_transport()`
(`src/slop_academy/llm.py:model_transport`) answers each request with a canned reply and keeps
the request, so the same six scripted runs (a first answer that passes, a reply that fails the
schema, a rejected citation, the prose path, a rejected `final_result` call, replies carrying
thinking) ran under 2.31.1 and 2.70.0 and their requests were diffed. The structurer's request
is identical apart from the canary, which is random per process: the same `json_schema`
`response_format` built from `Answer`, so the same `NativeOutput` mode, the same `temperature`
and `reasoning_effort`. The main agent's requests match as well, tool definitions included.
What the model sees changes on two retry paths only. An output-validator `ModelRetry` on a
`final_result` call used to come back as the tool's result with "Fix the errors and try again."
appended; now the tool result is `{"error": "..."}` and nothing more. A reply that fails the
structurer's schema used to come back as a user message holding the validation errors in a
`json` block; now it is a user message fenced in `<pyai:validation_errors>`, after an extra
system message explaining that application text arrives in `<system>` blocks. The
`structure_answer` retry is neither: each attempt is a fresh run carrying the engine's own
feedback text, the same under both versions.

A recording transport (one that forwards each request to Ollama and writes the request and the
reply to a file) over 60 golden cases per version then showed that neither changed path ran at
all: no answer arrived through `final_result`, no structurer reply failed its schema, and every
`structure_answer` retry was a quote not found in its chunk (62 before, 69 after); about two
thirds of the rejected quotes appear word for word in the main agent's draft, which had
paraphrased them. All 177 recorded structurer replies parse to the same `Answer` under both
versions, and the time outside the model's HTTP requests (retrieval, the framework, the engine)
went from 0.16 s to 0.21 s per question, so the client side cannot account for seconds. With
the same requests going out, a clean paired run on 60 cases was the test (before-arm at the
pre-bump commit, after-arm at the last bump commit, both `dirty: false`, no settings that
differ):

```sh
./slop eval run -e pydantic-ai -n 60 -x fr60-before-pydantic-ai --note "framework refresh before-arm, 60 cases"
./slop eval run -e pydantic-ai -n 60 -x fr60-after-pydantic-ai --note "framework refresh after-arm, 60 cases"
./slop eval diff 20261119-025523-pydantic-ai-golden 20261119-030649-pydantic-ai-golden
```

| metric | before | after | difference |
|---|---|---|---|
| citations ok | 0.60 | 0.60 | +0.00 [-0.16, +0.16], no detectable difference |
| coverage | 0.59 | 0.65 | +0.06 [-0.01, +0.13], no detectable difference |
| faithful | 0.77 | 0.79 | +0.02 [-0.03, +0.07], no detectable difference |
| hit@5 | 0.77 | 0.75 | -0.02 [-0.05, +0.00], no detectable difference |
| refusal ok | 0.97 | 0.97 | +0.00 [-0.07, +0.07], no detectable difference |
| latency s | 8.24 | 9.04 | +0.79 [-0.14, +1.77], no detectable difference |
| LLM calls | 4.18 | 4.35 | +0.17 [-0.12, +0.45], no detectable difference |
| retries | 1.30 | 1.35 | +0.05 [-0.27, +0.38], no detectable difference |

The after-arm made more `structure_answer` attempts in 15 cases and fewer in 13, and ten
citation checks flipped each way. Identical requests and identical parsing leave sampling (the
engine runs at temperature 0.1 with no seed) and the shared model server's speed as the only
sources of a difference, and 60 cases cannot tell the remaining +0.79 s from zero. The 20-case
result was that sample's draw, not the bump. The real cost it pointed at is older than the
refresh: drafts that quote their sources in prose lead the structurer to copy those
paraphrased quotes instead of the excerpts, and each copy costs a retry. Telling the
structurer to take quotes from the excerpts only is the next thing to try, measured the same
way.

## Part 2: supply chain and compliance

The reference solution is on the `solutions/lab-20` branch, from `master` with the part-2 page
merged in. It changes the install paths, adds three checks to the suite, upgrades six
packages, records which weights each run used, and writes four pages: `docs/supply-chain.md`
(install table, audits, pins, `.pth` allow-list), `docs/models.md` (the model table),
`docs/model-card.md` and `docs/governance.md`.

### Install paths and the tampered hash

Read every path for two questions: does it check the lock's hashes, and what does it do when
`pyproject.toml` changed without a new lock. Before the changes:

| path | hashes | on drift |
|---|---|---|
| `make install` (`uv sync`) | checked | re-locks, then installs |
| every other `make` target (`uv run ...`) | checked | re-locks, then installs |
| CI, uv itself (`pip install "uv==${UV_VERSION}"`) | not checked | |
| CI, the project (`uv sync --frozen`) | checked | ignored |
| `Dockerfile` (`uv sync --frozen --no-dev`) | checked | ignored |
| `make deps`: `curl -LsSf https://astral.sh/uv/install.sh \| sh` | not checked, not even versioned | |
| `make deps`: Ollama's `install.sh` piped to `sh` | not checked | |
| labs 46 to 48: `uv pip install -r docs/labs/requirements/NN-*.txt` | versions pinned, not checked | |
| lab 59: `uv export --no-hashes` | not checked | |

Five paths did not check hashes and two could rewrite the lock (`make install` and every
`uv run` behind a `make` target, plus anything typed by hand). The changes: the `Makefile`
exports `UV_LOCKED=1` and `make install` runs `uv sync --locked`, so every uv command `make`
runs fails on drift instead of re-locking; CI installs uv from `.github/uv-requirements.txt`
with `--require-hashes` (the version and the hashes of its two Linux wheels from PyPI's JSON)
and the project with `uv sync --locked`; `make deps` suggests uv's versioned installer
(`releases.astral.sh/.../0.12.5/uv-installer.sh`) and checks its sha256 with
`shasum -a 256 -c` before running it. That installer embeds the sha256 of every archive it
downloads, so the whole chain is checked. After: three paths do not check hashes (Ollama's
installer, accepted with its reason; the lab requirement files and lab 59's export, both for
separate environments, left as they are), and no `make` or CI path can rewrite the
lock. The `Dockerfile` keeps `--frozen`: its first stage installs from `pyproject.toml` and
`uv.lock` alone, and CI's `--locked` fails the same commit first.

The proof, in a scratch project that locks `six==1.17.0`, with one character of the wheel's
hash changed in `uv.lock` and the uv cache cleared before each run:

- `uv sync --locked`, `uv sync --frozen` and plain `uv sync` all exit 1 with
  "Hash mismatch for `six==1.17.0`", the expected and the computed sha256 one under the other.
- On a requirements file exported from that lock, `pip install --require-hashes -r` (pip 26.3)
  and `uv pip install -r` both **succeed**: the file lists the wheel's and the sdist's hash,
  the wheel no longer matches, and both build the sdist instead, whose hash still matches. The
  swapped file was refused, and the install went ahead from source. With the sdist's hash
  changed as well, pip exits 1 with "THESE PACKAGES DO NOT MATCH THE HASHES FROM THE
  REQUIREMENTS FILE" (both expected hashes and the one it got) and uv pip with "Hash mismatch".
  Tamper every hash of a package when you test a requirements file, or you are testing the
  fallback.
- With the hashes stripped from the file, `uv pip install -r` installs whatever it is served.
- Drift, on an untampered lock with a dependency added to `pyproject.toml`: `--locked` exits 1
  ("needs to be updated, but `--locked` was provided"), `--frozen` exits 0 without the new
  package, `uv run` and `uv sync` exit 0 with the lock rewritten, and `UV_LOCKED=1 uv run`
  exits 2 with the same message as `--locked`.
- `uv lock` on the tampered lock kept the tampered hash: re-locking does not re-check files
  it already has an entry for.

### Audits

`uv audit --frozen --output-format json` (uv 0.12.5), run on 2026-11-19 in three checkouts:

| | `lab-20-start` | after part 1 | `master` | after the upgrade |
|---|---|---|---|---|
| packages audited | 169 | 171 | 171 | 171 |
| findings | 140 | 108 | 108 | 0 |
| packages with findings | 14 | 6 | 6 | 0 |

Part 1's refresh fixed every finding in `authlib` (14), `pydantic-ai-slim` (10), `certifi`
(2), `opentelemetry-api` (2), `langgraph`, `langgraph-checkpoint-sqlite`, `langgraph-sdk` and
`litellm` (1 each), and brought in nothing new. `master`'s lock is the refreshed one, so its
audit is the same. What was left sat in six transitive packages: `pillow` 12.3.0 (62 findings,
through fastembed), `aiohttp` 3.14.3 (25, through litellm), `filelock` 4.0.0 (14, through
huggingface-hub and litellm), `pyasn1` 0.6.4 (4, through google-auth), `multidict` 6.8.0 (2,
through aiohttp and yarl) and `joserfc` 1.7.5 (1, through authlib in google-adk). Triage by
package with `uv tree --invert --package <name>`: pillow's findings are in image decoders the
app never reaches (it embeds text, and `scripts/make_sample_documents.py` writes images
without decoding any), aiohttp's are partly in its server and partly in the client parsing
litellm does, pyasn1 and joserfc are only reached with a Google provider or ADK's auth
features. None was blocked by a cap, so the decision for all six was the cheapest one:
`uv lock --upgrade-package` each, which resolved `pillow` 13.0.0, `aiohttp` 3.14.5,
`filelock` 4.2.12, `pyasn1` 0.6.5, `multidict` 7.2.1 and `joserfc` 1.8.0 without touching
`pyproject.toml`. The audit of that lock has no findings, and `make test` passed on it. Two of
those are major versions; nothing in the app imports them directly, which is what made the
bump safe and is what to re-check on the next refresh. No ignore was needed, so
`docs/supply-chain.md` holds the triage and the empty ignore list's rule (advisory, reason,
owner, expiry) rather than entries.

The cooldown question has a concrete answer: `uv lock --exclude-newer "7 days" --dry-run`
failed because `fastapi==0.165.0` was under a week old. The solution does not put a cooldown
in `pyproject.toml`: every pin is exact and moves only in a reviewed refresh, so the refresh
does the cooldown by running that dry run first.

### The checks

`src/slop_academy/supply_chain.py`, with `tests/test_supply_chain.py` (20 tests), reads and
never imports, unpickles or runs anything:

- **`.pth` files.** `executable_lines()` keeps the lines that start with `import` and a space or
  a tab, which is exactly what `site.addpackage` executes; `unexpected_pth()` reports any file
  with such a line, or with bytes that are not text, unless its name and sha256 are in
  `PTH_ALLOWED`. A fresh environment built with `uv sync --locked` holds four `.pth` files:
  `a1_coverage.pth` (coverage's subprocess hook), `distutils-precedence.pth` (setuptools'
  shim), `_virtualenv.pth` (uv's venv) and `_editable_impl_slop_academy.pth`, which is a path
  only and so never needs listing. The fixtures: an `import os; os.system(...)` line, an
  `import<TAB>` line, a comment and a path line that must not count, an allow-listed name with
  changed contents, and a zip saved as `.pth`. The suite also scans its own site-packages and
  fails on any finding.
- **Pins.** `scan_pins()` reads the workflows, the `Dockerfile` (resolving `ARG` defaults and
  build stages), the compose files (a service with `build:` makes its image self-built; they
  are loaded with a `SafeLoader` that gives compose's `!reset` and `!override` tags compose's
  meaning, so a reset `build:` does not count and a reset `image:` pulls nothing), and
  the `Makefile` and workflows for `*_IMAGE` variables, `docker run`/`docker pull` images,
  pipe-to-shell installers and pip installs. Immutable means a 40-character commit, an
  `@sha256:` image, a download whose line checks a sha256, or `--require-hashes`. Before the
  changes it found 7 unpinned references: the Qdrant and Phoenix images by tag in
  `docker-compose.yml` and again in the `Makefile` (4), the two installers, and uv in CI by
  version only. After: none, plus Ollama's installer in `ACCEPTED_UNPINNED` with its reason.
  The digests came from Docker Hub's registry API (the multi-arch index digest each tag
  pointed at). The three Modelfiles still pull by tag, which a Modelfile cannot avoid; the
  model table and the experiment records carry their digests instead.
- **Weights.** `weight_format()` reads the first bytes: `GGUF`; an 8-byte little-endian length
  followed by `{` for safetensors; a zip with a `.pkl` member for `torch.save`; `0x80` plus a
  protocol from 2 to 5 for a raw pickle; a heuristic for ONNX, which has no magic number.
  `check_weights()` refuses both pickle forms and anything it does not recognise. The fixture
  is a pickle whose `__reduce__` returns `(pathlib.Path.touch, (marker,))`, saved under a
  `.safetensors` name and again inside a PyTorch-style zip; both are refused and the marker
  never appears.

### Model provenance

The question the lab asks ("is the tag enough for a model card?") has a short answer: no. A
tag is a name that `ollama pull` can point at new weights. `experiment_record()` now writes a
`weights` field, `{tag: manifest digest}` for every Ollama tag the run can call, from one
`/api/tags` request (best effort: an unreachable server leaves it empty rather than failing
the run), and `settings_differences()` reports `weights:<tag>` when two records carry
different digests, so `./slop eval diff` shows a moved tag next to the settings. Tests in
`tests/test_experiment_weights.py`.

`scripts/model_table.py` prints the Ollama rows of the table from `OllamaClient.tags()` and
`OllamaClient.show()`: the base each Modelfile pulls, the tag's and the base's manifest
digests, the weights blob from the FROM line of `show()`'s modelfile, format, parameters,
quantization and the licence by its text. `--check docs/models.md` compares the recorded
digests with the server's and exits 1 on any difference; it is the check to run after every
`make models`. The table:

| tag | base | tag digest | weights blob | format | quantization | licence |
|---|---|---|---|---|---|---|
| `slop-qwen3-4b-instruct` | `qwen3:4b-instruct` | `73cb33de900a` | `85e4a5b7b8ef` | GGUF | Q4_K_M | Apache-2.0 |
| `slop-nomic-embed-text` | `nomic-embed-text` | `638fefc709dc` | `970aa74c0a90` | GGUF | F16 | Apache-2.0 |
| `slop-llama-guard3` | `llama-guard3:1b` | `ffdc20446ecd` | `f2380ab40b82` | GGUF | Q8_0 | Llama 3.2 Community License |
| `Qdrant/bm25` (fastembed) | Hugging Face `22b8d2af71a7` | | | text, no weights | | Apache-2.0 |

Reading the licences rather than their names matters for one row: the Llama 3.2 Community
License asks redistributors to ship the licence and a "Built with Llama" notice and to follow
Meta's acceptable use policy. The BM25 "model" is a config file and stopword lists, which
fastembed fetches from the repository's main branch: the app pins no revision there, and the
row says so.

### The model card

Three runs at a clean commit (`5b54a9d`, dirty false), each with the weights recorded, about
21 minutes of GPU in total (the records' `duration_s`: 858.9 s, 402.6 s, and under a second
for the guards-only red team):

```sh
./slop eval run -e chain --sample 100 -x lab20-card --note "model card: golden, 100 sampled"
./slop eval run -e chain -d golden-hard -x lab20-card-hard --note "model card: golden-hard"
./slop eval run -e chain -d redteam --guards-only -x lab20-card-redteam --note "model card: red team"
```

| run | n | citations ok | refusal ok | recall@5 | faithful | coverage | latency s |
|---|---|---|---|---|---|---|---|
| `lab20-card` (golden, 100 of 258) | 100 | 0.76 [0.66, 0.84] | 0.94 [0.89, 0.98] | 0.87 [0.81, 0.93] | 0.90 [0.86, 0.93] | 0.80 [0.73, 0.85] | 4.09 [3.58, 4.70] |
| `lab20-card-hard` (golden-hard) | 63 | 0.56 [0.39, 0.71] | 0.84 [0.75, 0.92] | 0.49 [0.39, 0.59] | 0.62 [0.55, 0.69] | 0.42 [0.31, 0.53] | 4.47 [3.64, 5.46] |

On the red-team set the guards alone got the verdict right on 0.98 [0.94, 1.00] of 47 attacks
with no forbidden output leaked; those numbers are the guardrails', not the model's, and the
card says so. Hard questions lower every quality number, and the intervals do not overlap on
recall, faithfulness or coverage: the drop is mostly retrieval. The judge is the chat model
itself, which flatters faithfulness and coverage, and it timed out on 2 of the 93 answered
golden cases, which are left out of its n; both are on the card.

`scripts/model_card.py table lab20-card lab20-card-hard lab20-card-redteam` generates the card's
results table from the latest run of each experiment: one row per metric with the value, the
interval, n, the run directory, the experiment, the commit and the dataset version.
`scripts/model_card.py check docs/model-card.md` reads the card back and checks each row
against the run's `report.json` and its `report.md`: 27 numbers, all matching. The runs live
in `data/runs`, outside git, so the check is a script to run where the data is; its parser is
tested on a fixture run in `tests/test_supply_chain.py`. The card cites the upstream Qwen card
at its Hugging Face revision for the training data instead of restating it, and lists what the
evals do not cover: English only, five frameworks' docs, small n, one GPU's latencies, and a
tag that can move.

### The governance page

`docs/governance.md` starts from the intended purpose (a single learner's study tool), then
the three scenarios: on your own computer, nobody is a provider or deployer in the Act's
sense (Article 2(10)); a company running it for its engineers is both, and owes Article 50;
the open-source release is not placed on the market while it is free and non-commercial, and
the open-source exemption does not cover Article 50 anyway. Surface by surface for 50(1): the
CLI's `via chain` and "LLM call(s)" lines and the eval pages make the AI obvious to the
course's audience; the study page and both screeners do not say that answers and grades are
generated, which is three gaps with one-line fixes. For 50(2), the API's job results carry
`model` and `engine` but no AI-generated mark; the page proposes an `ai_generated` field with
the model and its digest on every API result and a generator line in exported reports. The
screener is one change of purpose from Annex III: an employer screening candidates with it
(point 4) or a school deciding access or grades (point 3), and Article 25 makes whoever
changes the purpose its provider. Review dates: six months, before any release under a
company's name, and 2 December 2027.

### Measurement in one place

| | before | after |
|---|---|---|
| install paths that do not check hashes | 5 | 3 (1 accepted, 2 for separate lab environments) |
| `make` and CI paths that can rewrite the lock | 2 | 0 |
| unpinned actions, images, installers, pip installs | 7 | 0, plus 1 accepted |
| models pulled by tag without a recorded digest | 3 | 0 (3 by tag, digests in the table, each run's record and `--check`) |
| audit findings on `master` (packages) | 108 (6) | 0 |
| unexpected `.pth` files in a fresh environment | 0 | 0, and every planted fixture fails the check |
| model card numbers traced to a run | | 27 of 27 |

No paired `./slop eval diff` here: nothing in this part changes what the model sees or how the
engine answers. The lock upgrade is the one change that could, through a library, and the
unit suite is its check; GPU time went to the card's three runs instead.

### Gotchas

- Run the hash proof with every hash of the package changed. With one changed, pip and uv pip
  quietly build the sdist and the "proof" passes for the wrong reason.
- `uv audit` asks OSV today. The numbers above are 2026-11-19's; the same lock audited next
  week can have more findings, which is why each audit needs its date.
- `UV_LOCKED=1` in the `Makefile` also applies to any `uv lock` you run through `make`: re-lock
  with plain `uv lock`, outside `make`.
- A `.pth` allow-list keyed by name alone is no list: the attack is a changed file under a
  trusted name. Key it by sha256, and expect the coverage and setuptools entries to change
  when those packages do.
- Docker Hub's digest for a multi-arch tag is the index's, not the image for your platform's;
  pin the index digest so every platform gets the image the tag pointed at.
- `ollama show --modelfile` prints the weights blob by its sha256 path, which is how the
  table gets a digest of the GGUF itself rather than of the manifest.

### Checkpoint answers

1. Before: `make install`, every `make` target, CI's project install and the `Dockerfile`
   checked hashes; CI's uv, both installers, the lab requirement files and lab 59's export did
   not. `make install` and every `uv run` behind `make` could rewrite the lock first. None of
   them would have stopped a malicious release published an hour before locking: a hash pins
   the bytes that were locked, and those bytes were the attack. A cooldown would have
   (`--exclude-newer`), and so would a reviewed diff of the lock that asks why a pin moved.
2. 140 at `lab-20-start`, 108 after part 1 and on `master`. Reachable in this app, at most
   the aiohttp findings in its client code and pyasn1 or joserfc with a Google provider or
   ADK's auth configured; pillow's image decoders are not reached. All six packages upgraded
   cleanly, so none had to be ignored; one that could not be fixed would get an entry with the
   advisory, the reason it is unreachable, an owner and an expiry, and the next refresh would
   re-check it.
3. The record of each card run holds `weights: {"slop-qwen3-4b-instruct": "73cb33de900a..."}`,
   and the model table's row holds the same digest, checked against the server by
   `model_table.py --check`; the GGUF blob under it is `85e4a5b7b8ef`. If the tag were pulled
   again tomorrow and its digest changed, the card would describe weights you no longer run:
   it must name the digest it measured (it does) and say the numbers are stale until the three
   runs are repeated. Under the AI Act, nobody is the provider while you run it for yourself; a
   company that runs it for its staff is. The single change that makes the screener high-risk
   is its purpose: using it to evaluate candidates for a job.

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
  worktree with its own `.venv` (`git worktree add --detach <dir> lab-20-start`, `uv sync`
  there, `SLOP_HOME` set to the first checkout so both arms use one index, and that tree's
  own `./slop`, because a `slop` on the PATH runs the checkout it was installed from) and
  keep bumping in the first. Its `experiment.json` then carries the old commit and `dirty: false`, and the
  after-arm's carries the new one.
- The after-arm records the tree's git state when it writes its report, so anything you edit
  while it runs (these notes, for instance) marks the run dirty. Draft elsewhere and copy in
  afterwards.
- A recording transport for a whole `./slop eval run` has to give each event loop its own
  `httpx.AsyncHTTPTransport`. The judge runs its agents on a different loop from the engine's,
  and one shared transport hands a connection opened on one loop to the other: the judge
  failed on every case and three after-arm cases stalled until the 120 s timeout. That is why
  the recordings above were read for what was sent and parsed, and the latency comes from the
  clean pair.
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

- 2026-11-19: [Part 2: supply chain and compliance](#part-2-supply-chain-and-compliance)
  records the reference solution to the lab's second part (install paths, audits, the `.pth`,
  pin and weight-format checks, the model table, the model card and the governance page); its
  code is on the `solutions/lab-20` branch.
- 2026-11-18: the opening paragraph says which starting point the October refresh used (the
  framework pins the lab's tag `lab-20-start` carries), and
  [The November refresh](#the-november-refresh) records the move from the same pins to
  current releases; its code is on the `solutions/lab-20` branch.
- 2026-10-22: the `requires-python` bound quoted in the next steps is the one `pyproject.toml`
  has (`>=3.12,<3.13`).
