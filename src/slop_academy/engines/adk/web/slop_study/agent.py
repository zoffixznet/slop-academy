"""`adk web` entry point for the study-hall agent.

`root_agent` is the same guarded Workflow the `adk` engine runs (see ../../agent.py and
../../engine.py): a search_docs tool, guardrails through ADK's native callbacks, and the
guard/agent/validate/finalize graph. Launch it with:

    make adk-web

It serves one question at a time: the per-run state lives on the one shared ADKEngine, so
concurrent sessions would overwrite each other's run.

`root_agent` is a `Workflow`, not a plain `Agent`: ADK 2.14.1's agent loader explicitly
accepts a `BaseNode` (which `Workflow` subclasses) as the root, so the graph runs as-is
under `adk web` rather than falling back to the bare Agent.

Built from `Settings`, the same configuration the CLI reads, so this matches whatever
model and corpus the rest of the app is pointed at. Building it does not itself talk to
Ollama: constructing the ADKEngine's Agent/Workflow graph and the model client object is
pure Python. Answering a question through the web UI does reach the configured Ollama
server and the vector store, the same as any other way of running this engine.
"""

from __future__ import annotations

from slop_academy.config import get_settings
from slop_academy.engines.adk.engine import ADKEngine
from slop_academy.llm import Sampling, adk_model, quiet_litellm
from slop_academy.runtime import build_runtime


def _build_root_agent():
    settings = get_settings()
    # create_store=True: `adk web` should come up even before `slop ingest` has run, with
    # an empty collection, rather than fail to import. Real answers still need the corpus
    # ingested and Ollama reachable, exactly like the CLI's other engines.
    rt = build_runtime(settings, create_store=True)
    model = adk_model(
        settings.chat,
        settings,
        reasoning=settings.reasoning,
        sampling=Sampling.from_settings(settings),
    )
    if not isinstance(model, str):
        quiet_litellm()  # the CLI does this per run; here every run shares the one process
    return ADKEngine(rt, model=model).workflow


root_agent = _build_root_agent()
