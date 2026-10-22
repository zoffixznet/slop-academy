# Reading the source

The field guide pages explain how this repository uses each framework. These guides go one
level down, into the frameworks' own code as installed in `.venv`: an ordered reading list of
the files that decide how a run behaves, what to look for in each (the loop, the state, the
hook points, the error handling), and questions to answer afterwards. They assume you are
comfortable reading unfamiliar Python and want to know what the framework actually does
rather than what its docs say it does.

Each guide names the exact package versions it was read against. A test
(`tests/test_reading_guides.py`) checks that every cited file exists in the installed
packages and that the versions still match, so after a dependency upgrade it points at the
guides that need re-reading.

Suggested order, from the smallest mental model to the largest:

1. [pydantic-evals](pydantic-evals.md): small enough to read completely; how an eval harness
   records cases, failures and scores.
2. [LangGraph](langgraph.md): the Pregel superstep loop, channels, checkpoints and
   `interrupt()`.
3. [LangChain](langchain.md): runnables and callbacks in `langchain_core`, then
   `create_agent` and middleware, which compile to a LangGraph graph.
4. [PydanticAI](pydantic-ai.md): the three-node agent graph, output modes, `ModelRetry` and
   the retry budgets.
5. [Google ADK](google-adk.md): runner, events and sessions, the LLM flow and its callbacks,
   and the 2.x graph `Workflow`.
6. [LiteLLM](litellm.md): one call followed from `acompletion` to the Ollama request body.
7. [The Qdrant client](qdrant-client.md): local mode as a readable, brute-force
   implementation of a vector database.

Three more guides cover the plumbing around the frameworks rather than a framework itself.
Read them when you work on tracing, on model serving or on the web app:

8. [The Ollama HTTP API](ollama.md): the same chat model reached three ways (`ChatOllama`,
   the OpenAI-compatible `/v1` through the OpenAI SDK, LiteLLM's `ollama_chat`), plus
   `/api/embed`, `/api/ps` and `/api/show`; `think`, `keep_alive`, `num_ctx` and the limits
   of the `/v1` layer.
9. [OpenTelemetry and OpenInference](opentelemetry.md): the span lifecycle, processors and
   exporters in the SDK, and how each OpenInference instrumentor wraps its framework.
10. [FastAPI and Starlette](fastapi.md): the middleware stack and its order, exception
    handling, background tasks, streaming and server-sent events, and what `TestClient`
    really does.

Find the site-packages directory with:

```sh
uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'
```

Most editors jump into installed packages from an import (go to definition), which is often
the fastest way to follow a call. A debugger breakpoint in the framework code, hit from one of
the repository's tests, is the fastest way to check what you read.

The [concepts map](../concepts-map.md) ties these guides, the labs and the code together by
the terms job descriptions use.
