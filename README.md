# Slop Academy

A local-first training lab for AI engineering. One study agent answers questions about
LangChain, LangGraph, PydanticAI, Google ADK, RAG and evals from a RAG index over their official
docs, and the same agent is built separately in each framework so they can be compared under one
eval harness and one guardrails layer.

Runs on local models through Ollama by default. No API key needed.

## Quick start

```sh
make install     # uv sync
make models      # ollama pull the chat, embedding and guard models
make corpus      # fetch the pinned documentation sources
make ingest      # chunk, embed and index them
make doctor      # check everything is in place
make search Q="how does interrupt work in langgraph"
```
