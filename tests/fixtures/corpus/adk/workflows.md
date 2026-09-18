# Google ADK agents

The Agent Development Kit defines an `Agent` (an `LlmAgent`) with a model, an instruction and a list
of tools. Plain Python functions become function tools; the docstring and type hints describe them to
the model. A `Runner` executes the agent against a session service such as `InMemorySessionService`
and yields events.

## Callbacks

Callbacks are the guardrail hook points. `before_model_callback` runs before each LLM request and can
return an `LlmResponse` to skip the model call. `after_model_callback` can inspect or replace the
response. `before_tool_callback` can validate tool arguments and return a dict to skip the tool.
`before_agent_callback` and `after_agent_callback` wrap the whole agent run.

## Local models

ADK reaches Ollama through LiteLLM: `LiteLlm(model="ollama_chat/qwen3:8b")`. Use the `ollama_chat`
prefix, not `ollama`, which can cause tool-call loops. Pick a model with the tools capability.

# Graph workflows in ADK 2.0

ADK 2.0 added a graph-based `Workflow` runtime. Agents, tools and plain functions are nodes, and
edges connect them starting from `START`. A routing node returns an `Event` with a `route` value, and
an edge maps each route value to the next node, so a workflow can branch deterministically. Each
node's return value becomes the next node's input. The older `SequentialAgent`, `ParallelAgent` and
`LoopAgent` are deprecated in favour of graph workflows.

## Evaluation and dev UI

`adk eval` runs an agent against eval set files and compares tool trajectories and final responses.
`adk web` starts a local dev UI for any directory that exposes a `root_agent`.
