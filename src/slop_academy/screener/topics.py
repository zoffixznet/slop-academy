"""The screener's topic bank: what gets quizzed on, and how to retrieve grounding context.

`hint` is a retrieval query, not the question itself: it is handed to the shared retriever
so the graph can pull documentation chunks about the topic before writing a question. `source`
optionally narrows retrieval to one corpus source; it is left unset for topics that do not map
onto a single source in the real corpus (langgraph pages live inside the langchain source there,
and rag/evals/structured-output/guardrails are all covered by the field guide alongside other
material), so retrieval falls back to ranking the whole corpus by the hint text.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    name: str
    hint: str
    source: str | None = None


TOPICS: tuple[Topic, ...] = (
    Topic(
        "langchain",
        "LangChain LCEL runnables, prompts, chat models, with_structured_output, create_agent",
        source="langchain",
    ),
    Topic(
        "langgraph",
        "LangGraph StateGraph nodes edges conditional edges interrupt checkpointer persistence",
    ),
    Topic(
        "pydantic-ai",
        "PydanticAI Agent tools dependency injection output validators output types",
        source="pydantic-ai",
    ),
    Topic(
        "adk",
        "Google ADK Agent callbacks tools Workflow graph runtime LiteLLM Ollama",
        source="adk",
    ),
    Topic(
        "rag",
        "retrieval augmented generation chunking hybrid search reciprocal rank fusion vector database",
    ),
    Topic(
        "evals",
        "evaluating LLM applications golden dataset LLM as judge retrieval metrics hit rate MRR",
    ),
    Topic(
        "structured-output",
        "structured output validation schema retries citations grounded answers",
    ),
    Topic(
        "guardrails",
        "guardrails prompt injection PII redaction canary token output checks refusal",
    ),
)

TOPIC_NAMES: tuple[str, ...] = tuple(t.name for t in TOPICS)
_BY_NAME: dict[str, Topic] = {t.name: t for t in TOPICS}


def get_topic(name: str) -> Topic:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(
            f"unknown screener topic {name!r}; choose from {', '.join(TOPIC_NAMES)}"
        ) from None
