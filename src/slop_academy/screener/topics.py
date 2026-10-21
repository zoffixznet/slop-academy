"""The screener's topic bank: what gets quizzed on, and how to retrieve grounding context.

`hint` is a retrieval query, not the question itself: it is handed to the shared retriever
so the graph can pull documentation chunks about the topic before writing a question. `source`
optionally narrows retrieval to one corpus source; it is left unset for topics that do not map
onto a single source in the real corpus (langgraph pages live inside the langchain source there,
and rag/evals/structured-output/guardrails are all covered by the field guide alongside other
material), so retrieval falls back to ranking the whole corpus by the hint text.

`code_hint` is the retrieval query for code-reading questions: identifiers and terms that pull
up the repository's own implementation of the topic (the repo corpus source chunks Python per
function and class). Topics with no code of their own in the repository leave it unset and are
never asked as code-reading questions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    name: str
    hint: str
    source: str | None = None
    code_hint: str | None = None

    def supports(self, style: str) -> bool:
        """Whether a question in `style` can be grounded for this topic."""
        return style != "code-reading" or self.code_hint is not None


TOPICS: tuple[Topic, ...] = (
    Topic(
        "langchain",
        "LangChain LCEL runnables, prompts, chat models, with_structured_output, create_agent",
        source="langchain",
        code_hint="create_agent with_structured_output ChatPromptTemplate chain invoke tools",
    ),
    Topic(
        "langgraph",
        "LangGraph StateGraph nodes edges conditional edges interrupt checkpointer persistence",
        code_hint="StateGraph add_node add_conditional_edges route interrupt SqliteSaver",
    ),
    Topic(
        "pydantic-ai",
        "PydanticAI Agent tools dependency injection output validators output types",
        source="pydantic-ai",
        code_hint="pydantic_ai Agent output_validator ModelRetry RunContext deps tool",
    ),
    Topic(
        "adk",
        "Google ADK Agent callbacks tools Workflow graph runtime LiteLLM Ollama",
        source="adk",
        code_hint="LlmAgent before_model_callback after_model_callback LiteLlm Runner session",
    ),
    Topic(
        "rag",
        "retrieval augmented generation chunking hybrid search reciprocal rank fusion vector database",
        code_hint="rrf_fuse Retriever search dense_search sparse_search chunk fetch_k",
    ),
    Topic(
        "evals",
        "evaluating LLM applications golden dataset LLM as judge retrieval metrics hit rate MRR",
        code_hint="judge evaluators coverage faithfulness hit_rate mrr recall_at_k golden case",
    ),
    Topic(
        "structured-output",
        "structured output validation schema retries citations grounded answers",
        code_hint="with_structured_output model_validate retry validation quote_in_chunk citation",
    ),
    Topic(
        "guardrails",
        "guardrails prompt injection PII redaction canary token output checks refusal",
        code_hint="check_prompt_injection check_pii redact canary Guardrails check_context verdict",
    ),
    Topic(
        "tracing",
        "tracing observability OpenTelemetry spans attributes OpenInference Phoenix trace latency",
        code_hint="tracing span set_attributes configure_tracing instrument exporter trace_id",
    ),
    Topic(
        "vram",
        "VRAM budget KV cache num_ctx quantization partial offload num_gpu size_vram keep_alive",
        code_hint="vram estimate kv cache num_ctx size_vram budget block_count head_count_kv",
    ),
    Topic(
        "mcp",
        "Model Context Protocol MCP server client tools resources stdio transport MCPToolset",
    ),
    Topic(
        "multi-agent",
        "multi-agent orchestration supervisor subagents handoffs fan-out Send parallel workers",
    ),
    Topic(
        "agent-memory",
        "agent memory short-term state long-term store checkpointer thread session memory service",
        code_hint="build_graph store BaseStore checkpointer SqliteSaver thread_id session_config",
    ),
    Topic(
        "streaming",
        "streaming tokens events stream_mode astream_events partial output server-sent events",
        code_hint="stream engine events iterator yield StreamingResponse server-sent",
    ),
    Topic(
        "production",
        "production LLM apps timeouts retries backoff rate limiting async concurrency cost tokens",
        code_hint="translate_errors classify_error LLMTimeout timeout usage tokens JobManager",
    ),
    Topic(
        "judge-statistics",
        "LLM judge statistics sample size confidence interval bootstrap pairwise agreement bias",
        code_hint="bootstrap_mean paired_bootstrap confidence interval resample seed",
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
