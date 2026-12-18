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

Every other style asks about the concept, so its question is written only from concept
material (`is_concept`): the framework documentation, the learning guides in docs/learn, and
the parts of the field guide that explain an idea; never the repository's own source, its
other pages, or the field guide's "Where this repo uses it" sections. A question written from
those asks about this codebase's internals, which is not what an interviewer asks and not
what a newcomer can answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..schemas import Chunk

# The corpus source holding the repository itself (its code, README, labs and design pages).
REPO_SOURCE = "repo"
FIELD_GUIDE_SOURCE = "field-guide"
# The field-guide sections that explain the idea itself. The others describe this repository:
# "Where this repo uses it", "Gotchas actually hit in this codebase", the common mistakes and
# debugging notes (made, planted and measured here), and the self-check questions.
CONCEPT_SECTIONS = frozenset(
    {
        "The concept",
        "Trade-offs and alternatives",
        "Design trade-offs and alternatives",
        "In production",
    }
)
# The learning guides: tutorials on the concepts themselves, indexed with the repo source.
# Their closing sections are a reading list and exercises in this repository.
LEARN_GUIDES = "docs/learn/"
LEARN_SKIPPED_SECTIONS = frozenset({"Try it here", "Go deeper"})
# Text that points into the repository: its paths, its command, its settings, its labs.
_REPO_DETAIL = re.compile(
    r"slop_academy|\btests/|\bscripts/|`slop\b|\./slop\b|\bSLOP_[A-Z]"
    r"|\bthis\s+(?:repo|repository|codebase)\b|\b[Ll]abs?\s+\d",
)
# The parts of the study application the repository's own pages are built around: its
# engines (by name, in backticks, or as "the engines" and the like, across a line break too),
# its study agent, the search tool and the citation fields they share. A field-guide
# or learning-guide section that explains an idea through those parts is about this codebase,
# whatever its heading says. Framework documentation is not checked for them: it uses the
# same words for its own things (a durable execution engine, an example tool named
# search_docs, the framework itself as "this project").
_APP_DETAIL = re.compile(
    r"\bthis\s+project\b|\bsearch_docs\b|\bchunk_ids?\b|\bstudy\s+(?:agent|app)\b|\bGotchas\b"
    r"|\b(?:the|this|each|every|all|both|two|three|four|five|other|agent|agentic|across"
    r"|between|tool-using|tool-calling)\s+engines?\b|<engine>|`[\w-]+`\s+engines?\b"
    r"|\b(?:ADK|LangChain|LangGraph|PydanticAI|Pydantic\s+AI|baseline|hand-rolled)\s+engine\b"
    r"|\bmechanical\s+(?:citation\s+)?check\b",
)

# A learner's first session: the topics Level 1 of the learning path covers, asked as direct
# questions about how the technology works, at the basic level.
FOUNDATIONAL_TOPICS: tuple[str, ...] = ("rag", "evals", "structured-output", "guardrails")
FIRST_SESSION_STYLES: tuple[str, ...] = ("technical",)
FIRST_SESSION_DIFFICULTY = "basic"


def _sections(chunk: Chunk) -> list[str]:
    return [p.strip() for p in (chunk.heading or "").split(" > ")]


def is_learning_guide(chunk: Chunk) -> bool:
    """Whether a chunk is the body of a learning guide (docs/learn), not its index page or
    its closing reading list and exercises."""
    parts = _sections(chunk)
    return (
        chunk.source == REPO_SOURCE
        and chunk.line_start is None
        and chunk.path.startswith(LEARN_GUIDES)
        and chunk.path != f"{LEARN_GUIDES}README.md"
        and not (len(parts) >= 2 and parts[1] in LEARN_SKIPPED_SECTIONS)
    )


def is_concept(chunk: Chunk) -> bool:
    """Whether a chunk explains a concept rather than this repository: framework
    documentation, the body of a learning guide, and the concept sections of the field
    guide's top-level pages; none of them naming a repository path, command, setting or lab.
    Source code is never concept material."""
    if chunk.line_start is not None or _REPO_DETAIL.search(chunk.text):
        return False
    own = chunk.source in (REPO_SOURCE, FIELD_GUIDE_SOURCE)
    if own and _APP_DETAIL.search(chunk.text):
        return False
    if chunk.source == REPO_SOURCE:
        return is_learning_guide(chunk)
    if chunk.source != FIELD_GUIDE_SOURCE:
        return True
    parts = _sections(chunk)
    return "/" not in chunk.path and len(parts) >= 2 and parts[1] in CONCEPT_SECTIONS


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
