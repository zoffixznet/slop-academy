"""The Engine interface and registry. The CLI and the eval harness only depend on this."""

from __future__ import annotations

import functools
import importlib
import importlib.util
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, Protocol

from .. import tracing
from ..errors import ConfigError
from ..guardrails.checks import redact_pii

if TYPE_CHECKING:
    from ..runtime import Runtime
    from ..schemas import EngineResult

# name -> "module:Class". Imported lazily: each framework is slow to import.
REGISTRY: dict[str, str] = {
    "chain": "slop_academy.engines.chain:ChainEngine",
    "langgraph": "slop_academy.engines.langgraph_rag:LangGraphEngine",
    "pydantic-ai": "slop_academy.engines.pydantic_ai:PydanticAIEngine",
    "adk": "slop_academy.engines.adk.engine:ADKEngine",
    # New engines go above lc-agent: the cookbook's engine recipe patches the last entry.
    "lc-files": "slop_academy.engines.lc_files:LCFilesEngine",
    "lc-hybrid": "slop_academy.engines.lc_files:LCHybridEngine",
    "lc-agent": "slop_academy.engines.lc_agent:LCAgentEngine",
}


class AnswerCache(Protocol):
    """Extension point: a cache in front of generation (exact match, embedding similarity).

    When the runtime has one (`Runtime.answer_cache`), every engine's `answer()` asks it
    first. A hit is returned without running the engine, marked `cache_hit` with fresh usage
    (no model calls, the lookup's own latency) and the new question; a miss runs the engine
    and hands the result to `store()`. What to keep (refusals? blocked inputs?) and how keys
    are built (which engine, which model, which settings) is the cache's decision.
    """

    def lookup(self, engine: str, question: str) -> EngineResult | None: ...

    def store(self, engine: str, question: str, result: EngineResult) -> None: ...


class Engine(ABC):
    """Answers a question with a validated `Answer`, retrieved chunks, verdicts and usage.

    `model` lets tests inject a framework-specific fake; by default each engine builds its
    model from the settings.
    """

    name: str = ""
    description: str = ""

    def __init__(self, rt: Runtime, model: Any = None) -> None:
        self.rt = rt
        self.settings = rt.settings

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Every engine's answer() runs inside one `engine.answer` span, so traces carry the
        # engine, model, case id and outcome without each engine knowing about tracing.
        if "answer" in cls.__dict__:
            cls.answer = _traced(_cached(cls.__dict__["answer"]))  # type: ignore[method-assign]

    @abstractmethod
    def answer(self, question: str) -> EngineResult: ...

    def stream(self, question: str) -> Iterator[tuple[str, Any]]:
        """Incremental view of a run as `(event, payload)` pairs, ending with
        `("result", EngineResult)`.

        The default yields only the final result, so every engine streams in the loosest
        sense. An engine that overrides this can yield `("token", str)` for generated text and
        `("step", str)` for phase changes as they happen; consumers (the web app's job queue,
        a CLI flag) treat anything but "result" as progress. Each framework has its own way to
        get tokens out (LangChain's `stream`/`astream_events`, LangGraph stream modes,
        PydanticAI's `run_stream`, ADK's `run_async` events); wiring those in is lab 16.
        """
        yield "result", self.answer(question)


def _cached(answer: Callable[..., EngineResult]) -> Callable[..., EngineResult]:
    @functools.wraps(answer)
    def wrapper(self: Engine, question: str) -> EngineResult:
        cache: AnswerCache | None = getattr(self.rt, "answer_cache", None)
        if cache is None:
            return answer(self, question)
        from ..schemas import Usage

        started = time.perf_counter()
        hit = cache.lookup(self.name, question)
        if hit is not None:
            return hit.model_copy(
                deep=True,
                update={
                    "question": question,
                    "cache_hit": True,
                    "usage": Usage(latency_s=round(time.perf_counter() - started, 4)),
                    "trace": ["cache_hit", *hit.trace],
                    "trace_id": None,
                },
            )
        result = answer(self, question)
        cache.store(self.name, question, result)
        return result

    return wrapper


def _traced(answer: Callable[..., EngineResult]) -> Callable[..., EngineResult]:
    @functools.wraps(answer)
    def wrapper(self: Engine, question: str) -> EngineResult:
        with tracing.span(
            "engine.answer",
            engine=self.name,
            model=self.settings.chat_model,
            case_id=tracing.current_case_id(),
            question_chars=len(question),
        ) as span:
            trace_id = tracing.current_trace_id()
            result = answer(self, question)
            if result.model is None:
                result.model = self.settings.chat_model
            tracing.set_attributes(
                span,
                status=result.status,
                llm_calls=result.usage.llm_calls,
                tool_calls=result.usage.tool_calls,
                retries=result.usage.retries,
                latency_s=result.usage.latency_s,
                citations=len(result.answer.citations) if result.answer else 0,
                cache_hit=result.cache_hit,
                answered_by=result.model,
                flagged=[
                    f"{v.stage}/{v.check}:{v.status}" for v in result.verdicts if v.status != "pass"
                ],
                steps=result.trace,
                output_tokens=result.usage.output_tokens,
                # The thinking mode and the thinking itself, one entry per model call that
                # returned any (the framework spans may not show it: it is not message
                # content). Already PII-redacted, and emptied when it leaked the system prompt.
                reasoning=self.settings.reasoning,
                thinking_calls=len(result.thinking),
                thinking_chars=sum(len(t) for t in result.thinking),
                thinking=result.thinking or None,
            )
            if result.status == "error":
                # The error can quote the reply or an exception message; the span gets it
                # redacted like the rest of the result.
                error = redact_pii(result.error)[0] if result.error else None
                tracing.set_error(span, error)
            if trace_id and result.trace_id is None:
                result.trace_id = trace_id
            return result

    return wrapper


def _module_missing(module: str, exc: ModuleNotFoundError) -> bool:
    """Whether `exc` says the engine's own module (or a package it lives in) is absent, as
    opposed to a dependency that module imports."""
    return exc.name is not None and (module == exc.name or module.startswith(exc.name + "."))


def available_engines() -> list[str]:
    out = []
    for name, target in REGISTRY.items():
        module = target.split(":")[0]
        try:
            found = importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:  # a package the module would live in is missing
            found = False
        if found:
            out.append(name)
    return out


def engine_class(name: str) -> type[Engine]:
    if name not in REGISTRY:
        raise ConfigError(f"unknown engine {name!r}; choose from {', '.join(REGISTRY)}")
    module, cls = REGISTRY[name].split(":")
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if _module_missing(module, exc):
            raise ConfigError(f"engine {name!r} is not implemented yet") from exc
        raise
    return getattr(mod, cls)


def build_engine(name: str, rt: Runtime, model: Any = None) -> Engine:
    return engine_class(name)(rt, model=model)
