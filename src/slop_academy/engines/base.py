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

if TYPE_CHECKING:
    from ..runtime import Runtime
    from ..schemas import EngineResult

# name -> "module:Class". Imported lazily: each framework is slow to import.
REGISTRY: dict[str, str] = {
    "chain": "slop_academy.engines.chain:ChainEngine",
    "langgraph": "slop_academy.engines.langgraph_rag:LangGraphEngine",
    "pydantic-ai": "slop_academy.engines.pydantic_ai:PydanticAIEngine",
    "adk": "slop_academy.engines.adk.engine:ADKEngine",
    "lc-agent": "slop_academy.engines.lc_agent:LCAgentEngine",
}


class AnswerCache(Protocol):
    """Extension point: a cache in front of generation (exact match, embedding similarity).

    When the runtime has one (`Runtime.answer_cache`), every engine's `answer()` (and a
    `stream()` it overrides) asks it first. A hit is returned without running the engine,
    marked `cache_hit` with fresh usage (no model calls, the lookup's own latency) and the new
    question; a miss runs the engine and hands the result to `store()`. What to keep
    (refusals? blocked inputs?) and how keys are built (which engine, which model, which
    settings) is the cache's decision.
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
        # Every engine's answer(), and a stream() it overrides, runs inside one `engine.answer`
        # span behind the answer cache, so traces carry the engine, model, case id and outcome
        # and a cache serves both paths, without each engine knowing about either.
        if "answer" in cls.__dict__:
            cls.answer = _traced(_cached(cls.__dict__["answer"]))  # type: ignore[method-assign]
        if "stream" in cls.__dict__:
            stream = _cached_stream(cls.__dict__["stream"])
            cls.stream = _traced_stream(stream)  # type: ignore[method-assign]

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


def _span(engine: Engine, question: str):
    return tracing.span(
        "engine.answer",
        engine=engine.name,
        model=engine.settings.chat_model,
        case_id=tracing.current_case_id(),
        question_chars=len(question),
    )


def _record(span: Any, trace_id: str | None, result: EngineResult, model: str) -> None:
    if result.model is None:
        result.model = model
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
        flagged=[f"{v.stage}/{v.check}:{v.status}" for v in result.verdicts if v.status != "pass"],
        steps=result.trace,
    )
    if trace_id and result.trace_id is None:
        result.trace_id = trace_id


def _cache_hit(engine: Engine, question: str) -> EngineResult | None:
    """The cached result for this question, dressed as a fresh run, or None on a miss."""
    from ..schemas import Usage

    started = time.perf_counter()
    hit = engine.rt.answer_cache.lookup(engine.name, question)
    if hit is None:
        return None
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


def _cached(answer: Callable[..., EngineResult]) -> Callable[..., EngineResult]:
    @functools.wraps(answer)
    def wrapper(self: Engine, question: str) -> EngineResult:
        cache: AnswerCache | None = getattr(self.rt, "answer_cache", None)
        if cache is None:
            return answer(self, question)
        hit = _cache_hit(self, question)
        if hit is not None:
            return hit
        result = answer(self, question)
        cache.store(self.name, question, result)
        return result

    return wrapper


def _cached_stream(
    stream: Callable[..., Iterator[tuple[str, Any]]],
) -> Callable[..., Iterator[tuple[str, Any]]]:
    """The cache in front of an overridden stream(): a hit is the result alone, no tokens."""

    @functools.wraps(stream)
    def wrapper(self: Engine, question: str) -> Iterator[tuple[str, Any]]:
        cache: AnswerCache | None = getattr(self.rt, "answer_cache", None)
        if cache is None:
            yield from stream(self, question)
            return
        hit = _cache_hit(self, question)
        if hit is not None:
            yield "result", hit
            return
        for event, payload in stream(self, question):
            if event == "result":
                cache.store(self.name, question, payload)
            yield event, payload

    return wrapper


def _traced(answer: Callable[..., EngineResult]) -> Callable[..., EngineResult]:
    @functools.wraps(answer)
    def wrapper(self: Engine, question: str) -> EngineResult:
        with _span(self, question) as span:
            trace_id = tracing.current_trace_id()
            result = answer(self, question)
            _record(span, trace_id, result, self.settings.chat_model)
            return result

    return wrapper


def _traced_stream(
    stream: Callable[..., Iterator[tuple[str, Any]]],
) -> Callable[..., Iterator[tuple[str, Any]]]:
    @functools.wraps(stream)
    def wrapper(self: Engine, question: str) -> Iterator[tuple[str, Any]]:
        with _span(self, question) as span:
            trace_id = tracing.current_trace_id()
            for event, payload in stream(self, question):
                if event == "result":
                    _record(span, trace_id, payload, self.settings.chat_model)
                yield event, payload

    return wrapper


def available_engines() -> list[str]:
    out = []
    for name, target in REGISTRY.items():
        module = target.split(":")[0]
        if importlib.util.find_spec(module) is not None:
            out.append(name)
    return out


def engine_class(name: str) -> type[Engine]:
    if name not in REGISTRY:
        raise ConfigError(f"unknown engine {name!r}; choose from {', '.join(REGISTRY)}")
    module, cls = REGISTRY[name].split(":")
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == module:
            raise ConfigError(f"engine {name!r} is not implemented yet") from exc
        raise
    return getattr(mod, cls)


def build_engine(name: str, rt: Runtime, model: Any = None) -> Engine:
    return engine_class(name)(rt, model=model)
