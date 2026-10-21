"""The Engine interface and registry. The CLI and the eval harness only depend on this."""

from __future__ import annotations

import asyncio
import functools
import importlib
import importlib.util
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterator
from typing import TYPE_CHECKING, Any

from .. import tracing
from ..cost import run_cost
from ..errors import ConfigError
from ..resilience import count_retries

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
        # engine, model, case id and outcome without each engine knowing about tracing; the
        # same wrapper counts transport retries and prices the run.
        if "answer" in cls.__dict__:
            cls.answer = _traced(cls.__dict__["answer"])  # type: ignore[method-assign]
        if "aanswer" in cls.__dict__:
            cls.aanswer = _atraced(cls.__dict__["aanswer"])  # type: ignore[method-assign]

    @abstractmethod
    def answer(self, question: str) -> EngineResult: ...

    async def aanswer(self, question: str) -> EngineResult:
        """`answer()` for a caller that already has an event loop. The default runs the
        synchronous path on a worker thread so the loop is never blocked; an engine whose
        framework is async underneath overrides this and awaits it directly."""
        return await asyncio.to_thread(self.answer, question)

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


def _finish(
    engine: Engine, span: Any, trace_id: str | None, result: EngineResult, retries: list[int]
):
    result.usage.transport_retries = retries[0]
    result.usage.cost_usd = run_cost(result.usage, engine.settings)
    tracing.set_attributes(
        span,
        status=result.status,
        llm_calls=result.usage.llm_calls,
        tool_calls=result.usage.tool_calls,
        retries=result.usage.retries,
        transport_retries=result.usage.transport_retries,
        latency_s=result.usage.latency_s,
        cost_usd=result.usage.cost_usd,
        citations=len(result.answer.citations) if result.answer else 0,
        flagged=[f"{v.stage}/{v.check}:{v.status}" for v in result.verdicts if v.status != "pass"],
        steps=result.trace,
    )
    if trace_id and result.trace_id is None:
        result.trace_id = trace_id
    return result


def _traced(answer: Callable[..., EngineResult]) -> Callable[..., EngineResult]:
    @functools.wraps(answer)
    def wrapper(self: Engine, question: str) -> EngineResult:
        with _span(self, question) as span:
            trace_id = tracing.current_trace_id()
            retries = count_retries()
            return _finish(self, span, trace_id, answer(self, question), retries)

    return wrapper


def _atraced(
    aanswer: Callable[..., Awaitable[EngineResult]],
) -> Callable[..., Awaitable[EngineResult]]:
    @functools.wraps(aanswer)
    async def wrapper(self: Engine, question: str) -> EngineResult:
        with _span(self, question) as span:
            trace_id = tracing.current_trace_id()
            retries = count_retries()
            return _finish(self, span, trace_id, await aanswer(self, question), retries)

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
