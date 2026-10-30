"""`lc-code` engine: `lc-agent` plus a `run_python` tool that runs model-written code in a
sandbox (`slop_academy.sandbox`), for answers that need arithmetic rather than recall."""

from __future__ import annotations

import logging
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ToolCallLimitMiddleware

from ..errors import ConfigError
from ..logs import get_logger, log_event
from ..sandbox import Sandbox, echo_last_expression
from .common import RunState
from .lc_agent import LCAgentEngine

log = get_logger("sandbox")

CODE_HINT = (
    "\n\nWhen the answer needs arithmetic (a formula applied to numbers, a sum, a ratio, a "
    "conversion), do not calculate in your head: call the run_python tool with a short "
    "program that prints the result, and use the printed value in your answer. Take the "
    "formula from the documents and the numbers from the question."
)

# What the model reads about the sandbox, by backend. The subprocess one is not isolated, and
# the model is told so rather than promised otherwise.
_ISOLATION = {
    "namespace": "Standard library only; no network and no files outside the working directory",
    "subprocess": (
        "Standard library only. This sandbox is NOT isolated: it can read files and reach "
        "the network, so never run code that does either"
    ),
}

# Enough for a first attempt and a few corrections after an error or a limit; a model that
# keeps calling past it gets the middleware's error message instead of another run.
_RUN_PYTHON_LIMIT = 4


class LCCodeEngine(LCAgentEngine):
    name = "lc-code"
    description = "lc-agent with a sandboxed run_python tool for arithmetic"

    def __init__(self, rt, model: Any = None, sandbox: Sandbox | None = None) -> None:
        super().__init__(rt, model)
        # Without a sandbox that contains the code, run_python refuses to run and says why;
        # the rest of the engine works as lc-agent does.
        self.sandbox: Sandbox | None = sandbox
        self.sandbox_error = ""
        if sandbox is None:
            try:
                self.sandbox = Sandbox(
                    allow_subprocess=self.settings.sandbox_backend == "subprocess"
                )
            except ConfigError as exc:
                self.sandbox_error = str(exc)
                log_event(log, "sandbox.unavailable", logging.WARNING, error=self.sandbox_error)
        if self.sandbox is not None and self.sandbox.backend == "subprocess":
            log_event(
                log,
                "sandbox.uncontained",
                logging.WARNING,
                backend="subprocess",
                note="run_python code can read files, reach localhost and the network",
            )
        self._system_prompt += CODE_HINT

    def extra_tools(self, run: RunState) -> list[Any]:
        sandbox = self.sandbox
        error = self.sandbox_error

        def run_python(code: str) -> str:
            run.usage.tool_calls += 1
            if sandbox is None:
                run.record_tool_call("run_python", {"code": code})
                log_event(log, "run_python", backend="none", refused=True)
                return f"run_python is unavailable: {error}. Answer without running code."
            result = sandbox.run(echo_last_expression(code))
            run.record_tool_call("run_python", {"code": code})
            log_event(
                log,
                "run_python",
                backend=result.backend,
                exit_code=result.exit_code,
                limit=result.limit,
                wall_s=result.wall_s,
            )
            return result.for_model()

        backend = sandbox.backend if sandbox is not None else "namespace"
        isolation = _ISOLATION.get(backend, _ISOLATION["namespace"])
        run_python.__doc__ = (
            "Run a short Python 3 program and return its exit status, stdout and stderr. "
            "Use it to compute numbers: print() every value you need (a final bare expression "
            f"is printed too). {isolation}; the program is killed after a few seconds."
        )
        return [run_python]

    def extra_middleware(self, run: RunState) -> list[AgentMiddleware]:
        return [ToolCallLimitMiddleware(tool_name="run_python", run_limit=_RUN_PYTHON_LIMIT)]
