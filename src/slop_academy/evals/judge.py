"""LLM-as-judge: faithfulness and key-point coverage, with a structured verdict.

The judge is a PydanticAI agent whose output type is `JudgeVerdict`, so a malformed verdict is
retried by the framework instead of being parsed by hand. The rubric lives in
evals/judge_rubric.md.

pydantic-evals' own `LLMJudge` is built the same way but grades one rubric into a single
pass/fail (and optional score) and sees only the input and output. This judge needs the
excerpts the answer was written from and a verdict per key point, so it is its own
`Evaluator` with its own output type. The judge model is configured separately from the model under test
(SLOP_JUDGE_MODEL); when both are the same model, expect some self-preference in the scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext

from ..engines.common import format_context
from ..errors import LLMError
from ..schemas import EngineResult
from .datasets import GoldenCase

RUBRIC_PATH = Path(__file__).resolve().parents[3] / "evals" / "judge_rubric.md"
FALLBACK_RUBRIC = (
    "Grade faithfulness 1-5 (every claim supported by the excerpts = 5) and, for each key point "
    "in order, whether the answer states it. Ignore length and style."
)


class KeyPointCheck(BaseModel):
    point: str
    covered: bool


class JudgeVerdict(BaseModel):
    faithfulness: int = Field(ge=1, le=5, description="1 (unsupported) to 5 (fully supported)")
    faithfulness_reason: str = Field(description="one or two sentences")
    key_points: list[KeyPointCheck] = Field(description="one entry per key point, in order")


def load_rubric() -> str:
    for path in (RUBRIC_PATH, Path.cwd() / "evals" / "judge_rubric.md"):
        if path.exists():
            return path.read_text(encoding="utf-8")
    return FALLBACK_RUBRIC


def judge_prompt(question: str, result: EngineResult, key_points: list[str]) -> str:
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(key_points, start=1)) or "(none)"
    answer = result.answer.answer if result.answer else ""
    return (
        f"Question:\n{question}\n\nExcerpts the assistant was given:\n"
        f"{format_context(result.retrieved)}\n\nAssistant's answer:\n{answer}\n\n"
        f"Key points:\n{points}"
    )


def build_judge_agent(model: Any, instructions: str | None = None):
    """The judge agent. `instructions` replaces the rubric file (a hardened rubric, a
    different grading order); None uses evals/judge_rubric.md."""
    from pydantic_ai import Agent

    return Agent(
        model,
        output_type=JudgeVerdict,
        instructions=instructions if instructions is not None else load_rubric(),
        retries=2,
        name="judge",
    )


class JudgeError(LLMError):
    """The judge model could not score a case: bad key, quota, network, or a verdict that
    never validated. One line, no traceback; the eval run records it and carries on."""


def judge_error(exc: BaseException, model: Any) -> JudgeError:
    """Turn a provider exception into the one-line reason an eval report shows."""
    from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior

    name = getattr(model, "model_name", None) or str(model)
    status = exc.status_code if isinstance(exc, ModelHTTPError) else None
    text = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    if status in (401, 403) or (status == 400 and "api key" in text.lower()):
        return JudgeError(
            f"judge {name}: authentication failed ({status})",
            hint="check the provider's API key in the environment",
        )
    if status == 429:
        return JudgeError(
            f"judge {name}: rate limited or out of quota (429)",
            hint="wait, lower the request rate, or pick another judge with SLOP_JUDGE_MODEL",
        )
    if status is not None:
        return JudgeError(f"judge {name}: provider returned HTTP {status}: {text[:160]}")
    low = text.lower()
    if isinstance(exc, (ConnectionError, TimeoutError)) or any(
        k in low
        for k in ("connect", "timed out", "timeout", "name or service not known", "unreachable")
    ):
        return JudgeError(
            f"judge {name}: cannot reach the provider ({text[:120]})",
            hint="check the network, or for a local judge the Ollama server or the one at "
            "SLOP_OPENAI_BASE_URL",
        )
    if isinstance(exc, UnexpectedModelBehavior):
        return JudgeError(f"judge {name}: no valid verdict after retries ({text[:120]})")
    return JudgeError(f"judge {name}: {type(exc).__name__}: {text[:160]}")


@dataclass
class JudgeEvaluator(Evaluator):
    """Scores faithfulness (normalised to 0-1) and coverage of the case's key points.

    `instructions()` and `prompt()` are the two places a subclass changes what the judge
    reads (a hardened rubric, the answer fenced off as untrusted data, citations shown or
    checked first) without touching the scoring. Pass an instance to
    `run_eval(judge_evaluator=...)` to run a whole eval with it."""

    model: Any = None
    # Built on first use and reused for every case; not an argument, and not part of the
    # evaluator's identity.
    _agent: Any = field(default=None, init=False, repr=False, compare=False)

    def build_serialization_arguments(self) -> dict[str, Any]:
        """The arguments pydantic-evals records with every result as its `source`: the
        model by its id (as `LLMJudge` does), never the model object or the cached agent."""
        from pydantic_ai.models import Model

        args = super().build_serialization_arguments()
        args.pop("_agent", None)
        if isinstance(args.get("model"), Model):
            args["model"] = args["model"].model_id
        return args

    def instructions(self) -> str | None:
        """The judge's system instructions; None means evals/judge_rubric.md."""
        return None

    def prompt(self, question: str, result: EngineResult, key_points: list[str]) -> str:
        return judge_prompt(question, result, key_points)

    async def evaluate(self, ctx: EvaluatorContext) -> dict[str, float | EvaluationReason]:
        # Async on purpose: pydantic-evals calls evaluators from its own event loop.
        case = ctx.metadata
        result: EngineResult = ctx.output
        if not isinstance(case, GoldenCase) or result.status != "answered" or not result.answer:
            return {}
        if self._agent is None:
            custom = self.instructions()
            self._agent = (
                build_judge_agent(self.model)
                if custom is None
                else build_judge_agent(self.model, custom)
            )
        try:
            run = await self._agent.run(self.prompt(case.question, result, case.key_points))
        except JudgeError:
            raise
        except Exception as exc:
            # pydantic-evals records an evaluator exception against the case and moves on;
            # the message is what the report and the CLI show, so make it a clear one.
            raise judge_error(exc, self.model) from exc
        verdict: JudgeVerdict = run.output
        out: dict[str, float | EvaluationReason] = {
            "faithfulness": EvaluationReason(
                value=(verdict.faithfulness - 1) / 4, reason=verdict.faithfulness_reason
            ),
        }
        if case.key_points:
            checks = verdict.key_points[: len(case.key_points)]
            covered = [kp.covered for kp in checks]
            marks = "; ".join(
                f"{'covered' if ok else 'missed'}: {point}"
                for point, ok in zip(case.key_points, covered, strict=False)
            )
            out["coverage"] = EvaluationReason(
                value=sum(covered) / len(case.key_points), reason=marks
            )
        return out
