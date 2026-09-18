"""LLM-as-judge: faithfulness and key-point coverage, with a structured verdict.

The judge is a PydanticAI agent whose output type is `JudgeVerdict`, so a malformed verdict is
retried by the framework instead of being parsed by hand. The rubric lives in
evals/judge_rubric.md. The judge model is configured separately from the model under test
(SLOP_JUDGE_MODEL); when both are the same model, expect some self-preference in the scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext

from ..engines.common import format_context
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


def build_judge_agent(model: Any):
    from pydantic_ai import Agent

    return Agent(model, output_type=JudgeVerdict, instructions=load_rubric(), retries=2)


@dataclass
class JudgeEvaluator(Evaluator):
    """Scores faithfulness (normalised to 0-1) and coverage of the case's key points."""

    model: Any = None
    _agent: Any = field(default=None, repr=False)

    async def evaluate(self, ctx: EvaluatorContext) -> dict[str, float | EvaluationReason]:
        # Async on purpose: pydantic-evals calls evaluators from its own event loop.
        case = ctx.metadata
        result: EngineResult = ctx.output
        if not isinstance(case, GoldenCase) or result.status != "answered" or not result.answer:
            return {}
        if self._agent is None:
            self._agent = build_judge_agent(self.model)
        run = await self._agent.run(judge_prompt(case.question, result, case.key_points))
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
