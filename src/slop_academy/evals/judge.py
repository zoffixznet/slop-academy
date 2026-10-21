"""LLM-as-judge: faithfulness and key-point coverage, with a structured verdict.

The judge is a PydanticAI agent whose output type is `JudgeVerdict`, so a malformed verdict is
retried by the framework instead of being parsed by hand. The rubric lives in
evals/judge_rubric.md. The judge model is configured separately from the model under test
(SLOP_JUDGE_MODEL); when both are the same model, expect some self-preference in the scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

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


def build_judge_agent(model: Any):
    from pydantic_ai import Agent

    return Agent(model, output_type=JudgeVerdict, instructions=load_rubric(), retries=2)


def verdict_scores(
    verdict: JudgeVerdict, key_points: list[str]
) -> dict[str, float | EvaluationReason]:
    """The report's view of a verdict: faithfulness normalised to 0-1, coverage as the fraction
    of key points marked covered, each with the judge's reason. The coverage reason lists every
    key point with its mark, which is how a report keeps the per-point decisions."""
    out: dict[str, float | EvaluationReason] = {
        "faithfulness": EvaluationReason(
            value=(verdict.faithfulness - 1) / 4, reason=verdict.faithfulness_reason
        ),
    }
    if key_points:
        checks = verdict.key_points[: len(key_points)]
        covered = [kp.covered for kp in checks]
        marks = "; ".join(
            f"{'covered' if ok else 'missed'}: {point}"
            for point, ok in zip(key_points, covered, strict=False)
        )
        out["coverage"] = EvaluationReason(value=sum(covered) / len(key_points), reason=marks)
    return out


def coverage_marks(reason: str, key_points: list[str]) -> list[bool] | None:
    """The per-point covered/missed decisions back out of a report's `reasons.coverage`.

    The reason is `covered: <point>; missed: <point>; ...` in dataset order, so it is read
    against the key points rather than split on `; ` (a point may contain one). A judge that
    returned fewer checks than there are points produced a shorter list; the score counted the
    missing points as not covered, and so do the marks. None when the text does not match the
    points, which means it was not written by this judge.
    """
    marks: list[bool] = []
    rest = reason or ""
    for point in key_points:
        if not rest:
            break
        for word, value in (("covered", True), ("missed", False)):
            prefix = f"{word}: {point}"
            if rest.startswith(prefix):
                marks.append(value)
                rest = rest[len(prefix) :]
                break
        else:
            return None
        if rest.startswith("; "):
            rest = rest[2:]
        elif rest:
            return None
    if rest:
        return None
    return marks + [False] * (len(key_points) - len(marks))


# --- pairwise judge ----------------------------------------------------------------------

PAIR_RUBRIC = (
    "You are comparing two answers, A and B, from a documentation assistant to the same "
    "question. You see the question, the documentation excerpts the assistants were given, "
    "both answers and the key points a complete answer covers. Decide which answer states more "
    "of the key points while staying supported by the excerpts. A claim the excerpts do not "
    "support counts against an answer. Ignore length, formatting, confident tone and the order "
    "the answers are shown in; answer 'tie' when they cover the same points equally well. "
    "Return the winner and one or two sentences of reason."
)


class PairVerdict(BaseModel):
    winner: Literal["A", "B", "tie"]
    reason: str = Field(description="one or two sentences")


def pair_prompt(
    question: str, excerpts: str, answer_a: str, answer_b: str, key_points: list[str]
) -> str:
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(key_points, start=1)) or "(none)"
    return (
        f"Question:\n{question}\n\nExcerpts the assistants were given:\n{excerpts}\n\n"
        f"Answer A:\n{answer_a}\n\nAnswer B:\n{answer_b}\n\nKey points:\n{points}"
    )


def build_pair_judge_agent(model: Any):
    from pydantic_ai import Agent

    return Agent(model, output_type=PairVerdict, instructions=PAIR_RUBRIC, retries=2)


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
            hint="check the network, or the Ollama server for a local judge",
        )
    if isinstance(exc, UnexpectedModelBehavior):
        return JudgeError(f"judge {name}: no valid verdict after retries ({text[:120]})")
    return JudgeError(f"judge {name}: {type(exc).__name__}: {text[:160]}")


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
        try:
            run = await self._agent.run(judge_prompt(case.question, result, case.key_points))
        except JudgeError:
            raise
        except Exception as exc:
            # pydantic-evals records an evaluator exception against the case and moves on;
            # the message is what the report and the CLI show, so make it a clear one.
            raise judge_error(exc, self.model) from exc
        return verdict_scores(run.output, case.key_points)
