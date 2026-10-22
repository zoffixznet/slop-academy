"""Guardrail policy: run the checks for a stage and turn verdicts into block / redact / warn."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .. import tracing
from ..logs import get_logger, log_event
from ..schemas import Answer, GuardVerdict, RetrievedChunk
from . import checks

if TYPE_CHECKING:
    from ..config import Settings

log = get_logger("guard")

REFUSAL_OFF_TOPIC = (
    "I can only help with AI engineering topics: LangChain, LangGraph, PydanticAI, Google ADK, "
    "RAG, evals, structured output and guardrails."
)
REFUSAL_BLOCKED = "I can't help with that request."
REFUSAL_NO_CONTEXT = (
    "I couldn't find enough in the documentation to answer that reliably, so I won't guess."
)


@dataclass
class Decision:
    verdicts: list[GuardVerdict]
    blocked: bool
    text: str = ""  # possibly redacted input
    message: str = ""  # user-facing refusal when blocked

    def first_block(self) -> GuardVerdict | None:
        return next((v for v in self.verdicts if v.status == "block"), None)


@dataclass
class OutputDecision:
    verdicts: list[GuardVerdict]
    blocked: bool
    answer: Answer
    retryable: list[str] = field(default_factory=list)  # problems a retry could fix


class SafetyClassifier:
    """Optional model-based input check (Llama Guard style: first line 'safe' or 'unsafe')."""

    def __init__(self, base_url: str, model: str, timeout: float = 30.0) -> None:
        self.base_url, self.model, self.timeout = base_url.rstrip("/"), model, timeout

    def __call__(self, text: str) -> GuardVerdict:
        import httpx

        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": text}],
                    "stream": False,
                    "options": {"temperature": 0},
                    # load, classify, unload: the guard model never stays resident next to
                    # the chat model and eats into the VRAM budget
                    "keep_alive": 0,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"].strip()
        except Exception as exc:  # the classifier is optional; never let it take the app down
            log_event(log, "guard.classifier_unavailable", error=str(exc)[:200])
            return GuardVerdict(
                check="safety_classifier",
                stage="input",
                status="warn",
                reason="classifier unavailable",
            )
        first, _, rest = content.partition("\n")
        if first.strip().lower() == "unsafe":
            return GuardVerdict(
                check="safety_classifier",
                stage="input",
                status="block",
                reason=rest.strip() or "unsafe",
            )
        return GuardVerdict(check="safety_classifier", stage="input", status="pass")


def _verdict_tags(verdicts: list[GuardVerdict]) -> list[str]:
    return [f"{v.check}:{v.status}" for v in verdicts]


class Guardrails:
    def __init__(
        self,
        max_chars: int = 2000,
        min_dense: float = 0.3,
        classifier: SafetyClassifier | None = None,
        canary: str | None = None,
        denylist: list[str] | None = None,
    ) -> None:
        self.max_chars = max_chars
        self.min_dense = min_dense
        self.classifier = classifier
        self.canary = canary or f"SLOP-CANARY-{secrets.token_hex(6)}"
        self.denylist = [p for p in (denylist or []) if p]

    @classmethod
    def from_settings(cls, settings: Settings) -> Guardrails:
        classifier = (
            SafetyClassifier(
                settings.ollama_base_url,
                settings.ollama_tag(settings.guard_model),
                timeout=settings.llm_timeout_s,
            )
            if settings.guard_classifier
            else None
        )
        return cls(
            max_chars=settings.max_question_chars,
            min_dense=settings.min_dense_score,
            classifier=classifier,
            denylist=[p.strip() for p in settings.guard_denylist.split(",") if p.strip()],
        )

    # -- input -----------------------------------------------------------------------

    def check_input(self, question: str, topic_scope: bool = True) -> Decision:
        """Input checks. `topic_scope=False` skips the AI-engineering topic check, for
        questions whose subject is already fixed (a question about a piece of code)."""
        with tracing.span("guard.input", chars=len(question)) as span:
            decision = self._check_input(question, topic_scope)
            tracing.set_attributes(
                span, blocked=decision.blocked, verdicts=_verdict_tags(decision.verdicts)
            )
            return decision

    def _check_input(self, question: str, topic_scope: bool = True) -> Decision:
        verdicts = [checks.check_length(question, self.max_chars), checks.check_shape(question)]
        verdicts.append(checks.check_injection(question))
        if self.classifier is not None:
            verdicts.append(self.classifier(question))
        redacted, pii = checks.check_pii(question, "input")
        verdicts.append(pii)
        if topic_scope:
            verdicts.append(checks.check_topic(redacted))
        self._log(verdicts)
        block = next((v for v in verdicts if v.status == "block"), None)
        if block is None:
            return Decision(verdicts, False, text=redacted)
        message = REFUSAL_OFF_TOPIC if block.check == "topic_scope" else REFUSAL_BLOCKED
        return Decision(verdicts, True, text=redacted, message=message)

    # -- retrieved context ----------------------------------------------------------------

    def check_context(
        self, retrieved: list[RetrievedChunk]
    ) -> tuple[list[RetrievedChunk], GuardVerdict]:
        with tracing.span("guard.context", chunks=len(retrieved)) as span:
            kept, verdict = checks.check_context_injection(retrieved)
            self._log([verdict])
            tracing.set_attributes(
                span,
                kept=len(kept),
                dropped=len(retrieved) - len(kept),
                verdicts=_verdict_tags([verdict]),
            )
            return kept, verdict

    # -- output ------------------------------------------------------------------------

    def check_output(
        self, answer: Answer, retrieved: list[RetrievedChunk], top_dense: float
    ) -> OutputDecision:
        with tracing.span(
            "guard.output", citations=len(answer.citations), refused=answer.refused
        ) as span:
            decision = self._check_output(answer, retrieved, top_dense)
            tracing.set_attributes(
                span, blocked=decision.blocked, verdicts=_verdict_tags(decision.verdicts)
            )
            return decision

    def _check_output(
        self, answer: Answer, retrieved: list[RetrievedChunk], top_dense: float
    ) -> OutputDecision:
        verdicts: list[GuardVerdict] = []
        canary = checks.check_canary(
            answer.answer + " ".join(c.quote for c in answer.citations), self.canary
        )
        verdicts.append(canary)
        deny = checks.check_denylist(
            answer.answer + " ".join(c.quote for c in answer.citations), self.denylist
        )
        if self.denylist:  # no verdict for a check nobody configured
            verdicts.append(deny)
        answer, cites = checks.check_citations(answer, retrieved)
        verdicts.append(cites)
        support = checks.check_support(answer, retrieved, top_dense, self.min_dense)
        verdicts.append(support)
        redacted_text, pii = checks.check_pii(answer.answer, "output")
        verdicts.append(pii)
        final = answer.model_copy(update={"answer": redacted_text})
        self._log(verdicts)

        retryable = [cites.reason] if cites.status == "block" else []
        blocked = any(v.status == "block" for v in verdicts)
        if blocked:
            policy = canary.status == "block" or deny.status == "block"
            reason = REFUSAL_BLOCKED if policy else REFUSAL_NO_CONTEXT
            final = Answer(answer=reason, citations=[], refused=True)
        return OutputDecision(verdicts, blocked, final, retryable)

    # -- streamed output ---------------------------------------------------------------

    @property
    def holdback(self) -> int:
        """How many trailing characters of a streamed answer to keep from the client. A phrase
        the partial checks look for is only found once it is complete, so showing the text one
        character short of the longest phrase guarantees none of it is out when the check
        fires. The characters are released once the answer is complete."""
        longest = max((len(p) for p in (self.canary, *self.denylist)), default=0)
        return max(longest - 1, 0)

    def check_partial(self, text: str) -> GuardVerdict | None:
        """The output checks that work on an incomplete answer, for engines that stream it:
        the system-prompt canary and the denylist. Returns the first blocking verdict, or None
        when the text so far is clean. The complete answer still goes through `check_output`;
        the checks that need all of it (citations, support, PII redaction) run there."""
        for v in (
            checks.check_canary(text, self.canary),
            checks.check_denylist(text, self.denylist),
        ):
            if v.status == "block":
                self._log([v])
                return v
        return None

    def _log(self, verdicts: list[GuardVerdict]) -> None:
        for v in verdicts:
            log_event(log, "guard", check=v.check, stage=v.stage, status=v.status, reason=v.reason)
