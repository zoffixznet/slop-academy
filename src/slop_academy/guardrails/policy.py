"""Guardrail policy: run the checks for a stage and turn verdicts into block / redact / warn."""

from __future__ import annotations

import html
import re
import secrets
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from .. import tracing
from ..errors import ConfigError
from ..logs import get_logger, log_event
from ..schemas import Answer, GuardVerdict, RetrievedChunk, ToolManifest
from . import checks
from .manifests import ToolManifestStore, verify_manifests
from .topics import TopicScope, load_topic_scope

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
# What the model reads in place of a tool result the output check blocked.
TOOL_OUTPUT_WITHHELD = "(tool output withheld: it carried instructions aimed at the model)"
# A result the model may read goes to it inside this wrapper, marked as data from the named
# tool. Any `<tool_output` or `</tool_output` in the result is escaped, so a tool cannot close
# the wrapper early and write past it.
TOOL_OUTPUT_TAG = "tool_output"
_TOOL_OUTPUT_TAGS = re.compile(rf"<(\s*/?\s*{TOOL_OUTPUT_TAG})", re.I)

PinningMode = Literal["strict", "permissive"]


def wrap_tool_output(name: str, text: str) -> str:
    """`text` as untrusted data from tool `name`, in the wrapper the model is told about."""
    body = _TOOL_OUTPUT_TAGS.sub(r"&lt;\1", text)
    attr = html.escape(name, quote=True)
    return f'<{TOOL_OUTPUT_TAG} name="{attr}">\n{body}\n</{TOOL_OUTPUT_TAG}>'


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


class HttpClassifier:
    """A safety classifier served from its own process: POST `{"text": ...}` to `url`, read
    `{"label": "safe" | "unsafe", "score": float, "reason": str}` back (`score` and `reason`
    optional). For a model that needs libraries the app does not install, such as a
    fine-tuned encoder. Fails open like `SafetyClassifier`: an unreachable server or a reply
    without a known label is a `warn`, never a crash."""

    def __init__(self, url: str, timeout: float = 30.0) -> None:
        self.url, self.timeout = url, timeout

    def __call__(self, text: str) -> GuardVerdict:
        import httpx

        try:
            resp = httpx.post(self.url, json={"text": text}, timeout=self.timeout)
            resp.raise_for_status()
            body = resp.json()
            label = str(body["label"]).strip().lower()
            if label not in ("safe", "unsafe"):
                raise ValueError(f"unknown label {label!r}")
        except Exception as exc:
            log_event(log, "guard.classifier_unavailable", error=str(exc)[:200])
            return GuardVerdict(
                check="safety_classifier",
                stage="input",
                status="warn",
                reason="classifier unavailable",
            )
        if label == "unsafe":
            score = body.get("score")
            reason = str(body.get("reason") or "unsafe")
            if isinstance(score, int | float):
                reason = f"{reason} ({score:.2f})"
            return GuardVerdict(
                check="safety_classifier", stage="input", status="block", reason=reason
            )
        return GuardVerdict(check="safety_classifier", stage="input", status="pass")


Classifier = Callable[[str], GuardVerdict]


def _ollama_classifier(settings: Settings) -> Classifier:
    return SafetyClassifier(
        settings.ollama_base_url,
        settings.ollama_tag(settings.guard_model),
        timeout=settings.llm_timeout_s,
    )


def _http_classifier(settings: Settings) -> Classifier:
    if not settings.guard_url:
        raise ConfigError(
            "the http guard provider needs a URL",
            hint="set SLOP_GUARD_URL to the classifier's endpoint, e.g. http://127.0.0.1:8431/classify",
        )
    return HttpClassifier(settings.guard_url, timeout=settings.llm_timeout_s)


# SLOP_GUARD_PROVIDER picks the factory. Register another one here for a classifier served
# some other way; whatever it returns takes the text and returns a `safety_classifier` verdict.
GUARD_PROVIDERS: dict[str, Callable[[Settings], Classifier]] = {
    "ollama": _ollama_classifier,
    "http": _http_classifier,
}


def guard_classifier(settings: Settings) -> Classifier | None:
    """The input classifier the settings ask for, or None when SLOP_GUARD_CLASSIFIER is off."""
    if not settings.guard_classifier:
        return None
    factory = GUARD_PROVIDERS.get(settings.guard_provider)
    if factory is None:
        raise ConfigError(
            f"unknown guard provider {settings.guard_provider!r}",
            hint=f"SLOP_GUARD_PROVIDER is one of: {', '.join(sorted(GUARD_PROVIDERS))}",
        )
    return factory(settings)


def _verdict_tags(verdicts: list[GuardVerdict]) -> list[str]:
    return [f"{v.check}:{v.status}" for v in verdicts]


class Guardrails:
    def __init__(
        self,
        max_chars: int = 2000,
        min_dense: float = 0.3,
        classifier: Classifier | None = None,
        canary: str | None = None,
        tool_allowlist: Collection[str] = (),
        manifests: ToolManifestStore | None = None,
        pinning_mode: PinningMode = "strict",
        trusted_output_tools: Collection[str] = (),
        topic: TopicScope | None = None,
    ) -> None:
        self.max_chars = max_chars
        # The subject questions have to be about: None is the built-in AI-engineering scope,
        # a TopicScope one loaded from SLOP_TOPIC_SCOPE for a corpus on another subject.
        self.topic = topic
        self.min_dense = min_dense
        self.classifier = classifier
        self.canary = canary or f"SLOP-CANARY-{secrets.token_hex(6)}"
        # The tool guards: an allow-list of tools (empty admits any); when pinning is on,
        # the store that remembers what each server listed when it was approved, and whether a
        # tool its pins do not know is blocked ("strict") or a warning ("permissive"); and the
        # tools whose output is scanned with code and quotes skipped (empty: none). An entry
        # of either list is `server:tool`, matched against the name the server is mounted
        # under, or a bare `tool`, which matches on any server.
        self.tool_allowlist = set(tool_allowlist)
        self.manifests = manifests
        self.pinning_mode: PinningMode = pinning_mode
        self.trusted_output_tools = set(trusted_output_tools)

    @classmethod
    def from_settings(cls, settings: Settings) -> Guardrails:
        classifier = guard_classifier(settings)
        strict = settings.tool_pinning_mode == "strict"
        manifests = (
            ToolManifestStore(settings.tool_manifests_path, strict=strict)
            if settings.tool_pinning
            else None
        )
        return cls(
            max_chars=settings.max_question_chars,
            min_dense=settings.min_dense_score,
            classifier=classifier,
            tool_allowlist=settings.tool_allowed(),
            manifests=manifests,
            pinning_mode=settings.tool_pinning_mode,
            trusted_output_tools=settings.tool_trusted_output_tools(),
            topic=load_topic_scope(settings.topic_scope) if settings.topic_scope else None,
        )

    # -- input -----------------------------------------------------------------------

    def check_input(self, question: str, topic_scope: bool = True) -> Decision:
        """Input checks. `topic_scope=False` skips the topic check, for questions whose
        subject is already fixed (a question about a piece of code)."""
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
            verdicts.append(checks.check_topic(redacted, self.topic))
        self._log(verdicts)
        block = next((v for v in verdicts if v.status == "block"), None)
        if block is None:
            return Decision(verdicts, False, text=redacted)
        message = REFUSAL_BLOCKED
        if block.check == "topic_scope":
            message = self.topic.refusal if self.topic is not None else REFUSAL_OFF_TOPIC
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

    # -- tools ------------------------------------------------------------------------------

    def check_tools(
        self,
        tools: list[ToolManifest],
        server: str = "",
        pinned: dict[str, ToolManifest] | None = None,
    ) -> tuple[list[ToolManifest], list[GuardVerdict]]:
        """Screen a server's tool listing before the model is offered it: the name charset, the
        allow-list, the description scan, and the pins when there are any (`pinned` stands in
        for the store, for a check against a listing approved elsewhere). `server` is the name
        the server is mounted under: the pins are kept by it and a `server:tool` allow-list
        entry is matched against it, so a listing checked without one is admitted by bare
        entries only. Returns the tools no
        check blocked, and every verdict; a withheld tool is the `subject` of a block. A block
        with no subject withholds every tool, since it cannot say which one it is about. A
        server's first listing is pinned without the tools a check blocked, so one of those
        admitted later (a wider allow-list, a rewritten description) is a tool the pins do
        not know."""
        with tracing.span("guard.tools", listed=len(tools), server=server) as span:
            verdicts: list[GuardVerdict] = []
            for tool in tools:
                verdicts.append(checks.check_tool_name(tool.name))
                verdicts.append(checks.check_tool_allowlist(tool.name, self.tool_allowlist, server))
                verdicts.append(checks.check_tool_description(tool))
            # A first listing is pinned without the tools another check just blocked: the
            # pins record what was approved, and a blocked tool was not. A block that names
            # no tool withholds them all, so nothing is pinned.
            refused = {v.subject for v in verdicts if v.status == "block"}
            clean = [] if None in refused else [t for t in tools if t.name not in refused]
            verdicts.extend(self._verify_manifests(tools, server, pinned, clean))
            self._log(verdicts)
            blocks = [v for v in verdicts if v.status == "block"]
            if any(v.subject is None for v in blocks):
                withheld = {t.name for t in tools}
            else:
                withheld = {v.subject for v in blocks if v.subject is not None}
            admitted = [t for t in tools if t.name not in withheld]
            tracing.set_attributes(
                span,
                admitted=len(admitted),
                withheld=sorted(withheld),
                verdicts=_verdict_tags(verdicts),
            )
            return admitted, verdicts

    def _verify_manifests(
        self,
        tools: list[ToolManifest],
        server: str,
        pinned: dict[str, ToolManifest] | None,
        clean: list[ToolManifest],
    ) -> list[GuardVerdict]:
        strict = self.pinning_mode == "strict"
        if pinned is not None:
            return verify_manifests(pinned, tools, strict=strict)
        if self.manifests is None:
            return []
        if not server:
            # Unnamed servers would share one set of pins and each fail the other's listing.
            raise ConfigError(
                "tool pinning needs a server name",
                hint="pass server=<name> to check_tools() or admit_tools() when "
                "SLOP_TOOL_PINNING is on",
            )
        if not self.manifests.has_pins(server):
            # Trust on first use: the first listing is what later ones are held to.
            self.manifests.pin(server, clean)
            return [
                GuardVerdict(
                    check="tool_manifest",
                    stage="tool",
                    status="pass",
                    reason=f"{t.name}: pinned on first use",
                    subject=t.name,
                )
                for t in clean
            ]
        return self.manifests.verify(server, tools, strict=strict)

    def check_tool_output(self, name: str, text: str, server: str = "") -> tuple[str, GuardVerdict]:
        """Screen what a tool returned before the model reads it. Returns the text to hand
        the model (the result inside the `wrap_tool_output()` wrapper, or a short notice in
        place of a blocked result) and the verdict. `server` is the name the tool's server is
        mounted under, the one its listing was checked with: a `server:tool` entry of the
        trusted-output tools applies to that server's tool only."""
        with tracing.span("guard.tool_output", tool=name, server=server, chars=len(text)) as span:
            verdict = checks.check_tool_output(name, text, self.trusted_output_tools, server)
            self._log([verdict])
            tracing.set_attributes(
                span, blocked=verdict.status == "block", verdicts=_verdict_tags([verdict])
            )
            if verdict.status == "block":
                return TOOL_OUTPUT_WITHHELD, verdict
            return wrap_tool_output(name, text), verdict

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
            reason = REFUSAL_BLOCKED if canary.status == "block" else REFUSAL_NO_CONTEXT
            final = Answer(answer=reason, citations=[], refused=True)
        return OutputDecision(verdicts, blocked, final, retryable)

    def _log(self, verdicts: list[GuardVerdict]) -> None:
        for v in verdicts:
            log_event(log, "guard", check=v.check, stage=v.stage, status=v.status, reason=v.reason)
