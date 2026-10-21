"""`chain` engine: LangChain LCEL baseline. Guard, retrieve, one structured generation, verify.

No agent loop: the only repetition is the bounded validation retry, which feeds the
validation error back to the model as an extra message.

The generation is streamed. The model writes the `Answer` JSON under a schema constraint and
the `answer` field comes first, so its text can be read while the citations are still being
written. `stream()` hands that text out token by token; `answer()` runs the very same code and
keeps only the validated result. Both end in the same checks on the complete answer.

What streams is a draft, but not an unguarded one: the checks that work on a prefix (the
system-prompt canary and the denylist) run on the text as it grows, the client is kept one
character short of the longest phrase they look for, and a hit stops the model and refuses.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from pydantic import ValidationError

from ..citations import citation_problems
from ..llm import langchain_chat_model, translate_errors, usage_from_langchain
from ..schemas import Answer, EngineResult, GuardVerdict
from ..text import json_string_prefix
from .base import Engine
from .common import RunState, format_context, retry_feedback, system_prompt


class ChainEngine(Engine):
    name = "chain"
    description = "LangChain LCEL: retrieve, then one structured-output generation"

    def __init__(self, rt, model: Any = None) -> None:
        super().__init__(rt, model)
        llm = model or langchain_chat_model(self.settings.chat, self.settings)
        # format=<schema> is what `with_structured_output(method="json_schema")` binds: Ollama
        # constrains decoding to the Answer schema. Binding it directly keeps the model's
        # `.stream()`, and parsing the complete text here keeps a parse error as data that can
        # be fed back on a retry instead of an exception.
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "{system}"),
                ("human", "{context}\n\nQuestion: {question}"),
                MessagesPlaceholder("feedback", optional=True),
            ]
        )
        self.generate: Runnable = prompt | llm.bind(format=Answer.model_json_schema())
        # retrieve -> context guard -> format. Kept as an LCEL pipeline so it can be
        # inspected, batched and streamed like any other runnable.
        self.prepare: Runnable = RunnablePassthrough.assign(
            retrieved=RunnableLambda(
                lambda x: x["run"].set_retrieved(self.rt.retriever.search(x["question"]))
            )
        ) | RunnablePassthrough.assign(
            context=RunnableLambda(lambda x: format_context(x["retrieved"]))
        )

    def answer(self, question: str) -> EngineResult:
        for event, payload in self._run(question):
            if event == "result":
                return payload
        raise RuntimeError("the run ended without a result")  # _run always yields one

    def stream(self, question: str) -> Iterator[tuple[str, Any]]:
        """`("token", text)` as the answer is written (every attempt, so a retry starts the
        text over), then `("result", EngineResult)` once the complete answer has been checked."""
        return self._run(question)

    def _run(self, question: str) -> Iterator[tuple[str, Any]]:
        run = RunState(self.name, question, self.rt.guardrails)
        decision = run.guard_input()
        if decision.blocked:
            yield "result", run.blocked(decision.message)
            return

        with translate_errors(self.settings):
            run.step("retrieve")
            prepared = self.prepare.invoke({"question": run.clean_question, "run": run})
            inputs = {
                "system": system_prompt(self.rt.guardrails),
                "context": prepared["context"],
                "question": run.clean_question,
            }
            feedback: list = []
            problems: list[str] = []
            parsed: Answer | None = None
            guard = self.rt.guardrails
            for attempt in range(self.settings.output_retries + 1):
                run.step("generate" if attempt == 0 else "generate_retry")
                if attempt:
                    run.usage.retries += 1
                raw: Any = None
                shown = ""
                chunks = 0
                halted: GuardVerdict | None = None
                stream = self.generate.stream({**inputs, "feedback": feedback})
                try:
                    for chunk in stream:
                        chunks += 1
                        raw = chunk if raw is None else raw + chunk
                        text, complete = json_string_prefix(str(raw.text), "answer")
                        # The canary and denylist checks run on the text so far. The client
                        # sees it only up to where the longest phrase they look for could
                        # still be completing, so a hit stops the stream with none of it out.
                        halted = guard.check_partial(text)
                        if halted is not None:
                            break
                        visible = len(text) if complete else len(text) - guard.holdback
                        if visible > len(shown):
                            yield "token", text[len(shown) : visible]
                            shown = text[:visible]
                finally:
                    # Close the model stream (a halted generation stops at the server) and
                    # count the call whether it completed, was stopped or raised. The token
                    # counts ride on the last chunk; a stream cut short has none, and one
                    # chunk is close to one token.
                    close = getattr(stream, "close", None)
                    if close is not None:
                        close()
                    run.usage.llm_calls += 1
                    inp, out = usage_from_langchain(raw)
                    run.usage.add_tokens(inp, chunks if out is None else out)
                if halted is not None:
                    yield "result", run.halt(halted)
                    return
                content = str(raw.text) if raw is not None else ""
                try:
                    parsed = Answer.model_validate_json(content)
                except ValidationError as exc:
                    parsed = None
                    problems = [f"output did not match the Answer schema ({str(exc)[:300]})"]
                else:
                    problems = citation_problems(parsed, run.retrieved)
                    if not problems:
                        yield "result", run.finish(parsed)
                        return
                feedback = [
                    *feedback,
                    AIMessage(content=content),
                    HumanMessage(content=retry_feedback(problems)),
                ]
        if parsed is not None:
            # Schema-valid but still badly cited: the output guard removes bad quotes with a
            # warning and refuses only for unknown or missing citations.
            yield "result", run.finish(parsed)
            return
        yield "result", run.schema_failure(problems)
