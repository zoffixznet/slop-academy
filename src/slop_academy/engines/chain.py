"""`chain` engine: LangChain LCEL baseline. Guard, retrieve, one structured generation, verify.

No agent loop: the only repetition is the bounded validation retry, which feeds the
validation error back to the model as an extra message.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from ..citations import citation_problems
from ..llm import langchain_chat_model, translate_errors, usage_from_langchain
from ..schemas import Answer, EngineResult
from .base import Engine
from .common import RunState, format_context, retry_feedback, system_prompt


class ChainEngine(Engine):
    name = "chain"
    description = "LangChain LCEL: retrieve, then one structured-output generation"
    # How `with_structured_output` gets the Answer out of the model: "json_schema" (Ollama
    # constrains decoding to the schema), "function_calling" (the schema as a tool the model
    # calls) or "json_mode" (valid JSON, no schema). A subclass can pick another.
    structured_method: str = "json_schema"

    def __init__(self, rt, model: Any = None) -> None:
        super().__init__(rt, model)
        llm = model or langchain_chat_model(self.settings.chat, self.settings)
        # include_raw keeps parse errors as data instead of exceptions so they can be fed
        # back on a retry.
        structured = llm.with_structured_output(
            Answer, method=self.structured_method, include_raw=True
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "{system}"),
                ("human", "{context}\n\nQuestion: {question}"),
                MessagesPlaceholder("feedback", optional=True),
            ]
        )
        self.generate: Runnable = prompt | structured
        # retrieve -> context guard -> format. Kept as an LCEL pipeline so it can be
        # inspected, batched and streamed like any other runnable.
        self.prepare: Runnable = RunnablePassthrough.assign(
            retrieved=RunnableLambda(
                lambda x: x["run"].set_retrieved(self.rt.retriever.search(x["question"]))
            )
        ) | RunnablePassthrough.assign(
            context=RunnableLambda(lambda x: format_context(x["retrieved"]))
        )

    def revise(self, run: RunState, inputs: dict[str, Any], answer: Answer) -> Answer:
        """A second look at an answer that passed the citation check, before the output
        guard sees it. `inputs` holds what the generation saw (`system`, `context`,
        `question`); `self.generate` takes the same inputs plus `feedback` messages, and
        `run` is where a revision counts its model calls, tokens and steps. Whatever this
        returns goes to the output guard in place of `answer` without another citation
        check here: the guard drops quotes it cannot find and refuses an answer whose
        citations it cannot accept. Returns the answer unchanged by default."""
        return answer

    def answer(self, question: str) -> EngineResult:
        run = RunState(self.name, question, self.rt.guardrails)
        decision = run.guard_input()
        if decision.blocked:
            return run.blocked(decision.message)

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
            # The last schema-valid answer, kept even when a later retry comes back malformed.
            last_valid: Answer | None = None
            for attempt in range(self.settings.output_retries + 1):
                run.step("generate" if attempt == 0 else "generate_retry")
                if attempt:
                    run.usage.retries += 1
                out = self.generate.invoke({**inputs, "feedback": feedback})
                run.usage.llm_calls += 1
                raw = out.get("raw")
                run.usage.add_tokens(*usage_from_langchain(raw))
                parsed: Answer | None = out.get("parsed")
                if parsed is None:
                    err = out.get("parsing_error")
                    problems = [f"output did not match the Answer schema ({str(err)[:300]})"]
                else:
                    last_valid = parsed
                    problems = citation_problems(parsed, run.retrieved)
                    if not problems:
                        return run.finish(self.revise(run, inputs, parsed))
                feedback = [
                    *feedback,
                    raw if isinstance(raw, AIMessage) else AIMessage(content=str(raw)),
                    HumanMessage(content=retry_feedback(problems)),
                ]
        if last_valid is not None:
            # Schema-valid but still badly cited: the output guard removes bad quotes with a
            # warning and refuses only for unknown or missing citations.
            return run.finish(last_valid)
        return run.schema_failure(problems)
