"""`raw` engine: the agent loop written by hand against Ollama's native `/api/chat`.

No framework: an httpx client from `llm.ollama_http_client()`, a tool schema written out, every
tool call checked here, and the same `RunState` lifecycle as the other engines. Two stages:

1. Gather. The model sees one tool, `search_docs`, and calls it until it answers in text. The
   bounds are the frameworks' (12 model calls, 6 searches that ran), so a comparison measures
   the loop rather than the limits.
2. Answer. One tool-free call on the same conversation with the `Answer` JSON schema as
   `format`, then a bounded retry with feedback while the citations fail. Tools and a
   JSON-schema `format` never share a request: on a turn where the model wants a tool, Ollama
   breaks the reply (empty content, the call written into `thinking`, generation to the cap).

What happens to each kind of bad call (`_problem` and `_gather`):

| the model sent                         | the loop                                            |
|----------------------------------------|-----------------------------------------------------|
| a tool that does not exist             | rejects it in the tool message, names the real tool |
| arguments that are not an object       | rejects it; the turn goes back with `{}`, since     |
|                                        | `/api/chat` refuses string arguments with a 400     |
| a missing, empty or non-string query   | rejects it in the tool message                      |
| a query the length or injection check  | rejects it in the tool message                      |
| blocks                                 |                                                     |
| the same search again                  | rejects it: the results are already above           |
| a seventh search                       | rejects it: answer from what you have               |
| a reply cut off at `num_predict`       | drops the reply and goes to the answer stage        |
| `<tool_call>` text instead of a call   | drops the reply and goes to the answer stage        |
| an answer that does not validate       | retries with the parser's message                   |
| an answer whose citations fail         | retries with the problems, then the output guard    |
| a cut-off answer                       | retries asking for less; fails the run at the end   |

When the model answers without a search that found anything, the engine searches the question
on its behalf (`by="engine"`), as `lc-agent` does, so the answer stage has excerpts to cite.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from .. import tracing
from ..citations import citation_problems
from ..errors import ConfigError, LLMError
from ..guardrails import checks
from ..llm import classify_error, ollama_http_client, ollama_think, translate_errors
from ..schemas import Answer, EngineResult, RetrievedChunk
from .base import Engine
from .common import RunState, format_context, retry_feedback, system_prompt

if TYPE_CHECKING:
    from ..runtime import Runtime

# The bounds of lc-agent, pydantic-ai and adk, and ChatOllama's output cap
# (llm.langchain_chat_model), so a reply is cut off where lc-agent's would be.
_REQUEST_LIMIT = 12
_TOOL_CALLS_LIMIT = 6
NUM_PREDICT = 2048

# What ChatOllama sends for lc-agent's search_docs, byte for byte.
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search the Slop Academy documentation corpus for chunks relevant to query.",
        "parameters": {
            "type": "object",
            "required": ["query"],
            "properties": {"query": {"type": "string"}},
        },
    },
}
ANSWER_SCHEMA = Answer.model_json_schema()

# The first version said "call search_docs before you answer" and the model answered from
# memory on 27 of 40 golden questions (the engine's fallback search ran instead). Saying that
# the conversation starts with no excerpts and that the first reply must be a call is the fix
# lab66-raw-v2 measures.
SEARCH_FIRST = (
    "\n\nYou start with no excerpts: they come only from the search_docs tool. Your first "
    "reply must be a search_docs call with a focused query; do not answer before you have "
    "searched. Search again with a different query if the results are thin. Once you have "
    "enough, or are sure the documents do not cover the question, reply with your answer in "
    "plain text."
)
FINAL_ANSWER = (
    "Return your final answer as a JSON object with answer, citations and refused, citing the "
    "ids of the documents above that support it."
)
# A call the server did not parse, left in the content as the template's text.
TEXT_CALL = re.compile(r"<tool_call>|\"name\"\s*:\s*\"search_docs\"")


class _OutOfCalls(Exception):
    pass


def _norm(query: str) -> str:
    return " ".join(query.lower().split())


class RawEngine(Engine):
    name = "raw"
    description = "Hand-written agent loop: httpx against Ollama's /api/chat, no framework"

    def __init__(self, rt: Runtime, model: Any = None) -> None:
        super().__init__(rt, model)
        if self.settings.chat.provider != "ollama":
            raise ConfigError(
                f"the raw engine talks to Ollama's /api/chat only, not {self.settings.chat}",
                hint="set SLOP_CHAT_MODEL to an ollama: model, or pick another engine",
            )
        # `model` is an httpx.Client a test can hand in; by default the one on the settings'
        # base URL, through whatever llm.model_transport() installed.
        self.client = model or ollama_http_client(self.settings)
        self._system = system_prompt(self.rt.guardrails, self.settings) + SEARCH_FIRST
        # Whether an assistant turn goes back with its `thinking` (SLOP_RAW_THINKING). Qwen3's
        # template renders it only for the turns after the last user message, so this matters
        # within a tool cycle and nowhere else.
        self.keep_thinking = self.settings.raw_thinking == "keep"

    # -- the wire ---------------------------------------------------------------------------

    def _chat(self, run: RunState, messages: list[dict], *, tools=None, schema=None) -> dict:
        options: dict[str, Any] = {
            "temperature": self.settings.temperature,
            "num_predict": NUM_PREDICT,
        }
        if self.settings.num_ctx:
            options["num_ctx"] = self.settings.num_ctx
        body: dict[str, Any] = {
            "model": self.settings.ollama_tag(self.settings.chat.name),
            "messages": messages,
            "stream": False,
            "keep_alive": self.settings.ollama_keep_alive,
            "options": options,
        }
        think = ollama_think(self.settings.reasoning)
        if think is not None:
            body["think"] = think
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema
        # Counts and sizes only: an app span is exported as it is set, unredacted.
        with tracing.span(
            "llm.chat", **{"llm.model_name": body["model"], "llm.messages": len(messages)}
        ) as span:
            resp = self.client.post("/api/chat", json=body)
            if resp.status_code != 200:
                raise _http_error(resp, self)
            reply = resp.json()
            message = reply.get("message") or {}
            tracing.set_attributes(
                span,
                **{
                    "llm.token_count.prompt": reply.get("prompt_eval_count"),
                    "llm.token_count.completion": reply.get("eval_count"),
                    "llm.done_reason": reply.get("done_reason"),
                    "llm.tool_calls": len(message.get("tool_calls") or []),
                },
            )
        run.usage.llm_calls += 1
        run.usage.add_tokens(reply.get("prompt_eval_count"), reply.get("eval_count"))
        run.note_thinking(message.get("thinking"))
        return reply

    # -- stage 1: gather --------------------------------------------------------------------

    def _gather(self, run: RunState, messages: list[dict]) -> str:
        """The tool loop. Returns the model's text answer, or "" when its last reply was
        dropped (cut off, or a call written as text)."""
        while run.usage.llm_calls < _REQUEST_LIMIT:
            reply = self._chat(run, messages, tools=[SEARCH_TOOL])
            message = reply.get("message") or {}
            calls = message.get("tool_calls") or []
            text = (message.get("content") or "").strip()
            if reply.get("done_reason") == "length":
                run.step("reply_cut_off")
                return ""
            if not calls:
                if TEXT_CALL.search(text):
                    run.step("tool_call_as_text")
                    return ""
                return text
            messages.append(self._assistant_turn(message, calls))
            for call in calls:
                messages.append(self._tool_turn(run, call))
        raise _OutOfCalls(f"{_REQUEST_LIMIT} model calls without an answer")

    def _assistant_turn(self, message: dict, calls: list[dict]) -> dict:
        sent = []
        for call in calls:
            fn = call.get("function") or {}
            args = fn.get("arguments")
            sent.append(
                {**call, "function": {**fn, "arguments": args if isinstance(args, dict) else {}}}
            )
        turn = {"role": "assistant", "content": message.get("content") or "", "tool_calls": sent}
        if self.keep_thinking and message.get("thinking"):
            turn["thinking"] = message["thinking"]
        return turn

    def _tool_turn(self, run: RunState, call: dict) -> dict:
        fn = call.get("function") or {}
        name, args = str(fn.get("name") or ""), fn.get("arguments")
        tracing.report_tool_call(name, args, source="raw")
        problem = self._problem(run, name, args)
        if problem:
            logged = args if isinstance(args, dict) else {"arguments": args}
            run.record_tool_call(name, logged, status="rejected", reason=problem)
            content = f"Error: {problem}."
        else:
            found = self._search(run, args["query"].strip())
            content = (
                format_context(found)
                if found or not run.retrieved
                else ("No new documents: every result is already in the excerpts above.")
            )
        turn = {"role": "tool", "tool_name": name, "content": content}
        if call.get("id"):
            turn["tool_call_id"] = call["id"]
        return turn

    def _problem(self, run: RunState, name: str, args: Any) -> str:
        """Why a tool call cannot run, or "" when it can."""
        if name != "search_docs":
            return f"there is no tool {name!r}; the only tool is search_docs"
        if not isinstance(args, dict):
            return 'the arguments must be a JSON object such as {"query": "..."}'
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return "search_docs needs a non-empty string query"
        for verdict in (
            checks.check_length(query, self.settings.max_question_chars),
            checks.check_injection(query),
        ):
            if verdict.status == "block":
                return f"search query rejected: {verdict.reason}"
        ran = [t for t in run.tool_log if t.status == "ok" and t.by == "model"]
        if _norm(query) in {_norm(t.args.get("query", "")) for t in ran}:
            return "this search already ran and its results are above; search for something else or answer"
        if len(ran) >= _TOOL_CALLS_LIMIT:
            return f"the search limit ({_TOOL_CALLS_LIMIT}) is reached; answer from the documents above"
        return ""

    def _search(self, run: RunState, query: str, by: str = "model") -> list[RetrievedChunk]:
        """Run one search; return the chunks the model has not seen yet. `run.retrieved` keeps
        the union, so the citations may name any chunk from any search."""
        with tracing.span("tool.search_docs", query_chars=len(query), by=by) as span:
            run.step("search_docs")
            run.usage.tool_calls += 1
            hits = self.rt.retriever.search(query)
            seen = {r.chunk.id for r in run.retrieved}
            new = [h for h in hits if h.chunk.id not in seen]
            kept = {r.chunk.id for r in run.set_retrieved([*run.retrieved, *new])}
            found = [h for h in new if h.chunk.id in kept]
            run.record_tool_call("search_docs", {"query": query}, hits=len(found), by=by)
            tracing.set_attributes(span, hits=len(hits), new=len(found))
        return found

    # -- stage 2: answer --------------------------------------------------------------------

    def _answer(self, run: RunState, messages: list[dict], draft: str) -> EngineResult:
        docs = ""
        if not run.retrieved:
            run.step("fallback_search")
            docs = format_context(self._search(run, run.clean_question, by="engine")) + "\n\n"
        if draft:
            messages.append({"role": "assistant", "content": draft})
        messages.append({"role": "user", "content": docs + FINAL_ANSWER})
        problems: list[str] = []
        last_valid: Answer | None = None
        cut_off = False
        for attempt in range(self.settings.output_retries + 1):
            if attempt:
                run.usage.retries += 1
                messages.append({"role": "user", "content": retry_feedback(problems)})
            run.step("answer_retry" if attempt else "answer")
            reply = self._chat(run, messages, schema=ANSWER_SCHEMA)
            content = (reply.get("message") or {}).get("content") or ""
            cut_off = reply.get("done_reason") == "length"
            if cut_off:
                problems = [
                    f"the answer was cut off at the {NUM_PREDICT}-token output limit; write less"
                ]
                continue
            messages.append({"role": "assistant", "content": content})
            try:
                answer = Answer.model_validate_json(content)
            except ValidationError as exc:
                problems = [run.schema_problem(exc, content)]
                continue
            last_valid = answer
            problems = citation_problems(answer, run.retrieved)
            if not problems:
                return run.finish(answer)
        if last_valid is not None:
            # Valid but badly cited: the output guard drops bad quotes and refuses unknown ids.
            return run.finish(last_valid)
        if cut_off:
            return run.failed(
                f"every answer was cut off at the output limit ({NUM_PREDICT} tokens)"
            )
        return run.schema_failure(problems)

    # -- the run ----------------------------------------------------------------------------

    def answer(self, question: str) -> EngineResult:
        run = RunState(self.name, question, self.rt.guardrails)
        decision = run.guard_input()
        if decision.blocked:
            return run.blocked(decision.message)
        messages: list[dict] = [
            {"role": "system", "content": self._system},
            {"role": "user", "content": run.clean_question},
        ]
        with translate_errors(self.settings):
            try:
                draft = self._gather(run, messages)
            except _OutOfCalls as exc:
                return run.failed(f"usage limit exceeded: {exc}")
            return self._answer(run, messages, draft)


def _http_error(resp: Any, engine: RawEngine) -> Exception:
    """An error status as the error the CLI explains: a 404 that says the model is not pulled
    becomes ModelNotPulled, anything else an LLMError with the server's own message."""
    try:
        detail = str(resp.json().get("error", ""))
    except ValueError:
        detail = resp.text[:300]
    message = f"Ollama answered HTTP {resp.status_code}: {detail}"
    return classify_error(RuntimeError(message), engine.settings) or LLMError(message)
