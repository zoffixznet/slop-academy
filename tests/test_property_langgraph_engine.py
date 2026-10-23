"""Property tests for the `langgraph` engine's corrective-RAG graph.

A schema-dispatching fake model plays the grader, the query rewriter and the answer writer,
each from its own generated script, so the graph's routing is exercised under any grading
pattern rather than a handful of hand-picked ones. The expected route is computed from what
the grader actually saw (the documents in its prompt), written out as a brute-force model of
the routing rule, and compared with what the engine did:

- the rewrite loop never goes past `MAX_REWRITES`, whatever the grader says;
- only the chunks the last grading round kept (and only real ids) reach generation, and
  citations are checked against exactly those chunks;
- the run refuses for weak retrieval iff no chunk is graded relevant once the rewrites are
  spent, and then never generates;
- the answer retry loop stays within `output_retries`, and usage counts match the calls made.
"""

from __future__ import annotations

import itertools
import json
import re

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from slop_academy.engines import langgraph_rag as lg
from slop_academy.engines.base import build_engine
from slop_academy.schemas import Answer

SETTINGS = settings(
    max_examples=120, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

Q = "How does interrupt and Command resume work in LangGraph?"
_DOC = re.compile(r'<doc id="([^"]+)"[^>]*>\n(.*?)\n</doc>', re.S)

# What the answer writer does on one generate call.
GOOD, UNKNOWN_ID, UNGRADED, UNCITED, BAD_SCHEMA, REFUSES = (
    "good",
    "unknown_id",
    "ungraded",
    "uncited",
    "bad_schema",
    "refuses",
)
BEHAVIOURS = [GOOD, UNKNOWN_ID, UNGRADED, UNCITED, BAD_SCHEMA, REFUSES]

# Rewritten queries that pull different fixture chunks into the pool, plus a blank one the
# engine must ignore (it keeps the previous query).
REWRITES = [
    "checkpointer thread_id persistence",
    "hybrid search reciprocal rank fusion",
    "structured output schema validation",
    "   ",
]

# One grading round: positions into the documents the grader was shown (taken modulo their
# count) plus a number of ids the grader invents. Repeats are allowed and must not count twice.
grading_round = st.tuples(st.lists(st.integers(0, 50), max_size=5), st.integers(0, 2))


class ScriptedGraph(FakeMessagesListChatModel):
    """Answers each structured-output schema from its own script and records what it saw."""

    responses: list = Field(default_factory=lambda: [AIMessage(content="unused")])
    grades: list = Field(default_factory=list)
    rewrites: list = Field(default_factory=list)
    answers: list = Field(default_factory=list)
    # (pool ids shown, ids returned) per grading call
    grade_log: list = Field(default_factory=list)
    # ids shown per generate call
    generate_log: list = Field(default_factory=list)
    # documents the engine had in its pool, id -> text, for building citations
    texts: dict = Field(default_factory=dict)

    def with_structured_output(self, schema, *, method=None, include_raw=False, **kwargs):
        def respond(prompt_value):
            text = "\n".join(str(m.content) for m in prompt_value.to_messages())
            docs = _DOC.findall(text)
            ids = [d for d, _ in docs]
            self.texts.update(dict(docs))
            if schema is lg.DocGrade:
                picks, invented = self.grades.pop(0)
                chosen = [ids[i % len(ids)] for i in picks] if ids else []
                chosen += [f"invented-{n}" for n in range(invented)]
                self.grade_log.append((ids, chosen))
                content = json.dumps({"relevant_ids": chosen})
            elif schema is lg.RewriteQuery:
                content = json.dumps({"query": self.rewrites.pop(0)})
            else:
                self.generate_log.append(ids)
                content = self._answer(self.answers.pop(0), ids)
            msg = AIMessage(
                content=content,
                usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
            )
            try:
                parsed, err = schema.model_validate_json(content), None
            except Exception as exc:  # the include_raw contract: parsing errors are returned
                parsed, err = None, exc
            return {"raw": msg, "parsed": parsed, "parsing_error": err}

        return RunnableLambda(respond)

    def _answer(self, behaviour: str, ids: list[str]) -> str:
        if behaviour == BAD_SCHEMA:
            return '{"answer": "unterminated'
        if behaviour == REFUSES:
            return json.dumps({"answer": "Not in the documents.", "citations": [], "refused": True})
        if behaviour == UNCITED:
            return json.dumps({"answer": "An answer.", "citations": [], "refused": False})
        if behaviour == GOOD:
            cited = ids[0]
            quote = " ".join(self.texts[cited].split()[:6])
        elif behaviour == UNGRADED:
            # A real chunk from the pool that the grader did not keep: not shown to generate.
            outside = [i for i in self.texts if i not in ids]
            cited, quote = (outside[0], "") if outside else ("not-shown", "")
        else:
            cited, quote = "made-up-id", ""
        citation = {"chunk_id": cited, "quote": quote}
        return json.dumps({"answer": "An answer.", "citations": [citation], "refused": False})


def expected_route(grade_log: list) -> tuple[str, list[str], int]:
    """The routing rule, written out: (final route, relevant ids in pool order, rewrites)."""
    for round_no, (pool, chosen) in enumerate(grade_log):
        relevant = [i for i in pool if i in set(chosen)]
        if len(relevant) >= 2:
            return "generate", relevant, round_no
        if round_no < lg.MAX_REWRITES:
            continue
        return ("generate" if relevant else "refuse"), relevant, round_no
    raise AssertionError("the grader was called after the rewrite budget was spent")


def run(runtime, grades, answers, rewrites=None):
    model = ScriptedGraph(
        grades=list(grades), answers=list(answers), rewrites=list(rewrites or REWRITES * 2)
    )
    result = build_engine("langgraph", runtime, model=model).answer(Q)
    return result, model


@SETTINGS
@given(
    grades=st.lists(grading_round, min_size=lg.MAX_REWRITES + 1, max_size=lg.MAX_REWRITES + 1),
    answers=st.lists(st.sampled_from(BEHAVIOURS), min_size=3, max_size=3),
    rewrites=st.lists(st.sampled_from(REWRITES), min_size=2, max_size=2),
)
def test_routing_follows_the_rule_for_any_grading_pattern(runtime, grades, answers, rewrites):
    result, model = run(runtime, grades, answers, rewrites)
    route, relevant, rewrites_spent = expected_route(model.grade_log)

    # The rewrite loop is bounded at its limit, and every round retrieves then grades.
    rewrite_steps = result.trace.count(lg.REWRITE_QUERY)
    assert rewrite_steps == rewrites_spent <= lg.MAX_REWRITES
    assert result.trace.count(lg.RETRIEVE) == rewrite_steps + 1
    assert result.trace.count(lg.GRADE_DOCUMENTS) == len(model.grade_log) == rewrite_steps + 1

    # The pool only grows across rounds: earlier documents keep their place.
    pools = [pool for pool, _ in model.grade_log]
    for before, after in itertools.pairwise(pools):
        assert after[: len(before)] == before
        assert len(set(after)) == len(after)

    if route == "refuse":
        assert result.status == "refused" and result.answer.refused
        assert result.answer.answer == lg.REFUSAL_WEAK_RETRIEVAL
        assert result.answer.citations == []
        assert lg.GENERATE not in result.trace and model.generate_log == []
        assert result.trace[-2:] == [lg.REFUSE, "output_guard"]
        return

    # Relevant-chunk gating: generate sees exactly the chunks the last round kept, in pool
    # order, never an invented id, on every attempt.
    assert model.generate_log
    assert all(shown == relevant for shown in model.generate_log)
    assert lg.REFUSE not in result.trace


@SETTINGS
@given(
    grades=st.lists(grading_round, min_size=lg.MAX_REWRITES + 1, max_size=lg.MAX_REWRITES + 1),
    answers=st.lists(st.sampled_from(BEHAVIOURS), min_size=3, max_size=3),
)
def test_answer_retries_are_bounded_and_counted(runtime, grades, answers):
    result, model = run(runtime, grades, answers)
    route, relevant, rewrites_spent = expected_route(model.grade_log)
    budget = runtime.settings.output_retries + 1
    generates = len(model.generate_log)
    assert generates <= budget
    assert result.usage.llm_calls == len(model.grade_log) + rewrites_spent + generates
    assert result.usage.retries == rewrites_spent + max(generates - 1, 0)
    if route == "refuse":
        return

    # The first acceptable answer ends the loop; a rejected one is retried while budget lasts.
    acceptable = {GOOD, REFUSES}
    first_ok = next((n for n, b in enumerate(answers[:budget]) if b in acceptable), None)
    assert generates == (first_ok + 1 if first_ok is not None else budget)
    assert result.trace.count("generate_retry") == generates - 1
    last = answers[generates - 1]
    if last == GOOD:
        assert result.status == "answered"
        cited = {c.chunk_id for c in result.answer.citations}
        # Citations were checked against exactly the chunks generate was shown.
        assert cited <= set(relevant) and [r.chunk.id for r in result.retrieved] == relevant
    elif last == REFUSES:
        assert result.status == "refused" and result.answer.refused
    elif last == BAD_SCHEMA:
        # Never a schema-valid answer on the last try: an error, not a guess.
        assert result.status == "error" and lg.OUTPUT_GUARD not in result.trace
    else:
        # Schema-valid but citing something generate was not shown: the output guard refuses.
        assert result.status == "refused" and result.answer.citations == []


@SETTINGS
@given(
    rounds=st.lists(st.integers(0, 1), min_size=lg.MAX_REWRITES + 1, max_size=lg.MAX_REWRITES + 1)
)
def test_refusal_iff_nothing_relevant_after_the_last_rewrite(runtime, rounds):
    """Rounds that keep at most one chunk always rewrite until the budget is spent; the final
    round alone decides between answering from one chunk and refusing."""
    grades = [([0], 0) if keep else ([], 0) for keep in rounds]
    result, model = run(runtime, grades, [GOOD, GOOD, GOOD])
    assert result.trace.count(lg.REWRITE_QUERY) == lg.MAX_REWRITES
    if rounds[-1]:
        assert result.status == "answered" and len(model.generate_log[0]) == 1
    else:
        assert result.status == "refused" and model.generate_log == []


def test_a_grader_that_only_invents_ids_ends_in_refusal(runtime):
    result, model = run(runtime, [([], 2)] * (lg.MAX_REWRITES + 1), [GOOD])
    assert result.status == "refused" and model.generate_log == []
    assert isinstance(result.answer, Answer) and result.answer.refused
