"""Lab 15 part 2: a checkpointed study agent with a side effect, for kill-and-resume runs.

    plan (one model call: three study questions)
      -> answer (retrieve, one model call)
      -> file_card (append the card to the ledger: the side effect)
      -> answer again until three cards are filed

Four model calls and three effects per clean run. Every run in a directory continues the same
thread: with no checkpoint it starts from the topic, with one it resumes (`invoke(None)`), and
a finished thread does nothing. `crash_point()` sits at the start of every node, after every
model call, after the effect and (for `--keys caller`) between the caller's own "sent" mark and
the effect, so a clean run with `SLOP_CRASH_TRACE` set lists every kill point.

`--keys` picks where duplicates are stopped:
  none      no key: every append is an effect
  uuid      a fresh uuid4() key per attempt, checked by the receiver (dedups nothing on replay)
  receiver  a replay-stable key (thread, effect kind, question index); the receiver refuses a
            key it already holds
  caller    the same key; the node checks its own store and marks the key "sent" there before
            it sends (no receiver check)

The run appends one JSON line to DIR/runs.jsonl (what it did, model calls, seconds) and prints
it. `--model fake` answers from a deterministic stand-in with no GPU and no index.

usage: lab15_crash_agent.py DIR [--mode sync|async|exit] [--keys ...] [--model fake|real]
"""

from __future__ import annotations

import argparse
import json
import operator
import re
import sqlite3
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from slop_academy.faults import crash_point, hits
from slop_academy.ledger import Ledger

THREAD = "study-1"
QUESTIONS = 3
PLAN_PROMPT = (
    "You plan a short study session on: {topic}\n"
    "Write exactly three study questions, one per line, with no numbering and nothing else."
)
ANSWER_PROMPT = (
    "Answer the study question in two or three sentences, using the context where it helps.\n"
    "Context:\n{context}\n\nQuestion: {question}"
)
KEY_CHOICES = ("none", "uuid", "receiver", "caller")


class State(TypedDict, total=False):
    topic: str
    questions: list[str]
    idx: int
    answer: str
    filed: Annotated[list[int], operator.add]


def parse_questions(text: str, topic: str) -> list[str]:
    """The first three non-empty lines with any numbering or bullet removed, padded with
    generic questions when the model wrote fewer."""
    lines = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip() for line in text.splitlines()]
    questions = [line for line in lines if line][:QUESTIONS]
    while len(questions) < QUESTIONS:
        questions.append(f"What is one key idea of {topic} (part {len(questions) + 1})?")
    return questions


def effect_key(thread: str, kind: str, number: int) -> str:
    """A key a replay recomputes to the same value: nothing random, timed or model-made."""
    return f"{thread}:{kind}:{number}"


def receive(ledger: Ledger, record: dict[str, Any]) -> bool:
    """The receiver's side of an idempotency key: refuse a key it already holds.

    Read-then-append is enough for one writer; a real receiver makes the key a unique
    constraint so two concurrent senders cannot both pass the check."""
    key = record["idempotency_key"]
    if any(r.get("idempotency_key") == key for r in ledger.records()):
        return False
    ledger.append(record)
    return True


class Sender:
    """Delivers a card to the ledger with the duplicate check `keys` names."""

    def __init__(self, directory: Path, keys: str, thread: str = THREAD) -> None:
        if keys not in KEY_CHOICES:
            raise ValueError(f"keys {keys!r}: one of {', '.join(KEY_CHOICES)}")
        self.keys = keys
        self.thread = thread
        self.ledger = Ledger(directory / "ledger.jsonl")
        self.marks = Ledger(directory / "sent-marks.jsonl")  # the agent's own store

    def send(self, number: int, record: dict[str, Any]) -> bool:
        """Deliver `record` as card `number`; False when a duplicate check refused it."""
        if self.keys == "none":
            self.ledger.append(record)
            return True
        if self.keys == "uuid":
            return receive(self.ledger, {**record, "idempotency_key": str(uuid.uuid4())})
        key = effect_key(self.thread, "card", number)
        if self.keys == "receiver":
            return receive(self.ledger, {**record, "idempotency_key": key})
        # caller: check and mark in our own store, before the effect (at most once)
        if any(m.get("key") == key for m in self.marks.records()):
            return False
        self.marks.append({"key": key})
        crash_point("file_card:marked")
        self.ledger.append({**record, "idempotency_key": key})
        return True


def build_graph(chat: Callable[[str], str], retrieve: Callable[[str], str], sender: Sender):
    def plan(state: State) -> dict[str, Any]:
        crash_point("plan:start")
        text = chat(PLAN_PROMPT.format(topic=state["topic"]))
        crash_point("model")
        return {"questions": parse_questions(text, state["topic"]), "idx": 0}

    def answer(state: State) -> dict[str, Any]:
        crash_point("answer:start")
        question = state["questions"][state["idx"]]
        text = chat(ANSWER_PROMPT.format(context=retrieve(question), question=question))
        crash_point("model")
        return {"answer": text}

    def file_card(state: State) -> dict[str, Any]:
        crash_point("file_card:start")
        i = state["idx"]
        record = {
            "effect": f"card:{i + 1}",
            "question": state["questions"][i],
            "card": state["answer"],
        }
        sender.send(i + 1, record)
        crash_point("file_card:effect")
        return {"idx": i + 1, "filed": [i + 1]}

    def more(state: State) -> str:
        return "answer" if state["idx"] < len(state["questions"]) else END

    g = StateGraph(State)
    g.add_node("plan", plan)
    g.add_node("answer", answer)
    g.add_node("file_card", file_card)
    g.add_edge(START, "plan")
    g.add_edge("plan", "answer")
    g.add_edge("answer", "file_card")
    g.add_conditional_edges("file_card", more, {"answer": "answer", END: END})
    return g


class FakeChat:
    """Deterministic answers with no GPU: the plan lists three questions, an answer echoes."""

    def __call__(self, prompt: str) -> str:
        if prompt.startswith("You plan"):
            topic = prompt.splitlines()[0].split(": ", 1)[1]
            return "\n".join(f"Question {n} about {topic}?" for n in range(1, QUESTIONS + 1))
        question = prompt.rsplit("Question: ", 1)[1]
        return f"A short answer to: {question}"


def real_pieces() -> tuple[Callable[[str], str], Callable[[str], str]]:
    """The budgeted chat model and the shared retriever, built the way the engines build
    them."""
    from slop_academy.config import get_settings
    from slop_academy.llm import Sampling, langchain_chat_model
    from slop_academy.runtime import build_runtime

    settings = get_settings()
    llm = langchain_chat_model(
        settings.chat,
        settings,
        reasoning=settings.reasoning,
        sampling=Sampling.from_settings(settings),
    )
    rt = build_runtime(settings)

    def chat(prompt: str) -> str:
        content = llm.invoke(prompt).content
        return content if isinstance(content, str) else str(content)

    def retrieve(question: str) -> str:
        return "\n\n".join(hit.chunk.text for hit in rt.retriever.search(question, k=3))

    return chat, retrieve


def thread_action(state: Any) -> str:
    """What a run does with the thread `state` (a `get_state()` snapshot) describes.

    "start" when nothing is saved (a first run, or `exit` killed before its only write),
    "resume" when work is left, "done" when the thread finished. Not `state.next` alone: when
    every task of the last step saved its writes but the step's checkpoint was not written yet
    (a kill under `async`), `next` is empty while the finished task is still in `tasks`, and
    taking that for a finished thread drops the rest of the run. invoke(None) applies the
    saved writes and carries on."""
    if not state.values:
        return "start"
    if state.next or state.tasks:
        return "resume"
    return "done"


def run(directory: Path, mode: str, keys: str, model: str, topic: str) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    if model == "fake":
        chat, retrieve = FakeChat(), (lambda q: "")
    else:
        chat, retrieve = real_pieces()
    # LangGraph writes checkpoints from its executor threads in every durability mode, so the
    # connection must allow other threads; SqliteSaver serialises access itself.
    conn = sqlite3.connect(directory / "checkpoints.sqlite", check_same_thread=False)
    graph = build_graph(chat, retrieve, Sender(directory, keys)).compile(
        checkpointer=SqliteSaver(conn)
    )
    config = {"configurable": {"thread_id": THREAD}}
    action = thread_action(graph.get_state(config))
    started = time.perf_counter()
    if action == "start":
        graph.invoke({"topic": topic, "filed": []}, config, durability=mode)
    elif action == "resume":
        graph.invoke(None, config, durability=mode)
    crash_point("run:end")
    result = {
        "action": action,
        "mode": mode,
        "keys": keys,
        "model_calls": hits().get("model", 0),
        "graph_seconds": round(time.perf_counter() - started, 3),
        "filed": graph.get_state(config).values.get("filed", []),
    }
    with open(directory / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dir", type=Path)
    p.add_argument("--mode", choices=("sync", "async", "exit"), default="sync")
    p.add_argument("--keys", choices=KEY_CHOICES, default="none")
    p.add_argument("--model", choices=("fake", "real"), default="fake")
    p.add_argument("--topic", default="hybrid retrieval with BM25 and dense vectors")
    args = p.parse_args(argv)
    print(json.dumps(run(args.dir, args.mode, args.keys, args.model, args.topic)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
