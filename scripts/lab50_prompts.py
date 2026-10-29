"""Write a load-test prompt set with the shape the app's engines send: the shared system
prompt, then the retrieved excerpts and the question, for the first N golden cases.

    uv run python scripts/lab50_prompts.py -n 48 --out prompts.jsonl \\
        --scrambled prompts-scrambled.jsonl

Only the embedding model runs (for retrieval); no chat model is called. `--scrambled` writes a
second file with the shared prefix broken: a unique first line in every system prompt, so no
two prompts share a prefix while their length is almost unchanged. The difference in time to
first token between the two files is what a server's prefix cache is worth on this app's
prompts.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slop_academy.config import get_settings
from slop_academy.engines.common import system_prompt, user_prompt
from slop_academy.evals.datasets import load_dataset
from slop_academy.runtime import build_runtime


def scramble(prompt: dict[str, Any], nonce: str) -> dict[str, Any]:
    """The same messages with a unique line in front of the system prompt."""
    messages = [dict(m) for m in prompt["messages"]]
    messages[0] = {**messages[0], "content": f"Session {nonce}\n\n{messages[0]['content']}"}
    return {**prompt, "messages": messages}


def build(n: int, k: int | None = None, dataset: str = "golden") -> list[dict[str, Any]]:
    settings = get_settings()
    cases = load_dataset(dataset).cases[:n]
    with build_runtime(settings) as rt:
        rt.store.require()
        shared = system_prompt(rt.guardrails)
        prompts = []
        for case in cases:
            hits = rt.retriever.search(case.question, k=k or settings.top_k)
            prompts.append(
                {
                    "id": case.id,
                    "messages": [
                        {"role": "system", "content": shared},
                        {"role": "user", "content": user_prompt(case.question, hits)},
                    ],
                }
            )
    return prompts


def write(path: Path, prompts: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(p) + "\n" for p in prompts), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("-n", type=int, default=48, help="golden cases to take, in order")
    parser.add_argument("-k", type=int, help="chunks per prompt (default: SLOP_TOP_K)")
    parser.add_argument("-d", "--dataset", default="golden")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scrambled", type=Path, help="also write the broken-prefix set here")
    args = parser.parse_args(argv)
    prompts = build(args.n, args.k, args.dataset)
    write(args.out, prompts)
    if args.scrambled:
        write(args.scrambled, [scramble(p, secrets.token_hex(8)) for p in prompts])
    chars = sum(len(m["content"]) for p in prompts for m in p["messages"])
    print(f"{len(prompts)} prompts, {chars // len(prompts)} characters each on average")
    return 0


if __name__ == "__main__":
    sys.exit(main())
