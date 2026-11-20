"""The Ollama rows of the model table in docs/models.md, from the running Ollama server.

Ollama tags cannot be pinned by digest in a Modelfile: `make models` pulls each base by name,
and a tag can move. This script prints, for each `ollama/<tag>.Modelfile`, the base it is built
from, the manifest digests of the tag and its base, the weights blob the tag's FROM line names,
the format, quantization and licence, as Markdown rows. With `--check`, it compares the
digests in docs/models.md with the server's and exits 1 when any differ, which is the check to
run after every `make models`.

    uv run python scripts/model_table.py
    uv run python scripts/model_table.py --check docs/models.md

It calls `/api/tags` and `/api/show` only: no model is loaded.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from slop_academy.config import get_settings
from slop_academy.ollama_api import OllamaClient
from slop_academy.supply_chain import modelfile_bases, ollama_rows

ROOT = Path(__file__).resolve().parents[1]
HEADER = (
    "| tag | built from | source | tag digest | base digest | weights blob (sha256) | format "
    "| parameters | quantization | licence |\n|---|---|---|---|---|---|---|---|---|---|"
)


def short(digest: str | None) -> str:
    return f"`{digest[:12]}`" if digest else "-"


def markdown(rows: list[dict]) -> str:
    lines = [HEADER]
    for r in rows:
        lines.append(
            f"| `{r['tag']}` | `{r['base']}` | {r['source']} | {short(r.get('digest'))} "
            f"| {short(r.get('base_digest'))} | {short(r.get('weights'))} | {r.get('format') or '-'} "
            f"| {r.get('parameters') or '-'} | {r.get('quantization') or '-'} "
            f"| {r.get('licence') or r.get('note') or '-'} |"
        )
    return "\n".join(lines)


def recorded_digests(text: str) -> dict[str, str]:
    """`{tag: digest prefix}` from the tag rows of a table this script printed."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"\| `([^`]+)` \| `[^`]+` \| [^|]+\| `([0-9a-f]{12})`", line)
        if m:
            found[m.group(1)] = m.group(2)
    return found


def differences(recorded: dict[str, str], rows: list[dict]) -> list[str]:
    problems = []
    for r in rows:
        want = recorded.get(r["tag"])
        have = (r.get("digest") or "")[:12]
        if want is None:
            problems.append(f"{r['tag']}: not in the recorded table")
        elif want != have:
            problems.append(f"{r['tag']}: recorded {want}, server has {have or 'nothing'}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", type=Path, help="compare with the digests recorded in this file")
    args = parser.parse_args(argv)
    client = OllamaClient(get_settings().ollama_base_url, timeout=10.0)
    rows = ollama_rows(client, modelfile_bases(ROOT))
    if args.check:
        problems = differences(recorded_digests(args.check.read_text()), rows)
        for p in problems:
            print(p)
        if not problems:
            print(f"{len(rows)} tags match {args.check}")
        return 1 if problems else 0
    print(markdown(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
