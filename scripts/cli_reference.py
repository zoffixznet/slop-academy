"""Regenerate the generated parts of docs/cli.md from the live CLI.

Each command in docs/cli.md has a hand-written part (examples, exit codes, settings, links)
followed by a block between `<!-- cli-reference: slop ... -->` and `<!-- /cli-reference -->`
markers. The blocks are rendered here from the same Typer objects `--help` reads: the usage
line, the description, the arguments and options with their types, choices and defaults, and
the examples from the help epilog. Nothing else in the page is touched.

    uv run python scripts/cli_reference.py           # rewrite the blocks in place
    uv run python scripts/cli_reference.py --check   # exit 1 if any block is out of date

A command with no block yet gets a stub section appended at the end of the page; move it to
the right place and write its hand-written part. A block whose command no longer exists is
reported and left alone; delete its section by hand.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import UnionType
from typing import Union, get_args, get_origin

from rich.text import Text
from typer.core import TyperArgument, TyperGroup
from typer.main import get_command

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "cli.md"
BLOCK_RE = re.compile(
    r"^<!-- cli-reference: (?P<path>slop[\w -]*?) -->\n(?P<body>.*?)^<!-- /cli-reference -->$",
    re.M | re.S,
)
# Options every command has, or that only matter to the shell: listed once, at the top.
SKIPPED = {"--help"}


@dataclass
class Command:
    path: str  # "slop eval run"
    cmd: object  # a Typer command or group
    parent: Command | None = None

    @property
    def is_group(self) -> bool:
        return isinstance(self.cmd, TyperGroup)

    @property
    def anchor(self) -> str:
        return self.path.replace(" ", "-")


def commands() -> list[Command]:
    """Every command and group of `slop`, in the order the CLI registers them."""
    from slop_academy.cli import app

    out: list[Command] = []

    def walk(cmd, path: str, parent: Command | None) -> None:
        node = Command(path, cmd, parent)
        out.append(node)
        if isinstance(cmd, TyperGroup):
            ctx = cmd.context_class(cmd)
            for name in cmd.list_commands(ctx):
                sub = cmd.get_command(ctx, name)
                if not getattr(sub, "hidden", False):
                    walk(sub, f"{path} {name}", node)

    walk(get_command(app), "slop", None)
    return out


# --- rendering ------------------------------------------------------------------------------


def plain(text: str | None) -> str:
    """Help text as the terminal shows it, without Rich markup."""
    return Text.from_markup(text or "").plain.strip()


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def usage(c: Command) -> str:
    parts = [c.path, "[OPTIONS]"]
    for p in c.cmd.params:
        if isinstance(p, TyperArgument):
            name = p.name.upper()
            if p.nargs == -1:
                name += "..."
            parts.append(name if p.required else f"[{name}]")
    if c.is_group:
        parts.append("COMMAND [ARGS]...")
    return " ".join(parts)


def value_kind(p) -> str:
    """What the option takes, from the type Typer derived for it (`type_descriptor`: the
    annotation, its choices, whether it is a path)."""
    if getattr(p, "is_flag", False):
        return "flag"
    kind = p.type_descriptor
    if kind.choices:
        return ", ".join(f"`{_value(c)}`" for c in kind.choices)
    if kind.is_path:
        return "path"
    return {int: "integer", float: "number", bool: "flag"}.get(_element(kind.annotation), "text")


def _element(annotation):
    """The type a value is parsed as: `int` for `int | None` and for `list[int]`."""
    if get_origin(annotation) in (Union, UnionType):
        rest = [a for a in get_args(annotation) if a is not type(None)]
        annotation = rest[0] if len(rest) == 1 else annotation
    if get_origin(annotation) is list:
        annotation = get_args(annotation)[0]
    return annotation


def _value(v) -> str:
    return v.value if isinstance(v, Enum) else str(v)


def default(p) -> str:
    d = p.default
    if d is None or d == () or d == []:
        return ""
    if getattr(p, "is_flag", False):
        if p.secondary_opts:  # --judge/--no-judge: the default is one of the two spellings
            return f"`{p.opts[0] if d else p.secondary_opts[0]}`"
        return ""  # a plain flag is off unless given
    return f"`{_value(d)}`"


def option_names(p) -> str:
    longs = [o for o in p.opts if o.startswith("--")]
    shorts = [o for o in p.opts if not o.startswith("--")]
    names = ", ".join(f"`{o}`" for o in longs + shorts)
    if p.secondary_opts:
        names += " / " + ", ".join(f"`{o}`" for o in p.secondary_opts)
    return names


def help_text(p) -> str:
    text = plain(getattr(p, "help", None))
    if p.multiple and "repeatable" not in text:
        text = (text + " " if text else "") + "Repeatable."
    return cell(text)


def examples(c: Command) -> list[str]:
    lines = [plain(par) for par in (c.cmd.epilog or "").split("\n\n")]
    return [line for line in lines if line and line != "Examples"]


def render(c: Command) -> str:
    """The generated block for one command, without its markers."""
    out = ["```text", f"Usage: {usage(c)}", "```", ""]
    out += [plain(c.cmd.help), ""]
    args = [p for p in c.cmd.params if isinstance(p, TyperArgument)]
    opts = [
        p
        for p in c.cmd.params
        if not isinstance(p, TyperArgument) and not set(p.opts) & SKIPPED and not p.hidden
    ]
    if args:
        out += ["| Argument | Required | Help |", "|---|---|---|"]
        for p in args:
            out.append(f"| `{p.name.upper()}` | {'yes' if p.required else 'no'} | {help_text(p)} |")
        out.append("")
    if opts:
        out += ["| Option | Value | Default | Help |", "|---|---|---|---|"]
        for p in opts:
            out.append(f"| {option_names(p)} | {value_kind(p)} | {default(p)} | {help_text(p)} |")
        out.append("")
    if c.is_group:
        ctx = c.cmd.context_class(c.cmd)
        out += ["| Command | What it does |", "|---|---|"]
        for name in c.cmd.list_commands(ctx):
            sub = c.cmd.get_command(ctx, name)
            if getattr(sub, "hidden", False):
                continue
            path = f"{c.path} {name}"
            first = plain(sub.help).split("\n\n")[0].replace("\n", " ")
            out.append(f"| [`{path}`](#{path.replace(' ', '-')}) | {cell(first)} |")
        out.append("")
    if ex := examples(c):
        out += [f"Examples from `./{c.path} --help`:", "", "```sh", *ex, "```", ""]
    return "\n".join(out)


def block(c: Command) -> str:
    return f"<!-- cli-reference: {c.path} -->\n{render(c)}<!-- /cli-reference -->"


def stub(c: Command) -> str:
    return f"\n### {c.path}\n\nTODO: what it is for, examples, exit codes, settings, links.\n\n{block(c)}\n"


# --- checking and writing -------------------------------------------------------------------


def blocks(text: str) -> dict[str, str]:
    return {m["path"]: m["body"] for m in BLOCK_RE.finditer(text)}


def problems(text: str) -> list[str]:
    """Every way the page's generated blocks differ from the CLI."""
    found = blocks(text)
    out = []
    for c in commands():
        if c.path not in found:
            out.append(f"{c.path}: no generated block")
        elif found[c.path] != render(c):
            out.append(f"{c.path}: the generated block is out of date")
    known = {c.path for c in commands()}
    out += [f"{path}: no such command (delete its section)" for path in found if path not in known]
    return out


def regenerate(text: str) -> str:
    by_path = {c.path: c for c in commands()}

    def replace(m: re.Match) -> str:
        c = by_path.get(m["path"])
        return block(c) if c else m[0]

    text = BLOCK_RE.sub(replace, text)
    have = blocks(text)
    for c in by_path.values():
        if c.path not in have:
            text = text.rstrip("\n") + "\n" + stub(c)
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="Report drift instead of fixing it.")
    args = parser.parse_args(argv)
    text = PAGE.read_text(encoding="utf-8")
    if args.check:
        found = problems(text)
        for line in found:
            print(line)
        return 1 if found else 0
    new = regenerate(text)
    if new != text:
        PAGE.write_text(new, encoding="utf-8")
        print(f"updated {PAGE.relative_to(ROOT)}")
    orphans = [p for p in problems(new) if p.endswith("(delete its section)")]
    for line in orphans:
        print(line)
    return 1 if orphans else 0


if __name__ == "__main__":
    sys.exit(main())
