"""Every command in the first-hour guide parses against the current CLI and Makefile.

Nothing is invoked. Each `slop ...` command in a shell block is resolved to its command and
parsed with `make_context`, which rejects unknown commands and options, bad choices and
missing arguments. Inline mentions in the prose (`slop search`, `slop screener --list`) are
often partial, so for those only the command path and the option names are checked. Each
`make TARGET` must be a Makefile target.
"""

import re
import shlex
from pathlib import Path

import pytest
from typer.core import TyperGroup
from typer.exceptions import TyperException
from typer.main import get_command

from slop_academy.cli import app

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "first-hour.md"
FENCE_RE = re.compile(r"^```sh\n(.*?)^```", re.M | re.S)
INLINE_RE = re.compile(r"(?<!`)`((?:\./)?(?:slop|make) [^`]+)`")
TARGET_RE = re.compile(r"^([a-zA-Z0-9_-]+):", re.M)
PLACEHOLDERS = {"COMMAND"}  # stands for any subcommand in prose


def shell_lines(block: str) -> list[str]:
    """Logical command lines of a shell block: continuations joined, heredoc bodies dropped."""
    lines, heredoc = [], None
    for raw in block.replace("\\\n", " ").splitlines():
        if heredoc:
            if raw.strip() == heredoc:
                heredoc = None
            continue
        if m := re.search(r"<<'?(\w+)'?", raw):
            heredoc = m.group(1)
        lines.append(raw)
    return lines


def commands(text: str, inline: bool = False) -> list[list[str]]:
    """Each `slop ...` or `make ...` invocation in the guide's shell blocks, or with `inline`,
    in its inline code spans."""
    found = []
    if inline:
        candidates = INLINE_RE.findall(text)
    else:
        candidates = [line for b in FENCE_RE.findall(text) for line in shell_lines(b)]
    for line in candidates:
        tokens = shlex.split(line, comments=True)
        segment: list[str] = []
        for tok in [*tokens, "&&"]:
            if tok in ("&&", "|", ";", "||"):
                while segment and re.fullmatch(r"[A-Z_]+=\S*", segment[0]):
                    segment.pop(0)  # an environment assignment in front of the command
                if segment and segment[0] in ("slop", "./slop", "make"):
                    found.append(segment)
                segment = []
            else:
                segment.append(tok)
    return found


def option_names(cmd) -> set[str]:
    return {opt for p in cmd.params for opt in (*p.opts, *p.secondary_opts)} | {"--help"}


def parse_slop(argv: list[str], strict: bool = True) -> None:
    cmd = get_command(app)
    args = list(argv)
    while isinstance(cmd, TyperGroup):
        while args and args[0].startswith("-"):
            flag = args.pop(0)
            assert flag in option_names(cmd), f"unknown option {flag} for slop {cmd.name or ''}"
        if not args or args[0] in PLACEHOLDERS:
            return
        name = args.pop(0)
        sub = cmd.get_command(cmd.context_class(cmd), name)
        assert sub is not None, f"no such command: {name}"
        cmd = sub
    if strict:
        cmd.make_context(cmd.name, args)
        return
    for flag in (a.split("=", 1)[0] for a in args if a.startswith("-")):
        assert flag in option_names(cmd), f"unknown option {flag} for {cmd.name}"


def guide_commands(inline: bool = False) -> list[list[str]]:
    if not GUIDE.exists():
        pytest.skip("no docs/first-hour.md")
    return commands(GUIDE.read_text(encoding="utf-8"), inline)


def test_the_guide_walks_through_the_main_commands():
    used = {" ".join(c[1:3]) for c in guide_commands() if c[0].endswith("slop")}
    for expected in ("ask", "search", "compare", "screener", "progress", "curriculum"):
        assert any(u.split()[0] == expected for u in used if u), expected
    for expected in ("eval run", "eval list", "eval diff"):
        assert expected in used, expected


@pytest.mark.parametrize("inline", [False, True], ids=["shell blocks", "inline mentions"])
def test_every_slop_command_parses(inline):
    bad = []
    for cmd in guide_commands(inline):
        if not cmd[0].endswith("slop"):
            continue
        try:
            parse_slop(cmd[1:], strict=not inline)
        except (AssertionError, TyperException) as exc:
            bad.append(f"{shlex.join(cmd)}: {exc}")
    assert not bad, "\n".join(bad)


def test_every_make_target_exists():
    targets = set(TARGET_RE.findall((ROOT / "Makefile").read_text(encoding="utf-8")))
    missing = [
        shlex.join(cmd)
        for cmd in guide_commands() + guide_commands(inline=True)
        if cmd[0] == "make" and not set(t for t in cmd[1:] if "=" not in t) <= targets
    ]
    assert not missing, "\n".join(missing)


def test_the_checker_rejects_what_it_should():
    with pytest.raises(TyperException):
        parse_slop(["ask", "--no-such-flag", "q"])
    with pytest.raises(TyperException):
        parse_slop(["ask", "-e", "no-such-engine", "q"])
    with pytest.raises(TyperException):
        parse_slop(["eval", "diff", "only-one-run"])
    with pytest.raises(AssertionError):
        parse_slop(["no-such-command"])
    with pytest.raises(AssertionError):
        parse_slop(["screener", "--no-such-flag"], strict=False)
    parse_slop(["eval", "diff"], strict=False)
    assert commands(
        "```sh\nFOO=1 slop ask -k 3 x | jq .  # note\nmake test && make lint\n```\n"
    ) == [
        ["slop", "ask", "-k", "3", "x"],
        ["make", "test"],
        ["make", "lint"],
    ]


def test_quoted_defaults_match_the_code():
    """The numbers the guide quotes (budget, refusal floor, chunking, top-k, the diff's score
    threshold, the search preview length) are the code's current defaults."""
    from slop_academy.config import Settings
    from slop_academy.evals.report import PER_CASE_SCORE_DELTA

    text = GUIDE.read_text(encoding="utf-8")
    s = Settings(_env_file=None)
    assert f"`SLOP_VRAM_BUDGET_MB`, {s.vram_budget_mb} by default" in text
    assert f"`SLOP_MIN_DENSE_SCORE` ({s.min_dense_score})" in text
    assert f"default chunking, {s.chunk_size}/{s.chunk_overlap}" in text
    assert f"chunk_size: {s.chunk_size} -> 800" in text
    assert s.top_k == 5 and re.search(r"retrieve five\s+chunks", text)
    assert f"score changes of {PER_CASE_SCORE_DELTA} or more" in text
    cli = (ROOT / "src" / "slop_academy" / "cli.py").read_text(encoding="utf-8")
    preview = re.search(r"first (\d+) characters of the chunk", text).group(1)
    assert f"[:{preview}]" in cli
