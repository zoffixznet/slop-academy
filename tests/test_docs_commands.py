"""Every `slop` command in a shell block under docs/ and in the README parses against the
current CLI, and every `make` target the docs name exists in the Makefile.

Nothing is invoked. Each `slop ...` line in a ```sh, ```bash, ```shell or ```console block is
resolved to its command and parsed with `make_context`, which rejects unknown commands and
options, bad choices and missing arguments. A line that carries a placeholder (`<run-a>`,
`RUN_B`, `...`) cannot be parsed for values, so for those only the command path and the option
names are checked. `./slop`, `uv run slop` and `docker compose run --rm app` (the image's
entry point) count as `slop`. Inline mentions in prose (`slop search --json`) are checked the
same loose way. Each `make TARGET`, in a block or inline, must be a Makefile target.

Some pages describe commands that do not exist yet on purpose: a lab that asks for a new
engine or command names it in its eval commands, and a review exercise quotes the option its
pull request adds. Those are listed per page in ADDS below, in the form the checks report them
(`engine:<name>` for a choice, `slop <path> <option>` or `slop <path> <command>` otherwise).
An entry must be used by its page and must not parse against the live CLI: when it starts to
exist, the page needs another read, and this test says so.

The lab and exercise solution notes are left to `tests/test_solution_notes.py`, which keeps
the same kind of list for what each solution adds.
"""

from __future__ import annotations

import re
import shlex
from functools import cache
from pathlib import Path

import pytest
from typer.core import TyperGroup
from typer.exceptions import TyperException
from typer.main import get_command

from slop_academy.cli import app

ROOT = Path(__file__).resolve().parents[1]
SOLUTION_NOTES = (
    ROOT / "docs" / "labs" / "solutions",
    ROOT / "docs" / "exercises" / "solutions",
)
DOCS = [
    ROOT / "README.md",
    *sorted(
        p
        for p in (ROOT / "docs").rglob("*.md")
        if not any(p.is_relative_to(d) for d in SOLUTION_NOTES)
    ),
]
FENCE_RE = re.compile(r"^```(?:sh|bash|shell|console)[^\n]*\n(.*?)^```", re.M | re.S)
INLINE_RE = re.compile(r"(?<!`)`((?:\./)?(?:slop|make) [^`\n]+)`")
TARGET_RE = re.compile(r"^([a-zA-Z0-9_-]+):", re.M)
PLACEHOLDER = "PLACEHOLDER"
# An argument that stands for a value rather than being one: `<run-a>` (already replaced),
# `RUN_A`, `COMMAND`, `NN`, `...`, `labNN-...`.
PLACEHOLDER_RE = re.compile(r"^(?:PLACEHOLDER|[A-Z][A-Z0-9_-]*|.*\bNN\b.*|.*\.\.\..*)$")
SLOP_PREFIXES = (
    ("slop",),
    ("./slop",),
    ("uv", "run", "slop"),
    ("docker", "compose", "run", "--rm", "app"),
)
SEPARATORS = ("&&", "||", "|", ";", "&", "(", ")", ";;")
LEADING_KEYWORDS = {"do", "then", "else", "{", "time", "exec", "sudo"}

# What a page asks the reader to add, so its commands cannot parse yet.
ADDS: dict[str, set[str]] = {
    # The cookbook's recipes add an engine and a command, and show them in use.
    "docs/cookbook.md": {"engine:chain-brief", "slop eval datasets"},
    "docs/exercises/review/01-doctor-settings.md": {"slop doctor --settings"},
    "docs/exercises/review/solutions/01-doctor-settings.md": {"slop doctor --settings"},
    "docs/exercises/review/05-concurrent-eval-cases.md": {"slop eval run --jobs"},
    "docs/exercises/review/09-delete-eval-runs.md": {"slop eval rm"},
    "docs/exercises/review/solutions/09-delete-eval-runs.md": {"slop eval rm"},
    "docs/labs/10-mcp-search-docs.md": {"slop mcp"},
    "docs/labs/13-multi-agent-orchestration.md": {"engine:lg-multi", "engine:adk-multi"},
    "docs/labs/21-structured-output-modes.md": {
        "engine:chain-fc",
        "engine:chain-json",
        "engine:pydantic-ai-native",
        "engine:pydantic-ai-prompted",
    },
    "docs/labs/25-long-context-versus-rag.md": {"engine:long-context"},
    "docs/labs/31-framework-migration.md": {"engine:crag-adk"},
    "docs/labs/32-cost-model.md": {"slop eval cost", "slop eval run --budget"},
    "docs/labs/33-prompt-management.md": {"slop prompts"},
    "docs/labs/34-model-routing.md": {"engine:router"},
    "docs/labs/35-context-engineering.md": {
        "engine:lc-agent-trimmed",
        "engine:lc-agent-summary",
    },
    "docs/labs/36-trajectory-evals.md": {"slop eval trajectory"},
    "docs/labs/37-simulated-users.md": {"slop screener --simulate"},
    "docs/labs/38-reflection-and-self-critique.md": {"engine:reflect"},
    "docs/labs/40-incremental-git-aware-indexing.md": {"slop ingest --since"},
    "docs/labs/41-conversational-study.md": {"engine:chain-conv"},
    "docs/labs/44-text-to-sql-analytics.md": {"slop analytics"},
    "docs/labs/45-data-flywheel.md": {"slop feedback"},
    "docs/labs/52-sandboxed-code-execution.md": {"engine:lc-code"},
    "docs/labs/53-browsing-tool.md": {"engine:lc-browse"},
    "docs/labs/55-a2a-agent.md": {"engine:lg-a2a", "slop a2a"},
    "docs/labs/57-automated-red-teaming.md": {"slop eval attack"},
    "docs/labs/66-agent-loop-by-hand.md": {"engine:raw"},
    "docs/labs/69-agentic-search.md": {"engine:lc-files", "engine:lc-hybrid"},
}


class Unsupported(Exception):
    """The CLI would reject this command; `key` names what is missing, in ADDS form."""

    def __init__(self, key: str | None, message: str) -> None:
        super().__init__(message)
        self.key = key


# --- reading the docs ---------------------------------------------------------------------


def shell_lines(block: str) -> list[str]:
    """Logical command lines of a shell block: continuations joined, heredoc bodies dropped,
    console prompts stripped."""
    lines, heredoc = [], None
    for raw in block.replace("\\\n", " ").splitlines():
        if heredoc:
            if raw.strip() == heredoc:
                heredoc = None
            continue
        if m := re.search(r"<<-?\s*'?(\w+)'?", raw):
            heredoc = m.group(1)
            raw = raw[: m.start()]
        lines.append(re.sub(r"^\s*\$ ", "", raw))
    return lines


def normalise(line: str) -> str:
    """Replace `<placeholders>` with one token and drop redirections."""
    line = re.sub(r"<[^<>\n]+>", PLACEHOLDER, line)
    line = re.sub(r"\s\d*>>?&?\s*\S+", " ", line)  # > out, >> out, 2>/dev/null, 2>&1
    line = re.sub(r"\s<\s*\S+", " ", line)  # < input
    return line


def split(line: str) -> list[str]:
    """shlex with `;`, `|`, `&`, `(` and `)` as separate tokens, so `q; done` is two words."""
    lex = shlex.shlex(line, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = "#"
    return list(lex)


def commands(text: str, inline: bool = False) -> list[list[str]]:
    """Each `slop ...` or `make ...` invocation in the shell blocks of `text`, or with `inline`,
    in its inline code spans. `slop` is always the first token of a returned command."""
    found = []
    if inline:
        candidates = INLINE_RE.findall(text)
    else:
        candidates = [line for b in FENCE_RE.findall(text) for line in shell_lines(b)]
    for line in candidates:
        try:
            tokens = split(normalise(line))
        except ValueError:
            continue  # an unbalanced quote in a prose fragment, not a command
        segment: list[str] = []
        for tok in [*tokens, "&&"]:
            if tok in SEPARATORS:
                if cmd := _command(segment):
                    found.append(cmd)
                segment = []
            else:
                segment.append(tok)
    return found


def _command(segment: list[str]) -> list[str] | None:
    while segment and (re.fullmatch(r"[A-Z_]+=\S*", segment[0]) or segment[0] in LEADING_KEYWORDS):
        segment.pop(0)  # an environment assignment or a shell keyword in front of the command
    for prefix in SLOP_PREFIXES:
        if tuple(segment[: len(prefix)]) == prefix:
            return ["slop", *segment[len(prefix) :]]
    if segment and segment[0] == "make":
        return segment
    return None


def doc_commands(doc: Path, inline: bool = False) -> list[list[str]]:
    return commands(doc.read_text(encoding="utf-8"), inline)


# --- checking against the CLI ---------------------------------------------------------------


def option_names(cmd) -> set[str]:
    return {opt for p in cmd.params for opt in (*p.opts, *p.secondary_opts)} | {"--help"}


@cache
def cli():
    """The click command tree behind `slop`; building it is the slow part of a check."""
    return get_command(app)


def parse_slop(argv: list[str], strict: bool = True) -> None:
    """Resolve the command path and parse its arguments; raise Unsupported when the CLI would
    reject the command."""
    cmd = cli()
    args = list(argv)
    path = ["slop"]
    while isinstance(cmd, TyperGroup):
        while args and args[0].startswith("-"):
            flag = args.pop(0).split("=", 1)[0]
            if flag not in option_names(cmd):
                raise Unsupported(f"{' '.join(path)} {flag}", f"unknown option {flag}")
        if not args or PLACEHOLDER_RE.fullmatch(args[0]):
            return
        name = args.pop(0)
        sub = cmd.get_command(cmd.context_class(cmd), name)
        if sub is None:
            raise Unsupported(f"{' '.join(path)} {name}", f"no such command: {name}")
        cmd = sub
        path.append(name)
    if strict and not any(PLACEHOLDER_RE.fullmatch(a) for a in args):
        try:
            cmd.make_context(cmd.name, args)
        except TyperException as exc:  # Typer ships its own copy of click's exceptions
            raise Unsupported(_key(path, exc), str(exc)) from exc
        return
    for flag in (a.split("=", 1)[0] for a in args if a.startswith("-") and len(a) > 1):
        if flag not in option_names(cmd):
            raise Unsupported(f"{' '.join(path)} {flag}", f"unknown option {flag}")


def _key(path: list[str], exc: TyperException) -> str | None:
    """What a rejected command is missing, in ADDS form: an option, or a choice value such as
    an engine name. Other rejections (a missing argument, a non-integer `-n`) have no key: a
    page cannot be allowed to carry them."""
    option = getattr(exc, "option_name", None)
    if option:
        return f"{' '.join(path)} {option}"
    param = getattr(exc, "param", None)
    if param is not None and (m := re.search(r"'([^']+)' is not one of", str(exc))):
        return f"{param.name}:{m.group(1)}"  # a Choice value, such as an engine name
    return None


@cache
def failures(inline: bool) -> tuple[list[str], dict[str, set[str]]]:
    """Commands the CLI rejects (minus the ones their page is allowed to add), and the ADDS
    entries each page actually used. Two tests read the same result, so it is worked out once
    per run; callers must not change it."""
    bad, used = [], {}
    for doc in DOCS:
        rel = str(doc.relative_to(ROOT))
        for cmd in doc_commands(doc, inline):
            if cmd[0] != "slop":
                continue
            try:
                parse_slop(cmd[1:], strict=not inline)
            except Unsupported as exc:
                if exc.key in ADDS.get(rel, set()):
                    used.setdefault(rel, set()).add(exc.key)
                else:
                    bad.append(f"{rel}: {shlex.join(cmd)}: {exc}")
    return bad, used


# --- tests ----------------------------------------------------------------------------------


def test_the_docs_do_contain_commands():
    found = [c for doc in DOCS for c in doc_commands(doc)]
    assert len(found) >= 100, "the shell blocks under docs/ should hold many slop commands"
    assert len({tuple(c[:2]) for c in found if c[0] == "slop"}) >= 12


@pytest.mark.parametrize("inline", [False, True], ids=["shell blocks", "inline mentions"])
def test_every_slop_command_parses(inline):
    bad, _ = failures(inline=inline)
    assert not bad, "\n".join(bad)


def test_every_listed_addition_is_still_missing_and_still_mentioned():
    _, blocks = failures(inline=False)
    _, inline = failures(inline=True)
    used = {page: blocks.get(page, set()) | inline.get(page, set()) for page in ADDS}
    stale = [
        f"{page}: {sorted(ADDS[page] - used[page])}" for page in ADDS if ADDS[page] - used[page]
    ]
    assert not stale, (
        "ADDS entries that no longer fail (the page stopped mentioning them, or the CLI grew "
        "them; either way the page needs another read):\n" + "\n".join(stale)
    )


def test_every_make_target_exists():
    targets = set(TARGET_RE.findall((ROOT / "Makefile").read_text(encoding="utf-8")))
    missing = []
    for doc in DOCS:
        for cmd in doc_commands(doc) + doc_commands(doc, inline=True):
            if cmd[0] != "make":
                continue
            named = {t for t in cmd[1:] if "=" not in t and not t.startswith("-")}
            if not named <= targets:
                missing.append(f"{doc.relative_to(ROOT)}: {shlex.join(cmd)}")
    assert not missing, "\n".join(missing)


def test_the_checker_rejects_what_it_should():
    with pytest.raises(Unsupported, match="no-such-flag") as e:
        parse_slop(["ask", "--no-such-flag", "q"])
    assert e.value.key == "slop ask --no-such-flag"
    with pytest.raises(Unsupported, match="not one of") as e:
        parse_slop(["ask", "-e", "no-such-engine", "q"])
    assert e.value.key == "engine:no-such-engine"
    with pytest.raises(Unsupported, match="Missing parameter") as e:
        parse_slop(["eval", "diff", "only-one-run"])
    assert e.value.key is None
    with pytest.raises(Unsupported) as e:
        parse_slop(["no-such-command"])
    assert e.value.key == "slop no-such-command"
    with pytest.raises(Unsupported) as e:
        parse_slop(["screener", "--no-such-flag"], strict=False)
    assert e.value.key == "slop screener --no-such-flag"
    with pytest.raises(Unsupported) as e:
        parse_slop(["eval", "run", "-e", "ENGINE", "--no-such-flag"])
    assert e.value.key == "slop eval run --no-such-flag"
    parse_slop(["eval", "diff"], strict=False)
    parse_slop(["eval", "diff", "RUN_A", "RUN_B"])  # placeholders: names only
    parse_slop(["eval", "run", "-e", PLACEHOLDER])
    parse_slop(["--verbose", "COMMAND"])
    parse_slop(["--verbose", "ask", "q"])


def test_the_parser_reads_shell_blocks_the_way_people_write_them():
    text = (
        "```sh\n"
        "FOO=1 slop ask -k 3 x | jq .  # note\n"
        "make test && make lint\n"
        "./slop doctor >/dev/null 2>&1 || true\n"
        "uv run slop eval diff <run-a> <run-b>\n"
        "docker compose run --rm app corpus fetch\n"
        "for e in chain adk; do slop ask -e $e q; done\n"
        "uv run python - <<'PY'\nslop not a command\nPY\n"
        "```\n"
        "```console\n$ slop vram --json\n```\n"
        "```python\nslop.ask('not shell')\n```\n"
    )
    assert commands(text) == [
        ["slop", "ask", "-k", "3", "x"],
        ["make", "test"],
        ["make", "lint"],
        ["slop", "doctor"],
        ["slop", "eval", "diff", PLACEHOLDER, PLACEHOLDER],
        ["slop", "corpus", "fetch"],
        ["slop", "ask", "-e", "$e", "q"],
        ["slop", "vram", "--json"],
    ]
    assert commands("See `slop search --json` and `make smoke`, not `slop`.", inline=True) == [
        ["slop", "search", "--json"],
        ["make", "smoke"],
    ]


# --- the command-line reference -------------------------------------------------------------

CLI_PAGE = ROOT / "docs" / "cli.md"
GENERATED_RE = re.compile(r"^<!-- cli-reference: .*?^<!-- /cli-reference -->$", re.M | re.S)


def cli_commands() -> list[tuple[str, ...]]:
    """The path of every command that does something (groups only print help)."""
    found = []

    def walk(cmd, path: tuple[str, ...]) -> None:
        if not isinstance(cmd, TyperGroup):
            found.append(path)
            return
        ctx = cmd.context_class(cmd)
        for name in cmd.list_commands(ctx):
            walk(cmd.get_command(ctx, name), (*path, name))

    walk(get_command(app), ("slop",))
    return found


def reference_sections() -> dict[tuple[str, ...], str]:
    """docs/cli.md split at its `### slop ...` headings, generated blocks removed: the
    hand-written part of each command's section."""
    text = GENERATED_RE.sub("", CLI_PAGE.read_text(encoding="utf-8"))
    parts = re.split(r"^#{2,3} (slop[\w -]*)$", text, flags=re.M)
    return {tuple(parts[i].split()): parts[i + 1] for i in range(1, len(parts), 2)}


def test_the_cli_reference_has_a_runnable_example_of_every_command():
    sections = reference_sections()
    missing = []
    for path in cli_commands():
        examples = [
            c
            for c in commands(sections.get(path, ""))
            if tuple(c[: len(path)]) == path
            and not any(PLACEHOLDER_RE.fullmatch(a) for a in c[len(path) :])
        ]
        if not examples:
            missing.append(" ".join(path))
    assert not missing, (
        "commands with no hand-written example (one without placeholders, so it is parsed in "
        "full) in their docs/cli.md section:\n" + "\n".join(missing)
    )
