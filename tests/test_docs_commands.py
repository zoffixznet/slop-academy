"""Every `slop` command in a shell block under docs/ and in the README parses against the
current CLI, and every `make` target the docs name exists in the Makefile.

Nothing is invoked. Each `slop ...` line in a ```sh, ```bash, ```shell or ```console block is
resolved to its command and parsed with `make_context`, which rejects unknown commands and
options, bad choices and missing arguments. A line that carries a placeholder (`<run-a>`,
`RUN_B`, `...`) cannot be parsed for values, so for those only the command path and the option
names are checked. `./slop`, `uv run slop` and `docker compose run --rm app` (the image's
entry point) count as `slop`. Inline mentions in prose (`./slop search --json`) are checked the
same loose way. Each `make TARGET`, in a block or inline, must be a Makefile target. The docs
write commands as `./slop`, run from the checkout root, and a bare `slop COMMAND` is reported
unless it names something or runs inside the container image (see the last section).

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

import ast
import re
import shlex
from functools import cache
from pathlib import Path

import pytest
import yaml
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


# --- commands run from the checkout as `./slop` ---------------------------------------------

# The docs write every command the way it runs from a fresh checkout, `./slop ...`, so nothing
# has to be installed globally (`make install-cli` is optional). A bare `slop COMMAND` is left
# for what is not typed at the checkout root: `uv run slop`, the container image, where `slop`
# is the entry point on the PATH, and names rather than commands (headings, link text, a
# heading quoted by its title, a `slop` on its own in prose). Container passages outside the
# container page are listed here by the words around them, and each must still be on its page.
DOT_SLOP_PAGES = sorted(
    {
        ROOT / "README.md",
        ROOT / "START-HERE.md",
        ROOT / "AGENTS.md",
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / "evals").rglob("*.md"),
    }
)
CONTAINER_PAGES = {"docs/deploying.md"}
CONTAINER_PASSAGES: dict[str, tuple[str, ...]] = {
    "README.md": (
        "`slop` as the entry point, `slop serve` by default",
        "`slop doctor` answers cleanly inside it",
    ),
    "docs/CHANGELOG.md": ("`slop doctor` reports cleanly inside it",),
}
SPAN_RE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)
FENCE_LINE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})([^`]*)$")
# A shell block at any depth: one inside a numbered step is indented with its list item.
SHELL_FENCE_RE = re.compile(
    r"^[ \t]*```(?:sh|bash|shell|console)[^\n]*\n(.*?)^[ \t]*```", re.M | re.S
)
PROSE_CMD_RE = re.compile(r"(?<![./\w-])slop\s+([a-z][\w-]*)")


def _prose(text: str) -> str:
    """The text outside code fences, with headings blanked; the body of a ```markdown fence
    counts as prose (a page template, a skill file). Line breaks are kept."""
    out, fence = [], None
    for line in text.split("\n"):
        m = FENCE_LINE_RE.match(line)
        if fence is None and m:
            lang = m.group(2).strip().split(" ")[0]
            fence = (m.group(1)[0], len(m.group(1)), lang in ("markdown", "md"))
            out.append("")
        elif fence and m and m.group(1)[0] == fence[0] and len(m.group(1)) >= fence[1]:
            if not m.group(2).strip():
                fence = None
            out.append("" if fence is None else line)
        elif fence and not fence[2]:
            out.append("")
        else:
            out.append("" if re.match(r"^ {0,3}#{1,6} ", line) else line)
    return "\n".join(out)


def heading_names(pages: list[Path]) -> list[str]:
    """The headings that name a command in inline code, such as "Experiment records,
    `slop eval list` and `slop eval diff`": quoted elsewhere, they are titles."""
    found = set()
    for page in pages:
        for title in re.findall(r"^ {0,3}#{1,6} (.+)$", page.read_text(encoding="utf-8"), re.M):
            if "`slop " in title:
                found.add(title.strip())
    return sorted(found)


def prose_commands(text: str) -> list[str]:
    """Each `slop COMMAND` in plain prose without the `./`. Only a real command counts, so
    "another slop process" is a name. A line break may fall between the two words."""
    top = set(cli().commands)
    return [f"slop {m.group(1)}" for m in PROSE_CMD_RE.finditer(text) if m.group(1) in top]


def shell_comment(line: str) -> str:
    """The `# ...` comment that ends a shell line, outside quotes ('' when there is none)."""
    quote = None
    for i, ch in enumerate(line):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            return line[i + 1 :]
    return ""


def bare_slop(text: str, names: list[str] = ()) -> list[str]:
    """Every `slop COMMAND` written without the `./` in the shell blocks, inline code and plain
    prose of a markdown page, and in the comments of its shell blocks (`# then slop doctor` is
    an instruction too). A command behind a wrapper (`timeout 60 slop ask`) counts; `uv run
    slop` and a `docker` line do not. Link text (`[...](...)`), HTML comments and the titles in
    `names` are names, not commands, and are skipped."""
    shell = [line for b in SHELL_FENCE_RE.findall(text) for line in shell_lines(b)]
    lines = list(shell)
    # A shell block inside a ```markdown fence is prose to `_prose`; it was read above.
    prose = SHELL_FENCE_RE.sub(lambda m: re.sub(r"[^\n]", "", m.group(0)), _prose(text))
    prose = re.sub(r"<!--.*?-->", "", prose, flags=re.S)
    prose = re.sub(r"\[[^\[\]]*\]\(", lambda m: re.sub(r"[^\n]", " ", m.group(0)), prose)
    for name in names:
        prose = re.sub(r"\s+".join(map(re.escape, name.split())), "", prose)
    plain = []
    for para in re.split(r"\n[ \t]*\n", prose):
        for m in SPAN_RE.finditer(para):
            lines.append(m.group(2).replace("\n", " "))
        plain.append(SPAN_RE.sub(" ", para))
    top = set(cli().commands)
    found = []
    for line in lines:
        try:
            tokens = split(normalise(line))
        except ValueError:
            tokens = normalise(line).split()
        segment: list[str] = []
        for tok in [*tokens, "&&"]:
            if tok not in SEPARATORS:
                segment.append(tok)
                continue
            while segment and (
                re.fullmatch(r"[A-Z_]+=\S*", segment[0]) or segment[0] in LEADING_KEYWORDS
            ):
                segment.pop(0)
            if segment[:1] == ["slop"] and len(segment) > 1:
                found.append(" ".join(segment))
            elif segment[:1] != ["docker"]:
                for k in range(1, len(segment) - 1):
                    if segment[k] == "slop" and segment[k + 1] in top:
                        if segment[k - 2 : k] != ["uv", "run"]:
                            found.append(" ".join(segment[k:]))
                        break
            segment = []
    for line in shell:
        found += prose_commands(shell_comment(line))
    found += prose_commands("\n\n".join(plain))
    return found


def test_the_docs_write_commands_as_dot_slop():
    bad = []
    names = heading_names(DOT_SLOP_PAGES)
    for page in DOT_SLOP_PAGES:
        rel = str(page.relative_to(ROOT))
        if rel in CONTAINER_PAGES:
            continue
        text = page.read_text(encoding="utf-8")
        for passage in CONTAINER_PASSAGES.get(rel, ()):
            assert passage in text, f"{rel}: the container passage {passage!r} is gone"
            text = text.replace(passage, "")
        bad += [f"{rel}: {cmd}" for cmd in bare_slop(text, names)]
    assert not bad, (
        "commands written as a bare `slop` (write `./slop`, run from the checkout root):\n"
        + "\n".join(bad)
    )


def test_the_dot_slop_check_finds_bare_commands_and_skips_names():
    page = (
        "# Lab: `slop vram` says it fits\n\n"
        "Run `slop eval diff RUN_A RUN_B`, or `SLOP_TOP_K=8 ./slop search\nq`. The `slop`\n"
        "CLI; `uv run slop doctor` works too; see [`slop ask`](#slop-ask) and [Lab: `slop\n"
        'vram` says it fits](lab.md), or read "Lab: `slop vram`\nsays it fits".\n\n'
        "```sh\n./slop ingest\nfor e in chain adk; do slop ask -e $e q; done\n"
        "docker compose run --rm app corpus fetch\nmake setup  # then slop doctor\n"
        "./slop ask 'why # slop ingest' -k 3  # see `./slop eval list`, not another slop process\n"
        "```\n\n"
        "```python\nexamples('slop study')\n```\n\n"
        "````markdown\n1. Run `slop eval list`.\n\n```sh\nslop eval run -n 2\n```\n````\n\n"
        "1. Re-index:\n\n   ```sh\n   slop ingest -s repo\n   ```\n"
    )
    names = ["Lab: `slop vram` says it fits"]
    assert bare_slop(page, names) == [
        "slop ask -e $e q",
        "slop eval run -n 2",
        "slop ingest -s repo",
        "slop eval diff RUN_A RUN_B",
        "slop eval list",
        "slop doctor",
    ]
    assert "slop vram" in bare_slop(page)  # the quoted title, once it is not a known heading
    assert prose_commands("Verify with slop vram, not ./slop search or another slop process") == [
        "slop vram"
    ]


def test_the_dot_slop_check_reads_plain_prose_and_wrapped_commands():
    page = (
        "Then run slop\ningest again, not another slop process or the slop study-hall app.\n"
        "<!-- cli-reference: slop doctor -->\n\n"
        "```sh\ntimeout 60 slop ask q\nnohup slop serve &\nuv run slop doctor\n"
        "docker compose exec app slop doctor\n```\n"
    )
    assert bare_slop(page) == ["slop ask q", "slop serve", "slop ingest"]


# The eval files a learner reads as text: the screener's question bank (its questions, model
# answers and rubric points), and the comments and description of each dataset and of each
# lab's corpus manifest.
EVAL_TEXT_FILES = [
    ROOT / "evals" / "screener" / "question-bank.yaml",
    *sorted((ROOT / "evals" / "datasets").glob("*.yaml")),
    ROOT / "evals" / "access" / "sources.yaml",
    ROOT / "evals" / "documents" / "sources.yaml",
]


def eval_text(path: Path) -> str:
    """The prose of an eval file. A dataset's cases are left out: they are eval data, and their
    wording is what the runs before were measured on."""
    raw = path.read_text(encoding="utf-8")
    if path.name == "question-bank.yaml":
        return raw
    data = yaml.safe_load(raw)
    description = data.get("description") or "" if isinstance(data, dict) else ""
    comments = [line for line in raw.splitlines() if line.lstrip().startswith("#")]
    return "\n".join([*comments, description])


def test_the_eval_files_write_commands_as_dot_slop():
    bad = [
        f"{path.relative_to(ROOT)}: {cmd}"
        for path in EVAL_TEXT_FILES
        for cmd in prose_commands(eval_text(path))
    ]
    assert not bad, (
        "commands written as a bare `slop` in eval text (write `./slop`):\n" + "\n".join(bad)
    )


# What the program prints: error hints, the doctor's details, the CLI's messages and the web
# pages. Comments and docstrings describe the code (a command's docstring is its help, which
# docs/cli.md repeats and the checks above read), so only the other string literals count.
PRINTED_ALLOWED = {
    # The analytics schema's own SQL comments, which lab 44's text-to-SQL model reads.
    "src/slop_academy/analytics.py": ("or with slop curriculum",),
}


def printed_strings(source: str) -> list[str]:
    """The string literals of a module that are not docstrings, f-string parts included."""
    tree = ast.parse(source)
    docs = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs
    ]


def test_the_program_prints_commands_as_dot_slop():
    src = ROOT / "src" / "slop_academy"
    bad = []
    for path in sorted(src.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        for text in printed_strings(path.read_text(encoding="utf-8")):
            for allowed in PRINTED_ALLOWED.get(rel, ()):
                text = text.replace(allowed, "")
            bad += [f"{rel}: {cmd}" for cmd in prose_commands(text)]
    for path in sorted((src / "web").rglob("*")):
        if path.suffix in (".html", ".js"):
            rel = str(path.relative_to(ROOT))
            bad += [f"{rel}: {cmd}" for cmd in prose_commands(path.read_text(encoding="utf-8"))]
    assert not bad, (
        "commands the program prints with a bare `slop` (write `./slop`):\n" + "\n".join(bad)
    )


def test_the_printed_check_skips_comments_and_docstrings():
    source = (
        '"""Run `slop doctor` first."""\n'
        "def f(name):\n"
        '    """`slop eval run`."""\n'
        "    # slop ingest\n"
        '    raise Exception("x", hint=f"run `slop ingest -s {name}`")\n'
    )
    texts = printed_strings(source)
    assert [cmd for t in texts for cmd in prose_commands(t)] == ["slop ingest"]
