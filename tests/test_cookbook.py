"""docs/cookbook.md: every recipe is complete, names code that exists, and still works.

Static checks:

- each recipe (`## N. Title`) has its five parts in order: Goal, Files, Example, Test and
  Pitfalls, and the contents list links every one of them;
- every `path`, `path:Symbol` and `path::test_name` the page cites exists, in this checkout or
  in a file a recipe creates, and `Class.member` on one of this repository's classes exists;
- every Python block parses and the names it imports from `slop_academy` are defined;
- every `SLOP_*` variable the page names is a setting (or one the code reads directly);
- every YAML and TOML block parses, corpus manifests validate as sources, and the exercise
  entries name test files that exist;
- the recipes apply, in page order, to the current code.

Then the applied check: the recipes are applied in order to a copy of the checkout, and the
tests their "Test" parts name, plus every test file they create, are run there.

How a block applies. A first line naming a file (`# path`, `{# path #}` in a template,
`<!-- path -->` in markdown) makes the block a new file at that path, which must not exist yet.
`# path (add at the end)` appends the block to a file that must exist. A `diff` block's hunks
are located by their context and `-` lines, which must match exactly one place, and replaced
by the context and `+` lines. Every other block is an illustration or a command.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from test_docs import github_anchor
from test_walkthroughs import _defined, repo_classes

ROOT = Path(__file__).resolve().parents[1]
COOKBOOK = ROOT / "docs" / "cookbook.md"
TEXT = COOKBOOK.read_text(encoding="utf-8") if COOKBOOK.exists() else ""

PARTS = ("Goal", "Files", "Example", "Test", "Pitfalls")
MIN_RECIPES = 28
RECIPE_RE = re.compile(r"^## (\d+)\. (.+)$", re.M)
FENCE_RE = re.compile(r"^(`{3,})([\w-]*)[^\n]*\n(.*?)^\1[ \t]*$", re.M | re.S)
FILE_PATH = r"(?:src|tests|docs|evals|ollama|scripts)/[\w./-]+|Makefile|\.env\.example"
HEADER_RE = re.compile(
    rf"^(?:# |\{{# |<!-- )({FILE_PATH})( \(add at the end\))?(?: #\}}| -->)?\s*$"
)
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?:(::?)([\w.\[\]-]+))?`"
)
MEMBER_RE = re.compile(r"`([A-Z]\w+)\.(\w+)(?:\(\))?`")
TEST_REF_RE = re.compile(r"`(tests/[\w/.-]+\.py)(?:::([\w\[\]-]+))?`")
SETTING_RE = re.compile(r"\bSLOP_[A-Z0-9_]+\b")

# Tests a recipe names that cannot run in the applied copy, with the reason.
NOT_IN_COPY = {
    # The copy holds every recipe at once, and the topic and style recipes each add one bank
    # question where the bank's coverage policy (and the screener page's claim about it) asks
    # for ten per topic and ten per style; both recipes say so in their pitfalls. The new
    # field-guide page likewise has no bank question until one is written.
    "tests/test_question_bank.py::test_shipped_bank_covers_every_topic_style_and_level",
    "tests/test_question_bank.py::test_every_topic_is_asked_at_more_than_one_level_and_in_several_styles",
    "tests/test_docs_pages.py::test_screener_bank_claims_match_the_bank",
    "tests/test_question_bank.py::test_every_field_guide_page_and_lab_from_13_on_grounds_a_question",
}


# --- reading the page -----------------------------------------------------------------------


@dataclass
class Block:
    lang: str
    code: str
    header: str | None = None  # the file a block creates or appends to
    append: bool = False

    @property
    def body(self) -> str:
        """The block without its header line."""
        return self.code.split("\n", 1)[1] if self.header else self.code


@dataclass
class Recipe:
    number: int
    title: str
    text: str
    blocks: list[Block] = field(default_factory=list)

    def part(self, name: str) -> str:
        """The text of one part: from its bold label to the next label."""
        start = self.text.index(f"**{name}.**")
        rest = [self.text.find(f"**{p}.**", start + 1) for p in PARTS]
        ends = [i for i in rest if i > start]
        return self.text[start : min(ends) if ends else len(self.text)]


def blocks_in(text: str) -> list[Block]:
    out = []
    for _, lang, code in FENCE_RE.findall(text):
        first = code.split("\n", 1)[0]
        m = HEADER_RE.match(first) if lang != "diff" else None
        out.append(Block(lang, code, m.group(1) if m else None, bool(m and m.group(2))))
    return out


def recipes() -> list[Recipe]:
    heads = list(RECIPE_RE.finditer(TEXT))
    out = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(TEXT)
        body = TEXT[m.end() : end]
        out.append(Recipe(int(m.group(1)), m.group(2).strip(), body, blocks_in(body)))
    return out


RECIPES = recipes()


# --- applying the recipes -------------------------------------------------------------------


class ApplyError(AssertionError):
    pass


@dataclass
class Tree:
    """The checkout with the recipes' changes on top, held in memory."""

    files: dict[str, str] = field(default_factory=dict)
    created: set[str] = field(default_factory=set)

    def read(self, rel: str) -> str | None:
        if rel in self.files:
            return self.files[rel]
        path = ROOT / rel
        return path.read_text(encoding="utf-8") if path.is_file() else None

    def exists(self, rel: str) -> bool:
        return self.read(rel) is not None or (ROOT / rel).exists()

    def apply(self, block: Block) -> None:
        if block.lang == "diff":
            for rel, hunks in parse_diff(block.code):
                content = self.read(rel)
                if content is None:
                    raise ApplyError(f"the diff edits {rel}, which does not exist")
                for before, after in hunks:
                    content = replace_once(content, before, after, rel)
                self.files[rel] = content
            return
        if block.header is None:
            return
        rel, body = block.header, block.body
        current = self.read(rel)
        if block.append:
            if current is None:
                raise ApplyError(f"{rel} does not exist, so there is nothing to add to")
            sep = "\n\n\n" if rel.endswith(".py") else "\n\n"
            self.files[rel] = current.rstrip("\n") + sep + body.strip("\n") + "\n"
        else:
            if current is not None:
                raise ApplyError(f"{rel} already exists; a new-file block would overwrite it")
            self.files[rel] = body.strip("\n") + "\n"
            self.created.add(rel)


def parse_diff(code: str) -> list[tuple[str, list[tuple[list[str], list[str]]]]]:
    """[(path, [(before lines, after lines), ...]), ...] from a diff block."""
    out: list[tuple[str, list[tuple[list[str], list[str]]]]] = []
    for line in code.rstrip("\n").split("\n"):
        if line.startswith("--- a/"):
            out.append((line[len("--- a/") :].strip(), []))
        elif line.startswith("+++ "):
            continue
        elif line.startswith("@@"):
            if not out:
                raise ApplyError("a hunk before any `--- a/<path>` line")
            out[-1][1].append(([], []))
        else:
            if not out or not out[-1][1]:
                raise ApplyError(f"a diff line outside a hunk: {line!r}")
            before, after = out[-1][1][-1]
            mark, rest = (line[:1], line[1:]) if line else (" ", "")
            if mark not in " +-":
                raise ApplyError(f"a diff line that is not context, + or -: {line!r}")
            if mark in " -":
                before.append(rest)
            if mark in " +":
                after.append(rest)
    return out


def replace_once(content: str, before: list[str], after: list[str], rel: str) -> str:
    if not before:
        raise ApplyError(f"a hunk for {rel} has no context lines to find its place by")
    lines = content.split("\n")
    n = len(before)
    at = [i for i in range(len(lines) - n + 1) if lines[i : i + n] == before]
    if len(at) != 1:
        where = "nowhere" if not at else f"{len(at)} places"
        raise ApplyError(f"a hunk for {rel} matches {where}:\n" + "\n".join(before))
    i = at[0]
    return "\n".join(lines[:i] + after + lines[i + n :])


def applied_tree() -> Tree:
    tree = Tree()
    for r in RECIPES:
        for b in r.blocks:
            try:
                tree.apply(b)
            except ApplyError as exc:
                raise ApplyError(f"recipe {r.number} ({r.title}): {exc}") from None
    return tree


# --- symbols in source text -------------------------------------------------------------------


def symbol_in(source: str, symbol: str) -> bool:
    node: ast.AST = ast.parse(source)
    for part in symbol.split("."):
        found = _defined(getattr(node, "body", []), part)
        if found is None:
            return False
        node = found
    return True


def top_level_names(source: str) -> set[str]:
    names: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
    return names


def module_file(tree: Tree, module: str) -> str | None:
    rel = "src/" + module.replace(".", "/")
    for candidate in (f"{rel}.py", f"{rel}/__init__.py"):
        if tree.read(candidate) is not None:
            return candidate
    return None


def absolute_module(node: ast.ImportFrom, header: str | None) -> str | None:
    if node.level == 0:
        return node.module
    if not header or not header.startswith("src/"):
        return None
    package = header.removeprefix("src/").removesuffix(".py").split("/")[:-1]
    if node.level > 1:
        package = package[: -(node.level - 1)]
    return ".".join([*package, *([node.module] if node.module else [])])


# --- static checks ------------------------------------------------------------------------------


def test_the_page_has_enough_complete_recipes():
    assert COOKBOOK.exists(), "docs/cookbook.md is missing"
    assert len(RECIPES) >= MIN_RECIPES
    assert [r.number for r in RECIPES] == list(range(1, len(RECIPES) + 1))
    for r in RECIPES:
        at = [r.text.find(f"**{p}.**") for p in PARTS]
        assert all(i >= 0 for i in at), (
            f"recipe {r.number} lacks a part: {dict(zip(PARTS, at, strict=True))}"
        )
        assert at == sorted(at), f"recipe {r.number}: parts out of order"
        assert blocks_in(r.part("Example")), f"recipe {r.number} has no example block"
        test = r.part("Test")
        assert blocks_in(test) or TEST_REF_RE.search(test), f"recipe {r.number} names no test"


def test_the_contents_list_links_every_recipe():
    contents = TEXT.split("\n## ", 2)[1]
    links = re.findall(r"\]\(#([^)]+)\)", contents)
    assert links == [github_anchor(f"{r.number}. {r.title}") for r in RECIPES]


def test_cited_paths_and_symbols_exist():
    tree = applied_tree()
    missing = []
    for rel, sep, symbol in CITE_RE.findall(TEXT):
        rel = rel.rstrip(".,:")
        if "<" in rel or "*" in rel:
            continue
        source = tree.read(rel)
        if source is None:
            if not tree.exists(rel):
                missing.append(rel)
            continue
        if not symbol:
            continue
        name = symbol.split("[")[0].replace("::", ".")
        if not rel.endswith(".py") or not symbol_in(source, name):
            missing.append(f"{rel}{sep}{symbol}")
    assert not missing, "the cookbook cites what does not exist:\n" + "\n".join(missing)


def test_bare_class_members_exist():
    classes = repo_classes()
    missing = [
        f"{cls}.{member}"
        for cls, member in MEMBER_RE.findall(TEXT)
        if cls in classes
        and not member.startswith("model_")
        and not any(_defined(c.body, member) for c in classes[cls])
    ]
    assert not missing, "members that do not exist:\n" + "\n".join(missing)


def test_python_blocks_parse_and_their_imports_exist():
    tree = applied_tree()
    bad = []
    for r in RECIPES:
        for b in r.blocks:
            if b.lang != "python":
                continue
            try:
                parsed = ast.parse(b.code)
            except SyntaxError as exc:
                bad.append(f"recipe {r.number}: {exc}")
                continue
            for node in ast.walk(parsed):
                if not isinstance(node, ast.ImportFrom):
                    continue
                module = absolute_module(node, b.header)
                if not module or not module.startswith("slop_academy"):
                    continue
                path = module_file(tree, module)
                if path is None:
                    bad.append(f"recipe {r.number}: no module {module}")
                    continue
                names = top_level_names(tree.read(path))
                for alias in node.names:
                    sub = module_file(tree, f"{module}.{alias.name}")
                    if alias.name not in names and sub is None:
                        bad.append(f"recipe {r.number}: {module} has no {alias.name}")
    assert not bad, "\n".join(bad)


def _settings_fields(source: str) -> set[str]:
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name == "Settings":
            return {
                n.target.id
                for n in node.body
                if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
            }
    return set()


def test_named_settings_exist():
    tree = applied_tree()
    fields = _settings_fields(tree.read("src/slop_academy/config.py"))
    read_directly = set()
    for path in (ROOT / "src").rglob("*.py"):
        read_directly.update(re.findall(r"\"(SLOP_[A-Z0-9_]+)\"", path.read_text("utf-8")))
    unknown = sorted(
        {v for v in SETTING_RE.findall(TEXT) if v.lower().removeprefix("slop_") not in fields}
        - read_directly
    )
    assert not unknown, f"settings that do not exist: {unknown}"


def test_yaml_and_toml_blocks_are_valid():
    from slop_academy.corpus.manifest import Manifest, Source

    bad = []
    for r in RECIPES:
        for b in r.blocks:
            try:
                if b.lang == "yaml":
                    data = yaml.safe_load(b.code)
                    if isinstance(data, dict) and "sources" in data:
                        Manifest.model_validate(data)
                    elif isinstance(data, list) and all(
                        isinstance(d, dict) and "kind" in d and "name" in d for d in data
                    ):
                        for d in data:
                            Source.model_validate(d)
                elif b.lang == "toml":
                    data = tomllib.loads(b.code)
                    for entries in data.values():
                        for entry in entries:
                            for node in entry.get("exposure", []) + entry.get("ci", []):
                                rel = node.split("::")[0]
                                if not (ROOT / rel).is_file():
                                    bad.append(f"recipe {r.number}: no test file {rel}")
            except Exception as exc:  # any parse or validation error, reported per recipe
                bad.append(f"recipe {r.number} ({b.lang}): {exc}")
    assert not bad, "\n".join(bad)


def test_the_recipes_apply_to_this_checkout():
    tree = applied_tree()
    assert tree.created, "no recipe creates a file"
    assert any(rel.startswith("tests/") for rel in tree.created)


def test_the_applier_finds_hunks_and_refuses_ambiguity():
    hunks = parse_diff("--- a/x.py\n+++ b/x.py\n@@\n a = 1\n-b = 2\n+b = 3\n")
    assert hunks == [("x.py", [(["a = 1", "b = 2"], ["a = 1", "b = 3"])])]
    assert replace_once("a = 1\nb = 2\n", *hunks[0][1][0], "x.py") == "a = 1\nb = 3\n"
    with pytest.raises(ApplyError, match="2 places"):
        replace_once("a = 1\na = 1\n", ["a = 1"], ["a = 2"], "x.py")
    with pytest.raises(ApplyError, match="nowhere"):
        replace_once("a = 1\n", ["c = 1"], ["c = 2"], "x.py")
    (block,) = blocks_in("```yaml\n# evals/prices.yaml (add at the end)\nx: 1\n```\n")
    assert (block.header, block.append, block.body) == ("evals/prices.yaml", True, "x: 1\n")


# --- the applied copy ---------------------------------------------------------------------------


def _named_tests(tree: Tree) -> list[str]:
    nodes = set()
    for r in RECIPES:
        for rel, name in TEST_REF_RE.findall(r.part("Test")):
            if tree.read(rel) is not None:
                nodes.add(f"{rel}::{name}" if name else rel)
    nodes |= {rel for rel in tree.created if re.match(r"tests/(smoke/)?test_\w+\.py$", rel)}
    return sorted(nodes)


@pytest.mark.slow  # copies the checkout and runs pytest in a subprocess
def test_the_applied_recipes_pass_their_tests(tmp_path):
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs git and a git checkout")
    tree = applied_tree()
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode()
    copy = tmp_path / "tree"
    for rel in filter(None, listed.split("\0")):
        src = ROOT / rel
        if src.is_file() and not src.is_symlink():
            (copy / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, copy / rel)
    for rel, content in tree.files.items():
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        (copy / rel).write_text(content, encoding="utf-8")
    nodes = _named_tests(tree)
    assert len(nodes) >= 10, nodes
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLOP_", "PYTEST_"))}
    env["PYTHONPATH"] = str(copy / "src")
    deselect = [arg for node in sorted(NOT_IN_COPY) for arg in ("--deselect", node)]
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *deselect, *nodes],
        cwd=copy,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-2000:]
