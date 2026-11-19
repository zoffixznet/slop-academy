"""Tool schemas rendered as typed Python stubs, the view of a tool that code mode shows a model.

Native tool calling sends each tool's JSON Schema in the request and gets calls back one turn
at a time. Code mode shows the model the same tools as Python functions and asks for one
program that calls them; the program runs in a sandbox and only what it prints comes back.
`render_stub()` turns one `ToolSpec` into that function: keyword-only parameters annotated
from the schema, a `TypedDict` for every nested object, `Literal` for enums, the schema's
`default` as the parameter default, and the description and any keyword a Python type cannot
express (`minimum`, `pattern`, `minItems`, ...) in the docstring, so nothing in the schema is
silently dropped. A local `$ref` (`#/$defs/Address`, as Pydantic and the MCP servers built on
it write nested models) renders as the schema it points at; one that loops back stays `Any`,
with the reference in the docstring. A tool with a `returns` schema gets a return annotation
built the same way; without one the stub returns `Any`. The body is `...`: what a call does in the sandbox
(record it, return canned data) is the harness's business.
"""

from __future__ import annotations

import keyword
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .datasets import ToolSpec

_TYPING = ("Any", "Literal", "NotRequired", "TypedDict")
IMPORTS = f"from typing import {', '.join(_TYPING)}"
_SIMPLE = {"string": "str", "integer": "int", "number": "float", "boolean": "bool", "null": "None"}
# Keywords the annotation itself carries; every other keyword goes into the docstring.
_EXPRESSED = {
    "type", "description", "enum", "const", "default", "items", "properties", "required",
    "additionalProperties", "anyOf", "oneOf", "title", "$schema", "$defs", "definitions",
}  # fmt: skip


def _pascal(name: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in re.split(r"[^A-Za-z0-9]+", name) if part)


def _is_identifier(name: str) -> bool:
    return name.isidentifier() and not keyword.iskeyword(name)


def _union(parts: Iterable[str]) -> str:
    seen: list[str] = []
    for part in parts:
        if part not in seen:
            seen.append(part)
    if "Any" in seen:
        return "Any"
    return " | ".join(seen) if seen else "Any"


def _extras(schema: dict[str, Any]) -> list[str]:
    return [
        f"{k} {v}" if isinstance(v, str) else f"{k} {v!r}"
        for k, v in schema.items()
        if k not in _EXPRESSED
    ]


def _notes(schema: dict[str, Any]) -> str:
    """The description, then the keywords an annotation cannot carry in brackets:
    `Due date. (pattern ^\\d{4}-\\d{2}-\\d{2}$, minLength 10)`. Strings go in as written, and
    the keywords of an array's items follow (`items: minimum 1`)."""
    parts = _extras(schema)
    items = schema.get("items")
    if isinstance(items, dict) and (inner := _extras(items)):
        parts.append(f"items: {', '.join(inner)}")
    extra = ", ".join(parts)
    description = schema.get("description", "")
    return _one_line(f"{description} ({extra})" if description and extra else description or extra)


class _Renderer:
    def __init__(self, reserved: Iterable[str] = ()) -> None:
        self.classes: list[str] = []  # TypedDict definitions, innermost first
        # Names already defined in the stub. A second object that would get the same name (a
        # property `result` beside the `returns` schema, `a_b` beside `aB`) gets a number, so
        # each annotation points at its own TypedDict.
        self.names: set[str] = set(reserved)

    def unique(self, name: str) -> str:
        base, n = name, 2
        while name in self.names:
            name, n = f"{base}{n}", n + 1
        self.names.add(name)
        return name

    def annotation(self, schema: Any, hint: str) -> str:
        if not isinstance(schema, dict) or not schema:
            return "Any"
        if "enum" in schema:
            return f"Literal[{', '.join(repr(v) for v in schema['enum'])}]"
        if "const" in schema:
            return f"Literal[{schema['const']!r}]"
        for key in ("anyOf", "oneOf"):
            if isinstance(schema.get(key), list):
                return _union(
                    self.annotation(s, f"{hint}{i + 1}") for i, s in enumerate(schema[key])
                )
        kind = schema.get("type")
        if kind is None and isinstance(schema.get("properties"), dict):
            kind = "object"
        if isinstance(kind, list):
            return _union(self.annotation({**schema, "type": k}, hint) for k in kind)
        if kind in _SIMPLE:
            return _SIMPLE[kind]
        if kind == "array":
            items = schema.get("items")
            return f"list[{self.annotation(items, hint + 'Item')}]" if items else "list[Any]"
        if kind == "object":
            properties = schema.get("properties")
            if isinstance(properties, dict) and properties:
                return self.typed_dict(hint, properties, schema.get("required", []))
            extra = schema.get("additionalProperties")
            value = self.annotation(extra, hint + "Value") if isinstance(extra, dict) else "Any"
            return f"dict[str, {value}]"
        return "Any"

    def typed_dict(self, name: str, properties: dict[str, Any], required: list[str]) -> str:
        fields = []
        for key, sub in properties.items():
            sub = sub if isinstance(sub, dict) else {}
            ann = self.annotation(sub, name + _pascal(key))
            if key not in required:
                ann = f"NotRequired[{ann}]"
            fields.append((key, ann, _notes(sub)))
        name = self.unique(name)
        if all(_is_identifier(key) for key, _, _ in fields):
            lines = [f"class {name}(TypedDict):"]
            for key, ann, notes in fields:
                lines.append(f"    {key}: {ann}" + (f"  # {notes}" if notes else ""))
        else:  # a key such as "from" or "e-mail" only fits the functional form
            body = ", ".join(f"{key!r}: {ann}" for key, ann, _ in fields)
            lines = [f"{name} = TypedDict({name!r}, {{{body}}})"]
        self.classes.append("\n".join(lines))
        return name


def _pointer(root: Any, ref: str) -> Any:
    """What a local JSON Pointer (`#/$defs/Address`) names in `root`, or None."""
    node = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _inline(schema: Any, root: Any, expanding: tuple[str, ...] = ()) -> Any:
    """`schema` with every local `$ref` replaced by what it points at (keywords written beside
    the `$ref`, such as a description, win). A reference that loops back to one being expanded,
    or that points outside the document, stays as written."""
    if isinstance(schema, list):
        return [_inline(s, root, expanding) for s in schema]
    if not isinstance(schema, dict):
        return schema
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/") and ref not in expanding:
        target = _pointer(root, ref)
        if isinstance(target, dict):
            rest = {k: v for k, v in schema.items() if k != "$ref"}
            return _inline({**target, **rest}, root, (*expanding, ref))
    return {k: _inline(v, root, expanding) for k, v in schema.items()}


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def _docstring(text: str, indent: str = "    ") -> str:
    """A docstring that reads as written: raw when the text has backslashes (a `pattern`),
    escaped only when it also holds triple quotes."""
    prefix = "r" if "\\" in text and '"""' not in text else ""
    if not prefix:
        text = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    lines = text.splitlines() or [""]
    if len(lines) == 1 and not text.endswith(('"', "\\")):
        return f'{indent}{prefix}"""{text}"""'
    body = "\n".join(f"{indent}{line}" if line else "" for line in lines)
    return f'{indent}{prefix}"""{body.removeprefix(indent)}\n{indent}"""'


def render_stub(spec: ToolSpec) -> str:
    """One tool as Python source: its `TypedDict`s, then a keyword-only function stub.

    Raises ValueError when the tool or one of its top-level properties is not a Python
    identifier (`get-weather`, `from`): a stub that renamed it would report calls under a name
    the tool does not have.
    """
    if not _is_identifier(spec.name):
        raise ValueError(f"tool {spec.name!r} is not a Python identifier, so it cannot be a stub")
    renderer = _Renderer(reserved=(spec.name, *_TYPING))
    prefix = _pascal(spec.name)
    required = spec.required
    params, args_doc = [], []
    parameters = _inline(spec.parameters, spec.parameters)
    for name, schema in parameters.get("properties", {}).items():
        if not _is_identifier(name):
            raise ValueError(
                f"tool {spec.name}: property {name!r} is not a Python identifier, "
                "so it cannot be a parameter of the stub"
            )
        schema = schema if isinstance(schema, dict) else {}
        ann = renderer.annotation(schema, prefix + _pascal(name))
        if name in required:
            params.append(f"{name}: {ann}")
        elif "default" in schema:
            params.append(f"{name}: {ann} = {schema['default']!r}")
        else:
            optional = ann if ann in ("Any", "None") or ann.endswith(" | None") else f"{ann} | None"
            params.append(f"{name}: {optional} = None")
        notes = _notes(schema)
        if notes:
            args_doc.append(f"    {name}: {notes}")
    returns = (
        renderer.annotation(_inline(spec.returns, spec.returns), prefix + "Result")
        if spec.returns
        else "Any"
    )
    signature = (
        f"def {spec.name}(" + (f"*, {', '.join(params)}" if params else "") + f") -> {returns}:"
    )
    if len(signature) > 100 and params:
        inner = "".join(f"    {p},\n" for p in params)
        signature = f"def {spec.name}(\n    *,\n{inner}) -> {returns}:"
    doc = spec.description.strip()
    if args_doc:
        doc += "\n\nArgs:\n" + "\n".join(args_doc)
    return "\n\n\n".join([*renderer.classes, f"{signature}\n{_docstring(doc)}\n    ..."])


def render_stubs(specs: Iterable[ToolSpec]) -> str:
    """Several tools as one module: the typing import once, then each tool's stub.

    Raises ValueError when two definitions would share a name (two tools, a tool and a
    `TypedDict` another tool generates, or a tool and one of the typing names the module
    imports), since the second would replace the first.
    """
    blocks, seen = [IMPORTS], dict.fromkeys(_TYPING, "typing")
    for spec in specs:
        stub = spec.python_stub()
        for name in re.findall(r"^(?:class|def) (\w+)|^(\w+) = TypedDict", stub, re.M):
            name = name[0] or name[1]
            if name in seen:
                raise ValueError(f"{spec.name} and {seen[name]} both define {name}")
            seen[name] = spec.name
        blocks.append(stub)
    return "\n\n\n".join(blocks) + "\n"
