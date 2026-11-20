"""Supply-chain checks: `.pth` files, pins, weight formats, and the Ollama rows of the model table.

Every check here reads bytes or text. None of them imports, unpickles or runs what it looks
at: a check that loads a file to find out whether loading it is safe has already lost.
"""

from __future__ import annotations

import hashlib
import re
import struct
import sysconfig
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# --- .pth files ------------------------------------------------------------------------------

# Path configuration files with lines that `site` executes at every interpreter start, as a
# fresh environment built from uv.lock (`uv sync --locked`) holds them: name -> sha256. A new
# entry needs a reason; an entry whose hash changed is a new file until someone reads it.
PTH_ALLOWED: dict[str, str] = {
    # coverage: starts measuring subprocesses when COVERAGE_PROCESS_START is set.
    "a1_coverage.pth": "ef2ed06d19867ec669c09a804060666a9cd5e383af0a9d11aa2de79b77d448e8",
    # setuptools: the distutils shim, only active when SETUPTOOLS_USE_DISTUTILS=local.
    "distutils-precedence.pth": "2638ce9e2500e572a5e0de7faed6661eb569d1b696fcba07b0dd223da5f5d224",
    # uv's virtualenv: `import _virtualenv`, which patches distutils for the venv.
    "_virtualenv.pth": "69ac3d8f27e679c81b94ab30b3b56e9cd138219b1ba94a1fa3606d5a76a1433d",
}


@dataclass(frozen=True)
class PthFile:
    path: Path
    sha256: str
    executable: tuple[str, ...]  # the lines `site` would exec
    binary: bool = False  # not text: a checkpoint saved as .pth, or worse

    @property
    def name(self) -> str:
        return self.path.name


def executable_lines(text: str) -> tuple[str, ...]:
    """The lines of a `.pth` file that `site.addpackage` executes: those that start with
    `import` followed by a space or a tab. Every other line is a path or a comment."""
    return tuple(
        line.rstrip("\n") for line in text.splitlines() if line.startswith(("import ", "import\t"))
    )


def read_pth(path: Path) -> PthFile:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return PthFile(path, digest, (), binary=True)
    if "\x00" in text:
        return PthFile(path, digest, (), binary=True)
    return PthFile(path, digest, executable_lines(text))


def scan_pth(directories: Iterable[Path]) -> list[PthFile]:
    """Every `.pth` file directly inside the given directories (where `site` looks)."""
    found: list[PthFile] = []
    for directory in directories:
        if directory.is_dir():
            found.extend(read_pth(p) for p in sorted(directory.glob("*.pth")) if p.is_file())
    return found


def unexpected_pth(
    directories: Iterable[Path], allowed: Mapping[str, str] = PTH_ALLOWED
) -> list[PthFile]:
    """The `.pth` files that would run code (or are not text at all) and are not on the
    allow-list under that exact name and sha256. A path-only file is never a finding."""
    return [
        f
        for f in scan_pth(directories)
        if (f.executable or f.binary) and allowed.get(f.name) != f.sha256
    ]


def site_directories() -> list[Path]:
    """The current interpreter's site-packages directories."""
    paths = sysconfig.get_paths()
    return sorted({Path(paths["purelib"]), Path(paths["platlib"])})


# --- pins ------------------------------------------------------------------------------------

IMMUTABLE = "immutable"  # an action at a 40-hex commit, an image @sha256, a download hash-checked
SELF_BUILT = "self-built"  # an image this repository builds: never pulled
LOCAL = "local"  # an action in this repository (`./...`) or a build stage
UNPINNED = "unpinned"

_ACTION_SHA = re.compile(r"@[0-9a-f]{40}$")
_PIPE_TO_SHELL = re.compile(r"(curl|wget)\s[^|;&]*?(https?://\S+)[^|;&]*\|\s*(sudo\s+)?(ba)?sh\b")
_HASH_CHECK = re.compile(r"sha256sum\s+(--check|-c)|shasum\s+-a\s*256\s+(--check|-c)")
_PIP_INSTALL = re.compile(r"\bpip3?\s+install\s+(?P<args>[^\n;&|]+)")
# An image reference on a `docker run` or `docker pull` line: namespace/name[:tag][@sha256:...]
_IMAGE_TOKEN = re.compile(r"^[a-z0-9][\w.-]*(/[\w.-]+)+(:[\w.-]+)?(@sha256:[0-9a-f]{64})?$")


@dataclass(frozen=True)
class Pin:
    file: str
    line: int
    kind: str  # action, image, download, package
    ref: str
    status: str


# References that are knowingly not pinned, each with its reason. Keyed by (file, ref).
ACCEPTED_UNPINNED: dict[tuple[str, str], str] = {
    ("Makefile", "https://ollama.com/install.sh"): (
        "Ollama is a system service the user installs and updates outside this project; "
        "`make deps` only prints the vendor's instructions, and the models it serves are "
        "pinned by digest in docs/models.md instead."
    ),
}


def _image_status(ref: str, self_built: set[str]) -> str:
    if "@sha256:" in ref:
        return IMMUTABLE
    if ref in self_built:
        return SELF_BUILT
    return UNPINNED


def _workflow_pins(root: Path) -> list[Pin]:
    pins: list[Pin] = []
    for path in sorted((root / ".github" / "workflows").glob("*.y*ml")):
        rel = path.relative_to(root).as_posix()
        for n, line in enumerate(path.read_text().splitlines(), 1):
            m = re.match(r"\s*(?:-\s*)?uses:\s*['\"]?([^\s'\"#]+)", line)
            if m:
                ref = m.group(1)
                if ref.startswith("./"):
                    status = LOCAL
                elif ref.startswith("docker://"):
                    status = IMMUTABLE if "@sha256:" in ref else UNPINNED
                else:
                    status = IMMUTABLE if _ACTION_SHA.search(ref) else UNPINNED
                pins.append(Pin(rel, n, "action", ref, status))
    return pins


def _dockerfile_pins(root: Path, path: Path) -> list[Pin]:
    rel = path.relative_to(root).as_posix()
    args: dict[str, str] = {}
    stages: set[str] = set()
    pins: list[Pin] = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if m := re.match(r"\s*ARG\s+(\w+)=(\S+)", line):
            args[m.group(1)] = m.group(2)
        elif m := re.match(r"\s*FROM\s+(?:--platform=\S+\s+)?(\S+)(?:\s+AS\s+(\S+))?", line, re.I):
            ref = re.sub(r"\$\{?(\w+)\}?", lambda v: args.get(v.group(1), v.group(0)), m.group(1))
            local = ref in stages or ref == "scratch"
            status = LOCAL if local else _image_status(ref, set())
            pins.append(Pin(rel, n, "image", ref, status))
            if m.group(2):
                stages.add(m.group(2))
    return pins


class _Reset:
    """What compose's `!reset` leaves behind: the key is removed from the merged service."""

    def __repr__(self) -> str:
        return "RESET"


RESET = _Reset()


def _compose_loader() -> type:
    """A `SafeLoader` that reads compose's own tags the way `docker compose` does: `!reset`
    removes the key (here: the `RESET` marker, which never counts as present) and `!override`
    is the node's own value. Stripping the tags as text would read a different document."""
    import yaml

    class ComposeLoader(yaml.SafeLoader):
        pass

    def override(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        return loader.construct_scalar(node)

    ComposeLoader.add_constructor("!reset", lambda loader, node: RESET)
    ComposeLoader.add_constructor("!override", override)
    return ComposeLoader


def _load_compose(text: str) -> Any:
    """The compose document, built by the `SafeLoader` subclass above, which constructs plain
    types only. It is driven directly rather than through `yaml.load`, which the package never
    calls: every other YAML file it reads goes through `yaml.safe_load`."""
    loader = _compose_loader()(text)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def _present(value: Any) -> bool:
    return value is not RESET and bool(value)


# `image:` with an optional compose tag before the reference.
_COMPOSE_IMAGE = re.compile(r"\s*image:\s*(?P<tag>!\w+\s*)?['\"]?(?P<ref>[^\s'\"#]*)")


def _compose_pins(root: Path, path: Path) -> list[Pin]:
    rel = path.relative_to(root).as_posix()
    text = path.read_text()
    services = (_load_compose(text) or {}).get("services") or {}
    built = {
        s["image"]
        for s in services.values()
        if isinstance(s, dict) and _present(s.get("build")) and isinstance(s.get("image"), str)
    }
    pins: list[Pin] = []
    for n, line in enumerate(text.splitlines(), 1):
        if m := _COMPOSE_IMAGE.match(line):
            ref = m.group("ref")
            if (m.group("tag") or "").strip() == "!reset" or not ref:
                continue  # `!reset` removes the image: nothing is pulled
            pins.append(Pin(rel, n, "image", ref, _image_status(ref, built)))
    return pins


def _command_pins(rel: str, text: str, self_built: set[str]) -> list[Pin]:
    """Image variables, pipe-to-shell installers and pip installs in a Makefile or a workflow."""
    pins: list[Pin] = []
    for n, line in enumerate(text.splitlines(), 1):
        if m := re.match(r"\s*(\w+_IMAGE)\s*[?:]?=\s*(\S+)", line):
            pins.append(Pin(rel, n, "image", m.group(2), _image_status(m.group(2), self_built)))
        if re.search(r"\bdocker\s+(run|pull)\b", line):
            for token in line.split():
                if _IMAGE_TOKEN.match(token):
                    pins.append(Pin(rel, n, "image", token, _image_status(token, self_built)))
        for m in _PIPE_TO_SHELL.finditer(line):
            pins.append(Pin(rel, n, "download", m.group(2).rstrip("\"'"), UNPINNED))
        if _HASH_CHECK.search(line) and "://" in line:
            url = re.search(r"https?://[^\s\"']+", line)
            pins.append(Pin(rel, n, "download", url.group(0) if url else line.strip(), IMMUTABLE))
        if m := _PIP_INSTALL.search(line):
            args = m.group("args")
            status = IMMUTABLE if "--require-hashes" in args else UNPINNED
            pins.append(Pin(rel, n, "package", args.strip().strip("\"'"), status))
    return pins


def scan_pins(root: Path) -> list[Pin]:
    """Every action, image, downloaded installer and pip install the repository's build and
    CI files reference, with whether each is pinned to something immutable."""
    pins = _workflow_pins(root)
    compose = sorted(root.glob("docker-compose*.yml"))
    compose_pins = [p for c in compose for p in _compose_pins(root, c)]
    self_built = {p.ref for p in compose_pins if p.status == SELF_BUILT}
    for dockerfile in sorted(root.glob("Dockerfile*")):
        pins += _dockerfile_pins(root, dockerfile)
    pins += compose_pins
    makefile = root / "Makefile"
    if makefile.exists():
        pins += _command_pins("Makefile", makefile.read_text(), self_built)
    for path in sorted((root / ".github" / "workflows").glob("*.y*ml")):
        pins += _command_pins(path.relative_to(root).as_posix(), path.read_text(), self_built)
    return pins


def unpinned(
    pins: Iterable[Pin], accepted: Mapping[tuple[str, str], str] = ACCEPTED_UNPINNED
) -> list[Pin]:
    return [p for p in pins if p.status == UNPINNED and (p.file, p.ref) not in accepted]


# --- weight formats --------------------------------------------------------------------------

SAFE_FORMATS = frozenset({"safetensors", "gguf", "onnx"})


class UnsafeWeights(ValueError):
    """A weights file this project refuses to load."""


def _zip_members(path: Path) -> list[str]:
    try:
        with zipfile.ZipFile(path) as zf:  # reads the central directory, unpickles nothing
            return zf.namelist()
    except zipfile.BadZipFile:
        return []


def weight_format(path: Path) -> str:
    """The format of a weights file from its first bytes, never from its name:

    - `gguf`: starts with `GGUF`;
    - `safetensors`: an 8-byte little-endian header length, then a JSON header (`{`) that
      fits in the file;
    - `pytorch-pickle`: a zip (`PK\\x03\\x04`) with a `.pkl` member, what `torch.save` writes;
    - `pickle`: the PROTO opcode `0x80` followed by protocol 2 to 5;
    - `onnx`: a protobuf whose first field is `ir_version` (`0x08` and a small varint), a
      heuristic: ONNX has no magic number;
    - `zip` for any other zip, `unknown` for everything else.
    """
    size = path.stat().st_size
    with path.open("rb") as fh:
        head = fh.read(9)
    if head[:4] == b"GGUF":
        return "gguf"
    if len(head) == 9 and head[8:9] == b"{":
        (header_len,) = struct.unpack("<Q", head[:8])
        if 0 < header_len <= size - 8:
            return "safetensors"
    if head[:4] == b"PK\x03\x04":
        members = _zip_members(path)
        return "pytorch-pickle" if any(m.endswith(".pkl") for m in members) else "zip"
    if head[:1] == b"\x80" and len(head) > 1 and 2 <= head[1] <= 5:
        return "pickle"
    if head[:1] == b"\x08" and len(head) > 2 and 1 <= head[1] <= 20 and head[2] == 0x12:
        return "onnx"
    return "unknown"


def check_weights(path: Path) -> str:
    """The file's format if this project would load it; `UnsafeWeights` otherwise. Pickle
    formats are refused outright: unpickling runs whatever callables the file names."""
    fmt = weight_format(path)
    if fmt in ("pickle", "pytorch-pickle"):
        raise UnsafeWeights(f"{path.name}: {fmt} weights run code when loaded; use safetensors")
    if fmt not in SAFE_FORMATS:
        raise UnsafeWeights(f"{path.name}: unrecognised weights format ({fmt}); refusing")
    return fmt


# --- the Ollama rows of the model table ------------------------------------------------------

_LICENCE_NAMES = (
    ("Apache License", "Apache-2.0"),
    ("MIT License", "MIT"),
    ("LLAMA 3.2 COMMUNITY LICENSE", "Llama 3.2 Community License"),
    ("LLAMA 3.1 COMMUNITY LICENSE", "Llama 3.1 Community License"),
    ("Gemma Terms of Use", "Gemma Terms of Use"),
)


def licence_name(text: str | None) -> str:
    """A short name for a licence text: a known one by its title, else its first line."""
    if not text:
        return "none given"
    for needle, name in _LICENCE_NAMES:
        if needle.lower() in text.lower():
            return name
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first[:60] or "none given"


def weights_blob(modelfile: str | None) -> str | None:
    """The sha256 of the weights blob a `show()` modelfile's FROM line names."""
    m = re.search(r"^FROM\s+\S*?sha256[-:]([0-9a-f]{64})", modelfile or "", re.M)
    return m.group(1) if m else None


def modelfile_bases(root: Path) -> dict[str, str]:
    """`{tag: base}` for each `ollama/<tag>.Modelfile`: the registry tag its FROM line pulls."""
    bases: dict[str, str] = {}
    for path in sorted((root / "ollama").glob("*.Modelfile")):
        m = re.search(r"^FROM\s+(\S+)", path.read_text(), re.M)
        if m:
            bases[path.name.removesuffix(".Modelfile")] = m.group(1)
    return bases


def _tag_index(tags: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for entry in tags:
        name = entry.get("name") or entry.get("model") or ""
        index[name] = entry
        if name.endswith(":latest"):
            index.setdefault(name.removesuffix(":latest"), entry)
    return index


def ollama_rows(client: Any, bases: Mapping[str, str]) -> list[dict[str, Any]]:
    """One row per derived tag in `bases`: what it is built from, the manifest digests of the
    tag and its base, the weights blob, format, quantization and licence. A tag the server
    does not hold gets a row that says so rather than being left out."""
    index = _tag_index(client.tags())
    rows: list[dict[str, Any]] = []
    for tag, base in bases.items():
        entry = index.get(tag)
        base_entry = index.get(base)
        row: dict[str, Any] = {
            "tag": tag,
            "base": base,
            "source": f"registry.ollama.ai, `ollama pull {base}`",
            "base_digest": (base_entry or {}).get("digest"),
        }
        if entry is None:
            row.update(digest=None, weights=None, format=None, licence=None, note="not pulled")
            rows.append(row)
            continue
        details = entry.get("details") or {}
        shown = client.show(entry.get("name") or tag)
        row.update(
            digest=entry.get("digest"),
            weights=weights_blob(shown.get("modelfile")),
            format=details.get("format"),
            family=details.get("family"),
            parameters=details.get("parameter_size"),
            quantization=details.get("quantization_level"),
            size=entry.get("size"),
            licence=licence_name(shown.get("license")),
        )
        rows.append(row)
    return rows
