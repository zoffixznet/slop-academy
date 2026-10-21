"""The corpus manifest: which documentation sources to fetch, pinned to commits."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from ..errors import ConfigError

DEFAULT_MANIFEST = Path(__file__).with_name("sources.yaml")


class Source(BaseModel):
    name: str
    kind: Literal["git", "local"]
    # "auto" picks by file type: markdown pages, Python source, plain text for the rest.
    format: Literal["markdown", "mkdocs", "mintlify", "auto"] = "markdown"
    license: str = ""
    # git sources
    repo: str | None = None
    ref: str | None = None
    paths: list[str] = Field(default_factory=list)
    # local sources
    path: str | None = None
    include: list[str] = Field(default_factory=lambda: ["**/*.md"])
    exclude: list[str] = Field(default_factory=list)
    url_root: str = ""
    url_base: str | None = None
    url_trailing_slash: bool = False

    def url_for(self, rel_path: str) -> str | None:
        """Public docs URL for a file path relative to the source root."""
        if not self.url_base:
            return None
        p = rel_path
        if self.url_root and p.startswith(self.url_root.rstrip("/") + "/"):
            p = p[len(self.url_root.rstrip("/")) + 1 :]
        p = p.rsplit(".", 1)[0]
        if p == "index":
            p = ""
        elif p.endswith("/index"):
            p = p[: -len("/index")]
        url = self.url_base.rstrip("/") + "/" + p if p else self.url_base.rstrip("/") + "/"
        if self.url_trailing_slash and not url.endswith("/"):
            url += "/"
        return url


class Manifest(BaseModel):
    sources: list[Source]
    base_dir: Path = Path(".")

    def get(self, name: str) -> Source:
        for s in self.sources:
            if s.name == name:
                return s
        raise ConfigError(f"no corpus source named {name!r}")


def manifest_path() -> Path:
    override = os.environ.get("SLOP_CORPUS_MANIFEST")
    return Path(override) if override else DEFAULT_MANIFEST


def load_manifest(path: Path | None = None) -> Manifest:
    path = path or manifest_path()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"corpus manifest not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"corpus manifest {path} is not valid YAML: {exc}") from exc
    m = Manifest.model_validate(raw)
    m.base_dir = path.parent.resolve()
    return m


def local_source_dir(manifest: Manifest, source: Source) -> Path | None:
    """Local sources resolve against the manifest's directory, then the app home, then the
    working dir. A path of `.` means the source checkout itself (the repository as a corpus)
    and falls back to the app home."""
    from ..config import checkout_root, slop_home

    assert source.path is not None
    if source.path in (".", "./"):
        bases = [p for p in (checkout_root(), slop_home()) if p is not None]
    else:
        bases = [manifest.base_dir, slop_home(), Path.cwd()]
    for base in bases:
        candidate = (base / source.path).resolve()
        if candidate.is_dir():
            return candidate
    return None
