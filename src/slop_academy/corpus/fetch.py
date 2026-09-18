"""Fetch pinned documentation sources with a shallow, sparse git checkout."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..errors import CorpusError
from ..logs import get_logger, log_event
from .manifest import Manifest, Source

log = get_logger("corpus")

GIT_TIMEOUT_S = 300


@dataclass
class FetchResult:
    source: str
    status: str  # fetched | up-to-date | skipped | failed
    detail: str = ""


def _git(args: list[str], cwd: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise CorpusError("git is not installed", hint="run `make deps`") from exc
    except subprocess.TimeoutExpired as exc:
        raise CorpusError(f"git {args[0]} timed out after {GIT_TIMEOUT_S}s") from exc
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip().splitlines()
        raise CorpusError(f"git {args[0]} failed: {msg[-1] if msg else 'unknown error'}")
    return proc.stdout.strip()


def source_dir(corpus_dir: Path, source: Source) -> Path:
    return corpus_dir / source.name


def current_ref(dest: Path) -> str | None:
    if not (dest / ".git").exists():
        return None
    try:
        return _git(["rev-parse", "HEAD"], dest)
    except CorpusError:
        return None


def fetch_source(source: Source, corpus_dir: Path, force: bool = False) -> FetchResult:
    if source.kind != "git":
        return FetchResult(source.name, "skipped", "local source, nothing to fetch")
    assert source.repo and source.ref
    dest = source_dir(corpus_dir, source)
    if not force and current_ref(dest) == source.ref:
        return FetchResult(source.name, "up-to-date", source.ref[:12])

    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        _git(["init", "-q"], tmp)
        _git(["remote", "add", "origin", source.repo], tmp)
        _git(
            ["sparse-checkout", "set", "--no-cone", *[f"/{p.strip('/')}/" for p in source.paths]],
            tmp,
        )
        _git(["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", source.ref], tmp)
        _git(["checkout", "-q", "FETCH_HEAD"], tmp)
    except CorpusError as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        log_event(log, "corpus.fetch", source=source.name, status="failed", error=str(exc))
        return FetchResult(source.name, "failed", str(exc))
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    log_event(log, "corpus.fetch", source=source.name, status="fetched", ref=source.ref)
    return FetchResult(source.name, "fetched", source.ref[:12])


def fetch_all(
    manifest: Manifest, corpus_dir: Path, only: list[str] | None = None, force: bool = False
) -> list[FetchResult]:
    """Fetch every source; one failing source does not stop the others."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for source in manifest.sources:
        if only and source.name not in only:
            continue
        results.append(fetch_source(source, corpus_dir, force=force))
    return results
