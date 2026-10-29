"""What exactly produced a report: name, note, git state, effective settings, dataset version.

Every run gets a record (the provenance costs nothing to keep); `--experiment` and `--note`
give it a name worth listing. Two reports are only worth diffing when their records say the
same dataset version was used, and the record says which settings differed when they did.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ..config import Settings, checkout_root
from .datasets import dataset_path

RECORD_FILE = "experiment.json"

# Settings that change what a run measures. Models, retrieval, chunking and the guards.
SETTING_KEYS = (
    "chat_model",
    "judge_model",
    "embed_model",
    "guard_model",
    "guard_classifier",
    "guard_provider",
    "temperature",
    "num_ctx",
    "output_retries",
    "llm_timeout_s",
    "top_k",
    "fetch_k",
    "min_dense_score",
    "chunk_size",
    "chunk_overlap",
    "collection",
    "qdrant_hnsw_m",
    "qdrant_hnsw_ef_construct",
    "qdrant_quantization",
    "qdrant_indexing_threshold",
    "qdrant_full_scan_threshold",
    "qdrant_segments",
    "qdrant_hnsw_ef",
    "qdrant_exact",
    "qdrant_rescore",
    "qdrant_oversampling",
    "max_question_chars",
    "bootstrap_resamples",
    "bootstrap_seed",
)


def git_state(root: Path | None = None) -> dict[str, Any]:
    """`{"commit": sha, "dirty": bool}`, or `{"commit": None, "dirty": None}` outside a repo."""
    root = root or checkout_root()
    if root is None:
        return {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    if commit.returncode != 0:
        return {"commit": None, "dirty": None}
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}


def dataset_label(name: str, root: Path | None = None) -> str:
    """How a record names a dataset: a bare name as given, a file path relative to the checkout.

    Records are shared and compared across machines, so an absolute path of a checkout is noise
    (and a leak of where it lives). A path outside the checkout, or outside any checkout, stays
    as given.
    """
    if Path(name).suffix not in (".yaml", ".yml"):
        return name
    root = root or checkout_root()
    if root is None:
        return name
    try:
        return Path(name).resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return name


def relative_dataset_names(record: dict[str, Any]) -> dict[str, Any]:
    """Apply `dataset_label` to a record's absolute dataset paths in place; records written
    before paths were stored relative to the checkout then read the same as new ones. A name
    that is already relative is left alone: it is relative to the checkout, not to wherever
    the record is being read from."""
    for ds in record.get("datasets") or []:
        name = ds.get("name") if isinstance(ds, dict) else None
        if isinstance(name, str) and Path(name).is_absolute():
            ds["name"] = dataset_label(name)
    return record


def dataset_version(name: str, directory: Path | None = None) -> dict[str, Any]:
    """A short content hash of the dataset file plus its case count."""
    path = dataset_path(name, directory)
    label = dataset_label(name)
    try:
        raw = path.read_bytes()
    except OSError:
        return {"name": label, "sha": None, "cases": None}
    try:
        loaded = yaml.safe_load(raw.decode("utf-8", errors="replace")) or {}
        cases = len(loaded.get("cases") or []) if isinstance(loaded, dict) else None
    except yaml.YAMLError:
        cases = None
    return {"name": label, "sha": hashlib.sha256(raw).hexdigest()[:12], "cases": cases}


def effective_settings(settings: Settings) -> dict[str, Any]:
    return {key: getattr(settings, key) for key in SETTING_KEYS}


def experiment_record(
    settings: Settings,
    datasets: list[str],
    name: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "note": note or "",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "settings": effective_settings(settings),
        "datasets": [dataset_version(d) for d in datasets],
    }


def write_record(record: dict[str, Any], run_dir: Path) -> Path:
    path = run_dir / RECORD_FILE
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def read_record(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / RECORD_FILE
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return relative_dataset_names(record) if isinstance(record, dict) else None


def settings_differences(a: dict[str, Any] | None, b: dict[str, Any] | None) -> dict[str, tuple]:
    """`{setting: (a, b)}` for every effective setting that differs between two records."""
    sa = (a or {}).get("settings") or {}
    sb = (b or {}).get("settings") or {}
    return {k: (sa.get(k), sb.get(k)) for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k)}
