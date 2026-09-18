"""Structured key=value logging for LLM calls, retrievals and guard verdicts."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

LOGGER_NAME = "slop"

_configured_file: Path | None = None


def get_logger(name: str = "") -> logging.Logger:
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def _fmt_value(value: Any) -> str:
    if isinstance(value, str):
        text = value.replace("\n", " ")
        if len(text) > 200:
            text = text[:197] + "..."
        return json.dumps(text) if (" " in text or "=" in text or not text) else text
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, default=str)[:300]
    return str(value)


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any) -> None:
    """Emit `event=<name> k=v ...`. The raw fields are also attached as `record.slop` for tests."""
    parts = [f"event={event}"] + [f"{k}={_fmt_value(v)}" for k, v in fields.items()]
    logger.log(level, " ".join(parts), extra={"slop": {"event": event, **fields}})


def setup_logging(logs_dir: Path | None, verbose: bool = False, debug: bool = False) -> None:
    """File log under the data dir always; stderr only with --verbose/--debug."""
    global _configured_file
    root = logging.getLogger(LOGGER_NAME)
    root.setLevel(logging.DEBUG)
    root.propagate = True
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    for h in list(root.handlers):
        if getattr(h, "_slop", False):
            root.removeHandler(h)

    if logs_dir is not None:
        try:
            logs_dir.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(logs_dir / "slop.log", encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(fmt)
            fh._slop = True  # type: ignore[attr-defined]
            root.addHandler(fh)
            _configured_file = logs_dir / "slop.log"
        except OSError:
            _configured_file = None

    if verbose or debug:
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(logging.DEBUG if debug else logging.INFO)
        sh.setFormatter(fmt)
        sh._slop = True  # type: ignore[attr-defined]
        root.addHandler(sh)

    # Third-party libraries are chatty at INFO; keep them quiet unless debugging.
    for noisy in ("httpx", "httpcore", "LiteLLM", "litellm", "google_adk", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.DEBUG if debug else logging.WARNING)
