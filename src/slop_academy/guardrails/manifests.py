"""Pinned tool manifests: the digest of every tool a server listed when it was approved.

A tool server can change what it lists between two sessions, or between the listing a person
approved and the one the model runs with (a "rug-pull"). The store keeps, per server, the
manifest of each tool as it was pinned (its name, description, input and output schemas and
digest), in a JSON file under the data dir, and `verify()` compares a fresh listing with it: a
tool whose digest changed is blocked, and so is a tool the pins do not know (a tool added or
renamed since the approval), unless the check runs in permissive mode, where that is a
warning. A pinned tool that went missing is a warning. Pinning the new listing with `pin()` is
the re-approval. `Guardrails.check_tools()` runs it when `SLOP_TOOL_PINNING` is on, in the mode
`SLOP_TOOL_PINNING_MODE` names, and pins a server's first listing on first use, without the
tools its other checks blocked: a tool the allow-list or the description scan withheld was not
approved, so it stays unknown to the pins until the listing is pinned again.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from ..schemas import GuardStatus, GuardVerdict, ToolManifest

CHECK = "tool_manifest"


def verify_manifests(
    pinned: dict[str, ToolManifest], tools: list[ToolManifest], strict: bool = True
) -> list[GuardVerdict]:
    """One verdict per listed tool (pass, or block when it differs from its pin, or block when
    it has no pin, a warn instead with `strict=False`), then one warn per pinned tool the
    listing no longer has. Every verdict's `subject` is the tool's name."""
    verdicts: list[GuardVerdict] = []
    listed: set[str] = set()
    for tool in tools:
        listed.add(tool.name)
        pin = pinned.get(tool.name)
        if pin is None:
            status: GuardStatus = "block" if strict else "warn"
            verdicts.append(_verdict(status, tool.name, "not pinned"))
        elif pin.digest() != tool.digest():
            verdicts.append(
                _verdict(
                    "block",
                    tool.name,
                    f"changed since it was pinned ({_what_changed(pin, tool)})",
                )
            )
        else:
            verdicts.append(_verdict("pass", tool.name, "matches its pin"))
    for name in pinned:
        if name not in listed:
            verdicts.append(_verdict("warn", name, "pinned but no longer listed"))
    return verdicts


def _what_changed(pin: ToolManifest, tool: ToolManifest) -> str:
    parts = []
    if pin.description != tool.description:
        parts.append("description")
    if pin.input_schema != tool.input_schema:
        parts.append("input schema")
    if pin.output_schema != tool.output_schema:
        parts.append("output schema")
    return " and ".join(parts) or "name"


def _verdict(status: GuardStatus, name: str, what: str) -> GuardVerdict:
    return GuardVerdict(
        check=CHECK, stage="tool", status=status, reason=f"{name}: {what}", subject=name
    )


class ToolManifestStore:
    """The pins, per server, in one JSON file. Reads are cached; `pin()` and `forget()` write
    the file through at once. A missing or unreadable file is an empty store. `strict` (the
    default) blocks a listed tool the server's pins do not know; `strict=False` warns."""

    def __init__(self, path: Path, strict: bool = True) -> None:
        self.path = path
        self.strict = strict
        self._data: dict[str, dict] | None = None

    # -- reading ---------------------------------------------------------------------------

    def _load(self) -> dict[str, dict]:
        if self._data is None:
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = {}
            self._data = raw.get("servers", {}) if isinstance(raw, dict) else {}
        return self._data

    def servers(self) -> list[str]:
        return sorted(self._load())

    def pinned(self, server: str) -> dict[str, ToolManifest]:
        """The pinned manifests of `server`, by tool name; empty when it was never pinned."""
        entry = self._load().get(server, {})
        return {
            name: ToolManifest(
                name=name,
                description=item.get("description", ""),
                input_schema=item.get("input_schema", {}),
                output_schema=item.get("output_schema", {}),
            )
            for name, item in entry.get("tools", {}).items()
        }

    def has_pins(self, server: str) -> bool:
        """Whether `server` was ever pinned, even with an empty listing."""
        return server in self._load()

    def pinned_at(self, server: str) -> str | None:
        return self._load().get(server, {}).get("pinned_at")

    # -- writing ---------------------------------------------------------------------------

    def pin(self, server: str, tools: list[ToolManifest]) -> None:
        """Replace the server's pins with this listing. This is also how a changed or grown
        listing is re-approved: the next `verify()` holds the server to it."""
        data = self._load()
        data[server] = {
            "pinned_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "tools": {
                t.name: {
                    "digest": t.digest(),
                    "description": t.description,
                    "input_schema": t.input_schema,
                    "output_schema": t.output_schema,
                }
                for t in tools
            },
        }
        self._save()

    def forget(self, server: str) -> None:
        data = self._load()
        if data.pop(server, None) is not None:
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "servers": self._data or {}}
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # -- checking --------------------------------------------------------------------------

    def verify(
        self, server: str, tools: list[ToolManifest], strict: bool | None = None
    ) -> list[GuardVerdict]:
        """Compare a listing with the server's pins (see `verify_manifests`), in the store's
        mode unless `strict` says otherwise."""
        return verify_manifests(
            self.pinned(server), tools, self.strict if strict is None else strict
        )
