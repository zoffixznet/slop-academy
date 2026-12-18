"""Environment checks behind `slop doctor`."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .config import Settings, bare_tool_entries, cloud_keys_present
from .errors import SlopError
from .ollama_api import OllamaClient


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True


def shown_path(path: Path) -> str:
    """A path as `./relative` when it is under the working directory (the project root for
    `slop` and the web app), else as given: the form a reader would type."""
    try:
        rel = Path(path).resolve().relative_to(Path.cwd().resolve())
    except (OSError, ValueError):
        return str(path)
    return f"./{rel.as_posix()}" if rel.parts else "."


_USERINFO = re.compile(r"\b([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s@]+@")


def without_credentials(text: str) -> str:
    """`text` with the user name and password taken out of every URL in it:
    `http://user:pass@host` reads `http://***@host`, so a report can be pasted anywhere."""
    return _USERINFO.sub(r"\1***@", text)


def run_checks(settings: Settings, check_store: bool = True) -> list[Check]:
    checks: list[Check] = []

    # Data dir writable.
    try:
        settings.data_path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=settings.data_path):
            pass
        checks.append(Check("data dir writable", True, shown_path(settings.data_path)))
    except OSError as exc:
        shown = shown_path(settings.data_path)
        checks.append(Check("data dir writable", False, f"{shown}: {exc.strerror}"))

    # Ollama and models.
    client = OllamaClient(settings.ollama_base_url)
    try:
        version = client.version()
        checks.append(Check("ollama reachable", True, f"{settings.ollama_base_url} (v{version})"))
        pulled = client.list_models()
        tag = settings.ollama_tag
        wanted: list[tuple[str, str, bool]] = []
        if settings.embed_provider == "ollama":
            wanted.append((tag(settings.embed_model), "embedding", True))
        else:
            checks.append(
                Check(
                    "embedding model",
                    True,
                    f"{settings.embed_model} from the {settings.embed_provider} provider "
                    "(not checked here)",
                )
            )
        if settings.chat.provider == "ollama":
            wanted.append((tag(settings.chat.name), "chat", True))
        if settings.judge.provider == "ollama" and settings.judge.name != settings.chat.name:
            wanted.append((tag(settings.judge.name), "judge", True))
        grader = settings.grader
        if grader.provider == "ollama" and grader.name not in (
            settings.chat.name,
            settings.judge.name,
        ):
            wanted.append((tag(grader.name), "grader", True))
        if settings.guard_provider == "ollama":
            wanted.append(
                (tag(settings.guard_model), "guard classifier", settings.guard_classifier)
            )
        fix = "`make models-cpu`" if settings.ollama_device == "cpu" else "`make models`"
        for model, role, required in wanted:
            if model in pulled:
                detail = model
                if role in ("chat", "judge"):
                    caps = client.capabilities(model)
                    if "tools" not in caps:
                        checks.append(
                            Check(f"{role} model", False, f"{model} lacks the tools capability")
                        )
                        continue
                    detail += " (tools)"
                checks.append(Check(f"{role} model", True, detail, required))
            else:
                checks.append(
                    Check(f"{role} model", False, f"{model} not found: run {fix}", required)
                )
        if settings.ollama_device == "cpu":
            on_gpu = [m["name"] for m in client.loaded() if m.get("size_vram")]
            detail = f"loaded on GPU: {', '.join(on_gpu)}" if on_gpu else "no model in VRAM"
            checks.append(Check("cpu-only placement", not on_gpu, detail, False))
    except SlopError as exc:
        checks.append(Check("ollama reachable", False, str(exc)))

    # A guard classifier served some other way than by Ollama.
    guard = _guard_classifier_check(settings)
    if guard is not None:
        checks.append(guard)

    # Tool lists that name a tool without its server.
    checks.extend(_tool_binding_checks(settings))

    # Vector store.
    if check_store:
        store = _store_check(settings)
        checks.append(store)
        embedder = _index_embedder_check(settings) if store.ok else None
        if embedder is not None:
            checks.append(embedder)

    # Optional cloud keys: informational.
    for key, present in cloud_keys_present().items():
        checks.append(Check(key, present, "set" if present else "not set (optional)", False))
    # The URLs in the details (Ollama, the guard server, the ones in error messages) may carry
    # credentials; the report is printed, logged and pasted into bug reports.
    for check in checks:
        check.detail = without_credentials(check.detail)
    return checks


def _tool_binding_checks(settings: Settings) -> list[Check]:
    """A warning for each tool list with a bare tool name in it. `server:tool` matches the
    tool on the server mounted under that name; a bare name matches it on any server, so a
    second server that lists a tool of that name is allowed, or trusted, along with the
    first. Nothing is reported for a list that is unset."""
    lists = (
        ("tool allow-list", "SLOP_TOOL_ALLOWLIST", settings.tool_allowed()),
        ("tool trusted output", "SLOP_TOOL_TRUSTED_OUTPUT", settings.tool_trusted_output_tools()),
    )
    checks = []
    for name, key, entries in lists:
        if not entries:
            continue
        bare = bare_tool_entries(entries)
        if bare:
            detail = (
                f"{key}: {', '.join(bare)} matched by name on any server; "
                f"write <server>:{bare[0]} to bind it to one"
            )
        else:
            detail = f"{key}: every entry names its server"
        checks.append(Check(name, not bare, detail, False))
    return checks


GUARD_FIX = "start the classifier server or fix SLOP_GUARD_URL"


def _guard_classifier_check(settings: Settings) -> Check | None:
    """The classifier SLOP_GUARD_PROVIDER names, when SLOP_GUARD_CLASSIFIER is on and the
    provider is not Ollama (the Ollama model check covers that one). A provider that cannot
    be built fails every runtime build; an http classifier that does not answer makes every
    input verdict a warning, so the input guard runs on the regex checks alone."""
    from .guardrails.policy import guard_classifier

    if not settings.guard_classifier or settings.guard_provider == "ollama":
        return None
    try:
        guard_classifier(settings)
    except SlopError as exc:
        return Check("guard classifier", False, str(exc))
    if settings.guard_provider != "http":
        return Check("guard classifier", True, f"{settings.guard_provider} (not checked here)")
    import httpx

    url = settings.guard_url
    try:
        resp = httpx.post(url, json={"text": "hello"}, timeout=5.0)
        resp.raise_for_status()
        label = str(resp.json()["label"]).strip().lower()
    except httpx.HTTPStatusError as exc:
        return Check(
            "guard classifier", False, f"{url} answered {exc.response.status_code} ({GUARD_FIX})"
        )
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        return Check("guard classifier", False, f"cannot reach {url}: {exc} ({GUARD_FIX})")
    except (ValueError, KeyError, TypeError):
        return Check("guard classifier", False, f"{url} did not return a JSON label ({GUARD_FIX})")
    if label not in ("safe", "unsafe"):
        return Check("guard classifier", False, f"{url} returned label {label!r} ({GUARD_FIX})")
    return Check("guard classifier", True, f"{url} (http)")


def _index_embedder_check(settings: Settings) -> Check | None:
    """The embedder and vector size the index was built with, against the configured one.
    A mismatch fails every search, so it is reported here before a question runs into it.
    None when there is no index to compare with (the store check reports that)."""
    from .store.embeddings import encoder_name
    from .store.qdrant import VectorStore, open_client, rebuild_hint
    from .store.vectors import vector_config

    configured = encoder_name(settings)
    if not settings.qdrant_url and not settings.qdrant_dir.exists():
        return None
    try:
        client = open_client(settings)
        try:
            store = VectorStore(client, settings.collection_name())
            if not store.exists():
                return None
            meta = store.meta()
        finally:
            client.close()
    except SlopError as exc:
        return Check("index embedder", False, str(exc))
    built = meta.get("embed_model") or "an unknown embedder"
    size = f", {meta['dim']}-d" if meta.get("dim") else ""
    if built != configured:
        return Check(
            "index embedder",
            False,
            f"built with {built}{size}, but SLOP_EMBED_MODEL is {settings.embed_model} "
            f"({rebuild_hint(meta.get('embed_model'))})",
        )
    vectors = str(meta.get("vector_config") or "hybrid")
    legs = [str(name) for name in meta.get("legs") or []]
    try:
        config = vector_config(settings)
    except SlopError as exc:
        return Check("index embedder", False, str(exc))
    if not config.searchable_on(legs):
        return Check(
            "index embedder",
            False,
            f"{built}{size}, built with the {vectors} vector config "
            f"({', '.join(legs) or 'no extra legs'}), but SLOP_VECTOR_CONFIG is "
            f"{settings.vector_config}, which needs the "
            f"{', '.join(n for n in config.leg_names if n not in legs)} leg(s) "
            "(run `./slop ingest` to rebuild, or build one index per vector config in its own "
            "data dir)",
        )
    extra = f" + {', '.join(legs)}" if legs else ""
    return Check("index embedder", True, f"{built}{size}{extra}")


def _store_check(settings: Settings) -> Check:
    from .store.qdrant import open_client  # local import: qdrant-client is slow to import

    if not settings.qdrant_url and not settings.qdrant_dir.exists():
        return Check(
            "vector store", False, "not built: run `./slop corpus fetch` then `./slop ingest`"
        )
    try:
        client = open_client(settings)
        try:
            name = settings.collection_name()
            if not client.collection_exists(name):
                return Check(
                    "vector store", False, f"collection {name} missing: run `./slop ingest`"
                )
            count = client.count(name).count
            return Check("vector store", count > 0, f"{name}: {count} chunks")
        finally:
            client.close()
    except SlopError as exc:
        return Check("vector store", False, str(exc))


def env_summary() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k.startswith("SLOP_")}
