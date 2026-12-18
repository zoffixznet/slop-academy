"""VRAM planning: estimate what each configured Ollama model needs, compare with what is
loaded, and check both against the configured budget.

Estimate per model = weights (the model file) + KV cache + a fixed compute-buffer allowance.
KV cache = 2 (K and V) x layers x KV heads x head dim x bytes per element x context length.
Encoder-only embedding models keep no KV cache between requests, so theirs is counted as zero.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .config import Settings
from .errors import SlopError, VramBudgetExceeded
from .logs import get_logger, log_event
from .ollama_api import OllamaClient

log = get_logger("vram")

MB = 1024 * 1024
COMPUTE_OVERHEAD_MB = 250  # graph/scratch buffers; measured ~200-300 MB for 4B-8B models
ENCODER_ARCHS = ("bert", "nomic-bert", "xlm-roberta", "roberta")
KV_BYTES = {"f16": 2.0, "q8_0": 1.0, "q4_0": 0.5}


@dataclass
class ModelEstimate:
    tag: str
    role: str
    weights_mb: float
    kv_mb: float
    overhead_mb: float
    num_ctx: int
    loaded_mb: float | None = None  # size_vram from /api/ps, when loaded
    loaded_total_mb: float | None = None  # size from /api/ps (VRAM + system RAM)
    error: str | None = None

    @property
    def estimate_mb(self) -> float:
        return self.weights_mb + self.kv_mb + self.overhead_mb

    @property
    def offloaded(self) -> bool:
        """Loaded, but partly in system RAM: slower and CPU-heavy."""
        return (
            self.loaded_mb is not None
            and self.loaded_total_mb is not None
            and self.loaded_mb < self.loaded_total_mb * 0.99
        )


@dataclass
class VramReport:
    budget_mb: int
    models: list[ModelEstimate]
    other_loaded: list[tuple[str, float]] = field(default_factory=list)

    @property
    def estimate_mb(self) -> float:
        return sum(m.estimate_mb for m in self.models if m.error is None)

    @property
    def loaded_mb(self) -> float:
        return sum(m.loaded_mb or 0 for m in self.models) + sum(v for _, v in self.other_loaded)

    def problems(self) -> list[str]:
        out = []
        if self.estimate_mb > self.budget_mb:
            out.append(
                f"configured models need about {self.estimate_mb:.0f} MB, "
                f"over the {self.budget_mb} MB budget"
            )
        if self.loaded_mb > self.budget_mb:
            out.append(
                f"loaded models use {self.loaded_mb:.0f} MB, over the {self.budget_mb} MB budget"
            )
        out.extend(f"{m.tag} is partly offloaded to system RAM" for m in self.models if m.offloaded)
        out.extend(f"{m.tag}: {m.error}" for m in self.models if m.error)
        return out


def parse_num_ctx(parameters: str | None) -> int | None:
    m = re.search(r"^num_ctx\s+(\d+)", parameters or "", re.MULTILINE)
    return int(m.group(1)) if m else None


def kv_bytes_per_element() -> float:
    """Ollama's KV cache type is a server setting (needs flash attention for quantised types)."""
    return KV_BYTES.get(os.environ.get("OLLAMA_KV_CACHE_TYPE", "f16").lower(), 2.0)


def estimate_model(
    tag: str,
    role: str,
    show: dict,
    file_size: int,
    num_ctx: int | None = None,
    kv_bytes: float = 2.0,
) -> ModelEstimate:
    """Estimate one model from its /api/show payload and file size (from /api/tags)."""
    info = show.get("model_info") or {}
    arch = info.get("general.architecture", "")
    ctx = num_ctx or parse_num_ctx(show.get("parameters")) or 2048

    def field_(name: str) -> int | None:
        value = info.get(f"{arch}.{name}")
        return int(value) if isinstance(value, (int, float)) else None

    kv = 0.0
    if arch not in ENCODER_ARCHS:
        layers = field_("block_count") or 0
        heads = field_("attention.head_count") or 1
        kv_heads = field_("attention.head_count_kv") or heads
        embed = field_("embedding_length") or 0
        k_len = field_("attention.key_length") or (embed // heads if heads else 0)
        v_len = field_("attention.value_length") or k_len
        kv = layers * kv_heads * (k_len + v_len) * kv_bytes * ctx
    overhead = COMPUTE_OVERHEAD_MB if arch not in ENCODER_ARCHS else 50
    return ModelEstimate(tag, role, file_size / MB, kv / MB, overhead, ctx)


def configured_models(settings: Settings) -> list[tuple[str, str]]:
    """(ollama tag, role) for every Ollama model the configuration can load."""
    models: list[tuple[str, str]] = []
    if settings.embed_provider == "ollama":
        models.append((settings.ollama_tag(settings.embed_model), "embedding"))
    if settings.chat.provider == "ollama":
        models.append((settings.ollama_tag(settings.chat.name), "chat"))
    if settings.judge.provider == "ollama" and settings.judge.name != settings.chat.name:
        models.append((settings.ollama_tag(settings.judge.name), "judge"))
    grader = settings.grader
    if grader.provider == "ollama" and grader.name not in (settings.chat.name, settings.judge.name):
        models.append((settings.ollama_tag(grader.name), "grader"))
    if settings.guard_classifier and settings.guard_provider == "ollama":
        models.append((settings.ollama_tag(settings.guard_model), "guard"))
    return models


def _norm(tag: str) -> str:
    return tag if ":" in tag else f"{tag}:latest"


def build_report(
    settings: Settings,
    shows: dict[str, dict],
    sizes: dict[str, int],
    loaded: list[dict],
    kv_bytes: float = 2.0,
) -> VramReport:
    """Pure: combine canned or live API payloads into a report."""
    loaded_by = {_norm(m.get("name") or m.get("model", "")): m for m in loaded}
    estimates = []
    for tag, role in configured_models(settings):
        key = _norm(tag)
        if key not in shows or key not in sizes:
            estimates.append(ModelEstimate(tag, role, 0, 0, 0, 0, error="not found in Ollama"))
            continue
        # Only the chat model receives SLOP_NUM_CTX (on the LangChain and ADK paths). The judge
        # goes through the PydanticAI /v1 path and the guard and embedder send no context, so
        # they load at their Modelfile's num_ctx.
        ctx = settings.num_ctx if role == "chat" else None
        est = estimate_model(tag, role, shows[key], sizes[key], ctx, kv_bytes)
        if key in loaded_by:
            est.loaded_mb = loaded_by[key].get("size_vram", 0) / MB
            est.loaded_total_mb = loaded_by[key].get("size", 0) / MB
        estimates.append(est)
    ours = {_norm(t) for t, _ in configured_models(settings)}
    others = [
        (name, m.get("size_vram", 0) / MB) for name, m in loaded_by.items() if name not in ours
    ]
    return VramReport(settings.vram_budget_mb, estimates, others)


def collect(settings: Settings, client: OllamaClient | None = None) -> VramReport:
    client = client or OllamaClient(settings.ollama_base_url)
    tags = client._request("GET", "/api/tags", timeout=10.0).json().get("models", [])
    sizes = {_norm(m["name"]): int(m.get("size", 0)) for m in tags}
    shows = {}
    for tag, _ in configured_models(settings):
        resp = client._request("POST", "/api/show", json={"model": tag}, timeout=10.0)
        if resp.status_code == 200:
            shows[_norm(tag)] = resp.json()
    return build_report(settings, shows, sizes, client.loaded(), kv_bytes_per_element())


def context_window(client: OllamaClient, tag: str) -> int | None:
    """The context window, in tokens, that prompt and reply share on `tag`.

    While the model is loaded this is `context_length` from `/api/ps`, the context the running
    instance was actually given (a request with another `num_ctx` reloads the model, so read it
    after the request you are measuring). Otherwise it is the Modelfile's `num_ctx` from
    `/api/show`, which is what the next load gets when no request overrides it, and None when
    the Modelfile sets none and the server's own default applies. What happens to a prompt
    longer than this window depends on the server: Ollama 0.32 refuses a single message with
    HTTP 400 (`exceed_context_size_error`), older releases cut it to fit. Keep each response's
    status, and compare `prompt_eval_count` with this window.
    """
    for m in client.loaded():
        if _norm(m.get("name") or m.get("model", "")) == _norm(tag) and m.get("context_length"):
            return int(m["context_length"])
    return parse_num_ctx(client.show(tag).get("parameters"))


def chat_context_window(settings: Settings, client: OllamaClient | None = None) -> int | None:
    """`context_window()` for the configured chat model, or None for a cloud chat model."""
    if settings.chat.provider != "ollama":
        return None
    client = client or OllamaClient(settings.ollama_base_url)
    return context_window(client, settings.ollama_tag(settings.chat.name))


def preflight(settings: Settings, warn=None) -> VramReport | None:
    """Before loading models: warn (or refuse with vram_strict) if the plan exceeds the budget.

    Skipped quietly when Ollama cannot be reached; the real call reports that properly.
    """
    if settings.chat.provider != "ollama" and not settings.embed_model:
        return None
    if not configured_models(settings):
        return None
    try:
        report = collect(settings)
    except SlopError:
        return None
    over = report.estimate_mb > report.budget_mb
    log_event(
        log,
        "vram.preflight",
        estimate_mb=round(report.estimate_mb),
        loaded_mb=round(report.loaded_mb),
        budget_mb=report.budget_mb,
        over=over,
    )
    if over:
        msg = (
            f"the configured models need about {report.estimate_mb:.0f} MB of VRAM, over the "
            f"{report.budget_mb} MB budget (see `./slop vram`)"
        )
        if settings.vram_strict:
            raise VramBudgetExceeded(msg, hint="pick smaller models or a smaller num_ctx")
        if warn:
            warn(msg)
    return report
