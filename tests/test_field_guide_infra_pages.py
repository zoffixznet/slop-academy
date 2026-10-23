"""The VRAM budget, tracing and serving-layer pages of the field guide point at code that
exists and keep the sections a second-edition page promises.

A pointer is `path` or `path:Symbol` (dotted for methods and nested functions); every path
must exist and every symbol must be defined at that place in that file. Every `SLOP_*`
variable the pages name must be a setting, every `make` target a Makefile target (the
command parsing itself is `tests/test_docs_commands.py`), and each page must carry the
sections readers are told to expect, with at least ten questions at the end.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from slop_academy.config import Settings
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
PAGES = [GUIDE / "vram-budget.md", GUIDE / "tracing.md", GUIDE / "serving-layer.md"]
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts)/[\w./-]+?)(?::([A-Za-z_][\w.]*))?`"
)
SETTING_RE = re.compile(r"`SLOP_([A-Z0-9_]+)(?:=[^`]*)?`")
TARGET_RE = re.compile(r"^([a-zA-Z0-9_-]+):", re.M)
# Read by `slop_home()` before `Settings` exists, so it is not a field.
ENV_ONLY = {"HOME"}
REQUIRED_SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## In production",
    "## Common mistakes",
    "## How to debug it",
    "## Questions you should be able to answer",
]
# The serving-layer page opens with the app's shape rather than a concept section.
SECTIONS = {
    "serving-layer.md": [s for s in REQUIRED_SECTIONS if "concept" not in s and "repo" not in s]
}


def text(page: Path) -> str:
    return page.read_text(encoding="utf-8")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_cited_paths_and_symbols_exist(page: Path):
    cites = CITE_RE.findall(text(page))
    assert sum(1 for _, sym in cites if sym) >= 5, f"{page.name} cites too few symbols"
    missing = []
    for rel, symbol in cites:
        path = ROOT / rel.rstrip(".,:")
        if not path.exists():
            missing.append(f"{rel} (no such file)")
        elif symbol and not symbol_exists(path, symbol):
            missing.append(f"{rel}:{symbol}")
    assert not missing, f"{page.name} points at what does not exist:\n" + "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_named_settings_exist(page: Path):
    fields = {name.upper() for name in Settings.model_fields} | ENV_ONLY
    named = set(SETTING_RE.findall(text(page)))
    assert named, f"{page.name} names no SLOP_ setting"
    unknown = sorted(n for n in named if n not in fields)
    assert not unknown, f"{page.name} names settings that do not exist: {unknown}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_make_targets_exist(page: Path):
    targets = set(TARGET_RE.findall((ROOT / "Makefile").read_text(encoding="utf-8")))
    named = set(re.findall(r"`make ([a-zA-Z0-9_-]+)", text(page)))
    assert named <= targets, f"{page.name}: {sorted(named - targets)}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_second_edition_sections_in_order(page: Path):
    body = text(page)
    wanted = SECTIONS.get(page.name, REQUIRED_SECTIONS)
    positions = [body.find(f"\n{heading}\n") for heading in wanted]
    assert all(p >= 0 for p in positions), f"{page.name} is missing {wanted[positions.index(-1)]}"
    assert positions == sorted(positions), f"{page.name}: sections out of order"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_at_least_ten_answered_questions(page: Path):
    questions = text(page).split("\n## Questions you should be able to answer\n")[1]
    items = re.findall(r"^- \*\*(.+?)\*\*\s+(.+?)(?=^- \*\*|\Z)", questions, re.M | re.S)
    assert len(items) >= 10, f"{page.name} has {len(items)} questions"
    for question, answer in items:
        assert question.rstrip().endswith("?"), question
        assert len(answer.split()) >= 15, f"answer too short: {question}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_relative_links_resolve(page: Path):
    broken = [
        target
        for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", text(page))
        if not (page.parent / target).exists()
    ]
    assert not broken, f"{page.name}: {broken}"


def quoted_numbers() -> list[tuple[str, str]]:
    """(page, phrase) pairs: each phrase is built from the value the code holds now, so a
    changed constant, default, pin or template interval fails here instead of going stale."""
    import inspect
    from importlib.metadata import version

    from slop_academy import tracing
    from slop_academy.errors import VramBudgetExceeded
    from slop_academy.vram import COMPUTE_OVERHEAD_MB, KV_BYTES
    from slop_academy.web.jobs import JobManager

    defaults = {name: f.default for name, f in Settings.model_fields.items()}
    words = {5: "five", 10: "ten"}
    src = lambda rel: (ROOT / rel).read_text(encoding="utf-8")  # noqa: E731
    vram_src = src("src/slop_academy/vram.py")
    encoder_mb = re.search(r"COMPUTE_OVERHEAD_MB if arch not in ENCODER_ARCHS else (\d+)", vram_src)
    offload = re.search(r"loaded_total_mb \* ([0-9.]+)", vram_src)
    ctx = lambda tag: re.search(r"num_ctx (\d+)", src(f"ollama/{tag}.Modelfile")).group(1)  # noqa: E731
    tracing_src = src("src/slop_academy/tracing.py")
    exporter_timeout = re.search(r"OTLPSpanExporter\(.*timeout=(\d+)", tracing_src).group(1)
    lookup_timeout = re.search(r'/v1/projects", timeout=(\d+)', tracing_src).group(1)
    flush_ms = re.search(r"force_flush\(timeout_millis=(\d+)\)", tracing_src).group(1)
    phoenix_image = re.search(r"^PHOENIX_IMAGE\s*\?=\s*(\S+)", src("Makefile"), re.M).group(1)
    # The job stream is a FastAPI EventSourceResponse, so the keep-alive is FastAPI's own ping.
    from fastapi import sse

    keepalive = sse._PING_INTERVAL
    jobs_src = src("src/slop_academy/web/jobs.py")
    cut = re.search(r"len\(value\) > (\d+)", jobs_src).group(1)
    items = int(re.search(r"for v in value\[:(\d+)\]", jobs_src).group(1))
    templates = " ".join(
        p.read_text(encoding="utf-8")
        for p in (ROOT / "src/slop_academy/web/templates").glob("*.html")
    )

    def poll(name: str) -> str:
        return re.search(rf'hx-get="/partials/{name}"[^>]*every (\d+)s', templates).group(1)

    keep = inspect.signature(JobManager).parameters["keep"].default
    return [
        ("vram-budget", f"`COMPUTE_OVERHEAD_MB`, {COMPUTE_OVERHEAD_MB},"),
        ("vram-budget", f"gives them a {encoder_mb.group(1)} MB allowance"),
        (
            "vram-budget",
            f"(`f16` = {KV_BYTES['f16']:g} bytes, `q8_0` = {KV_BYTES['q8_0']:g}, `q4_0` = {KV_BYTES['q4_0']:g})",
        ),
        ("vram-budget", f"`Settings.vram_budget_mb` (default {defaults['vram_budget_mb']})"),
        ("vram-budget", f"`PARAMETER num_ctx {ctx('slop-qwen3-4b-instruct')}` for chat"),
        (
            "vram-budget",
            f"`PARAMETER num_ctx {ctx('slop-nomic-embed-text')}` for the embedding and guard models",
        ),
        ("vram-budget", f"exits with code {VramBudgetExceeded.exit_code}"),
        (
            "vram-budget",
            f"`size_vram` is under {round(float(offload.group(1)) * 100)}% of its `size`",
        ),
        (
            "vram-budget",
            f'`Settings.ollama_keep_alive`, default `"{defaults["ollama_keep_alive"]}"`',
        ),
        ("tracing", f"`OTLPSpanExporter` (HTTP, {exporter_timeout} second timeout)"),
        ("tracing", f"`GET /v1/projects` ({lookup_timeout} second timeout)"),
        ("tracing", f"`LOOKUP_RETRY_S` ({tracing.LOOKUP_RETRY_S:g} s)"),
        ("tracing", f"`force_flush(timeout_millis={flush_ms})`"),
        ("tracing", f"default `{tracing.DEFAULT_PHOENIX_URL}`"),
        ("tracing", f"`{phoenix_image}`"),
        (
            "tracing",
            f"pinned at {version('opentelemetry-sdk')} and the ADK instrumentor at "
            f"{version('openinference-instrumentation-google-adk')}",
        ),
        ("serving-layer", f"every {poll('status')} seconds from `/partials/status`"),
        ("serving-layer", f"every {poll('vram')} seconds from `/partials/vram`"),
        (
            "serving-layer",
            f"(`SLOP_WEB_JOB_TIMEOUT_S`, {defaults['web_job_timeout_s']:.0f} seconds by default)",
        ),
        ("serving-layer", f"keeps the last {keep} finished jobs"),
        ("serving-layer", f"cut at {cut} characters and lists at {words[items]} items"),
        (
            "serving-layer",
            f"a `: ping` comment after {keepalive:g} seconds of silence as a keep-alive",
        ),
        ("serving-layer", f"`http://{defaults['web_host']}:{defaults['web_port']}`"),
    ]


def test_quoted_numbers_match_the_code():
    stale = []
    for page, phrase in quoted_numbers():
        body = re.sub(r"\s+", " ", text(GUIDE / f"{page}.md"))
        if phrase not in body:
            stale.append(f"{page}: {phrase}")
    assert not stale, "pages quote values the code no longer has:\n" + "\n".join(stale)
