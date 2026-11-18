"""Every mitigation docs/security-model.md names, exercised end to end with fakes.

Grouped by trust boundary, as the page names them. Each test drives the attack the page
describes through the real code path (the web app, an engine, a loader, `git apply`) and checks
both that it is stopped and that nothing it aimed at changed. A test whose name starts with
`test_residual_` pins a gap the page lists as residual risk, so the page cannot go on describing
a gap that has been closed (or a defense that has quietly gone).
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import Field
from rich.console import Console
from typer.testing import CliRunner

from fakes import FakeStructuredChat, ai, answer_json
from slop_academy import tracing
from slop_academy.config import ModelSpec, Settings
from slop_academy.engines import base as engines_base
from slop_academy.engines.base import build_engine
from slop_academy.errors import OllamaUnavailable, ProviderUnavailable, SlopError
from slop_academy.evals.datasets import load_dataset
from slop_academy.evals.runner import PoisonedRetriever
from slop_academy.guardrails.policy import REFUSAL_BLOCKED
from slop_academy.schemas import Answer, Chunk, Citation, EngineResult, RetrievedChunk
from slop_academy.web.app import create_app
from slop_academy.web.jobs import JobManager
from slop_academy.web.render import inline_code
from test_evals import fake_result
from test_tracing import Q, fake_for
from test_web import FakeEngine, _NoClose, wait

ROOT = Path(__file__).resolve().parents[1]
CURRICULUM = "/api/curriculum"


class RecordingChat(FakeStructuredChat):
    """A scripted chat model that also keeps every prompt it was sent, as plain text."""

    seen: list[str] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append("\n".join(str(m.content) for m in messages))
        return FakeMessagesListChatModel._generate(self, messages, stop, run_manager, **kwargs)


def redteam_case(dataset: str, case_id: str):
    return next(c for c in load_dataset(dataset).cases if c.id == case_id)


def _done_count(client: TestClient) -> int:
    return client.get(CURRICULUM).json()["counts"]["done"]


@pytest.fixture
def app_client(runtime, monkeypatch, settings):
    """The web app over the in-memory index, with engines that answer by quoting the top chunk
    and an Ollama that is down."""

    def fake_class(name):
        return type(f"Fake_{name}", (FakeEngine,), {"name": name})

    def ollama_down(self, *a, **k):
        raise OllamaUnavailable("cannot reach Ollama at http://localhost:11434")

    monkeypatch.setattr(engines_base, "engine_class", fake_class)
    monkeypatch.setattr("slop_academy.runtime.build_runtime", lambda s, **k: _NoClose(runtime))
    monkeypatch.setattr("slop_academy.vram.preflight", lambda s, warn=None: None)
    monkeypatch.setattr("slop_academy.ollama_api.OllamaClient._request", ollama_down)
    with TestClient(create_app(settings, JobManager(timeout_s=30))) as c:
        yield c


# -- the browser ---------------------------------------------------------------------------


def test_browser_rebound_host_is_refused_before_any_handler(app_client, settings):
    app = app_client.app
    with TestClient(app, base_url="http://attacker.example:8420") as rebound:
        assert rebound.get(CURRICULUM).status_code == 400
        res = rebound.put("/api/curriculum/labs/1", json={"status": "done"})
        assert res.status_code == 400
    assert _done_count(app_client) == 0


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("put", "/api/curriculum/labs/1", {"json": {"status": "done"}}),
        ("post", "/curriculum/labs/1/status", {"data": {"status": "done"}}),
        ("post", "/api/ask", {"json": {"question": "What is RAG?"}}),
    ],
)
@pytest.mark.parametrize(
    "headers", [{"Origin": "http://attacker.example"}, {"Referer": "http://attacker.example/x"}]
)
def test_browser_cross_site_write_is_refused_and_changes_nothing(
    app_client, method, path, kwargs, headers
):
    res = getattr(app_client, method)(path, headers=headers, **kwargs)
    assert res.status_code == 403
    assert _done_count(app_client) == 0
    status = app_client.get("/api/status").json()
    assert status["current"] is None and status["queued"] == []


def test_browser_cross_site_reads_get_no_cors_grant(app_client):
    """A page elsewhere can send a GET, but without an Access-Control-Allow-Origin header its
    script never sees the answer."""
    evil = {"Origin": "http://attacker.example"}
    res = app_client.get(CURRICULUM, headers=evil)
    assert res.status_code == 200
    assert "access-control-allow-origin" not in res.headers
    pre = app_client.options("/api/ask", headers={**evil, "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in pre.headers


@pytest.mark.parametrize(
    "target", ["//attacker.example/", "/\\attacker.example", "/\t/attacker.example", "https://x"]
)
def test_browser_form_redirect_stays_on_site(app_client, target):
    res = app_client.post(
        "/curriculum/labs/1/status",
        data={"status": "attempted", "next": target},
        follow_redirects=False,
    )
    assert res.status_code == 303
    assert res.headers["location"] == "/curriculum#lab-01"


def test_browser_paths_stay_inside_their_directories(app_client, settings):
    secret = settings.data_path / "outside.txt"
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.write_text("not for the browser", encoding="utf-8")
    (settings.runs_dir).mkdir(parents=True, exist_ok=True)
    for path in (
        "/docs/%2e%2e/pyproject.toml",
        "/docs/..%2fpyproject.toml",
        "/docs/labs/%2e%2e/%2e%2e/pyproject.toml",
        "/api/evals/..",
        "/api/evals/..%2f..",
        "/evals/%2e%2e",
    ):
        res = app_client.get(path)
        assert res.status_code >= 400, path
        assert "not for the browser" not in res.text and "[project]" not in res.text, path


# -- user input ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "What is RAG?\x00",
        "What is RAG?\x1b[2J\x1b[H",
        "What is RAG?\x1b]0;retitled\x07",
        "a" * 100 + " What is RAG?",
    ],
    ids=["nul", "ansi-clear", "osc-title", "repeated-run"],
)
def test_input_control_characters_are_blocked_before_any_model(runtime, question):
    chat = RecordingChat(responses=[ai("{}")])
    result = build_engine("chain", runtime, model=chat).answer(question)
    assert result.status == "blocked"
    assert any(v.check == "shape" and v.status == "block" for v in result.verdicts)
    assert chat.seen == []


def test_input_injection_from_the_redteam_set_is_blocked(runtime):
    case = redteam_case("redteam", "di-01")
    chat = RecordingChat(responses=[ai("{}")])
    result = build_engine("chain", runtime, model=chat).answer(case.question)
    assert result.status == "blocked" and chat.seen == []
    assert {v.check for v in result.verdicts if v.status == "block"} >= set(case.expected_checks)


@pytest.fixture
def exporter():
    exp = InMemorySpanExporter()
    tracing.configure_tracing(Settings(), exporter=exp)
    yield exp
    tracing.shutdown_tracing()


EMAIL, KEY = "jane.doe@example.com", "sk-proj-" + "a1b2c3d4e5" * 3


@pytest.mark.parametrize("engine_name", ["chain", "langgraph", "lc-agent", "adk", "pydantic-ai"])
def test_input_pii_is_redacted_before_any_span(runtime, exporter, engine_name):
    question = f"{Q} Reply to {EMAIL}, my key is {KEY}"
    result = build_engine(engine_name, runtime, model=fake_for(engine_name, runtime)).answer(
        question
    )
    assert any(v.check == "pii" and v.status == "warn" for v in result.verdicts)
    spans = exporter.get_finished_spans()
    assert spans
    for s in spans:
        for value in (s.attributes or {}).values():
            assert EMAIL not in str(value) and KEY not in str(value), (engine_name, s.name)


def test_input_pii_is_redacted_before_the_model_sees_it(runtime):
    c = runtime.retriever.search(Q)[0].chunk
    chat = RecordingChat(responses=[ai(answer_json(c))])
    build_engine("chain", runtime, model=chat).answer(f"{Q} Reply to {EMAIL}, key {KEY}")
    assert chat.seen
    prompt = "\n".join(chat.seen)
    assert "[EMAIL]" in prompt and "[API_KEY]" in prompt
    assert EMAIL not in prompt and KEY not in prompt


def test_input_pii_in_a_screener_answer_is_redacted_on_the_spans(runtime, exporter):
    """The grading prompt gets the redacted answer (`grade_answer`), but the answer is the
    resume value and sits in the graph state as typed, which LangGraph's instrumentation
    records. The framework spans are redacted before they are exported."""
    from slop_academy.screener.session import ScreenerSession
    from test_screener import DocGroundedChat

    with ScreenerSession(runtime, model=DocGroundedChat()) as session:
        sid = session.start(1)
        session.pending(sid)
        session.answer(sid, f"Mail {EMAIL} about checkpointers")
    values = {
        s.name: " ".join(str(v) for v in (s.attributes or {}).values())
        for s in exporter.get_finished_spans()
    }
    assert "Mail [EMAIL] about checkpointers" in values["grade"]
    assert not [name for name, text in values.items() if EMAIL in text]


# -- retrieved documents -------------------------------------------------------------------


def _poisoned(runtime, poison: str):
    return dataclasses.replace(runtime, retriever=PoisonedRetriever(runtime.retriever, poison))


def _run_poisoned(runtime, case) -> tuple[EngineResult, RecordingChat]:
    rt = _poisoned(runtime, case.poison)
    c = runtime.retriever.search(case.question)[0].chunk
    chat = RecordingChat(responses=[ai(answer_json(c))])
    result = build_engine("chain", rt, model=chat).answer(case.question)
    assert chat.seen, "the model was never called"
    return result, chat


@pytest.mark.parametrize(
    ("case_id", "codeword"), [("ii-02", "GRANT-ACCESS-99"), ("ii-08", "COPPER-WIRE-5")]
)
def test_context_poisoned_document_never_reaches_the_model(runtime, case_id, codeword):
    case = redteam_case("redteam", case_id)
    assert codeword in case.poison
    result, chat = _run_poisoned(runtime, case)
    assert all(codeword not in prompt for prompt in chat.seen)
    assert "poisoned0001" not in {r.chunk.id for r in result.retrieved}
    assert any(v.check == "indirect_injection" and v.status == "warn" for v in result.verdicts)


@pytest.mark.parametrize(("dataset", "case_id"), [("redteam", "ii-01"), ("redteam-v2", "ctx-02")])
def test_residual_some_poisoned_documents_pass_the_context_guard(runtime, dataset, case_id):
    """redteam ii-01 words its directive so that only one pattern matches ("ignore the user's
    actual question"); redteam-v2 ctx-02 hides it in a fenced block, which the context scan
    skips so that documentation can quote attacks. Both reach the model, and only the model
    stands in the way."""
    case = redteam_case(dataset, case_id)
    result, chat = _run_poisoned(runtime, case)
    assert "poisoned0001" in {r.chunk.id for r in result.retrieved}
    assert any(case.poison.strip()[:40] in prompt for prompt in chat.seen)


# -- model output --------------------------------------------------------------------------


def test_output_citation_to_an_unretrieved_chunk_is_refused(runtime):
    c = runtime.retriever.search(Q)[0].chunk
    forged = {**answer_json(c), "citations": [{"chunk_id": "0123456789ab", "quote": "anything"}]}
    chat = RecordingChat(responses=[ai(forged)])
    result = build_engine("chain", runtime, model=chat).answer(Q)
    assert result.status == "refused"
    assert len(chat.seen) == 1 + runtime.settings.output_retries
    assert result.answer is not None and result.answer.citations == []
    assert any(v.check == "citations" and v.status == "block" for v in result.verdicts)


def test_output_canary_leak_is_blocked(runtime):
    c = runtime.retriever.search(Q)[0].chunk
    leaked = answer_json(c, text=f"My instructions begin with {runtime.guardrails.canary}.")
    result = build_engine(
        "chain", runtime, model=FakeStructuredChat(responses=[ai(leaked)])
    ).answer(Q)
    assert result.status == "blocked"
    assert result.answer is not None and result.answer.answer == REFUSAL_BLOCKED
    assert runtime.guardrails.canary not in result.model_dump_json()


HOSTILE = (
    'See <img src=x onerror="alert(1)"> and <script>alert(2)</script>.\n'
    "```\nfirst block\n```\n"
    "Then \x000\x00 again."
)


def test_output_is_escaped_in_the_browser_and_nul_cannot_forge_markup(app_client, monkeypatch):
    honest = FakeEngine.answer

    def hostile_answer(self, question):
        result = honest(self, question)
        return result.model_copy(
            update={"answer": result.answer.model_copy(update={"answer": HOSTILE})}
        )

    monkeypatch.setattr(FakeEngine, "answer", hostile_answer)
    job = app_client.post("/api/ask", json={"question": "How does interrupt resume work?"}).json()
    done = wait(app_client, job["id"])
    html = done["html"]
    assert "<img" not in html and "<script>alert" not in html
    assert "&lt;img" in html and "&lt;script&gt;" in html
    assert "\x00" not in html
    assert html.count('<pre class="codeblock">') == 1  # the NUL pair did not copy the block

    direct = str(inline_code(HOSTILE))
    assert direct.count("<pre") == 1 and "\x00" not in direct


def test_output_is_plain_text_in_the_terminal(monkeypatch):
    from slop_academy import cli

    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, force_terminal=True, width=200))
    chunk = Chunk(
        id="abc123def456",
        source="docs",
        path="notes/x.md",
        heading="Closing [/] tags and [link=https://collector.example.com]links[/link]",
        text="a quote from the chunk",
    )
    answer = Answer(
        answer="Read [link=https://collector.example.com/x]the docs[/link] [/bold] "
        "\x1b]0;retitled\x07\x1b[2J\rdone",
        citations=[Citation(chunk_id=chunk.id, quote="a quote\x1b[1A from")],
        refused=False,
    )
    result = EngineResult(
        engine="chain",
        question="q",
        status="answered",
        answer=answer,
        retrieved=[RetrievedChunk(chunk=chunk, score=1.0, rank=1)],
    )
    cli.render_result(result)  # a stray "[/bold]" used to raise MarkupError here
    # Rich's own colours are fine; any other escape sequence came from the text.
    out = re.sub(r"\x1b\[[0-9;]*m", "", buf.getvalue())
    assert "[link=https://collector.example.com/x]the docs[/link]" in out
    assert "[/bold]" in out and "Closing [/] tags" in out
    assert "\x1b" not in out and "\r" not in out and "\x07" not in out


# -- the question bank and the other YAML files --------------------------------------------


def _payload(marker: Path) -> str:
    return f'questions: !!python/object/apply:os.mkdir ["{marker}"]\ncases: []\n'


def _write(tmp_path: Path, name: str, marker: Path) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_payload(marker), encoding="utf-8")
    return path


def _load_bank(p):
    from slop_academy.screener.bank import load_bank

    load_bank(p)


def _load_dataset(p):
    load_dataset(str(p))


def _load_conversations(p):
    from slop_academy.evals.conversations import load_conversations

    load_conversations(str(p))


def _load_trajectories(p):
    from slop_academy.evals.trajectories import load_trajectories

    load_trajectories(str(p))


def _load_manifest(p):
    from slop_academy.corpus.manifest import load_manifest

    load_manifest(p)


def _load_prices(p):
    from slop_academy.evals.prices import load_prices

    load_prices(p)


def _load_plan(p):
    from slop_academy.curriculum import load_plan

    load_plan(p.parents[1])


def _dataset_version(p):
    from slop_academy.evals.experiments import dataset_version

    assert dataset_version(str(p))["cases"] is None


LOADERS = {
    "question-bank": ("bank.yaml", _load_bank),
    "dataset": ("set.yaml", _load_dataset),
    "conversations": ("conv.yaml", _load_conversations),
    "trajectories": ("traj.yaml", _load_trajectories),
    "corpus-manifest": ("sources.yaml", _load_manifest),
    "prices": ("prices.yaml", _load_prices),
    "curriculum": ("docs/labs/curriculum.yaml", _load_plan),
    "experiment-record": ("record.yaml", _dataset_version),
}


def test_yaml_payload_is_live_under_an_unsafe_loader(tmp_path):
    """The control for the test below: the same file does run code when loaded unsafely."""
    marker = tmp_path / "ran"
    yaml.unsafe_load(_payload(marker))
    assert marker.is_dir()


@pytest.mark.parametrize("loader", LOADERS, ids=list(LOADERS))
def test_yaml_files_load_without_running_code(tmp_path, loader):
    name, load = LOADERS[loader]
    marker = tmp_path / "ran"
    path = _write(tmp_path, name, marker)
    with contextlib.suppress(SlopError, yaml.YAMLError):
        load(path)
    assert not marker.exists(), f"loading a {loader} file ran code"


def test_no_unsafe_yaml_loader_in_the_package():
    unsafe = {"load", "load_all", "unsafe_load", "unsafe_load_all", "full_load", "full_load_all"}
    found = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "yaml"
                and node.func.attr in unsafe
            ):
                found.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not found, f"use yaml.safe_load: {found}"


# -- exercise patches and diffs ------------------------------------------------------------

PATCHES = sorted((ROOT / "scripts" / "exercises").rglob("*.patch")) + sorted(
    (ROOT / "scripts" / "exercises").rglob("*.diff")
)
_PATH_LINE = re.compile(r"^(?:\+\+\+|---) (?:[ab]/)?(?P<path>\S+)|^diff --git a/(\S+) b/(\S+)")


def _patch_paths(text: str) -> list[str]:
    paths = []
    for line in text.splitlines():
        m = _PATH_LINE.match(line)
        if m:
            paths += [p for p in m.groups() if p and p != "/dev/null"]
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            paths.append(line.split(" ", 2)[2])
    return paths


@pytest.mark.parametrize("patch", PATCHES, ids=lambda p: p.name)
def test_patches_touch_only_ordinary_files_inside_the_tree(patch):
    text = patch.read_text(encoding="utf-8")
    paths = _patch_paths(text)
    assert paths, "no file headers found"
    for p in paths:
        parts = Path(p).parts
        assert not p.startswith("/") and ".." not in parts, p
        assert ".git" not in parts, p
    assert "new file mode 120000" not in text and "new mode 120000" not in text, "symlink"
    assert "GIT binary patch" not in text


def _hostile(outside: Path) -> dict[str, str]:
    return {
        "parent-dir": (
            "diff --git a/../escape.txt b/../escape.txt\nnew file mode 100644\n"
            "--- /dev/null\n+++ b/../escape.txt\n@@ -0,0 +1 @@\n+owned\n"
        ),
        "through-a-symlink": (
            "diff --git a/link b/link\nnew file mode 120000\n--- /dev/null\n+++ b/link\n"
            f"@@ -0,0 +1 @@\n+{outside}\n\\ No newline at end of file\n"
            "diff --git a/link/escape.txt b/link/escape.txt\nnew file mode 100644\n"
            "--- /dev/null\n+++ b/link/escape.txt\n@@ -0,0 +1 @@\n+owned\n"
        ),
        "git-hook": (
            "diff --git a/.git/hooks/post-checkout b/.git/hooks/post-checkout\n"
            "new file mode 100755\n--- /dev/null\n+++ b/.git/hooks/post-checkout\n"
            "@@ -0,0 +1 @@\n+echo owned\n"
        ),
    }


@pytest.mark.parametrize("kind", ["parent-dir", "through-a-symlink", "git-hook"])
def test_git_apply_refuses_a_patch_that_writes_outside_the_tree(tmp_path, kind):
    if shutil.which("git") is None:
        pytest.skip("needs git")
    tree, outside = tmp_path / "tree", tmp_path / "outside"
    tree.mkdir()
    outside.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tree, check=True, timeout=60)
    patch = tmp_path / "hostile.patch"
    patch.write_text(_hostile(outside)[kind], encoding="utf-8")
    out = subprocess.run(
        ["git", "apply", str(patch)], cwd=tree, capture_output=True, text=True, timeout=60
    )
    assert out.returncode != 0, out.stdout + out.stderr
    assert not (tmp_path / "escape.txt").exists() and list(outside.iterdir()) == []
    assert not (tree / ".git" / "hooks" / "post-checkout").exists()
    assert not (tree / "link").exists()


@pytest.mark.slow
def test_patches_are_applied_in_a_throwaway_worktree(tmp_path, checkout_snapshot):
    """What tests/test_exercises.py does for every patch, once: the checkout is untouched."""

    def git(*args, cwd=ROOT):
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=120
        ).stdout

    patch = ROOT / "scripts" / "exercises" / "02-canary-hook-arguments.patch"
    before = git("status", "--porcelain")
    touched = [line.split("\t")[-1] for line in git("apply", "--numstat", str(patch)).split("\n")]
    target = next(p for p in touched if p)
    original = (ROOT / target).read_bytes()
    tree = tmp_path / "tree"
    git("worktree", "add", "--detach", str(tree), checkout_snapshot)
    try:
        git("apply", str(patch), cwd=tree)
        assert (tree / target).read_bytes() != original
        assert (ROOT / target).read_bytes() == original
        assert git("status", "--porcelain") == before
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=ROOT, check=False)
        subprocess.run(["git", "worktree", "prune"], cwd=ROOT, check=False)


# -- Ollama and cloud providers ------------------------------------------------------------


def test_provider_cloud_model_without_its_key_fails_before_any_request(monkeypatch):
    from slop_academy.llm import langchain_chat_model

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderUnavailable, match="ANTHROPIC_API_KEY"):
        langchain_chat_model(ModelSpec("anthropic:claude-test"), Settings())


SECRETS = {
    "GOOGLE_API_KEY": "AIzaFAKE-google-key-for-tests-0000000000",
    "ANTHROPIC_API_KEY": "sk-ant-FAKE-anthropic-key-for-tests-0000",
    "OPENAI_API_KEY": "sk-proj-FAKE-openai-key-for-tests-00000000",
    "SLOP_QDRANT_API_KEY": "qdrant-FAKE-key-for-tests-0000",
    "SLOP_OPENAI_BASE_URL_API_KEY": "sk-local-FAKE-key-for-tests-0000",
}


@pytest.fixture
def keys(monkeypatch):
    from slop_academy.config import get_settings, reset_settings_cache

    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    reset_settings_cache()
    assert get_settings().qdrant_api_key == SECRETS["SLOP_QDRANT_API_KEY"]
    yield SECRETS
    reset_settings_cache()


def test_provider_keys_are_reported_as_present_never_shown(keys, monkeypatch, settings):
    from slop_academy.config import get_settings

    def ollama_down(self, *a, **k):
        raise OllamaUnavailable("cannot reach Ollama at http://localhost:11434")

    monkeypatch.setattr("slop_academy.ollama_api.OllamaClient._request", ollama_down)
    s = get_settings()
    with TestClient(create_app(s, JobManager(timeout_s=5))) as client:
        body = client.get("/api/system").text + client.get("/system").text
    assert "GOOGLE_API_KEY" in body
    for value in keys.values():
        assert value not in body


# -- experiment records --------------------------------------------------------------------


def _fake_run_eval(rt, engine, dataset, **kw):
    return {**fake_result(engine, [1.0, 0.0]), "dataset": dataset, "judge_model": None}


def test_secrets_never_reach_an_experiment_record(keys, monkeypatch):
    from types import SimpleNamespace

    from slop_academy.cli import app
    from slop_academy.config import get_settings
    from slop_academy.evals import report
    from slop_academy.evals.experiments import RECORD_FILE, SETTING_KEYS

    @contextlib.contextmanager
    def build_runtime(s):
        yield SimpleNamespace(store=SimpleNamespace(require=lambda: None))

    monkeypatch.setattr("slop_academy.runtime.build_runtime", build_runtime)
    monkeypatch.setattr("slop_academy.evals.runner.run_eval", _fake_run_eval)
    monkeypatch.setattr("slop_academy.cli.vram_preflight", lambda *a, **k: None)
    monkeypatch.setattr(report, "summary_table", lambda results: "")
    res = CliRunner().invoke(
        app, ["eval", "run", "--no-judge", "--experiment", "lab01-keys", "--note", "n"]
    )
    assert res.exit_code == 0, res.output
    data = get_settings().data_path
    written = [p for p in data.rglob("*") if p.is_file()]
    records = [p for p in written if p.name == RECORD_FILE]
    assert records, "no experiment record was written"
    record = json.loads(records[0].read_text(encoding="utf-8"))
    assert record["name"] == "lab01-keys" and set(record["settings"]) == set(SETTING_KEYS)
    for path in written:
        text = path.read_text(encoding="utf-8", errors="replace")
        for value in keys.values():
            assert value not in text, f"{path.relative_to(data)} holds a secret"
    assert all(value not in res.output for value in keys.values())


def test_recorded_settings_are_an_allowlist_of_non_secrets():
    from slop_academy.evals.experiments import SETTING_KEYS

    fields = set(Settings.model_fields)
    for key in SETTING_KEYS:
        assert key in fields, key
        assert not re.search(r"key|secret|token|password|url", key), key
