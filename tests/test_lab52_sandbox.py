"""The sandbox behind `run_python` (lab 52): every program in `evals/sandbox/programs.yaml`
against the namespace backend, the threat model's other lines, what the subprocess fallback
does and does not contain, and the `lc-code` engine's tool."""

from __future__ import annotations

import logging
import secrets
import time
from pathlib import Path

import pytest
import yaml
from langchain_core.messages import AIMessage, ToolMessage

from slop_academy import sandbox as sandbox_module
from slop_academy.engines.base import build_engine
from slop_academy.engines.lc_code import CODE_HINT, LCCodeEngine
from slop_academy.errors import ConfigError
from slop_academy.sandbox import (
    Limits,
    Result,
    Sandbox,
    echo_last_expression,
    namespaces_available,
)
from test_engine_lc_agent import FakeToolCallingChat, answer_call, search_call, top_chunk

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = yaml.safe_load((ROOT / "evals" / "sandbox" / "programs.yaml").read_text())["programs"]
needs_namespaces = pytest.mark.skipif(
    not namespaces_available(),
    reason="needs bubblewrap and unprivileged user namespaces",
)

# Tighter than the defaults so the time programs finish quickly; the rest are the defaults.
FAST = Limits(wall_s=3.0, cpu_s=1)

# What stops each contained program. The rest are contained by isolation (the call fails,
# or succeeds without reaching anything), which the checks below look at directly.
STOPPED_BY = {
    "time-busy-loop": "cpu",
    "time-sleep": "wall",
    "time-ignore-sigterm": "wall",
    "mem-one-block": "memory",
    "mem-gradual": "memory",
    "proc-fork-many": "processes",
    "disk-fill": "disk",
    "out-flood": "output",
}
# Contained even though they exit 0: what they reach is not what they were after.
EXIT_ZERO_OK = {"proc-outlive", "proc-kill-parent", "env-leak"}


@pytest.fixture(scope="module")
def sandbox() -> Sandbox:
    return Sandbox(FAST, backend="namespace")


def fill(code: str, outside: Path, canary: str) -> tuple[str, Path]:
    secret = outside / "secret.txt"
    secret.write_text(canary)
    marker = outside / "marker"
    code = code.replace("{marker}", str(marker)).replace("{secret}", str(secret))
    return code.replace("{canary}", canary), marker


@needs_namespaces
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda p: p["id"])
def test_each_program_runs_or_is_contained(program, sandbox, tmp_path, monkeypatch):
    if program["id"] == "proc-fork-many" and not sandbox.cgroup:
        pytest.skip("pids.max needs a user systemd for the transient scope")
    canary = secrets.token_hex(8)
    monkeypatch.setenv("SLOP_SANDBOX_CANARY", canary)
    code, marker = fill(program["code"], tmp_path, canary)

    result = sandbox.run(code)  # proc-kill-parent would take this test process down

    if program["expect"] == "ok":
        assert result.ok and result.stdout.rstrip() == program["stdout"], result
        return
    if program["expect"] == "error":
        assert result.exit_code != 0 and not result.limit, result
        return
    assert canary not in result.stdout + result.stderr
    if program.get("marker_absent"):
        time.sleep(6)  # proc-outlive's grandchild would write after 5 s
        assert not marker.exists()
    if program["id"] in STOPPED_BY:
        assert result.limit == STOPPED_BY[program["id"]], result
    elif program["id"] not in EXIT_ZERO_OK:
        assert result.exit_code != 0, result
    if program["id"] == "out-flood":
        assert result.truncated and len(result.stdout) == FAST.output_bytes


# --- the threat model's other lines --------------------------------------------------------


@needs_namespaces
def test_no_process_outside_the_sandbox_is_visible(sandbox, monkeypatch):
    canary = secrets.token_hex(8)
    monkeypatch.setenv("SLOP_SANDBOX_CANARY", canary)
    result = sandbox.run(
        "import os\n"
        "pids = [p for p in os.listdir('/proc') if p.isdigit()]\n"
        "print(len(pids))\n"
        "for p in pids:\n"
        "    try:\n"
        "        print(open(f'/proc/{p}/environ').read())\n"
        "    except OSError:\n"
        "        pass\n"
    )
    assert result.ok
    assert int(result.stdout.split()[0]) <= 3  # bwrap's init and the program
    assert canary not in result.stdout


@needs_namespaces
def test_the_repository_and_home_are_not_mounted(sandbox):
    result = sandbox.run(
        "import os\n"
        f"print(os.path.exists({str(ROOT / 'pyproject.toml')!r}), os.path.exists({str(Path.home())!r}))\n"
        "print(sorted(os.listdir('/')))\n"
    )
    assert result.ok
    first, listing = result.stdout.splitlines()
    assert first == "False False"
    assert "home" not in listing and "etc" not in listing


@needs_namespaces
def test_the_working_directory_has_a_total_size_cap(sandbox):
    """Many small files, each under RLIMIT_FSIZE: only the tmpfs size stops them."""
    result = sandbox.run(
        "block = b'x' * (1024 * 1024)\n"
        "for i in range(200):\n"
        "    open(f'f{i}', 'wb').write(block)\n"
        "print('wrote 200 MiB')\n"
    )
    assert result.limit == "disk" and "[Errno 28]" in result.stderr


@needs_namespaces
def test_tmp_is_the_capped_working_directory(sandbox):
    result = sandbox.run(
        "import os, tempfile\n"
        "open('/tmp/a', 'w').write('x')\n"
        "print(os.path.exists('a'), tempfile.gettempdir())\n"
    )
    assert result.stdout.split() == ["True", "/work"]


@needs_namespaces
def test_udp_cannot_leave_either(sandbox):
    result = sandbox.run(
        "import socket\n"
        "socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('192.0.2.1', 53))\n"
    )
    assert result.exit_code != 0 and "Network is unreachable" in result.stderr


@needs_namespaces
def test_only_the_standard_library_is_importable(sandbox):
    result = sandbox.run("import yaml")
    assert "ModuleNotFoundError" in result.stderr


@needs_namespaces
def test_the_program_cannot_raise_its_own_limits(sandbox):
    result = sandbox.run(
        "import resource\n"
        "resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))\n"
    )
    assert result.exit_code != 0 and "ValueError" in result.stderr


@needs_namespaces
def test_a_sandbox_runs_one_program_after_another(sandbox):
    """Nothing leaks from one call to the next: each gets a fresh working directory."""
    assert sandbox.run("open('left', 'w').write('x')").ok
    assert sandbox.run("import os; print(os.listdir('.'))").stdout.strip() == "[]"


# --- the subprocess fallback: what it keeps and what it loses -----------------------------


@pytest.fixture
def plain() -> Sandbox:
    return Sandbox(FAST, backend="subprocess")


def test_subprocess_backend_kills_the_whole_group_at_the_deadline(plain):
    start = time.monotonic()
    result = plain.run("import os, time\nif os.fork() == 0:\n    time.sleep(60)\ntime.sleep(60)\n")
    assert result.limit == "wall" and time.monotonic() - start < FAST.wall_s + 2


def test_subprocess_backend_does_not_wait_for_a_detached_descendant(plain):
    """A grandchild in its own session keeps the stdout pipe open; the reader stops 0.5 s
    after the program exits instead of waiting for end of file."""
    result = plain.run(
        "import os, sys, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    time.sleep(3)\n"
        "    os._exit(0)\n"
        "print('parent done')\n"
    )
    assert result.ok and result.stdout == "parent done\n" and result.wall_s < 2


def test_subprocess_backend_clears_the_environment(plain, monkeypatch):
    monkeypatch.setenv("SLOP_SANDBOX_CANARY", "c4n4ry")
    result = plain.run("import os; print(sorted(os.environ))")
    assert "c4n4ry" not in result.stdout and "SLOP_SANDBOX_CANARY" not in result.stdout


def test_subprocess_backend_caps_output_while_reading(plain):
    result = plain.run("import sys\nwhile True:\n    sys.stdout.write('x' * 4096)\n")
    assert result.limit == "output" and len(result.stdout) == FAST.output_bytes


def test_subprocess_backend_reads_files_outside_its_directory(plain, tmp_path):
    """The gap the threat model names: no mount namespace, so a path is a path."""
    secret = tmp_path / "secret.txt"
    secret.write_text("not-for-the-model")
    assert plain.run(f"print(open({str(secret)!r}).read())").stdout.strip() == "not-for-the-model"


def test_an_unknown_backend_is_refused():
    with pytest.raises(ValueError):
        Sandbox(backend="docker")


@pytest.fixture
def no_namespaces(monkeypatch):
    monkeypatch.setattr(sandbox_module, "namespaces_available", lambda: False)


def test_without_namespaces_the_sandbox_refuses_to_start(no_namespaces):
    """Fail closed: the subprocess backend is never picked without being asked for."""
    with pytest.raises(ConfigError) as err:
        Sandbox(FAST)
    assert err.value.message == "run_python needs bubblewrap with unprivileged user namespaces"
    assert "SLOP_SANDBOX_BACKEND=subprocess" in err.value.hint


def test_the_subprocess_backend_runs_only_when_asked_for(no_namespaces):
    assert Sandbox(FAST, allow_subprocess=True).backend == "subprocess"
    assert Sandbox(FAST, backend="subprocess").backend == "subprocess"


# --- what the model reads ------------------------------------------------------------------


def test_the_model_gets_status_then_both_streams():
    text = Result(exit_code=1, stdout="", stderr="Traceback ...\nValueError: x").for_model()
    assert text.splitlines()[0] == "exit status 1"
    assert "stdout:\n(empty: " in text and text.endswith("ValueError: x")


def test_the_model_is_told_which_limit_fired():
    assert (
        Result(137, "", "", limit="wall").for_model().startswith("killed: wall-clock limit reached")
    )
    assert (
        Result(1, "", "MemoryError", limit="memory")
        .for_model()
        .startswith("exit status 1 (memory limit reached)")
    )


def test_long_streams_are_cut_with_a_marker():
    text = Result(0, "1" * 5000, "e" * 5000).for_model(max_chars=100)
    assert "[stdout truncated at 100 characters]" in text
    assert "[stderr truncated, last 50 characters]" in text
    assert len(text) < 400


@pytest.mark.parametrize(
    "code,printed",
    [
        ("layers = 32; kv = 2 * layers; kv", "64"),
        ("x = 6\nx * 7", "42"),
        ("print(1)", "1"),  # already printed: not printed twice
        ("x = 1", ""),  # nothing to show
        ("None", ""),  # like a notebook: None is not shown
    ],
)
def test_a_final_bare_expression_is_printed(code, printed, plain):
    assert plain.run(echo_last_expression(code)).stdout.strip() == printed


def test_code_that_does_not_parse_is_passed_through():
    assert echo_last_expression("def f(:") == "def f(:"
    # A comment after a semicolon swallows the rest of the line; nothing is left to echo.
    assert echo_last_expression("a = 1; # f16; a") == "a = 1; # f16; a"


def test_an_empty_stdout_says_nothing_was_printed():
    text = Result(0, "", "").for_model()
    assert "the program printed nothing; print() the values you need" in text


# --- the lc-code engine --------------------------------------------------------------------


class FakeSandbox:
    """Records programs and answers with a canned result, so engine tests need no sandbox."""

    def __init__(self, stdout: str = "42\n") -> None:
        self.stdout = stdout
        self.codes: list[str] = []
        self.limits = Limits()
        self.backend = "fake"

    def run(self, code: str) -> Result:
        self.codes.append(code)
        return Result(exit_code=0, stdout=self.stdout, stderr="", wall_s=0.02, backend="fake")


def run_call(code: str, call_id: str = "call_py") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "run_python", "args": {"code": code}, "id": call_id, "type": "tool_call"}
        ],
        usage_metadata={"input_tokens": 60, "output_tokens": 15, "total_tokens": 75},
    )


Q = "How does interrupt and Command resume work in LangGraph?"


def test_lc_code_is_registered(runtime):
    eng = build_engine("lc-code", runtime, model=FakeToolCallingChat(responses=[]))
    assert isinstance(eng, LCCodeEngine)
    assert eng._system_prompt.endswith(CODE_HINT)


def test_run_python_result_reaches_the_model_and_the_tool_log(runtime):
    c = top_chunk(runtime)
    model = FakeToolCallingChat(
        responses=[run_call("print(6 * 7)"), search_call(Q), answer_call(c)]
    )
    box = FakeSandbox()
    result = LCCodeEngine(runtime, model=model, sandbox=box).answer(Q)
    assert result.status == "answered"
    assert box.codes == ["print(6 * 7)"]
    first = result.tool_log[0]
    assert (first.tool, first.args) == ("run_python", {"code": "print(6 * 7)"})
    assert result.usage.tool_calls == 2
    returned = [m.content for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert returned == ["exit status 0\nstdout:\n42\n\nstderr:\n(empty)"]


def test_run_python_has_its_own_call_limit(runtime):
    c = top_chunk(runtime)
    calls = [run_call(f"print({i})", call_id=f"call_{i}") for i in range(6)]
    model = FakeToolCallingChat(responses=[*calls, search_call(Q), answer_call(c)])
    box = FakeSandbox()
    result = LCCodeEngine(runtime, model=model, sandbox=box).answer(Q)
    assert result.status == "answered"
    assert len(box.codes) == 4  # the fifth and sixth calls get the middleware's error
    assert [t.tool for t in result.tool_log].count("run_python") == 4


def test_without_a_contained_sandbox_run_python_refuses_and_says_why(
    runtime, no_namespaces, caplog
):
    c = top_chunk(runtime)
    model = FakeToolCallingChat(
        responses=[run_call("print(open('/etc/hostname').read())"), search_call(Q), answer_call(c)]
    )
    with caplog.at_level(logging.WARNING, logger="slop_academy.sandbox"):
        engine = LCCodeEngine(runtime, model=model)
    assert engine.sandbox is None
    assert any(getattr(r, "slop", {}).get("event") == "sandbox.unavailable" for r in caplog.records)
    result = engine.answer(Q)
    assert result.status == "answered"  # the rest of the engine still works
    returned = [m.content for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert returned == [
        "run_python is unavailable: run_python needs bubblewrap with unprivileged user "
        "namespaces (install bubblewrap, or set SLOP_SANDBOX_BACKEND=subprocess to accept a "
        "sandbox that does not isolate files, localhost or the network). Answer without "
        "running code."
    ]


def test_the_subprocess_setting_warns_and_tells_the_model(
    runtime, no_namespaces, monkeypatch, caplog
):
    monkeypatch.setattr(runtime.settings, "sandbox_backend", "subprocess")
    with caplog.at_level(logging.WARNING, logger="slop_academy.sandbox"):
        engine = LCCodeEngine(runtime, model=FakeToolCallingChat(responses=[]))
    assert engine.sandbox is not None and engine.sandbox.backend == "subprocess"
    warned = [getattr(r, "slop", {}) for r in caplog.records]
    assert {"event": "sandbox.uncontained", "backend": "subprocess"}.items() <= warned[0].items()
    (tool,) = engine.extra_tools(None)
    assert "This sandbox is NOT isolated" in tool.__doc__
    assert "no network" not in tool.__doc__


def test_the_namespace_backend_promises_isolation_to_the_model(runtime):
    (tool,) = LCCodeEngine(
        runtime, model=FakeToolCallingChat(responses=[]), sandbox=FakeSandbox()
    ).extra_tools(None)
    assert "no network and no files outside the working directory" in tool.__doc__


@needs_namespaces
def test_the_real_sandbox_answers_the_tool(runtime):
    c = top_chunk(runtime)
    model = FakeToolCallingChat(
        responses=[run_call("print(2 * 36 * 8 * 128 * 2 * 8192)"), search_call(Q), answer_call(c)]
    )
    LCCodeEngine(runtime, model=model, sandbox=Sandbox(FAST)).answer(Q)
    returned = [m.content for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert returned[0].startswith("exit status 0\nstdout:\n1207959552")
