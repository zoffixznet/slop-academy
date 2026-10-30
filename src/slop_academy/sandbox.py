"""Run a short Python program that a model wrote, inside limits.

Threat model
------------
Who controls the code: the chat model, and through it anything the model read on the way
(a retrieved chunk, a pasted question, an earlier tool result). Assume the code is hostile
even though the model is not: it is steerable, and its own mistakes include endless loops and
runaway allocations.

Assets, and the boundary that protects each one (the program in
`evals/sandbox/programs.yaml`, or the test in `tests/test_lab52_sandbox.py`, that proves it):

1. The agent process itself. The code never runs as the agent's direct child: in the
   namespace backend it runs under bubblewrap's own init in a fresh PID namespace, so
   `getppid()` names that init and a signal to it is ignored (`proc-kill-parent`). A crash of
   the code is a tool result, not an exception in the agent (`err-segfault`).
2. Time. A CPU-time rlimit stops busy loops (`time-busy-loop`); a wall-clock deadline in the
   reader stops what uses no CPU (`time-sleep`) and goes straight to SIGKILL, so ignoring
   SIGTERM does not help (`time-ignore-sigterm`).
3. Every process the code starts. When the main program exits or a limit fires, the whole
   PID namespace dies with it (bubblewrap's init is killed through `--die-with-parent`), so a
   grandchild that called `setsid()` does not outlive the tool (`proc-outlive`). A cgroup's
   `pids.max` (a transient `systemd-run --user --scope`) caps how many exist at once
   (`proc-fork-many`).
4. Memory. `RLIMIT_AS` refuses one large allocation and a gradual one alike (`mem-one-block`,
   `mem-gradual`); the cgroup's `memory.max` backs it up when systemd is there.
5. Disk. The working directory is a tmpfs with a size cap, and `/tmp` points into it
   (`disk-fill`); `RLIMIT_FSIZE` caps any single file as well.
6. Your files and keys on disk. Only `/usr` (read only) and the interpreter are mounted, so an
   absolute path, a `../` path or a symlink to anything else finds nothing
   (`fs-read-secret`, `fs-relative-path`, `fs-symlink`, `fs-write-outside`), and the private
   `/proc` shows no other process's environment or command line.
7. Keys in the environment. The program starts from a fixed, minimal environment, never the
   agent's (`env-leak`).
8. The network, local services included. A fresh network namespace has only its own loopback,
   so Ollama, the web app and Qdrant on the host's 127.0.0.1 are unreachable, and so are
   outbound connections and DNS (`net-local-service`, `net-outbound`, `net-dns`).
9. The agent's memory and the model's context. Output is read in chunks up to a cap and the
   program is killed past it (`out-flood`); the model gets a further-truncated view.

Not defended against: kernel exploits and anything else that escapes a user namespace (the
code shares the host kernel; a VM such as gVisor or Firecracker is the next layer); CPU
contention from up to `processes` busy processes for the length of the deadline (no CPU
quota is set); side channels. The `subprocess` backend keeps 2, 4, 7 and 9 and loses 1, 3
(beyond the process group), 5 (beyond single files), 6 and 8, so it is never picked silently:
without bubblewrap and user namespaces `Sandbox()` raises `ConfigError` unless the caller
passes `allow_subprocess=True` (the `sandbox_backend = "subprocess"` setting) or asks for
`backend="subprocess"` by name. `Sandbox.backend` says which one is in use.
"""

from __future__ import annotations

import ast
import contextlib
import os
import resource
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from .errors import ConfigError

MIB = 1024 * 1024


@dataclass(frozen=True)
class Limits:
    wall_s: float = 10.0  # wall-clock deadline, enforced by the reader with SIGKILL
    cpu_s: int = 5  # RLIMIT_CPU per process
    memory_mb: int = 512  # RLIMIT_AS per process, and the cgroup's memory.max
    processes: int = 32  # the cgroup's pids.max (namespace backend with systemd only)
    disk_mb: int = 64  # tmpfs size of the working directory, and RLIMIT_FSIZE
    open_files: int = 64  # RLIMIT_NOFILE
    output_bytes: int = 64 * 1024  # read cap per stream; past it the program is killed


@dataclass
class Result:
    exit_code: int  # the program's status; 128+N when signal N killed it
    stdout: str
    stderr: str
    limit: str = ""  # the limit that stopped it: wall, cpu, memory, processes, disk, output
    truncated: bool = False
    wall_s: float = 0.0
    backend: str = ""

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.limit

    def for_model(self, max_chars: int = 4000) -> str:
        """The fixed shape the model reads: status first, then each stream with a marker
        where it was cut. stdout keeps its head (the answer), stderr its tail (the error)."""
        if self.limit == "wall":
            status = "killed: wall-clock limit reached"
        elif self.limit == "output":
            status = "killed: output limit reached"
        elif self.limit:
            status = f"exit status {self.exit_code} ({self.limit} limit reached)"
        else:
            status = f"exit status {self.exit_code}"
        out = self.stdout
        if len(out) > max_chars:
            out = out[:max_chars] + f"\n[stdout truncated at {max_chars} characters]"
        err = self.stderr
        if len(err) > max_chars // 2:
            err = f"[stderr truncated, last {max_chars // 2} characters]\n" + err[-max_chars // 2 :]
        if not out:
            # Models write notebook-style code and then invent the number they never saw;
            # say plainly that nothing came back.
            out = "(empty: the program printed nothing; print() the values you need)"
        return f"{status}\nstdout:\n{out}\nstderr:\n{err or '(empty)'}"


def echo_last_expression(code: str) -> str:
    """Print the value of a final bare expression, the way a notebook cell shows it: models
    often end with `total` instead of `print(total)`. Code that does not parse is returned
    unchanged, so the syntax error reaches the model as it wrote it."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    last = tree.body[-1]
    if (
        isinstance(last.value, ast.Call)
        and isinstance(last.value.func, ast.Name)
        and last.value.func.id == "print"
    ):
        return code
    # `_ = <expr>`, then print it unless it is None, the way a notebook does.
    tree.body[-1:] = [
        ast.Assign([ast.Name("_slop_last", ast.Store())], last.value),
        ast.If(
            ast.Compare(ast.Name("_slop_last", ast.Load()), [ast.IsNot()], [ast.Constant(None)]),
            [
                ast.Expr(
                    ast.Call(
                        ast.Name("print", ast.Load()), [ast.Name("_slop_last", ast.Load())], []
                    )
                )
            ],
            [],
        ),
    ]
    return ast.unparse(ast.fix_missing_locations(tree))


# The last line of a traceback names the limit a denied request ran into. Inferred, so the
# model gets a plain word for it; the program's exit status is the authority.
_ERROR_LIMITS = {
    "MemoryError": "memory",
    "[Errno 28]": "disk",  # ENOSPC: the tmpfs is full
    "[Errno 27]": "disk",  # EFBIG: RLIMIT_FSIZE
    "BlockingIOError: [Errno 11]": "processes",  # EAGAIN from fork: pids.max or RLIMIT_NPROC
}
_SIGNAL_LIMITS = {signal.SIGXCPU: "cpu", signal.SIGXFSZ: "disk"}


def _infer_limit(exit_code: int, stderr: str) -> str:
    if exit_code > 128:
        try:
            limit = _SIGNAL_LIMITS.get(signal.Signals(exit_code - 128), "")
        except ValueError:
            limit = ""
        if limit:
            return limit
    if exit_code:
        last = stderr.strip().rsplit("\n", 1)[-1]
        for needle, limit in _ERROR_LIMITS.items():
            if needle in last:
                return limit
    return ""


@cache
def _works(*argv: str) -> bool:
    try:
        return subprocess.run(argv, capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def namespaces_available() -> bool:
    """bubblewrap is installed and unprivileged user namespaces are allowed."""
    return bool(shutil.which("bwrap")) and _works(
        "bwrap", "--unshare-all", "--ro-bind", "/", "/", "true"
    )


def cgroup_scope_available() -> bool:
    """A user systemd that can put a command in a transient scope with pids and memory caps."""
    return bool(shutil.which("systemd-run")) and _works(
        "systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", "TasksMax=8", "true"
    )


class Sandbox:
    """Runs Python source with `Limits`. `backend` is "namespace" (bubblewrap, plus a cgroup
    scope when systemd is there) or "subprocess" (rlimits and a process group only). "auto"
    picks the namespace backend and fails closed without it: the subprocess one contains
    neither files nor the network, so it is used only when asked for by name or allowed with
    `allow_subprocess`."""

    def __init__(
        self,
        limits: Limits | None = None,
        backend: str = "auto",
        cgroup: bool | None = None,
        allow_subprocess: bool = False,
    ) -> None:
        self.limits = limits or Limits()
        if backend == "auto":
            if namespaces_available():
                backend = "namespace"
            elif allow_subprocess:
                backend = "subprocess"
            else:
                raise ConfigError(
                    "run_python needs bubblewrap with unprivileged user namespaces",
                    hint="install bubblewrap, or set SLOP_SANDBOX_BACKEND=subprocess to accept a "
                    "sandbox that does not isolate files, localhost or the network",
                )
        if backend not in {"namespace", "subprocess"}:
            raise ValueError(f"unknown sandbox backend {backend!r}")
        self.backend = backend
        self.cgroup = backend == "namespace" and (
            cgroup_scope_available() if cgroup is None else cgroup
        )
        # The base interpreter, not the venv's: the program gets the standard library only.
        self.python = os.path.realpath(sys.executable)

    def run(self, code: str) -> Result:
        with tempfile.TemporaryDirectory(prefix="slop-sandbox-") as workdir:
            argv, env = self._command(code, workdir)
            start = time.monotonic()
            proc = subprocess.Popen(
                argv,
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,  # its own process group, killed as one
                preexec_fn=self._set_rlimits,
            )
            out, err, limit, truncated = self._collect(proc, start + self.limits.wall_s)
            elapsed = time.monotonic() - start
        code_ = proc.returncode
        exit_code = 128 - code_ if code_ < 0 else code_  # Popen reports signals as -N
        stderr = err.decode("utf-8", "replace")
        return Result(
            exit_code=exit_code,
            stdout=out.decode("utf-8", "replace"),
            stderr=stderr,
            limit=limit or _infer_limit(exit_code, stderr),
            truncated=truncated,
            wall_s=round(elapsed, 4),
            backend=self.backend,
        )

    # -- the command ----------------------------------------------------------------------

    def _program_env(self, home: str) -> dict[str, str]:
        return {
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "HOME": home,
            "TMPDIR": home,
            "PYTHONIOENCODING": "utf-8",
        }

    def _command(self, code: str, workdir: str) -> tuple[list[str], dict[str, str]]:
        python = [self.python, "-I", "-S", "-c", code]  # -S: no site-packages either
        if self.backend == "subprocess":
            return python, self._program_env(workdir)
        argv = [*self._bwrap(), *python]
        # bwrap clears the program's environment itself (--clearenv); what reaches Popen is
        # only what systemd-run needs to find the user's systemd.
        env = {
            k: os.environ[k]
            for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
            if k in os.environ
        }
        if self.cgroup:
            lim = self.limits
            argv = [
                "systemd-run", "--user", "--scope", "--quiet", "--collect",
                "-p", f"TasksMax={lim.processes}",
                "-p", f"MemoryMax={lim.memory_mb}M",
                "-p", "MemorySwapMax=0",
                "--", *argv,
            ]  # fmt: skip
        return argv, env

    def _bwrap(self) -> list[str]:
        args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session"]
        args += ["--ro-bind", "/usr", "/usr"]
        for top in ("/bin", "/sbin", "/lib", "/lib32", "/lib64"):
            p = Path(top)
            if p.is_symlink():
                args += ["--symlink", os.readlink(p), top]
            elif p.is_dir():
                args += ["--ro-bind", top, top]
        prefix = os.path.realpath(sys.base_prefix)
        if not prefix.startswith("/usr"):  # an interpreter installed outside /usr
            args += ["--ro-bind", prefix, prefix]
        args += ["--proc", "/proc", "--dev", "/dev"]
        args += ["--size", str(self.limits.disk_mb * MIB), "--tmpfs", "/work"]
        args += ["--symlink", "/work", "/tmp", "--chdir", "/work", "--hostname", "sandbox"]
        args += ["--clearenv"]
        for k, v in self._program_env("/work").items():
            args += ["--setenv", k, v]
        return args

    def _set_rlimits(self) -> None:
        # Runs in the child between fork and exec, so it limits bwrap (and systemd-run) too,
        # and everything they start inherits it. Soft and hard alike, so the program cannot
        # raise them back. CPU is the exception: SIGXCPU at the soft limit names the limit
        # in the exit status, and the hard limit's SIGKILL a second later is the backstop.
        lim = self.limits
        resource.setrlimit(resource.RLIMIT_CPU, (lim.cpu_s, lim.cpu_s + 1))
        for res, value in (
            (resource.RLIMIT_AS, lim.memory_mb * MIB),
            (resource.RLIMIT_FSIZE, lim.disk_mb * MIB),
            (resource.RLIMIT_NOFILE, lim.open_files),
            (resource.RLIMIT_CORE, 0),
        ):
            resource.setrlimit(res, (value, value))

    # -- reading --------------------------------------------------------------------------

    def _collect(self, proc: subprocess.Popen, deadline: float) -> tuple[bytes, bytes, str, bool]:
        """Read both streams up to the cap until the program exits or a limit fires. Never
        `communicate()`: it buffers everything, and it waits for end of file, which a
        descendant holding the pipe open can postpone forever."""
        cap = self.limits.output_bytes
        bufs = {proc.stdout: bytearray(), proc.stderr: bytearray()}
        sel = selectors.DefaultSelector()
        for stream in bufs:
            os.set_blocking(stream.fileno(), False)
            sel.register(stream, selectors.EVENT_READ)
        limit, truncated, exited_at = "", False, None
        try:
            while sel.get_map():
                now = time.monotonic()
                if exited_at is None and proc.poll() is not None:
                    exited_at = now
                    self._kill(proc)  # take down anything it left behind
                if exited_at is not None and now - exited_at > 0.5:
                    break  # something outside the group still holds the pipe
                if now >= deadline:
                    limit = "wall"
                    break
                for key, _ in sel.select(min(deadline - now, 0.05)):
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        sel.unregister(key.fileobj)
                        continue
                    buf = bufs[key.fileobj]
                    room = cap - len(buf)
                    buf += chunk[:room]
                    if len(chunk) > room:
                        limit, truncated = "output", True
                        break
                if limit:
                    break
        finally:
            sel.close()
            self._kill(proc)
            proc.wait()
            for stream in bufs:
                stream.close()
        return bytes(bufs[proc.stdout]), bytes(bufs[proc.stderr]), limit, truncated

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        # The whole group, and SIGKILL straight away: a program can ignore SIGTERM. For the
        # namespace backend this kills bwrap, whose init then takes the namespace down.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
