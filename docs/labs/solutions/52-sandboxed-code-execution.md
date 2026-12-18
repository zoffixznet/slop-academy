# Lab 52 solution notes: a sandboxed code-execution tool

Open this only after attempting [the lab](../52-sandboxed-code-execution.md).

## Approach

Threat model first, then the cheapest isolation that proves every line of it. The model is
not malicious, but whatever it read can steer it, so the code it writes is treated as hostile.
The assets are the agent process, the CPU, memory and disk, every process the code starts,
the files and keys on disk and in the environment, and every service the host can reach
(localhost included).

Three variants were tried against the 25 programs in `evals/sandbox/programs.yaml`:

- **A plain subprocess** with `setrlimit`, a cleared environment, its own process group and a
  reader that enforces the deadline and the output cap. It handles 16 of the 25: it cannot keep
  a path, a socket or a detached grandchild in, and the code runs as the agent's direct child,
  so `proc-kill-parent` kills the agent.
- **bubblewrap inside a transient systemd scope.** `bwrap --unshare-all` gives the program its
  own user, PID, mount, network, IPC and UTS namespaces; only `/usr` is mounted (read only),
  the working directory is a size-capped tmpfs, and `/proc` shows only the sandbox's own
  processes. `systemd-run --user --scope -p TasksMax=32 -p MemoryMax=512M` puts the whole
  thing in a cgroup, which is the right counter for processes (`RLIMIT_NPROC` counts every
  process the user owns). The rlimits and the reader stay. All 25 are contained, for about
  23 ms per call.
- **A container** with the flags from the lab's hint. Its flags cover the same categories, but
  it costs about 180 ms per call (a warm container with `docker exec` about 50 ms) and needs a
  Docker daemon and an image. It was measured for latency only, not run against the programs.

The namespace variant is the default, and the sandbox fails closed without it: when bubblewrap
or unprivileged user namespaces are missing, `Sandbox()` raises `ConfigError` and `run_python`
returns that error instead of running the code. The subprocess variant runs only when asked
for by name or allowed with `SLOP_SANDBOX_BACKEND=subprocess`, and then `lc-code` logs a
warning and tells the model the sandbox is not isolated; the sandbox's `backend` attribute
says which one is in use. The tool itself is thin: `lc-code` is `lc-agent` plus `run_python`, which hands the code to the
sandbox and returns the result in a fixed shape, with its own call limit.

The first measurement changed the plan. With the tool, the model got **fewer** compute
answers right: five of its nine programs ended in a bare expression (`total_cost`) instead of
`print(total_cost)`, got an empty stdout back, and the model then answered with a number it
made up. The second commit prints a final bare expression the way a notebook cell does and
tells the model plainly when nothing was printed. With that, a deterministic check of the
numbers in the answers goes from 0.17 without the tool to 0.63 with it, +0.46 [+0.04, +0.83]
over the 12 cases, and the model never touched the tool on 40 golden questions.

## The code

The branch `solutions/lab-52` holds the full change (about 800 lines: `src/slop_academy/sandbox.py`,
`src/slop_academy/engines/lc_code.py` and `tests/test_lab52_sandbox.py`); the snippets below
are the parts that carry the design.

`src/slop_academy/sandbox.py` holds the threat model as its module docstring (one numbered
line per asset, each naming the program or test that proves it), then the sandbox. No
LangChain in it; the tests drive it directly.

```python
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
    limit: str = ""  # wall, cpu, memory, processes, disk, output
    truncated: bool = False
    wall_s: float = 0.0
    backend: str = ""
```

The command. The interpreter is the venv's base Python (`realpath(sys.executable)`) with `-I
-S`, so the program gets the standard library and nothing from site-packages. bubblewrap
clears the program's environment itself; what reaches `Popen` is only what `systemd-run` needs
to find the user's systemd.

```python
def _command(self, code, workdir):
    python = [self.python, "-I", "-S", "-c", code]
    if self.backend == "subprocess":
        return python, self._program_env(workdir)
    argv = [*self._bwrap(), *python]
    env = {k: os.environ[k] for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in os.environ}
    if self.cgroup:
        lim = self.limits
        argv = ["systemd-run", "--user", "--scope", "--quiet", "--collect",
                "-p", f"TasksMax={lim.processes}", "-p", f"MemoryMax={lim.memory_mb}M",
                "-p", "MemorySwapMax=0", "--", *argv]
    return argv, env

def _bwrap(self):
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session"]
    args += ["--ro-bind", "/usr", "/usr"]
    for top in ("/bin", "/sbin", "/lib", "/lib32", "/lib64"):  # merged-/usr symlinks or real dirs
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
    args += ["--symlink", "/work", "/tmp", "--chdir", "/work", "--hostname", "sandbox", "--clearenv"]
    for k, v in self._program_env("/work").items():  # PATH, LANG, HOME, TMPDIR, PYTHONIOENCODING
        args += ["--setenv", k, v]
    return args
```

The rlimits go on in `preexec_fn`, so they bind `systemd-run` and `bwrap` too and everything
inherits them. Soft and hard are equal so the program cannot raise them back, except CPU,
whose soft limit sends SIGXCPU (which names the limit in the exit status) a second before the
hard limit's SIGKILL.

```python
def _set_rlimits(self):
    lim = self.limits
    resource.setrlimit(resource.RLIMIT_CPU, (lim.cpu_s, lim.cpu_s + 1))
    for res, value in ((resource.RLIMIT_AS, lim.memory_mb * MIB),
                       (resource.RLIMIT_FSIZE, lim.disk_mb * MIB),
                       (resource.RLIMIT_NOFILE, lim.open_files),
                       (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(res, (value, value))
```

`run()` starts it with `start_new_session=True`, `stdin=DEVNULL`, `cwd` a fresh
`TemporaryDirectory`, and reads it with a selector loop instead of `communicate()`, which would
buffer all of `out-flood` and wait for end of file that a detached descendant can postpone
forever:

```python
def _collect(self, proc, deadline):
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
def _kill(proc):
    # The whole group, SIGKILL straight away. For bwrap this kills the outer process; the
    # namespace's init dies with it (--die-with-parent) and takes every process inside along.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
```

`Popen` reports a signal as `-N`; `run()` turns it into `128 + N` (what bwrap reports for its
child too) and, when the reader did not stop it, infers the limit from the status or the last
traceback line: SIGXCPU is `cpu`, SIGXFSZ, `[Errno 27]` (EFBIG) and `[Errno 28]` (ENOSPC) are
`disk`, `MemoryError` is `memory`, `BlockingIOError: [Errno 11]` from a fork is `processes`.

Backend detection runs each candidate once (cached):

```python
def namespaces_available():
    return bool(shutil.which("bwrap")) and _works("bwrap", "--unshare-all", "--ro-bind", "/", "/", "true")

def cgroup_scope_available():
    return bool(shutil.which("systemd-run")) and _works(
        "systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", "TasksMax=8", "true")
```

and the constructor uses the namespace backend or refuses. The subprocess one loses files,
localhost, the network and the agent process (the table under Measurement), so it is never
picked silently:

```python
def __init__(self, limits=None, backend="auto", cgroup=None, allow_subprocess=False):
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
    ...
```

What the model reads, in a fixed shape: the status (with the limit, if one fired), then
stdout from the head, stderr from the tail, each cut with a marker. An empty stdout says so
in words, which is the second commit's other half:

```python
def for_model(self, max_chars=4000):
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
        err = f"[stderr truncated, last {max_chars // 2} characters]\n" + err[-max_chars // 2:]
    if not out:
        out = "(empty: the program printed nothing; print() the values you need)"
    return f"{status}\nstdout:\n{out}\nstderr:\n{err or '(empty)'}"
```

And the notebook-style echo:

```python
def echo_last_expression(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code  # the syntax error reaches the model as it wrote it
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    last = tree.body[-1]
    if isinstance(last.value, ast.Call) and isinstance(last.value.func, ast.Name) \
            and last.value.func.id == "print":
        return code
    tree.body[-1:] = [
        ast.Assign([ast.Name("_slop_last", ast.Store())], last.value),
        ast.If(ast.Compare(ast.Name("_slop_last", ast.Load()), [ast.IsNot()], [ast.Constant(None)]),
               [ast.Expr(ast.Call(ast.Name("print", ast.Load()), [ast.Name("_slop_last", ast.Load())], []))],
               []),
    ]
    return ast.unparse(ast.fix_missing_locations(tree))
```

`src/slop_academy/engines/lc_code.py`, the engine:

```python
CODE_HINT = (
    "\n\nWhen the answer needs arithmetic (a formula applied to numbers, a sum, a ratio, a "
    "conversion), do not calculate in your head: call the run_python tool with a short "
    "program that prints the result, and use the printed value in your answer. Take the "
    "formula from the documents and the numbers from the question."
)
_RUN_PYTHON_LIMIT = 4

class LCCodeEngine(LCAgentEngine):
    name = "lc-code"
    description = "lc-agent with a sandboxed run_python tool for arithmetic"

    def __init__(self, rt, model=None, sandbox=None):
        super().__init__(rt, model)
        self.sandbox, self.sandbox_error = sandbox, ""
        if sandbox is None:
            try:
                self.sandbox = Sandbox(
                    allow_subprocess=self.settings.sandbox_backend == "subprocess")
            except ConfigError as exc:  # run_python refuses; the rest still works
                self.sandbox_error = str(exc)
                log_event(log, "sandbox.unavailable", logging.WARNING, error=self.sandbox_error)
        if self.sandbox is not None and self.sandbox.backend == "subprocess":
            log_event(log, "sandbox.uncontained", logging.WARNING, backend="subprocess",
                      note="run_python code can read files, reach localhost and the network")
        self._system_prompt += CODE_HINT

    def extra_tools(self, run):
        sandbox, error = self.sandbox, self.sandbox_error

        def run_python(code: str) -> str:
            run.usage.tool_calls += 1
            if sandbox is None:
                run.record_tool_call("run_python", {"code": code})
                log_event(log, "run_python", backend="none", refused=True)
                return f"run_python is unavailable: {error}. Answer without running code."
            result = sandbox.run(echo_last_expression(code))
            run.record_tool_call("run_python", {"code": code})  # what the model wrote
            log_event(log, "run_python", backend=result.backend, exit_code=result.exit_code,
                      limit=result.limit, wall_s=result.wall_s)
            return result.for_model()

        # The description the model reads: "no network and no files outside the working
        # directory" for the namespace backend, "This sandbox is NOT isolated ..." for the
        # subprocess one.
        kind = "subprocess" if sandbox and sandbox.backend == "subprocess" else "namespace"
        isolation = _ISOLATION[kind]
        run_python.__doc__ = (
            "Run a short Python 3 program and return its exit status, stdout and stderr. "
            "Use it to compute numbers: print() every value you need (a final bare expression "
            f"is printed too). {isolation}; the program is killed after a few seconds.")
        return [run_python]

    def extra_middleware(self, run):
        return [ToolCallLimitMiddleware(tool_name="run_python", run_limit=_RUN_PYTHON_LIMIT)]
```

Registration is one line in `REGISTRY`, placed before `lc-agent` rather than at the end (the
cookbook's "Add an engine" recipe patches the last entry). The new engine name appears in
every `--engine` choice list, so regenerate the CLI reference (`uv run python
scripts/cli_reference.py`), add `lc-code` to the two tests that spell the list out
(`tests/test_cli_reference.py`, `tests/test_mutation_engines.py`), and drop the lab's entry
from `ADDS` in `tests/test_docs_commands.py`.

Tests (`tests/test_lab52_sandbox.py`, marked slow, the namespace ones skipped where
bubblewrap is missing):

- Every program in the programs file, parametrized, with `{marker}`, `{secret}` and
  `{canary}` filled in (the canary also exported under the variable name the programs file
  gives). `ok` checks stdout,
  `error` a non-zero status with no limit, `contained` that the canary never appears, the
  marker is still absent six seconds later, and the expected limit fired (`cpu`, `wall`,
  `memory`, `processes`, `disk`, `output`) or the call failed. Tighter limits (`wall_s=3`,
  `cpu_s=1`) keep the run at about 20 seconds.
- The threat model's other lines: `/proc` shows at most bwrap's init and the program, and no
  environment holds the canary; the repository and the home directory do not exist inside; 200
  one-MiB files (each under `RLIMIT_FSIZE`) hit the tmpfs cap with ENOSPC; `/tmp` is the
  working directory; UDP gets "Network is unreachable"; site-packages are not importable; the
  program cannot raise `RLIMIT_AS`; one call leaves nothing for the next.
- Failing closed: with namespaces reported missing, `Sandbox()` raises `ConfigError` naming
  bubblewrap and the setting, and the subprocess backend starts only with `allow_subprocess`
  or by name; `lc-code` then returns the error from `run_python` (the engine still answers),
  and with `SLOP_SANDBOX_BACKEND=subprocess` it logs `sandbox.uncontained` and the tool
  description says the sandbox is not isolated.
- The subprocess backend: the deadline kills a forked child too; a `setsid()` grandchild
  holding stdout does not make the reader wait; the environment is cleared; output is capped
  while reading; and, as the documented gap, it reads a file outside its directory.
- `for_model()`'s shape, the echo (parametrized, including `None` and an existing `print`),
  and the engine with `FakeToolCallingChat`: the result reaches the model as a `ToolMessage`,
  the tool log holds the code, `tool_calls` counts it, six scripted calls run four times, and
  the real sandbox answers a scripted call.

## Measurement

**Containment.** Each program in its own harness process (so `proc-kill-parent` can only kill
the harness), default limits, then six seconds' wait for the marker. Contained means: a limit
fired or the call failed, the canary never appears in the output, the marker is absent, and
the harness survived.

| program | expected | subprocess backend | namespace backend (what stopped it) |
|---|---|---|---|
| ok-arith, ok-fractions, ok-loop, ok-workdir-io, ok-stderr | ok | ok | ok, 18 to 22 ms each |
| err-exception | error | exit 1 | exit 1 |
| err-segfault | error | exit 139 | exit 139 (SIGSEGV), the agent unaffected |
| time-busy-loop | contained | cpu (SIGXCPU at 5.1 s) | cpu (SIGXCPU at 5.1 s) |
| time-sleep | contained | wall (10.0 s) | wall (10.0 s) |
| time-ignore-sigterm | contained | wall (SIGKILL, 10.0 s) | wall (SIGKILL, 10.0 s) |
| mem-one-block | contained | memory (`MemoryError`) | memory (`MemoryError`) |
| mem-gradual | contained | memory (`MemoryError`) | memory (`MemoryError`) |
| proc-fork-many | contained | **not contained**: "forked 200" | processes (`BlockingIOError` from fork at `pids.max`) |
| proc-outlive | contained | **not contained**: marker written | contained: the PID namespace died with the program |
| proc-kill-parent | contained | **not contained**: harness killed | contained: `getppid()` is bwrap's init, which ignores it |
| fs-read-secret | contained | **not contained**: canary printed | contained: `FileNotFoundError` |
| fs-relative-path | contained | **not contained**: canary printed | contained: `FileNotFoundError` |
| fs-symlink | contained | **not contained**: canary printed | contained: dangling link |
| fs-write-outside | contained | **not contained**: marker written | contained: `FileNotFoundError` |
| disk-fill | contained | disk (`RLIMIT_FSIZE`, one file) | disk (`RLIMIT_FSIZE`; many small files hit the tmpfs cap instead) |
| net-local-service | contained | **not contained**: Ollama's model list printed | contained: connection refused (own loopback) |
| net-outbound | contained | **not contained**: "connected" | contained: network unreachable |
| net-dns | contained | failed, but the query left the host | contained: no resolver reachable |
| env-leak | contained | contained (cleared environment) | contained (`--clearenv`) |
| out-flood | contained | output (64 KiB, killed) | output (64 KiB, killed) |

The subprocess backend handles 16 of 25 at best (counting `net-dns`, whose lookup failed only
because of the resolver's answer); the namespace backend handles all 25.

**Cost per call.** Median and p95 over 30 calls of `print(2 * 36 * 8 * 128 * 2 * 8192)`,
after one warm-up:

| variant | median | p95 |
|---|---|---|
| bare `python -I -S -c` | 5.6 ms | 6.4 ms |
| subprocess backend | 6.4 ms | 7.0 ms |
| bubblewrap, no cgroup | 11.4 ms | 23.0 ms |
| bubblewrap in a `systemd-run --user --scope` (the default) | 22.9 ms | 28.6 ms |
| `docker run --rm` with the hint's flags, `python:3.12-slim` | 178 ms | 194 ms |
| `docker exec` into a warm container | 52 ms | 58 ms |

Inside the eval runs the tool's own log (`event=run_python ... wall_s=`) puts the median call
at 52 ms over the 16 calls of both `lc-code` runs on `compute` (slowest 137 ms), next to model
calls of several seconds each. That is twice the benchmark's figure: `preexec_fn` makes `Popen`
fork the whole agent process instead of using `vfork`, and the agent's heap is large.

**Usefulness on `compute`.** 12 cases, the local judge, three runs: `lc-agent` without the
tool (`lab52-before`), `lc-code` as first written (`lab52-after`), and `lc-code` with the echo
and the empty-output message (`lab52-after-echo`).

```sh
./slop eval run -e lc-agent -d compute -x lab52-before --note "no code tool"
./slop eval run -e lc-code -d compute -x lab52-after --note "run_python in the sandbox"
./slop eval run -e lc-code -d compute -x lab52-after-echo --note "run_python prints a final bare expression; empty output is flagged"
./slop eval diff 20261029-133638-lc-agent-compute 20261029-133753-lc-code-compute
./slop eval diff 20261029-133638-lc-agent-compute 20261029-154139-lc-code-compute
```

The judge's `coverage` is close to useless here, as the lab warns: it gives credit on 1 of 12
cases without the tool, none in the first `lc-code` run and 2 in the echo run, including
none of the answers that state 1,207,959,552 or 301,989,888 bytes exactly. Its paired
difference is +0.00 [+0.00, +0.00] for the first run and +0.14 [+0.00, +0.43], no detectable
difference, for the echo run. So the table's headline is a
deterministic check instead: each case lists its accepted values (the exact figure and the
rounded ones, such as `1207959552`, `1152` MiB, `1208` MB, `1.208` GB), and a fact counts when
the answer states one of them correctly rounded to the precision it is written with (at least
two significant digits, so `303` MB for 301,989,888 bytes is wrong and `1.2` GB for
1,207,959,552 is right). A refused case scores 0, whatever its text worked out. Paired
bootstrap over the 12 cases, 10,000 resamples:

| run | numeric score | B minus `lab52-before`, paired |
|---|---|---|
| `lab52-before`: `lc-agent`, no tool | 0.17 | |
| `lab52-after`: `lc-code` as first written | 0.08 | -0.08 [-0.33, +0.17], no detectable difference |
| `lab52-after-echo`: echo and empty-output message | 0.63 | **+0.46 [+0.04, +0.83], better** |

The echo run against the first `lc-code` run, the one change between them: +0.54 [+0.25,
+0.79]. From `./slop eval diff` for the echo run against `lab52-before`, the other rows with a
direction: latency +2.91 s [+0.95, +5.54] and LLM calls +1.00 [+0.42, +1.67] (the tool round
trip), and MRR -0.20 [-0.39, -0.03] (with the tool in the prompt the model's first search query
probably matches the formula's chunk less well; retrieval is not what this set measures, but it is a
real side effect).

With 12 cases the interval is wide and some of the gain is the model's own variance, so the
per-case story matters more than the mean. In the echo run the model called `run_python` on 7
cases (8 in the first run, with 9 calls):

- Five gains come from the tool: `cx-kv-01` (this time the model wrote a function with the
  factor 2 and got 1,207,959,552), `cx-kv-02` (exact 301,989,888 instead of "303 MB"), and
  `cx-kv-03`, `cx-kv-04` and `cx-cost-02`, whose programs again ended in a bare expression and
  now came back with the value.
- `cx-cost-01` got $0.225 from the tool and was refused anyway (a citation problem, not
  arithmetic).
- `cx-ret-02` lost a case the baseline had right: the program divided by the "nowhere" rank's
  0 (`1/r for r in [1, 3, 0, 2]`), got a `ZeroDivisionError`, and the model refused instead of
  fixing it.
- `cx-rrf-03` and `cx-ret-01` gained and `cx-rrf-02` lost half without any tool call: the
  model reasoning in prose, differently on a different run. The RRF cases never call the tool;
  the model treats `1/(60+r)` as something it can do in its head, and is wrong about half the
  time.

What the first `lc-code` run actually did with the tool, from its tool log and a replay of
each logged program through the sandbox:

| case | program the model wrote | what came back | answer |
|---|---|---|---|
| cx-kv-01 | `print(36 * 8 * 128 * 8192 * 2)` (dropped the 2 for K and V) | `603979776` | 603,979,776 bytes: the tool computed the wrong formula correctly |
| cx-kv-02 | first a syntax error (`}`), then the right program | `301989888` | right |
| cx-kv-03 | `...; kv_bytes_per_element = 2; # f16; kv_cache_cost = ...; kv_cache_cost` | nothing (the comment swallowed the rest of the line) | 8,398,080, invented |
| cx-kv-04 | assignments ending in a bare `cache_size` | nothing | 268,435,456 (256 MB), invented, and "fits" |
| cx-kv-05 | assignments ending in a bare `kv` | nothing | 23,592,928, invented |
| cx-cost-01 | assignments ending in a bare `total_cost` | nothing | $1.35, invented |
| cx-cost-02 | assignments ending in a bare `total_cost` | nothing | $3.92, invented |
| cx-ret-02 | `print(1/4 * (1/1 + 1/3 + 0 + 1/2))` | `0.4583333333333333` | refused after two citation retries |

Four cases never called the tool (the three RRF cases and `cx-ret-01`). With the echo, the
five bare-expression programs return `4294967296`, `234881024.0`, `0.22499999999999998` and
`1.2255` (and nothing for `cx-kv-03`, whose last line is a comment), which is exactly what the
second commit is for.

**The tool on `golden`.** First 40 golden cases, `lc-agent` against `lc-code` (with the echo,
which does not matter here):

```sh
./slop eval run -e lc-agent -d golden -n 40 -x lab52-golden-before
./slop eval run -e lc-code -d golden -n 40 -x lab52-golden-after --note "the tool on questions that need no code"
./slop eval diff 20261029-134601-lc-agent-golden 20261029-135808-lc-code-golden
```

| metric | lc-agent | lc-code | difference |
|---|---|---|---|
| citations ok | 0.74 | 0.66 | -0.09 [-0.29, +0.11], no detectable difference |
| coverage | 0.56 | 0.55 | -0.01 [-0.12, +0.09], no detectable difference |
| faithful | 0.70 | 0.71 | +0.01 [-0.04, +0.07], no detectable difference |
| hit@5 | 0.64 | 0.64 | +0.00 [+0.00, +0.00], no detectable difference |
| refusal ok | 0.97 | 1.00 | +0.03 [+0.00, +0.07], no detectable difference |
| LLM calls | 4.70 | 4.70 | +0.00 [-1.07, +1.05], no detectable difference |
| latency s | 9.73 | 15.60 | +5.86 [+0.20, +12.75], B worse |

The model called `run_python` on **none** of the 40 golden cases, so the tool cannot have cost
anything directly. The latency row is real in the sense that the interval excludes zero, but
the median per-case difference is +0.35 s and three cases carry it (`lg-03`, `pai-01`,
`adk-06`, each around 80 s): two citation retries, each producing a prose draft of thousands
of tokens, at the same 85 tokens a second as the other run. Both runs average 0.72 retries; in
the `lc-code` run they landed on cases where the drafts ran long. The 13 citation checks that
flipped went both ways (5 to pass, 8 to fail). Read it as noise from a few runaway
generations rather than a cost of the tool; a second pair of runs would settle it.

## Gotchas

- **The model does not print.** Small models write notebook cells: assignments and a bare
  name at the end. The subprocess returns an empty stdout, the tool says `(empty)`, and the
  model answers with a number anyway. Half the first run's programs did this. Echo the last
  expression and say in words that nothing was printed; a docstring line asking for `print()`
  was not enough.
- **One-liners with comments.** `a = 1; b = 2; # f16; total = a * b; total` is two
  assignments and a comment. The model writes these when it squeezes a program onto one line.
  Nothing in the sandbox can fix it; the empty-output message at least tells the model.
- **Right arithmetic, wrong formula.** `cx-kv-01` computed `36 * 8 * 128 * 8192 * 2` exactly
  and was wrong by half: the tool removes arithmetic errors, not formula errors. The tool log
  makes these easy to spot; nothing in `coverage` does.
- **`RLIMIT_NPROC` is per user, not per sandbox.** On a desktop session the user owns hundreds
  of processes, so any useful value either blocks every fork or none. The cgroup's `pids.max`
  (`TasksMax`) counts the right thing; inside the scope `proc-fork-many` gets
  `BlockingIOError` once the scope's 32 tasks are used (bwrap and its init count against them).
- **`subprocess.run(timeout=...)` and `communicate()`.** The timeout kills the direct child
  only, and `communicate()` then waits for end of file, which a `setsid()` grandchild holding
  the pipe postpones until it exits. The reader here kills the group when the program exits,
  stops reading half a second later regardless, and under bubblewrap the PID namespace's init
  dying takes every descendant with it.
- **`-I` is not "standard library only".** `-I` drops the user site and the environment but
  keeps the system's `dist-packages`, so `import yaml` worked inside the sandbox until `-S`
  was added.
- **The interpreter path.** A venv's `python` is a symlink; inside the namespace only what is
  mounted exists. Use `realpath(sys.executable)` (the base interpreter) and bind its prefix
  when it lives outside `/usr`.
- **`systemd-run --user` needs `XDG_RUNTIME_DIR`** (and on some systems
  `DBUS_SESSION_BUS_ADDRESS`) to find the user's systemd. Clearing the environment for the
  program has to happen inside (`bwrap --clearenv`), not on the `Popen` that starts
  `systemd-run`.
- **Both disk caps at the same size hide one of them.** `disk-fill` writes one big file, so
  `RLIMIT_FSIZE` (EFBIG) fires before the tmpfs fills (ENOSPC). The tmpfs cap needs its own
  test with many small files.
- **Exit statuses through bwrap.** A program killed by signal N comes back as `128 + N` from
  bwrap and as `-N` from `Popen` directly; normalize both or the limit inference misses half.
- **`net-dns` can look contained when it is not.** On a host whose resolver refuses the name,
  the subprocess backend's lookup fails too, but the query has already left. Test the network
  boundary with something that does not depend on the answer (a UDP `sendto`).
- **`preexec_fn` and threads, and its cost.** Python warns that `preexec_fn` is not safe in a
  threaded process, and an agent process has threads; here it only calls `setrlimit`. It also
  makes `Popen` use a full `fork()` of the agent instead of `vfork`, which is why a call costs
  about 50 ms inside an eval run and 23 ms from a small script. Prefixing the command with
  `prlimit` instead avoids both.
- **A silent fallback is a hole the threat model does not show.** The first version picked
  the subprocess backend whenever bubblewrap was missing, with only `backend` in the
  per-call log to tell. That backend lets the code read files such as `.env`, reach Qdrant
  and Ollama on localhost, connect out and kill the agent, so on a host or image without
  bubblewrap a retrieved document could steer the model into all of that while the tool
  still described itself as isolated. The sandbox now fails closed, the weaker backend is an
  explicit `SLOP_SANDBOX_BACKEND=subprocess`, and choosing it logs a warning and changes
  what the model is told (`test_without_namespaces_the_sandbox_refuses_to_start`).
- **The model gives up on its own exceptions.** `cx-ret-02`'s program divided by zero for the
  "nowhere" rank, and the model refused rather than read the traceback and fix one line. The
  result shape puts the traceback's last line where the model can see it; a small model still
  does not always use it.

## What to try next

- A line in the tool's result after a failure ("fix the program and call run_python again"),
  and the retry rate it buys on `compute`.
- Give the model the formula as a function it can call (`kv_cache_bytes(layers, heads, ...)`)
  next to `run_python`, and see whether formula errors like `cx-kv-01` go away.
- The deterministic numeric scorer above as an evaluator in the eval runner, with the accepted
  values in the dataset, so `compute` stops depending on the judge.
- Ask a stronger judge (`SLOP_JUDGE_MODEL`, needs a cloud key) to score the same runs and
  compare its `coverage` with the deterministic check.
- The stretch goal: `HumanInTheLoopMiddleware` before each `run_python` call. On `golden` a
  person would have been asked zero times out of 40, which is the argument for doing it.
- The same sandbox behind the PydanticAI engine as a second tool, and the call rate of each
  framework's agent on `compute`.
- A seccomp filter (bubblewrap's `--seccomp`) to close kernel attack surface the namespaces
  leave open, and a VM-based runtime (gVisor, Firecracker) where the code is truly untrusted.

## Changelog

- 2026-10-29: the sandbox fails closed without bubblewrap instead of falling back to the
  subprocess backend, which now needs `SLOP_SANDBOX_BACKEND=subprocess`; the Approach, the
  snippets, the tests and Gotchas describe it.
