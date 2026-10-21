"""A local HTTP proxy that forwards to Ollama and fails some requests on purpose.

    python scripts/flaky_proxy.py --port 11435 --fail-rate 0.25
    SLOP_OLLAMA_BASE_URL=http://127.0.0.1:11435 slop eval run -e chain -n 20 -x flaky-before

Failures hit model calls only (/api/chat, /api/generate, /v1/chat/completions) unless
--all-paths is given; embeddings and health checks pass through. `--mode 503` answers a 503
without forwarding, `--mode drop` closes the connection without a response, and `--delay S`
sleeps before forwarding every request (set it past SLOP_LLM_TIMEOUT_S to exercise the
timeout path). The random choice is seeded, so a run is repeatable. The proxy counts what it
did and prints the totals on exit.
"""

from __future__ import annotations

import argparse
import random
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

MODEL_PATHS = ("/api/chat", "/api/generate", "/v1/chat/completions", "/v1/completions")
HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection", "accept-encoding"}


class Counters:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.forwarded = 0
        self.failed = 0

    def bump(self, failed: bool) -> None:
        with self.lock:
            if failed:
                self.failed += 1
            else:
                self.forwarded += 1


def make_handler(upstream: str, rate: float, mode: str, delay: float, all_paths: bool, seed: int):
    rng = random.Random(seed)
    rng_lock = threading.Lock()
    client = httpx.Client(timeout=httpx.Timeout(900.0, connect=10.0))
    counters = Counters()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # one line per request, to stderr
            sys.stderr.write(f"proxy: {fmt % args}\n")

        def _should_fail(self) -> bool:
            if not (all_paths or self.path.split("?")[0] in MODEL_PATHS):
                return False
            with rng_lock:
                return rng.random() < rate

        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            if self._should_fail():
                counters.bump(failed=True)
                if mode == "drop":
                    self.log_message("%s %s -> dropped", self.command, self.path)
                    self.close_connection = True
                    return
                self.log_message("%s %s -> 503", self.command, self.path)
                payload = b'{"error":"induced failure"}'
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if delay:
                time.sleep(delay)
            counters.bump(failed=False)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS}
            headers["accept-encoding"] = "identity"
            try:
                with client.stream(
                    self.command, upstream + self.path, content=body, headers=headers
                ) as resp:
                    self.send_response(resp.status_code)
                    for k, v in resp.headers.items():
                        if k.lower() not in HOP_HEADERS | {"content-encoding"}:
                            self.send_header(k, v)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for chunk in resp.iter_raw():
                        if chunk:
                            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                            self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
            except httpx.HTTPError as exc:
                self.log_message("%s %s -> upstream error %s", self.command, self.path, exc)
                payload = f'{{"error":"upstream: {type(exc).__name__}"}}'.encode()
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        do_GET = do_POST = do_DELETE = do_HEAD = _handle

    return Handler, counters


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--port", type=int, default=11435)
    ap.add_argument("--upstream", default="http://127.0.0.1:11434")
    ap.add_argument("--fail-rate", type=float, default=0.25, help="share of model calls to fail")
    ap.add_argument("--mode", choices=("503", "drop"), default="503")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to sleep before forwarding")
    ap.add_argument(
        "--all-paths", action="store_true", help="fail every path, not only model calls"
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    handler, counters = make_handler(
        args.upstream.rstrip("/"), args.fail_rate, args.mode, args.delay, args.all_paths, args.seed
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    server.daemon_threads = True

    def stop(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(
        f"proxy: 127.0.0.1:{args.port} -> {args.upstream}, failing {args.fail_rate:.0%} of model "
        f"calls with {args.mode}" + (f", delay {args.delay}s" if args.delay else ""),
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        print(
            f"proxy: forwarded {counters.forwarded}, failed {counters.failed}",
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    main()
