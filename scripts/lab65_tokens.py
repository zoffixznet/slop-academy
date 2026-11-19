"""Lab 65 measurements: token census, chat template, sampling sweep, logprob confidence.

Every subcommand that calls the model makes one call at a time on the budgeted chat model.

    uv run python scripts/lab65_tokens.py census --out lab65/census.jsonl
    uv run python scripts/lab65_tokens.py template --out lab65/template.json
    uv run python scripts/lab65_tokens.py sweep
    uv run python scripts/lab65_tokens.py classify --out lab65/classify.jsonl
    uv run python scripts/lab65_tokens.py calibrate lab65/classify.jsonl --engine-run lab65-hard-chain
    uv run python scripts/lab65_tokens.py answer-confidence --out lab65/answer-conf.jsonl
    uv run python scripts/lab65_tokens.py determinism --out lab65/determinism.json

`census` counts samples of prose, code, JSON and non-English text with the server
(`OllamaClient.count_tokens()`), the base model's own `tokenizer.json` and tiktoken's
`o200k_base`. `template` renders the model's chat template by hand and checks it against the
server, then prices the engines' scaffolding and tool definitions. `sweep` reads the lab65-*
eval runs and builds the sweep table. `classify` asks the model for one label token per case
with logprobs; `calibrate` turns that into accuracy per class, a reliability table and the
expected calibration error, next to the chain engine's refusal_correct on the same cases.
`answer-confidence` reads the probability of the `refused` value inside the chain engine's own
schema-constrained answer instead. `determinism` repeats one seeded call with and without the
server's prompt cache in between, to see why two seeded runs differ.

The tokenizer files come from the Hugging Face Hub (Qwen/Qwen3-4B-Instruct-2507, the base of
the default chat model) on first use; tiktoken downloads its encoding the same way.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
HUB_REPO = "Qwen/Qwen3-4B-Instruct-2507"
HUB_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
WINDOW = 8192
RULE_CHARS = 4 * WINDOW  # what "four characters per token" sizes as a full window
SAMPLE_CHARS = 2000
PER_KIND = 12

# --- samples ------------------------------------------------------------------------------


def _cut(text: str, limit: int = SAMPLE_CHARS) -> str:
    """At most `limit` characters, ending at a line break when there is one past half way."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    nl = head.rfind("\n")
    return head[:nl] if nl > limit // 2 else head


def _spread(items: Sequence[Any], n: int) -> list[Any]:
    """`n` items spaced evenly through `items` (all of them when there are fewer)."""
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def prose_of(markdown: str) -> str:
    """The running prose of a markdown page: paragraphs and list items, without headings,
    fenced code, tables or HTML comments."""
    out: list[str] = []
    fenced = False
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            fenced = not fenced
            continue
        if fenced or stripped.startswith(("#", "|", "<!--")):
            continue
        out.append(line)
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def code_of(source: str) -> str:
    """A Python file from its first top-level `def` or `class` on, so the sample is code and
    not the module docstring."""
    m = re.search(r"^(?:async def|def|class|@)\s*\w", source, flags=re.MULTILINE)
    return source[m.start() :] if m else source


def answer_json(case: dict[str, Any]) -> str:
    """An eval row's answer as the chain engine's model writes it: the Answer schema's JSON."""
    answer = {
        "answer": case.get("answer") or "",
        "citations": [
            {"chunk_id": q.get("chunk_id", ""), "quote": q.get("quote", "")}
            for q in case.get("quotes") or []
        ],
        "refused": case.get("status") == "refused",
    }
    return json.dumps(answer, ensure_ascii=False)


def latest_report(pattern: str = "*-chain-golden") -> Path:
    from slop_academy.config import get_settings

    runs = sorted((get_settings().data_dir / "runs").glob(f"{pattern}/report.json"))
    if not runs:
        raise SystemExit(f"no report matching {pattern}; run `slop eval run -n 20` first")
    return runs[-1]


def collect_samples(report: Path, full: bool = False) -> list[dict[str, str]]:
    """The census samples, `PER_KIND` per kind. With `full`, one long text per kind instead
    (everything the kind's samples come from, joined), for the four-characters check."""
    import yaml

    pages = sorted((ROOT / "docs" / "field-guide").glob("*.md"))
    files = sorted(
        p for p in (ROOT / "src" / "slop_academy").rglob("*.py") if p.stat().st_size > 4000
    )
    cases = json.loads(report.read_text(encoding="utf-8"))["cases"]
    non_english = yaml.safe_load(
        (ROOT / "scripts" / "lab65_non_english.yaml").read_text(encoding="utf-8")
    )["samples"]
    kinds: dict[str, list[tuple[str, str]]] = {
        "prose": [(p.name, prose_of(p.read_text(encoding="utf-8"))) for p in pages],
        "code": [(str(p.relative_to(ROOT)), code_of(p.read_text(encoding="utf-8"))) for p in files],
        "json": [(c["id"], json.dumps(c, indent=2, ensure_ascii=False)) for c in cases],
        "json-compact": [
            (c["id"], json.dumps(c, separators=(",", ":"), ensure_ascii=False)) for c in cases
        ],
        "answer-json": [(c["id"], answer_json(c)) for c in cases if c.get("answer")],
        # Keys and numbers only: the summary block of other eval reports.
        "json-numbers": [
            (
                r.parent.name,
                json.dumps(json.loads(r.read_text(encoding="utf-8"))["summary"], indent=2),
            )
            for r in sorted((report.parent.parent).glob("*-golden/report.json"))
        ],
    }
    out: list[dict[str, str]] = []
    if full:
        # Only kinds with enough text to fill the rule's 32,768 characters on their own.
        for kind, items in kinds.items():
            text = "\n\n".join(t for _, t in items)
            if len(text) >= RULE_CHARS:
                out.append({"kind": kind, "id": "all", "text": text})
        return out
    for kind, items in kinds.items():
        cut = SAMPLE_CHARS if kind != "answer-json" else 10_000
        for sid, text in _spread(items, PER_KIND):
            out.append({"kind": kind, "id": sid, "text": _cut(text, cut)})
    for s in non_english:
        out.append({"kind": f"non-english-{s['script']}", "id": s["id"], "text": s["text"]})
    return out


# --- tokenizers ---------------------------------------------------------------------------


def hub_file(name: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(HUB_REPO, name, revision=HUB_REVISION))


def hub_tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(hub_file("tokenizer.json")))


def o200k():
    import tiktoken

    return tiktoken.get_encoding("o200k_base")


def client_and_tag():
    from slop_academy.config import get_settings
    from slop_academy.ollama_api import OllamaClient

    s = get_settings()
    return OllamaClient(s.ollama_base_url, timeout=s.llm_timeout_s), s.ollama_tag(s.chat.name)


# --- census -------------------------------------------------------------------------------


def ratio_interval(rows: list[dict[str, Any]], key: str = "server") -> dict[str, Any]:
    """Characters per token for a group of census rows: the mean of the per-sample ratios with
    a bootstrap interval, and the pooled ratio (all characters over all tokens)."""
    from slop_academy.evals.stats import bootstrap_mean

    ratios = [r["chars"] / r[key] for r in rows if r.get(key)]
    iv = bootstrap_mean(ratios)
    chars = sum(r["chars"] for r in rows if r.get(key))
    tokens = sum(r[key] for r in rows if r.get(key))
    return {
        "n": len(ratios),
        "mean": iv.mean if iv else None,
        "lo": iv.lo if iv else None,
        "hi": iv.hi if iv else None,
        "pooled": chars / tokens if tokens else None,
    }


def rule_tokens(ratio: float) -> int:
    """Real tokens in a prompt the four-characters rule sizes at a full window."""
    return round(RULE_CHARS / ratio)


def cmd_census(args: argparse.Namespace) -> None:
    client, tag = client_and_tag()
    hub, oai = hub_tokenizer(), o200k()
    report = Path(args.report) if args.report else latest_report()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    checks = {
        "one_char_server": client.count_tokens(tag, "a"),
        "one_char_hub": len(hub.encode("a", add_special_tokens=False).ids),
        "report": str(report.relative_to(ROOT) if report.is_relative_to(ROOT) else report),
    }
    rows = []
    for s in collect_samples(report):
        text = s["text"]
        row = {
            "kind": s["kind"],
            "id": s["id"],
            "chars": len(text),
            "bytes": len(text.encode("utf-8")),
            "server": client.count_tokens(tag, text),
            "hub": len(hub.encode(text, add_special_tokens=False).ids),
            "o200k": len(oai.encode(text, disallowed_special=())),
        }
        rows.append(row)
    # The same text twice in a row, then with a few words added: a server that reused its
    # prompt cache and counted only the tokens it had to evaluate would report less.
    first = collect_samples(report)[0]["text"]
    checks["repeat"] = [client.count_tokens(tag, first), client.count_tokens(tag, first)]
    checks["extended"] = [
        client.count_tokens(tag, first + " And one more sentence."),
        len(hub.encode(first + " And one more sentence.", add_special_tokens=False).ids),
    ]
    full = []
    for s in collect_samples(report, full=True):
        text = s["text"][:RULE_CHARS]
        full.append(
            {
                "kind": s["kind"],
                "chars": len(text),
                "hub": len(hub.encode(text, add_special_tokens=False).ids),
                "o200k": len(oai.encode(text, disallowed_special=())),
            }
        )
    # One prompt the rule says fills the window, sent to the server: JSON, the densest kind.
    json_full = next(s for s in collect_samples(report, full=True) if s["kind"] == "json")
    try:
        checks["rule_sized_json_server"] = client.count_tokens(tag, json_full["text"][:RULE_CHARS])
    except Exception as exc:
        checks["rule_sized_json_server"] = f"{type(exc).__name__}: {_error_text(exc)}"
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    summary = {"checks": checks, "kinds": census_summary(rows), "rule_sized": full}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
    print(census_table(summary))


def _error_text(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    if response is not None:
        with contextlib.suppress(Exception):
            return f"{response.status_code} {response.text[:200]}"
    return str(exc)[:200]


def census_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    kinds: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        kinds.setdefault(r["kind"], []).append(r)
    english = [r for r in rows if not r["kind"].startswith("non-english")]
    kinds_out: dict[str, Any] = {}
    for kind, group in kinds.items():
        kinds_out[kind] = {
            "server": ratio_interval(group, "server"),
            "o200k": ratio_interval(group, "o200k"),
            "chars_mean": sum(r["chars"] for r in group) / len(group),
            "server_vs_hub_mismatches": sum(1 for r in group if r["server"] != r["hub"]),
            "bytes_per_char": sum(r["bytes"] for r in group) / sum(r["chars"] for r in group),
        }
    kinds_out["_english_kinds"] = {"server": ratio_interval(english, "server")}
    return kinds_out


def census_table(summary: dict[str, Any]) -> str:
    lines = [
        "| kind | samples | mean chars | chars/token (server) | pooled | o200k chars/token |"
        " real tokens at 4x8192 chars | server != hub |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kind, k in summary["kinds"].items():
        if kind.startswith("_"):
            continue
        s, o = k["server"], k["o200k"]
        lines.append(
            f"| {kind} | {s['n']} | {k['chars_mean']:.0f} | {s['mean']:.2f} [{s['lo']:.2f},"
            f" {s['hi']:.2f}] | {s['pooled']:.2f} | {o['mean']:.2f} |"
            f" {rule_tokens(s['pooled'])} ({rule_tokens(s['pooled']) / WINDOW:.2f}x) |"
            f" {k['server_vs_hub_mismatches']} |"
        )
    lines.append("")
    lines.append("| kind (first 32,768 characters of all its text) | hub tokens | x window |")
    lines.append("|---|---|---|")
    for r in summary["rule_sized"]:
        lines.append(f"| {r['kind']} | {r['hub']} | {r['hub'] / WINDOW:.2f} |")
    return "\n".join(lines)


# --- chat template ------------------------------------------------------------------------


def hub_chat_template() -> str:
    return json.loads(hub_file("tokenizer_config.json").read_text(encoding="utf-8"))[
        "chat_template"
    ]


def render_template(
    template: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render a Hugging Face chat template the way transformers does: a sandboxed Jinja
    environment with trim_blocks and lstrip_blocks, and a `tojson` that is plain `json.dumps`
    (Jinja's own escapes <, > and & for HTML, which would change the tokens)."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def tojson(x: Any, ensure_ascii: bool = False, indent: int | None = None, **kw: Any) -> str:
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, **kw)

    def raise_exception(message: str) -> None:
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(
        messages=messages, tools=tools, add_generation_prompt=add_generation_prompt
    )


class Recorder(httpx.BaseTransport, httpx.AsyncBaseTransport):
    """An httpx transport that keeps every request body and forwards the request to the real
    server, for both the sync and async clients the frameworks build."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        self._sync = httpx.HTTPTransport()
        self._async = httpx.AsyncHTTPTransport()

    def _keep(self, request: Any) -> None:
        with contextlib.suppress(ValueError):
            self.bodies.append(json.loads(request.content or b"{}"))

    def handle_request(self, request):
        self._keep(request)
        return self._sync.handle_request(request)

    async def handle_async_request(self, request):
        await request.aread()
        self._keep(request)
        return await self._async.handle_async_request(request)


# Four tools of the sizes an agent here would carry, for "one tool against five".
EXTRA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fetch_chunk",
            "description": "Fetch the full text of one chunk of the corpus by its id.",
            "parameters": {
                "type": "object",
                "properties": {"chunk_id": {"type": "string", "description": "the chunk id"}},
                "required": ["chunk_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_sources",
            "description": "List the documentation sources in the index with their chunk counts.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_eval",
            "description": "Run an engine over the first n cases of an eval dataset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "engine": {"type": "string", "enum": ["chain", "langgraph", "lc-agent"]},
                    "dataset": {"type": "string", "description": "dataset name"},
                    "n": {"type": "integer", "description": "how many cases"},
                },
                "required": ["engine", "dataset"],
            },
        },
    },
]


def scaffold_pieces(tokenizer: Any, rendered: str, contents: Sequence[str]) -> list[str]:
    """The tokens of `rendered` that are not inside any of `contents`: what the template
    added. Uses the tokenizer's offsets, so a token is the template's when it starts outside
    every content span."""
    spans = []
    start = 0
    for c in contents:
        i = rendered.index(c, start)
        spans.append((i, i + len(c)))
        start = i + len(c)
    enc = tokenizer.encode(rendered, add_special_tokens=False)
    pieces = []
    for tok, (a, _b) in zip(enc.tokens, enc.offsets, strict=True):
        if not any(lo <= a < hi for lo, hi in spans):
            pieces.append(tok)
    return pieces


def cmd_template(args: argparse.Namespace) -> None:
    from slop_academy import llm
    from slop_academy.config import get_settings
    from slop_academy.engines.common import format_context, system_prompt
    from slop_academy.evals.datasets import load_dataset
    from slop_academy.runtime import build_runtime

    settings = get_settings()
    client, tag = client_and_tag()
    hub = hub_tokenizer()
    hub_template = hub_chat_template()
    show = httpx.post(f"{settings.ollama_base_url}/api/show", json={"model": tag}).json()
    server_template = show.get("template", "")
    # Recent Ollama keeps the GGUF's own Jinja template; older releases (and models imported
    # without one) carry a Go text/template instead, which jinja2 cannot render.
    jinja = "{%" in server_template
    template = server_template if jinja else hub_template
    result: dict[str, Any] = {
        "server_template_head": server_template[:400],
        "server_template_is_jinja": jinja,
        "server_template_equals_hub": server_template.strip() == hub_template.strip(),
        "rendered_with": "server" if jinja else "hub",
        "parameters": show.get("parameters", ""),
    }

    def server_chat(messages, tools=None) -> int:
        body: dict[str, Any] = {
            "model": tag,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": 1, "temperature": 0},
        }
        if tools:
            body["tools"] = tools
        r = httpx.post(f"{settings.ollama_base_url}/api/chat", json=body, timeout=120)
        r.raise_for_status()
        return r.json()["prompt_eval_count"]

    def hub_count(text: str) -> int:
        return len(hub.encode(text, add_special_tokens=False).ids)

    rt = build_runtime(settings)
    try:
        sys_prompt = system_prompt(rt.guardrails, settings)
        case = load_dataset("golden").cases[0]
        chunks = rt.retriever.search(case.question)
        context = format_context(chunks)
        engine_user = f"{context}\n\nQuestion: {case.question}"
        calls = {
            "user only": [{"role": "user", "content": "What is a token?"}],
            "system + user": [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "What is a token?"},
            ],
            "chain engine": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": engine_user},
            ],
        }
        turns = {}
        for name, messages in calls.items():
            rendered = render_template(template, messages)
            contents = [m["content"] for m in messages]
            turns[name] = {
                "rendered_head": rendered[:200],
                "hub_template_renders_the_same": render_template(hub_template, messages)
                == rendered,
                "raw_server": client.count_tokens(tag, rendered),
                "chat_server": client.chat_once(
                    tag, messages, options={"num_predict": 1, "temperature": 0}
                ).prompt_tokens,
                "hub_rendered": hub_count(rendered),
                "hub_contents": sum(hub_count(c) for c in contents),
                "added_pieces": scaffold_pieces(hub, rendered, contents),
            }
            turns[name]["added"] = turns[name]["hub_rendered"] - turns[name]["hub_contents"]
        result["calls"] = turns
        chunk_tokens = sum(hub_count(r.chunk.text) for r in chunks)
        result["engine_parts"] = {
            "system_prompt": hub_count(sys_prompt),
            "excerpts_block": hub_count(context),
            "chunk_texts": chunk_tokens,
            "chunks": len(chunks),
            "excerpt_markup": hub_count(context) - chunk_tokens,
            "question": hub_count(case.question),
        }

        # The tools the lc-agent engine really sends: record its first request.
        from slop_academy.engines.base import build_engine

        recorder = Recorder()
        with llm.model_transport(recorder):
            engine = build_engine("lc-agent", rt)
            started = time.monotonic()
            engine.answer(case.question)
            result["lc_agent_seconds"] = round(time.monotonic() - started, 1)
        first = next(b for b in recorder.bodies if b.get("tools"))
        sent_tools = first["tools"]
        sent_messages = [
            {"role": m["role"], "content": m.get("content", "")} for m in first["messages"][:2]
        ]
        by_name = {t["function"]["name"]: t for t in sent_tools}
        search = by_name.get("search_docs")
        sets = {
            "none": [],
            "search_docs": [search],
            "as sent": sent_tools,
            "five": [*sent_tools, *EXTRA_TOOLS][:5],
        }
        tools_out = {}
        for name, tools in sets.items():
            rendered = render_template(template, sent_messages, tools=tools or None)
            hub_rendered = render_template(hub_template, sent_messages, tools=tools or None)
            tools_out[name] = {
                "hub_template_renders_the_same": hub_rendered == rendered,
                "names": [t["function"]["name"] for t in tools],
                "server": server_chat(sent_messages, tools or None),
                "rendered": hub_count(rendered),
                "tool_json_tokens": sum(hub_count(json.dumps(t)) for t in tools),
            }
        result["tools"] = tools_out
        result["tool_names_sent"] = list(by_name)
        result["sent_search_docs"] = search
    finally:
        rt.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "sent_search_docs"}, indent=2))


# --- sampling sweep -----------------------------------------------------------------------

ARMS = ["t01", "t01-seed", "t07", "t07-seed", "t10-p10", "t10-p08", "t15"]
ASSERTIONS = ("schema_valid", "citations_valid", "refusal_correct")


def runs_by_experiment(prefix: str = "lab65-") -> dict[str, dict[str, Any]]:
    """The latest report of every experiment whose name starts with `prefix`."""
    from slop_academy.config import get_settings

    found: dict[str, tuple[str, dict[str, Any]]] = {}
    for path in sorted((get_settings().data_dir / "runs").glob("*/report.json")):
        exp = path.parent / "experiment.json"
        if not exp.exists():
            continue
        name = json.loads(exp.read_text(encoding="utf-8")).get("name") or ""
        if name.startswith(prefix):
            found[name] = (path.parent.name, json.loads(path.read_text(encoding="utf-8")))
    return {name: {"run": run, "report": rep} for name, (run, rep) in found.items()}


def distinct_answers(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Pair two reports by case id: how many shared cases have a different answer text, a
    different status, and which assertions flipped."""
    ca = {c["id"]: c for c in a["cases"]}
    cb = {c["id"]: c for c in b["cases"]}
    shared = sorted(set(ca) & set(cb))
    flips = dict.fromkeys(ASSERTIONS, 0)
    for k in shared:
        for name in ASSERTIONS:
            x = (ca[k].get("assertions") or {}).get(name)
            y = (cb[k].get("assertions") or {}).get(name)
            if x is not None and y is not None and x != y:
                flips[name] += 1
    return {
        "cases": len(shared),
        "answers_differ": sum(1 for k in shared if ca[k].get("answer") != cb[k].get("answer")),
        "status_differs": sum(1 for k in shared if ca[k].get("status") != cb[k].get("status")),
        "flips": flips,
    }


def twin_means(reports: Sequence[dict[str, Any]], field: str) -> dict[str, float]:
    """Per case id, the mean of `field` (an assertion, or a numeric column such as
    latency_s) over the runs that have a value for it."""
    values: dict[str, list[float]] = {}
    for rep in reports:
        for c in rep["cases"]:
            v = (c.get("assertions") or {}).get(field, c.get(field))
            if isinstance(v, bool | int | float):
                values.setdefault(c["id"], []).append(float(v))
    return {k: sum(v) / len(v) for k, v in values.items()}


def sweep_table(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from slop_academy.evals.stats import bootstrap_mean, paired_bootstrap

    arms: dict[str, Any] = {}
    for arm in ARMS:
        a, b = runs.get(f"lab65-{arm}-a"), runs.get(f"lab65-{arm}-b")
        if not a or not b:
            continue
        reps = [a["report"], b["report"]]
        row: dict[str, Any] = {
            "runs": [a["run"], b["run"]],
            **distinct_answers(*reps),
        }
        for field in (*ASSERTIONS, "latency_s", "output_tokens"):
            iv = bootstrap_mean(list(twin_means(reps, field).values()))
            row[field] = None if iv is None else [iv.mean, iv.lo, iv.hi]
        arms[arm] = row
    pairs = [
        ("t01", "t15"),
        ("t10-p10", "t10-p08"),
        ("t01", "t01-seed"),
        ("t07", "t07-seed"),
        ("t01", "t07"),
    ]
    diffs = {}
    for x, y in pairs:
        rx = [runs[f"lab65-{x}-{s}"]["report"] for s in "ab" if f"lab65-{x}-{s}" in runs]
        ry = [runs[f"lab65-{y}-{s}"]["report"] for s in "ab" if f"lab65-{y}-{s}" in runs]
        if not rx or not ry:
            continue
        d = {}
        for field in (*ASSERTIONS, "latency_s", "output_tokens"):
            iv = paired_bootstrap(twin_means(rx, field), twin_means(ry, field))
            d[field] = None if iv is None else [iv.mean, iv.lo, iv.hi, iv.n]
        diffs[f"{x} -> {y}"] = d
    pai = {}
    for name in ("lab65-pai-t10-unset", "lab65-pai-t10-p08"):
        if name in runs:
            rep = runs[name]["report"]
            pai[name] = {
                "run": runs[name]["run"],
                **{f: rep["summary"].get(f) for f in (*ASSERTIONS, "mean_latency_s")},
            }
    if len(pai) == 2:
        u, p = (runs[n]["report"] for n in ("lab65-pai-t10-unset", "lab65-pai-t10-p08"))
        pai["between"] = distinct_answers(u, p)
        for field in (*ASSERTIONS, "latency_s"):
            iv = paired_bootstrap(twin_means([u], field), twin_means([p], field))
            pai["between"][field] = None if iv is None else [iv.mean, iv.lo, iv.hi, iv.n]
    # Distinct answers across arms, against the first run of the baseline.
    base = runs.get("lab65-t01-a")
    across = {}
    if base:
        for name, r in sorted(runs.items()):
            if name != "lab65-t01-a" and r["report"].get("dataset") == base["report"].get(
                "dataset"
            ):
                across[name] = distinct_answers(base["report"], r["report"])["answers_differ"]
    return {"arms": arms, "paired": diffs, "pydantic_ai": pai, "vs_t01_a": across}


def cmd_sweep(args: argparse.Namespace) -> None:
    runs = runs_by_experiment(args.prefix)
    table = sweep_table(runs)
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=2) + "\n")

    def iv(v: list[float] | None, d: int = 2) -> str:
        return "-" if v is None else f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"

    print(
        "| arm | distinct answers /20 | flips s/c/r | schema_valid | citations_valid |"
        " refusal_correct | latency s | output tokens |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for arm, r in table["arms"].items():
        f = r["flips"]
        print(
            f"| {arm} | {r['answers_differ']} | {f['schema_valid']}/{f['citations_valid']}/"
            f"{f['refusal_correct']} | {iv(r['schema_valid'])} | {iv(r['citations_valid'])} |"
            f" {iv(r['refusal_correct'])} | {iv(r['latency_s'], 1)} | {iv(r['output_tokens'], 0)} |"
        )
    print()
    for pair, d in table["paired"].items():
        print(pair, {k: (None if v is None else [round(x, 3) for x in v]) for k, v in d.items()})
    print()
    print(json.dumps(table["pydantic_ai"], indent=1))
    print(json.dumps(table["vs_t01_a"], indent=1))


# --- the one-token classifier -------------------------------------------------------------

LABELS = {"answer": ["yes"], "refuse": ["no"]}
CLASSIFY_SYSTEM = (
    "You check whether documentation excerpts are enough to answer a question. "
    "Reply with exactly one word: Yes if the excerpts contain the answer, No if they do not."
)


def classify_prompt(context: str, question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": CLASSIFY_SYSTEM},
        {
            "role": "user",
            "content": f"{context}\n\nQuestion: {question}\n\n"
            "Do these excerpts contain the answer? Reply Yes or No.",
        },
    ]


def dataset_cases(spec: str) -> Iterator[tuple[str, Any, Any]]:
    """Cases for a `name` or `name:N` (the first N) dataset spec, a path allowed for name."""
    from slop_academy.evals.datasets import load_dataset

    name, _, limit = spec.partition(":")
    ds = load_dataset(name)
    cases = ds.cases[: int(limit)] if limit else ds.cases
    for case in cases:
        yield ds.name, ds, case


def _scope(rt: Any, ds: Any):
    if getattr(ds, "retrieval", None) is None:
        return contextlib.nullcontext()
    return rt.retriever.scoped(ds.retrieval.sources, ds.retrieval.include_paths)


def score_record(gen: Any) -> dict[str, Any]:
    """The label scores of a classifier reply, as one JSON-ready dict."""
    from slop_academy.evals.calibration import label_position, label_scores

    i = label_position(gen.logprobs)
    if i is None:
        return {"position": None, "found": False, "decision": None}
    s = label_scores(gen.logprobs[i], LABELS)
    return {
        "position": i,
        "found": s.found,
        "covered": s.covered,
        "mass": s.mass,
        "p_answer": s.probs.get("answer"),
        "p_refuse": s.probs.get("refuse"),
        "decision": s.decision,
        "emitted": s.emitted,
        "log_odds_answer": s.log_odds("answer", "refuse") if s.found else None,
        "top": [[t.token, round(t.prob, 5)] for t in gen.logprobs[i].top[:6]],
    }


def cmd_classify(args: argparse.Namespace) -> None:
    from slop_academy.config import get_settings
    from slop_academy.engines.common import format_context
    from slop_academy.runtime import build_runtime

    settings = get_settings()
    client, tag = client_and_tag()
    rt = build_runtime(settings)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with out.open("w", encoding="utf-8") as f:
            for spec in args.dataset:
                for ds_name, ds, case in dataset_cases(spec):
                    with _scope(rt, ds):
                        chunks = rt.retriever.search(case.question)
                    started = time.monotonic()
                    gen = client.chat_once(
                        tag,
                        classify_prompt(format_context(chunks), case.question),
                        options={"temperature": 0, "num_predict": 3},
                        top_logprobs=20,
                        keep_alive=settings.ollama_keep_alive,
                    )
                    row = {
                        "id": case.id,
                        "dataset": ds_name,
                        "should_refuse": bool(case.should_refuse),
                        "text": gen.text,
                        "prompt_tokens": gen.prompt_tokens,
                        "seconds": round(time.monotonic() - started, 3),
                        **score_record(gen),
                    }
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(case.id, row["decision"], row.get("p_refuse"), flush=True)
    finally:
        rt.close()


# --- calibration report -------------------------------------------------------------------


def _half(case_id: str) -> int:
    """A fixed split of cases into two halves, by a hash of the id."""
    return hashlib.sha256(case_id.encode()).digest()[0] % 2


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def refusal_by_case(names: Iterable[str]) -> dict[str, bool]:
    """refusal_correct per case id from the named experiments' latest runs."""
    runs = runs_by_experiment("")
    out: dict[str, bool] = {}
    for name in names:
        if name not in runs:
            raise SystemExit(f"no run named {name}")
        for c in runs[name]["report"]["cases"]:
            v = (c.get("assertions") or {}).get("refusal_correct")
            if v is not None:
                out[c["id"]] = bool(v)
    return out


def calibration_report(
    rows: list[dict[str, Any]],
    refusal: dict[str, bool] | None = None,
    p_key: str = "p_refuse",
    bins: Sequence[int] = (10, 5),
) -> dict[str, Any]:
    """Accuracy per class, the reliability tables and the calibration error of a refuse /
    answer decision whose probability of refusing is `row[p_key]`. Rows without a label
    among the alternatives count as answering with no confidence and are reported apart."""
    from slop_academy.evals import calibration as cal
    from slop_academy.evals.stats import bootstrap_mean

    scored = [r for r in rows if r.get(p_key) is not None]
    missing = [r["id"] for r in rows if r.get(p_key) is None]
    p = [float(r[p_key]) for r in scored]
    should = [bool(r["should_refuse"]) for r in scored]
    refuse = [x > 0.5 for x in p]
    conf = [max(x, 1 - x) for x in p]
    right = [a == b for a, b in zip(refuse, should, strict=True)]

    def acc(sel: list[bool]) -> list[float] | None:
        vals = [float(r) for r, s in zip(right, sel, strict=True) if s]
        iv = bootstrap_mean(vals)
        return None if iv is None else [iv.mean, iv.lo, iv.hi, iv.n]

    out: dict[str, Any] = {
        "cases": len(rows),
        "no_label_in_top": missing,
        "accuracy": acc([True] * len(scored)),
        "accuracy_should_refuse": acc(should),
        "accuracy_should_answer": acc([not s for s in should]),
        "mean_confidence": sum(conf) / len(conf) if conf else None,
        "brier_refuse": cal.brier_score(p, should) if p else None,
    }
    for b in bins:
        iv = cal.ece_interval(conf, right, bins=b)
        out[f"ece_{b}"] = [iv.mean, iv.lo, iv.hi]
        out[f"table_{b}"] = [
            [t.lo, t.hi, t.count, t.confidence, t.accuracy]
            for t in cal.reliability_table(conf, right, b)
        ]
    if refusal is not None:
        ids = [r["id"] for r in scored if r["id"] in refusal]
        by_id = {r["id"]: r for r in scored}
        engine_ok = [refusal[i] for i in ids]
        cls_ok = [(by_id[i][p_key] > 0.5) == by_id[i]["should_refuse"] for i in ids]
        sr = [by_id[i]["should_refuse"] for i in ids]

        def rate(vals: list[bool], sel: list[bool]) -> list[float] | None:
            iv = bootstrap_mean([float(v) for v, s in zip(vals, sel, strict=True) if s])
            return None if iv is None else [iv.mean, iv.lo, iv.hi, iv.n]

        out["engine_vs_classifier"] = {
            "cases": len(ids),
            "engine_should_refuse": rate(engine_ok, sr),
            "engine_should_answer": rate(engine_ok, [not s for s in sr]),
            "classifier_should_refuse": rate(cls_ok, sr),
            "classifier_should_answer": rate(cls_ok, [not s for s in sr]),
            "both_wrong": sum(1 for e, c in zip(engine_ok, cls_ok, strict=True) if not e and not c),
            "engine_wrong_classifier_right": sum(
                1 for e, c in zip(engine_ok, cls_ok, strict=True) if not e and c
            ),
            "engine_right_classifier_wrong": sum(
                1 for e, c in zip(engine_ok, cls_ok, strict=True) if e and not c
            ),
        }
    # Temperature scaling on log-odds of refusing, fitted on one half, read on the other. The
    # classifier's rows carry the log-odds of answering, the stretch's those of refusing.
    halves = {0: [], 1: []}
    for r in scored:
        if r.get("log_odds_refuse_true") is not None:
            z = r["log_odds_refuse_true"]
        elif r.get("log_odds_answer") is not None:
            z = -r["log_odds_answer"]
        else:
            continue
        halves[_half(r["id"])].append((z, r["should_refuse"]))
    if halves[0] and halves[1]:
        fit, test = halves[0], halves[1]
        t = cal.fit_temperature([z for z, _ in fit], [y for _, y in fit])
        before = cal.scale([z for z, _ in test], 1.0)
        after = cal.scale([z for z, _ in test], t)
        ys = [y for _, y in test]

        def ece_of(ps: list[float]) -> float:
            c = [max(x, 1 - x) for x in ps]
            ok = [(x > 0.5) == y for x, y in zip(ps, ys, strict=True)]
            return cal.expected_calibration_error(c, ok, bins=5)

        out["temperature_scaling"] = {
            "fit_cases": len(fit),
            "test_cases": len(test),
            "temperature": t,
            "ece5_before": ece_of(before),
            "ece5_after": ece_of(after),
            "brier_before": cal.brier_score(before, ys),
            "brier_after": cal.brier_score(after, ys),
        }
    # How often a threshold on the confidence would keep only the cases it is right on.
    out["selective"] = [
        [
            th,
            sum(1 for c in conf if c >= th),
            (
                sum(1 for c, ok in zip(conf, right, strict=True) if c >= th and ok)
                / max(1, sum(1 for c in conf if c >= th))
            ),
        ]
        for th in (0.5, 0.9, 0.99, 0.999)
    ]
    return out


def cmd_calibrate(args: argparse.Namespace) -> None:
    rows = load_jsonl(args.rows)
    refusal = refusal_by_case(args.engine_run) if args.engine_run else None
    report = calibration_report(rows, refusal, p_key=args.p_key)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    for b in (10, 5):
        print(f"bins={b}: ECE {report[f'ece_{b}']}")
        print("| bin | cases | mean confidence | accuracy |")
        print("|---|---|---|---|")
        for lo, hi, n, c, a in report[f"table_{b}"]:
            if n:
                print(f"| {lo:.1f}-{hi:.1f} | {n} | {c:.3f} | {a:.3f} |")
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("table_")}, indent=1))


# --- the stretch: the confidence inside the engine's own answer ---------------------------


def refused_position(logprobs: Sequence[Any]) -> int | None:
    """Index of the token that starts the value of `"refused"` in a JSON reply made of these
    tokens: the first token after the key's colon that is not only whitespace."""
    text = ""
    starts = []
    for t in logprobs:
        starts.append(len(text))
        text += t.token
    m = re.search(r'"refused"\s*:\s*', text)
    if m is None:
        return None
    for i, s in enumerate(starts):
        if s + len(logprobs[i].token) > m.end() and logprobs[i].token.strip():
            return i
    return None


def cmd_answer_confidence(args: argparse.Namespace) -> None:
    from slop_academy.config import get_settings
    from slop_academy.engines.common import format_context, system_prompt
    from slop_academy.evals.calibration import label_scores
    from slop_academy.runtime import build_runtime
    from slop_academy.schemas import Answer

    settings = get_settings()
    client, tag = client_and_tag()
    rt = build_runtime(settings)
    schema = Answer.model_json_schema()
    sys_prompt = system_prompt(rt.guardrails, settings)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with out.open("w", encoding="utf-8") as f:
            for spec in args.dataset:
                for ds_name, ds, case in dataset_cases(spec):
                    with _scope(rt, ds):
                        chunks = rt.retriever.search(case.question)
                    messages = [
                        {"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": f"{format_context(chunks)}\n\nQuestion: {case.question}",
                        },
                    ]
                    started = time.monotonic()
                    gen = client.chat_once(
                        tag,
                        messages,
                        format=schema,
                        options={"temperature": 0, "num_predict": 1024},
                        top_logprobs=20,
                        keep_alive=settings.ollama_keep_alive,
                    )
                    row: dict[str, Any] = {
                        "id": case.id,
                        "dataset": ds_name,
                        "should_refuse": bool(case.should_refuse),
                        "seconds": round(time.monotonic() - started, 3),
                        "output_tokens": gen.output_tokens,
                    }
                    with contextlib.suppress(ValueError):
                        row["refused"] = json.loads(gen.text).get("refused")
                    i = refused_position(gen.logprobs)
                    if i is not None:
                        s = label_scores(gen.logprobs[i], {"true": [], "false": []})
                        row.update(
                            position=i,
                            token=gen.logprobs[i].token,
                            covered=s.covered,
                            p_refuse=s.probs.get("true"),
                            log_odds_refuse_true=s.log_odds("true", "false") if s.found else None,
                            top=[[t.token, round(t.prob, 5)] for t in gen.logprobs[i].top[:6]],
                        )
                    # Where the model chose between refusing and answering in prose first:
                    # the first token of the answer text.
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(case.id, row.get("refused"), row.get("p_refuse"), flush=True)
    finally:
        rt.close()


# --- why a seeded rerun differs ---------------------------------------------------------


def first_divergence(a: Sequence[Any], b: Sequence[Any]) -> int | None:
    """Index of the first generated token where two replies differ, or None when one is a
    prefix of the other (the same reply, or one stopped earlier)."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x.token != y.token:
            return i
    return None


def logprob_drift(a: Sequence[Any], b: Sequence[Any]) -> float:
    """The largest difference between the two replies' logprobs of the same chosen token,
    over the tokens before they first differ."""
    end = first_divergence(a, b)
    pairs = list(zip(a, b, strict=False))[: end if end is not None else None]
    return max((abs(x.logprob - y.logprob) for x, y in pairs), default=0.0)


def compare_replies(a: Any, b: Any) -> dict[str, Any]:
    return {
        "same_text": a.text == b.text,
        "first_divergence": first_divergence(a.logprobs, b.logprobs),
        "tokens": [len(a.logprobs), len(b.logprobs)],
        "logprob_drift": logprob_drift(a.logprobs, b.logprobs),
    }


FLUSH_PROMPT = "List three colours."


def cmd_determinism(args: argparse.Namespace) -> None:
    """The chain engine's first call for a few golden questions, three times per setting with
    a fixed seed: the first time the server sees the prompt, once more straight after (warm,
    the whole prompt cached) and once after a prompt that replaces the cache (later). The
    draw cannot explain a difference here, and the cache explains it only if `later` differs
    from `warm`. Half the cases run the seeded block first and half the greedy block, so each
    setting has cases where it is the first to see the prompt. A last call swaps the system
    prompt's canary for another, as a second process would have: a new process draws its
    own, so two eval runs never send quite the same prompt."""
    from slop_academy.config import get_settings
    from slop_academy.engines.common import system_prompt, user_prompt
    from slop_academy.runtime import build_runtime
    from slop_academy.schemas import Answer

    settings = get_settings()
    client, tag = client_and_tag()
    rt = build_runtime(settings)
    schema = Answer.model_json_schema()
    sys_prompt = system_prompt(rt.guardrails, settings)
    ps = httpx.get(f"{settings.ollama_base_url}/api/ps").json().get("models", [])
    result: dict[str, Any] = {
        "loaded": [[m.get("name"), m.get("context_length")] for m in ps],
        "canary_in_system_prompt": rt.guardrails.canary in sys_prompt,
        "cases": [],
    }
    settings_by_label = {"t07-seed": 0.7, "greedy": 0.0}
    pairs = ("first_vs_warm", "first_vs_later", "warm_vs_later", "later_vs_other_canary")
    other_canary = "SLOP-CANARY-" + hashlib.sha256(rt.guardrails.canary.encode()).hexdigest()[:12]

    def flush() -> None:  # a prompt sharing no prefix with the next one replaces the cache
        client.generate(tag, FLUSH_PROMPT, raw=True, options={"num_predict": 1})

    cases = [c for _, _, c in dataset_cases("golden")][args.skip : args.skip + args.cases]
    try:
        for n, case in enumerate(cases):
            chunks = rt.retriever.search(case.question)
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt(case.question, chunks)},
            ]
            other = [
                {**messages[0], "content": sys_prompt.replace(rt.guardrails.canary, other_canary)},
                messages[1],
            ]
            order = list(settings_by_label) if n % 2 == 0 else list(settings_by_label)[::-1]
            row: dict[str, Any] = {"id": case.id, "order": order}
            for label in order:
                options = {
                    "temperature": settings_by_label[label],
                    "seed": args.seed,
                    "num_predict": 400,
                }

                def call(messages: list[dict[str, Any]] = messages, options=options) -> Any:
                    return client.chat_once(
                        tag, messages, format=schema, options=options, logprobs=True
                    )

                flush()
                first = call()
                warm = call()
                flush()
                later = call()
                flush()
                swapped = call(other)
                row[label] = {
                    "first_vs_warm": compare_replies(first, warm),
                    "first_vs_later": compare_replies(first, later),
                    "warm_vs_later": compare_replies(warm, later),
                    "later_vs_other_canary": compare_replies(later, swapped),
                    "first_token_logprob": [
                        g.logprobs[0].logprob if g.logprobs else None
                        for g in (first, warm, later, swapped)
                    ],
                }
            result["cases"].append(row)
            print(json.dumps(row), flush=True)
    finally:
        rt.close()
    for label in settings_by_label:
        for opened in (True, False):
            group = [r for r in result["cases"] if (r["order"][0] == label) == opened]
            for pair in pairs:
                same = sum(1 for r in group if r[label][pair]["same_text"])
                key = f"{label} ({'first' if opened else 'second'} block) {pair} same"
                result[key] = f"{same}/{len(group)}"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=1))


# --- entry point --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("census", help="count tokens by kind of text")
    p.add_argument("--out", default="lab65/census.jsonl")
    p.add_argument(
        "--report", help="report.json to take JSON samples from (default: latest chain run)"
    )
    p.set_defaults(func=cmd_census)
    p = sub.add_parser("template", help="render the chat template and price the scaffolding")
    p.add_argument("--out", default="lab65/template.json")
    p.set_defaults(func=cmd_template)
    p = sub.add_parser("sweep", help="the sampling sweep table from the lab65-* runs")
    p.add_argument("--prefix", default="lab65-")
    p.add_argument("--out")
    p.set_defaults(func=cmd_sweep)
    for name, func, default in (
        ("classify", cmd_classify, "lab65/classify.jsonl"),
        ("answer-confidence", cmd_answer_confidence, "lab65/answer-confidence.jsonl"),
    ):
        p = sub.add_parser(name)
        p.add_argument("--out", default=default)
        p.add_argument(
            "--dataset",
            action="append",
            help="name, name:N for the first N, or a path (repeatable;"
            " default golden-hard and golden:40)",
        )
        p.set_defaults(func=func)
    p = sub.add_parser("determinism", help="seeded reruns with and without the prompt cache")
    p.add_argument("--out", default="lab65/determinism.json")
    p.add_argument("--cases", type=int, default=6)
    p.add_argument("--skip", type=int, default=0, help="start after this many golden cases")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_determinism)
    p = sub.add_parser("calibrate", help="accuracy, reliability table and ECE of a JSONL file")
    p.add_argument("rows")
    p.add_argument(
        "--engine-run",
        action="append",
        help="experiment whose refusal_correct to set beside (repeatable)",
    )
    p.add_argument("--p-key", default="p_refuse")
    p.add_argument("--out")
    p.set_defaults(func=cmd_calibrate)
    args = parser.parse_args(argv)
    if getattr(args, "dataset", "unset") is None:
        args.dataset = ["golden-hard", "golden:40"]
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
