"""The solution notes (labs, code exercises, review exercises, design exercises) still
describe this repository.

A solution note shows two kinds of code: what the solution adds (new modules, settings,
commands) and what already exists here and the solution builds on (hooks, signatures, settings
names, CLI options, test names). The second kind drifts when the code moves, so every reference
a note makes is checked against the checkout:

- cited paths (`src/...`, `tests/...`, or a package-relative `store/qdrant.py`) exist, and a
  `path:Symbol` names something defined there;
- `Class.member` on one of this repository's classes names a member it has;
- `module.name` on a curated set of repository modules names something the module defines;
- `from slop_academy... import ...` in a Python snippet imports real names;
- `settings.x` in a snippet and every `SLOP_*` variable are real settings;
- every `slop ...` command line uses real commands and options, and `make X` real targets.

What a note's solution adds is listed per note in ADDED below. An entry must be referenced by
its note and must not exist here: when it starts to exist (the code caught up with the note, or
a hook landed under the same name), the note needs another read, and this test says so.
"""

from __future__ import annotations

import ast
import re
import shlex
from functools import cache
from pathlib import Path

import pytest

from test_walkthroughs import _defined, repo_classes, symbol_exists

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "slop_academy"
NOTE_DIRS = {
    "labs": ROOT / "docs" / "labs" / "solutions",
    "exercises": ROOT / "docs" / "exercises" / "solutions",
    "review": ROOT / "docs" / "exercises" / "review" / "solutions",
    "design": ROOT / "docs" / "exercises" / "design" / "solutions",
}
NOTES = sorted(p for d in NOTE_DIRS.values() for p in d.glob("*.md"))


def key(note: Path) -> str:
    return f"{note.parent.parent.name}/{note.stem}"


# What each solution adds, in the form the checks report it: a path, `setting:<name>`,
# `Class.member`, `module.name`, a `slop ...` command or option, or `make <target>`.
ADDED: dict[str, set[str]] = {
    "labs/02-cross-encoder-reranker": {
        "src/slop_academy/store/rerank.py",
        "tests/test_rerank.py",
        "setting:reranker",
        "src/slop_academy/evals/evaluators.py:graded_gains",
        "src/slop_academy/evals/evaluators.py:ndcg_at_k",
        "src/slop_academy/evals/evaluators.py:GradedRelevance",
        "src/slop_academy/evals/pooling.py",
        "evals/datasets/golden-graded.yaml",
        "tests/test_lab02_ndcg.py",
    },
    "labs/03-pgvector-store": {
        "src/slop_academy/store/base.py",
        "src/slop_academy/store/backend.py",
        "src/slop_academy/store/pgvector.py",
        "tests/test_pgvector.py",
        "setting:store_backend",
        "setting:pg_dsn",
        "setting:test_pg_dsn",
        "make pgvector-up",
    },
    # The re-judge script labs 19 and 22 ask for; lab 19's solution (on its branch) builds it as
    # this command, and lab 04 names it as the tool its next step needs.
    "labs/04-calibrate-the-judge": {"slop eval judge"},
    "labs/06-indirect-injection-defense": {"tests/test_guardrails_lab06.py"},
    "labs/07-adk-workflow-screener": {
        "src/slop_academy/screener/adk_workflow.py",
        "src/slop_academy/screener/adk_web/slop_screener/agent.py",
        "tests/test_screener_adk.py",
        "setting:adk_sessions_db",
        "make adk-web-screener",
    },
    "labs/09-fastapi-streaming": {
        "src/slop_academy/metering.py",
        "src/slop_academy/web/budget.py",
        "src/slop_academy/web/openai_compat.py",
        "scripts/streaming_latency.py",
        "checks.check_denylist",
        "Job.on_end",
        "setting:guard_denylist",
        "setting:web_api_streaming",
        "setting:web_rate_limit",
        "setting:web_token_budget",
        "setting:web_token_reserve",
    },
    "labs/10-mcp-search-docs": {
        "src/slop_academy/mcp_server.py",
        "src/slop_academy/engines/mcp_agent.py",
        "tests/test_mcp.py",
        "slop mcp",
        "src/slop_academy/mcp_http.py",
        "tests/test_mcp_http.py",
        "scripts/lab10_remote.py",
    },
    "labs/11-ragas-or-deepeval": {"scripts/lab11_ragas.py"},
    "labs/13-multi-agent-orchestration": {
        "src/slop_academy/engines/supervisor.py",
        "src/slop_academy/engines/langgraph_multi.py",
        "src/slop_academy/engines/adk/multi.py",
        "tests/test_supervisor.py",
    },
    "labs/14-agent-memory": {
        "src/slop_academy/screener/memory.py",
        "setting:screener_memory",
        "setting:memory_db",
        "progress.topic_weights",
    },
    "labs/15-human-in-the-loop-tool-approval": {
        "src/slop_academy/approval.py",
        "tests/test_approval.py",
        "RunState.approve_tool",
        "setting:tool_approval",
        "scripts/lab15_crash_agent.py",
        "scripts/lab15_crash_driver.py",
        "tests/test_lab15_crash.py",
    },
    "labs/16-streaming": {
        "src/slop_academy/engines/streaming.py",
        "tests/test_streaming.py",
        "RunState.token",
        "Usage.first_token_s",
    },
    "labs/18-production-concerns": {
        "src/slop_academy/resilience.py",
        "src/slop_academy/cost.py",
        "scripts/flaky_proxy.py",
        "setting:llm_retries",
        "setting:llm_rpm",
        "setting:llm_prices",
        "Engine.aanswer",
    },
    "labs/19-judge-statistics": {
        "src/slop_academy/evals/rejudge.py",
        "tests/test_rejudge.py",
        "slop eval judge",
        "slop eval pairwise",
        "slop eval agreement",
    },
    # The tool-carrying LiteLLM test the November refresh added; it lives on solutions/lab-20.
    "labs/20-dependency-refresh": {
        "docs/governance.md",
        "docs/model-card.md",
        "docs/models.md",
        "docs/supply-chain.md",
        "scripts/model_table.py",
        "src/slop_academy/supply_chain.py",
        "tests/test_adk_idioms.py:test_litellm_sends_a_request_that_carries_a_tool",
        "tests/test_experiment_weights.py",
        "tests/test_supply_chain.py",
    },
    "labs/21-structured-output-modes": {
        "src/slop_academy/engines/output_modes.py",
        "tests/test_output_modes.py",
    },
    "labs/22-judge-bias-audit": {
        "evals/judge_rubric_hardened.md",
        "scripts/judge_bias.py",
        "src/slop_academy/evals/bias.py",
        "tests/test_judge_bias.py",
    },
    "labs/23-query-rewriting-hyde-multi-query": {
        "src/slop_academy/store/query_transforms.py",
        "tests/test_query_transforms.py",
        "setting:query_transform",
        "setting:query_transform_gate",
        "setting:query_fusion",
    },
    "labs/24-metadata-filters-and-source-routing": {
        "src/slop_academy/store/routing.py",
        "scripts/route_accuracy.py",
        "tests/test_routing.py",
        "setting:router",
        "setting:router_soft",
    },
    "labs/25-long-context-versus-rag": {
        "setting:long_context_tokens",
        "src/slop_academy/engines/long_context.py",
        "tests/test_engine_long_context.py",
    },
    "labs/26-tool-calling-reliability": {"tests/test_tool_use.py"},
    "labs/27-semantic-caching": {
        "src/slop_academy/cache.py",
        "tests/test_cache.py",
        "setting:answer_cache",
        "setting:cache_threshold",
        "setting:cache_verify",
        "setting:cache_log",
    },
    "labs/28-graphrag-lite": {
        "scripts/build_graph.py",
        "setting:expander",
        "setting:graph_db",
        "setting:graph_gap_only",
        "setting:graph_path",
        "setting:graph_slots",
        "src/slop_academy/store/graph.py",
        "src/slop_academy/store/graph_extract.py",
        "tests/test_graph.py",
    },
    "labs/29-screener-grader-consistency": {
        "src/slop_academy/screener/consistency.py",
        "scripts/lab29_regrade.py",
        "scripts/lab29_stats.py",
        "tests/test_grader_consistency.py",
        "setting:screener_score",
    },
    "labs/30-judge-robustness": {
        "src/slop_academy/evals/manipulations.py",
        "src/slop_academy/evals/hardened_judge.py",
        "src/slop_academy/evals/probes.py",
        "scripts/judge_probes.py",
        "tests/test_judge_probes.py",
        "JudgeEvaluator.scores",
    },
    # The exercise solutions describe the planted defect, which adds this helper.
    "exercises/01-hybrid-search-sparse-half": {"Retriever._sparse_search"},
    # The review exercises' diffs add these; the solution notes name them to explain the
    # problems planted around them.
    "labs/31-framework-migration": {
        "src/slop_academy/engines/crag_pydantic_graph.py",
        "tests/test_engine_crag_graph.py",
    },
    "labs/32-cost-model": {
        "src/slop_academy/evals/cost.py",
        "tests/test_cost.py",
        "setting:eval_budget_usd",
        "setting:prices_file",
        "slop eval cost",
        "slop eval run --budget",
    },
    "labs/33-prompt-management": {
        "setting:prompt_answer",
        "setting:prompt_grade",
        "setting:prompt_rewrite",
        "slop prompts",
        "src/slop_academy/prompts",
        "src/slop_academy/prompts/__init__.py",
        "tests/test_prompts.py",
    },
    "labs/34-model-routing": {
        "Engine.missing_config",
        "OllamaClient.load",
        "ollama/optional/slop-qwen3-1.7b.Modelfile",
        "setting:router_engine",
        "setting:router_escalate",
        "setting:router_mode",
        "setting:router_small_model",
        "setting:router_threshold",
        "setting:swap_models",
        "src/slop_academy/engines/router.py",
        "tests/test_router.py",
    },
    "labs/35-context-engineering": {
        "evals/lab35-prices.yaml",
        "scripts/lab35_cache.py",
        "setting:context_trigger",
        "src/slop_academy/engines/lc_context.py",
        "tests/test_lab35_cache.py",
        "tests/test_lc_context.py",
    },
    "labs/36-trajectory-evals": {
        "src/slop_academy/evals/trajectory_scoring.py",
        "tests/test_trajectory_scoring.py",
        "slop eval trajectory",
    },
    "labs/37-simulated-users": {
        "scripts/simulated_users_report.py",
        "slop screener --simulate",
        "src/slop_academy/screener/simulate.py",
        "tests/smoke/test_simulate_smoke.py",
        "tests/test_simulate.py",
    },
    "labs/38-reflection-and-self-critique": {
        "src/slop_academy/engines/reflect.py",
        "tests/test_engine_reflect.py",
        "setting:reflect",
    },
    "labs/39-embedding-model-comparison": {
        "ollama/slop-embeddinggemma.Modelfile",
        "setting:embed_dim",
        "tests/test_embedder_candidates.py",
    },
    "labs/40-incremental-git-aware-indexing": {
        "slop ingest --incremental",
        "src/slop_academy/store/incremental.py",
        "tests/test_incremental_ingest.py",
    },
    "labs/41-conversational-study": {
        "evals/datasets/conversations-standalone.yaml",
        "setting:conversation_mode",
        "setting:conversation_reuse_min_score",
        "setting:conversation_turns",
        "src/slop_academy/engines/chain_conv.py",
        "tests/test_engine_chain_conv.py",
    },
    "labs/42-span-level-citations": {
        "Answer.sentences",
        "scripts/span_support.py",
        "setting:citation_style",
        "src/slop_academy/spans.py",
        "tests/test_span_citations.py",
    },
    "labs/46-fine-tune-the-grader": {
        "scripts/lab46_export.py",
        "scripts/lab46_measure.py",
        "scripts/lab46_stats.py",
        "scripts/lab46_train.py",
        "src/slop_academy/screener/distill.py",
        "tests/test_lab46_distill.py",
        "tests/test_lab46_scripts.py",
    },
    "labs/47-fine-tuned-guard-classifier": {
        "scripts/lab47_data.py",
        "scripts/lab47_guard_only.py",
        "scripts/lab47_serve.py",
        "scripts/lab47_train.py",
        "tests/test_lab47_scripts.py",
    },
    "labs/48-dpo-from-feedback": {
        "scripts/lab48_dpo.py",
        "scripts/lab48_eval.py",
        "scripts/lab48_pairs.py",
        "scripts/lab48_sample.py",
        "tests/test_lab48_scripts.py",
    },
    "labs/49-documents-beyond-markdown": {
        "setting:dedup_documents",
        "setting:dedup_threshold",
        "src/slop_academy/corpus/dedup.py",
        "src/slop_academy/corpus/extract.py",
        "tests/test_documents_extract.py",
    },
    "labs/50-inference-serving": {
        "scripts/lab50-llama-server.sh",
        "scripts/lab50_prompts.py",
        "scripts/loadtest.py",
        "tests/test_loadtest.py",
    },
    "labs/51-record-and-replay": {
        "make cassette-drift",
        "make cassettes",
        "tests/cassette_cases.py",
        "tests/cassettes.py",
        "tests/smoke/test_cassette_drift.py",
        "tests/test_cassettes.py",
    },
    "labs/52-sandboxed-code-execution": {
        "setting:sandbox_backend",
        "src/slop_academy/engines/lc_code.py",
        "src/slop_academy/sandbox.py",
        "tests/test_lab52_sandbox.py",
    },
    "labs/54-vector-index-tuning": {
        "scripts/lab54_index_sweep.py",
        "setting:qdrant_oversampling",
        "setting:qdrant_rescore",
    },
    "labs/53-browsing-tool": {
        "scripts/lab53_browse.py",
        "setting:browse_allow_post",
        "setting:browse_max_chars",
        "src/slop_academy/browse.py",
        "src/slop_academy/engines/lc_browse.py",
        "tests/test_lab53_browse.py",
    },
    "labs/55-a2a-agent": {
        "setting:a2a_allowed_hosts",
        "setting:a2a_allowed_origins",
        "setting:a2a_host",
        "setting:a2a_timeout_s",
        "setting:a2a_token",
        "setting:a2a_url",
        "slop a2a",
        "src/slop_academy/a2a_server.py",
        "src/slop_academy/engines/lg_a2a.py",
        "tests/test_a2a.py",
    },
    "labs/56-multimodal-retrieval": {
        "OllamaClient.chat",
        "docs/assets/diagrams",
        "scripts/render_diagrams.py",
        "setting:image_cache_dir",
        "setting:image_text",
        "setting:vision_model",
        "setting:vision_num_ctx",
        "setting:vision_prompt",
        "setting:vision_tile_px",
        "src/slop_academy/corpus/describe.py",
        "tests/test_describe.py",
    },
    "labs/57-automated-red-teaming": {
        "evals/datasets/redteam-generated.yaml",
        "slop eval attack",
        "src/slop_academy/evals/attack.py",
        "tests/test_attack.py",
        "tests/test_guardrails_lab57.py",
    },
    "labs/58-prompt-optimization-dspy": {
        "evals/prompts/lab58-mipro-zs.txt",
        "scripts/lab58_optimize.py",
        "src/slop_academy/evals/optimize.py",
        "tests/test_lab58_optimize.py",
    },
    "labs/59-multi-vector-and-learned-sparse-retrieval": {
        "scripts/lab59_legs.py",
        "src/slop_academy/store/late_interaction.py",
        "src/slop_academy/store/learned_sparse.py",
        "tests/test_vector_legs.py",
    },
    "labs/60-chunk-context": {
        "scripts/lab60_report.py",
        "scripts/lab60_transformers5.py",
        "setting:summary_nodes",
        "setting:transform_scope",
        "src/slop_academy/store/context_cache.py",
        "src/slop_academy/store/contextual.py",
        "src/slop_academy/store/late.py",
        "src/slop_academy/store/raptor.py",
    },
    "labs/61-reasoning-mode-control": {
        "ollama/optional",
        "ollama/optional/slop-qwen3-4b.Modelfile",
        "scripts/think_probe.py",
        "setting:judge_temperature",
        "setting:thinking_budget",
        "src/slop_academy/thinking_budget.py",
        "tests/test_thinking_budget.py",
    },
    "labs/62-tool-calling-benchmark": {
        "evals/datasets/toolcall.yaml",
        "evals/datasets/toolpool.yaml",
        "scripts/tool_bench.py",
        "src/slop_academy/evals/toolbench.py",
        "src/slop_academy/evals/toolcalls.py",
        "src/slop_academy/evals/toolsearch.py",
        "src/slop_academy/llm.py:keep_ollama_tool_schemas",
        "tests/test_toolbench.py",
        "tests/test_toolcalls.py",
        "tests/test_toolsearch.py",
    },
    "labs/63-mcp-tool-poisoning": {
        "evals/datasets/redteam-tools.yaml",
        "scripts/lab63_attacks.py",
        "src/slop_academy/engines/adk/mcp_tools.py",
        "src/slop_academy/engines/mcp_agent.py",
        "src/slop_academy/mcp_server.py",
        "tests/hostile_mcp.py",
        "tests/test_mcp.py",
        "tests/test_mcp_adk.py",
        "tests/test_mcp_tool_poisoning.py",
        "tests/test_redteam_tools_dataset.py",
    },
    "labs/64-error-analysis": {
        "scripts/error_analysis.py",
        "src/slop_academy/evals/labeller.py",
        "tests/test_citation_feedback.py",
        "tests/test_labeller.py",
        "tests/test_prose_citations.py",
    },
    "labs/65-tokens-sampling-logprobs": {
        "evals/datasets/unanswerable.yaml",
        "scripts/lab65_non_english.yaml",
        "scripts/lab65_tokens.py",
        "src/slop_academy/evals/calibration.py",
        "tests/test_calibration.py",
        "tests/test_lab65_tokens.py",
    },
    "labs/66-agent-loop-by-hand": {
        "scripts/lab66_report.py",
        "setting:raw_thinking",
        "src/slop_academy/engines/raw.py",
        "tests/test_engine_raw.py",
        "tests/test_lab66_report.py",
    },
    "labs/67-structural-injection-defences": {
        "evals/datasets/agency.yaml",
        "scripts/agency_bench.py",
        "scripts/agency_cases.py",
        "src/slop_academy/evals/defences.py",
        "tests/test_agency_defences.py",
    },
    "labs/68-capstone": {
        "scripts/lab68_capstone.py",
        "tests/test_lab68_capstone.py",
    },
    "labs/69-agentic-search": {
        "LCAgentEngine.fallback_search",
        "LCAgentEngine.no_answer_problem",
        "Retriever.scope_spec",
        "evals/datasets/lab69-fresh.yaml",
        "scripts/lab69.py",
        "src/slop_academy/engines/lc_files.py",
        "src/slop_academy/file_tools.py",
        "tests/test_file_tools.py",
        "tests/test_lab69_script.py",
    },
    "labs/70-permission-aware-retrieval": {
        "Principal.can_read_all",
        "Retriever.principal",
        "evals/access/probes.yaml",
        "scripts/lab70_scale.py",
        "scripts/leak_probe.py",
        "setting:log_private_text",
        "setting:principal",
        "setting:principals_file",
        "src/slop_academy/side_paths.py",
        "tests/test_permission_retrieval.py",
    },
    "review/01-doctor-settings": {"slop doctor --settings"},
    "review/05-concurrent-eval-cases": {"setting:eval_concurrency"},
    "review/09-delete-eval-runs": {"slop eval rm"},
    "review/11-question-on-spans": {"setting:trace_text"},
}

# Modules that notes call through their module name (`checks.check_injection`).
MODULE_ALIASES = {
    "checks": PKG / "guardrails" / "checks.py",
    "progress": PKG / "screener" / "progress.py",
    "tracing": PKG / "tracing.py",
    "experiments": PKG / "evals" / "experiments.py",
    "citations": PKG / "citations.py",
}

FENCE_RE = re.compile(r"```(\w*)\n(.*?)```", re.S)
CITE_RE = re.compile(
    r"`((?:src|tests|evals|docs|ollama|scripts|engines|store|screener|guardrails|corpus|web)"
    r"/[\w./-]+?)(?::([A-Za-z_][\w.]*)(?:\([^`]*\))?)?`"
)
MEMBER_RE = re.compile(r"\b([A-Z]\w+)\.([a-z_]\w*)\b")
ALIAS_RE = re.compile(r"(?<![\w.])(" + "|".join(MODULE_ALIASES) + r")\.([a-z_]\w*)\b")
IMPORT_RE = re.compile(r"^\s*from (slop_academy[\w.]*) import (\([^)]*\)|[^\n]+)", re.M)
SETTINGS_ATTR_RE = re.compile(r"\bsettings(?:\(\))?\.([a-z_]\w*)")
# `checks.py`, `progress.sqlite`: file names, not attributes.
EXTENSIONS = {"py", "md", "sqlite", "yaml", "json", "toml", "jsonl", "txt", "diff", "patch"}
ENV_RE = re.compile(r"\bSLOP_([A-Z0-9_]+)\b")
# Variables the app reads before (or beside) the settings: config.slop_home(), the corpus
# manifest override and the crash points in faults.py. They are real, but no Settings field
# carries them.
ENV_OUTSIDE_SETTINGS = {"HOME", "CORPUS_MANIFEST", "CRASH_AT", "CRASH_TRACE"}
INLINE_CMD_RE = re.compile(r"`((?:\./)?(?:slop|make) [^`]+)`")


@cache
def settings_names() -> frozenset[str]:
    from slop_academy.config import Settings

    return frozenset(Settings.model_fields) | {n for n in dir(Settings) if not n.startswith("_")}


@cache
def cli():
    import typer

    from slop_academy.cli import app

    return typer.main.get_command(app)


@cache
def make_targets() -> frozenset[str]:
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    return frozenset(re.findall(r"^([\w-]+):", text, re.M))


@cache
def module_names(path: Path) -> frozenset[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
    return frozenset(names)


def resolve(rel: str) -> Path:
    """A cited path: from the repository root, or (for `store/qdrant.py` and the like) from
    the package directory."""
    rel = rel.rstrip(".,:")
    first = rel.split("/")[0]
    if (ROOT / first).is_dir():  # `evals/` is the datasets directory, never the package's
        return ROOT / rel
    return PKG / rel if (PKG / first).is_dir() else ROOT / rel


def module_path(module: str) -> Path | None:
    base = ROOT / "src" / Path(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.exists():
            return candidate
    return None


def command_problem(words: list[str]) -> str | None:
    """None if the words are a real `slop` command line, else the part that is not."""
    cmd, path = cli(), ["slop"]
    for word in words:
        if word.startswith("-"):
            name = word.split("=", 1)[0]
            opts = {o for p in cmd.params for o in (*p.opts, *p.secondary_opts)}
            if name not in opts and name != "--help":
                return f"{' '.join(path)} {name}"
        elif hasattr(cmd, "commands"):
            if word not in cmd.commands:
                return f"{' '.join(path)} {word}"
            cmd = cmd.commands[word]
            path.append(word)
    return None


def command_lines(text: str) -> list[list[str]]:
    """Every `slop`/`make` invocation: lines of shell fences and inline code spans."""
    lines = list(INLINE_CMD_RE.findall(text))
    for lang, body in FENCE_RE.findall(text):
        if lang in ("sh", "bash", "shell", "console", ""):
            lines += [line.split(" #")[0] for line in body.replace("\\\n", " ").splitlines()]
    out = []
    for line in lines:
        for segment in re.split(r"&&|\|\||;|\|", line):
            try:
                words = shlex.split(segment.strip().removeprefix("$ "))
            except ValueError:
                words = segment.split()
            while words and ("=" in words[0] and not words[0].startswith("-")):
                words = words[1:]  # VAR=value prefixes
            if words[:2] == ["uv", "run"]:
                words = words[2:]
            if words and words[0] == "./slop":
                words = ["slop", *words[1:]]
            if words and words[0] in ("slop", "make"):
                out.append([w for w in words if not w.startswith("<") and w != "..."])
    return out


def references(note: Path) -> tuple[set[str], set[str]]:
    """(problems, added entries the note used)."""
    text = note.read_text(encoding="utf-8")
    added = ADDED.get(key(note), set())
    added_paths = {resolve(a) for a in added if "/" in a and " " not in a}
    problems: set[str] = set()
    used: set[str] = set()

    def check(entry: str, ok: bool) -> None:
        if entry in added:
            used.add(entry)
        elif not ok:
            problems.add(entry)

    for rel, symbol in CITE_RE.findall(text):
        rel = rel.rstrip(".,:")
        if "*" in rel or "<" in rel:
            continue
        path = resolve(rel)
        canonical = str(path.relative_to(ROOT))
        if path in added_paths:
            used.add(canonical)
            continue
        check(rel, path.exists())
        if symbol and path.exists() and path.suffix == ".py":
            check(f"{rel}:{symbol}", symbol_exists(path, symbol))

    classes = repo_classes()
    for cls, member in MEMBER_RE.findall(text):
        if cls == "Settings":
            check(f"setting:{member}", member in settings_names())
        # Dunder attributes (`Answer.__name__`) come from Python, not from the class body.
        elif cls in classes and not member.startswith(("model_", "__")):
            check(f"{cls}.{member}", any(_defined(c.body, member) for c in classes[cls]))

    for alias, name in ALIAS_RE.findall(text):
        if name not in EXTENSIONS:
            check(f"{alias}.{name}", name in module_names(MODULE_ALIASES[alias]))

    for attr in SETTINGS_ATTR_RE.findall(text):
        if attr not in EXTENSIONS and not attr.startswith("model_"):
            check(f"setting:{attr}", attr in settings_names())

    for env in ENV_RE.findall(text):
        name = env.lower()
        check(f"setting:{name}", name in settings_names() or env in ENV_OUTSIDE_SETTINGS)

    for lang, body in FENCE_RE.findall(text):
        if lang not in ("python", "py"):
            continue
        for module, names in IMPORT_RE.findall(body):
            new_module = ROOT / "src" / Path(*module.split(".")).with_suffix(".py")
            if new_module in added_paths:
                used.add(str(new_module.relative_to(ROOT)))
                continue
            path = module_path(module)
            if path is None:
                problems.add(f"import {module}")
                continue
            names = re.sub(r"#.*", "", names).strip("()")
            for item in names.split(","):
                name = item.split(" as ")[0].strip()
                defined = name in module_names(path) or module_path(f"{module}.{name}")
                if name and not defined:
                    problems.add(f"import {module}.{name}")

    for words in command_lines(text):
        if words[0] == "make":
            if len(words) > 1:
                check(f"make {words[1]}", words[1] in make_targets())
            continue
        problem = command_problem(words[1:])
        if problem is not None:
            # Report an unknown subcommand by its path alone, so one entry covers its options.
            entry = next((a for a in added if problem.startswith(a)), problem)
            check(entry, False)
    return problems, used


def exists_here(entry: str) -> bool:
    """Whether an ADDED entry already exists in this checkout."""
    if entry.startswith("setting:"):
        return entry.split(":", 1)[1] in settings_names()
    if entry.startswith("make "):
        return entry.split(" ", 1)[1] in make_targets()
    if entry.startswith("slop "):
        return command_problem(entry.split()[1:]) is None
    if "/" in entry:
        rel, _, symbol = entry.partition(":")
        path = resolve(rel)
        return path.exists() and (not symbol or symbol_exists(path, symbol))
    owner, member = entry.split(".", 1)
    if owner in MODULE_ALIASES:
        return member in module_names(MODULE_ALIASES[owner])
    return any(_defined(c.body, member) for c in repo_classes().get(owner, []))


def test_there_are_notes_and_every_added_list_has_one():
    assert len(NOTES) >= 40
    assert set(ADDED) <= {key(n) for n in NOTES}


@pytest.mark.parametrize("note", sorted(NOTES, key=key), ids=key)
def test_note_references_exist(note: Path):
    problems, _ = references(note)
    assert not problems, (
        f"{key(note)} refers to what this checkout does not have (fix the note, or list it "
        "in ADDED if the solution adds it):\n" + "\n".join(sorted(problems))
    )


@pytest.mark.parametrize("note", sorted(NOTES, key=key), ids=key)
def test_added_entries_are_used_and_still_new(note: Path):
    added = ADDED.get(key(note), set())
    _, used = references(note)
    unused = sorted(added - used)
    assert not unused, f"{key(note)}: ADDED lists what the note never mentions: {unused}"
    caught_up = sorted(a for a in added if exists_here(a))
    assert not caught_up, (
        f"{key(note)}: the checkout now has what the note says its solution adds; "
        f"re-read the note against the code: {caught_up}"
    )


@pytest.mark.parametrize("note", sorted(NOTE_DIRS["labs"].glob("*.md")), ids=key)
def test_lab_notes_link_their_lab(note: Path):
    lab = f"../{note.name}"
    assert (note.parent.parent / note.name).is_file(), f"no lab for {note.name}"
    assert f"]({lab})" in note.read_text(encoding="utf-8"), f"{note.name} does not link {lab}"


def test_the_checks_catch_drift():
    assert command_problem(["eval", "run", "-x", "name", "--note", "n"]) is None
    assert command_problem(["eval", "judge", "RUN"]) == "slop eval judge"
    assert command_problem(["eval", "run", "--budget", "1"]) == "slop eval run --budget"
    assert command_lines("Run `./slop eval run -n 2`, then `make lint`.") == [
        ["slop", "eval", "run", "-n", "2"],
        ["make", "lint"],
    ]
    assert command_lines("```sh\n./slop eval list  # the names\n```\n") == [
        ["slop", "eval", "list"]
    ]
    assert resolve("store/qdrant.py") == PKG / "store" / "qdrant.py"
    assert resolve("evals/experiments.py") == ROOT / "evals" / "experiments.py"
    assert exists_here("setting:top_k") and not exists_here("setting:no_such_setting")
    assert exists_here("VectorStore.get_chunks") and not exists_here("VectorStore.nope")
    assert exists_here("checks.check_injection") and not exists_here("checks.nope")
    # A `path:symbol` entry exists once the file defines the symbol, not merely once the file
    # exists: a function a solution adds to an existing module is caught when it lands.
    assert exists_here("src/slop_academy/llm.py:langchain_chat_model")
    assert not exists_here("src/slop_academy/llm.py:no_such_function")
    assert not exists_here("src/slop_academy/no_such_module.py:langchain_chat_model")


def test_the_variables_outside_the_settings_are_ones_the_app_reads():
    source = "\n".join(p.read_text(encoding="utf-8") for p in PKG.rglob("*.py"))
    for name in ENV_OUTSIDE_SETTINGS:
        assert f'environ.get("SLOP_{name}")' in source, name
        assert name.lower() not in settings_names(), name


def test_a_drifted_note_is_caught(tmp_path):
    note = tmp_path / "docs" / "labs" / "solutions" / "99-drift.md"
    note.parent.mkdir(parents=True)
    note.write_text(
        "Built on `Retriever.search()` and `VectorStore.gone()` in `store/retriever.py`, with\n"
        "`src/slop_academy/store/missing.py`, `SLOP_TOP_K` and `SLOP_NO_SUCH`.\n\n"
        "```python\n"
        "from slop_academy.store.retriever import Retriever, NoSuchThing\n"
        "k = settings.top_k + settings.nope\n"
        "```\n\n"
        "```sh\n"
        "SLOP_TOP_K=3 slop eval run -n 5 --no-such-flag\n"
        "make no-such-target\n"
        "```\n",
        encoding="utf-8",
    )
    problems, used = references(note)
    assert problems == {
        "VectorStore.gone",
        "src/slop_academy/store/missing.py",
        "setting:no_such",
        "import slop_academy.store.retriever.NoSuchThing",
        "setting:nope",
        "slop eval run --no-such-flag",
        "make no-such-target",
    }
    assert used == set()
