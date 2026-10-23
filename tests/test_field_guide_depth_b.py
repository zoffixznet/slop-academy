"""The PydanticAI, Google ADK, evals and guardrails field-guide pages keep their structure,
point at code that exists, and answer at least ten questions each.

Every `path.py:Symbol` pointer must name a symbol defined in that file (nested names resolve
the way tests/test_walkthroughs.py resolves them), every `SLOP_*` setting named must be a
`Settings` field, and every lab or exercise a page sends the reader to must exist.
"""

import re
from pathlib import Path

import pytest

from slop_academy.config import Settings
from test_walkthroughs import symbol_exists

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "field-guide"
PAGES = [
    GUIDE / f"{name}.md" for name in ("pydantic-ai", "google-adk", "evals", "guardrails-and-safety")
]
SECTIONS = [
    "## The concept",
    "## Where this repo uses it",
    "## Design trade-offs and alternatives",
    "## Gotchas actually hit in this codebase",
    "## Common mistakes",
    "## How to debug it",
    "## In production",
    "## Questions you should be able to answer",
]
SYMBOL_RE = re.compile(r"`((?:src|tests)/[\w./-]+\.py):([A-Za-z_][\w.]*)`")
SETTING_RE = re.compile(r"\bSLOP_([A-Z0-9_]+)\b")
LAB_RE = re.compile(r"\b[Ll]abs? (\d{2})\b")
EXERCISE_RE = re.compile(r"\b([Rr]eview )?[Ee]xercises? (\d{2})\b")
QUESTION_RE = re.compile(r"^- \*\*([^*]+)\*\*(.*)$", re.M)


def text(page: Path) -> str:
    return page.read_text(encoding="utf-8")


def questions(page: Path) -> str:
    return text(page).partition("## Questions you should be able to answer\n")[2]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_sections_are_present_in_order(page: Path):
    body = text(page)
    positions = [body.find(f"\n{heading}\n") for heading in SECTIONS]
    missing = [h for h, p in zip(SECTIONS, positions, strict=True) if p < 0]
    assert not missing, f"{page.name}: missing {missing}"
    assert positions == sorted(positions), f"{page.name}: sections out of order"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_at_least_ten_questions_each_with_an_answer(page: Path):
    found = QUESTION_RE.findall(questions(page))
    assert len(found) >= 10, f"{page.name}: {len(found)} questions"
    unanswered = [q for q, rest in found if not rest.strip() and q.strip().endswith("?")]
    # A question may wrap onto the next line; only a bullet that ends at the bold text with
    # nothing after it on that line and no continuation line is unanswered.
    body = questions(page)
    for q in unanswered:
        after = body.partition(f"**{q}**")[2].split("\n", 2)
        assert len(after) > 1 and after[1].startswith("  "), f"{page.name}: no answer for {q!r}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_mistakes_debugging_and_production_sections_have_substance(page: Path):
    body = text(page)
    for heading in ("## Common mistakes", "## How to debug it", "## In production"):
        section = body.partition(f"\n{heading}\n")[2].partition("\n## ")[0]
        bullets = re.findall(r"^- \*\*", section, re.M)
        assert len(bullets) >= 5, f"{page.name}: {heading} has {len(bullets)} points"


def test_every_symbol_pointer_resolves():
    missing = []
    for page in PAGES:
        for rel, symbol in SYMBOL_RE.findall(text(page)):
            path = ROOT / rel
            if not path.is_file():
                missing.append(f"{page.name}: {rel} (no such file)")
            elif not symbol_exists(path, symbol):
                missing.append(f"{page.name}: {rel}:{symbol}")
    assert not missing, "\n".join(missing)


def test_every_pointer_section_has_symbol_pointers():
    for page in PAGES:
        body = text(page)
        section = body.partition("\n## Common mistakes\n")[2].partition("\n## ")[0]
        assert len(SYMBOL_RE.findall(section)) >= 2, f"{page.name}: too few pointers"


def test_every_setting_named_is_a_settings_field():
    fields = set(Settings.model_fields)
    unknown = sorted(
        {
            f"{page.name}: SLOP_{name}"
            for page in PAGES
            for name in SETTING_RE.findall(text(page))
            if name.lower() not in fields
        }
    )
    assert not unknown, "\n".join(unknown)


def test_every_lab_and_exercise_mentioned_exists():
    missing = []
    for page in PAGES:
        body = text(page)
        for number in LAB_RE.findall(body):
            if not list((ROOT / "docs" / "labs").glob(f"{number}-*.md")):
                missing.append(f"{page.name}: lab {number}")
        for review, number in EXERCISE_RE.findall(body):
            folder = ROOT / "docs" / "exercises" / ("review" if review else "")
            if not list(folder.glob(f"{number}-*.md")):
                missing.append(f"{page.name}: {'review ' if review else ''}exercise {number}")
    assert not missing, "\n".join(missing)


def quoted_numbers() -> list[tuple[str, str]]:
    """(page, phrase) pairs: each phrase is built from the value the code, the installed
    packages or the Makefile hold now, so a changed limit, default or pin fails here."""
    from importlib.metadata import version

    from google.adk.agents.run_config import RunConfig
    from pydantic_ai.usage import UsageLimits

    from slop_academy.engines import pydantic_ai as pai
    from slop_academy.engines.adk import engine as adk_engine
    from slop_academy.errors import EvalError, LLMError
    from slop_academy.evals.judge import JudgeVerdict
    from slop_academy.evals.report import PATH_ROWS, PER_CASE_SCORE_DELTA, REGRESSION_TOLERANCE

    defaults = {name: f.default for name, f in Settings.model_fields.items()}
    src = lambda rel: (ROOT / rel).read_text(encoding="utf-8")  # noqa: E731
    checks_src = src("src/slop_academy/guardrails/checks.py")
    block_at = re.search(r"scan\.score >= (\d+)", checks_src).group(1)
    warn_at = re.search(r"scan\.score == (\d+)", checks_src).group(1)
    canary = re.search(r"secrets\.token_hex\((\d+)\)", src("src/slop_academy/guardrails/policy.py"))
    guard_modelfile = src("ollama/slop-llama-guard3.Modelfile")
    guard_size = re.search(r"^FROM \S+:(\d+)b", guard_modelfile, re.M).group(1)
    guard_ctx = re.search(r"num_ctx (\d+)", guard_modelfile).group(1)
    sample = re.search(r"^BASELINE_SAMPLE\s*\?=\s*(\d+)", src("Makefile"), re.M).group(1)
    bounds = JudgeVerdict.model_fields["faithfulness"].metadata
    lo = next(m.ge for m in bounds if hasattr(m, "ge"))
    hi = next(m.le for m in bounds if hasattr(m, "le"))
    limits = UsageLimits()
    assert limits.tool_calls_limit is None, "re-read the PydanticAI default the page states"
    return [
        (
            "pydantic-ai",
            f"`UsageLimits(request_limit={pai._REQUEST_LIMIT}, tool_calls_limit={pai._TOOL_CALLS_LIMIT})`",
        ),
        (
            "pydantic-ai",
            f"PydanticAI's own default is `request_limit={limits.request_limit}` with no tool-call limit",
        ),
        ("pydantic-ai", f"(PydanticAI {version('pydantic-ai-slim')},"),
        ("pydantic-ai", f"the {pai._REQUEST_LIMIT}-request, {pai._TOOL_CALLS_LIMIT}-search budget"),
        (
            "google-adk",
            f"`RunConfig(max_llm_calls={adk_engine._REQUEST_LIMIT})` is the same budget",
        ),
        ("google-adk", f"ADK's own default is {RunConfig().max_llm_calls} model calls per run"),
        ("google-adk", f"ADK {version('google-adk')} rejects two routes"),
        ("google-adk", f"`litellm=={version('litellm')}` pin"),
        ("evals", f"`REGRESSION_TOLERANCE` of {REGRESSION_TOLERANCE:.2f}"),
        ("evals", f"(default {defaults['bootstrap_resamples']}, `SLOP_BOOTSTRAP_RESAMPLES`)"),
        (
            "evals",
            f"(`bootstrap_seed`, default {defaults['bootstrap_seed']}, `SLOP_BOOTSTRAP_SEED`)",
        ),
        ("evals", f"`BASELINE_SAMPLE` ({sample})"),
        ("evals", f'"Score changes of {PER_CASE_SCORE_DELTA:.2f} or more" (`PER_CASE_SCORE_DELTA`'),
        ("evals", f"the first {PATH_ROWS} in the markdown"),
        ("evals", f"line per metric and exits {EvalError.exit_code}."),
        (
            "evals",
            f"and exit code {LLMError.exit_code}, since that means the judge itself is broken",
        ),
        ("evals", f"scores **faithfulness** ({lo}-{hi},"),
        (
            "guardrails-and-safety",
            f"A total weight of {block_at} or more blocks; exactly {warn_at} warns.",
        ),
        ("guardrails-and-safety", f"(`secrets.token_hex({canary.group(1)})`"),
        ("guardrails-and-safety", f"a {guard_size}B model with `num_ctx {guard_ctx}`"),
        ("guardrails-and-safety", f"`SLOP_MIN_DENSE_SCORE`, default {defaults['min_dense_score']}"),
        ("guardrails-and-safety", f"`SLOP_GUARD_MODEL` (default `{defaults['guard_model']}`"),
        ("guardrails-and-safety", f"pins `litellm=={version('litellm')}` exactly"),
    ]


def test_quoted_numbers_match_the_code():
    stale = []
    for page, phrase in quoted_numbers():
        body = re.sub(r"\s+", " ", text(GUIDE / f"{page}.md"))
        if phrase not in body:
            stale.append(f"{page}: {phrase}")
    assert not stale, "pages quote values the code no longer has:\n" + "\n".join(stale)
