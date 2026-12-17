# Lab 33 solution notes: prompt management

Open this only after attempting [the lab](../33-prompt-management.md).

## Approach

Three decisions shape the solution.

**A version is an immutable file.** Each managed prompt is a directory under
`src/slop_academy/prompts/` with one file per version (`answer/v1.md`, `answer/v2.md`,
`grade/v1.md`, `rewrite/v1.md`). Once a run has measured a version, its file never changes: a
lock file, `prompts.lock`, holds the SHA-256 of every frozen version, and loading a frozen
version whose bytes no longer match raises a `ConfigError` instead of quietly running different
text under an old name. A change to a prompt is a new version, picked with its setting.

**The registry is small and strict.** `prompts.load(name, version)` reads the file, checks its
`str.format` placeholders against what the name requires (the answer prompt needs exactly
`{canary}`; the grade and rewrite prompts take none), checks the lock, and returns the text with
its hash. An answer prompt without `{canary}` is rejected on load, because a version that drops
it silently turns off the prompt-leak check in `check_canary()`; one with an extra placeholder is
rejected too, since nothing would fill it and `str.format` would raise mid-run.

**The run record names the version and the bytes.** A setting per prompt
(`SLOP_PROMPT_ANSWER`, `SLOP_PROMPT_GRADE`, `SLOP_PROMPT_REWRITE`) goes into `SETTING_KEYS`, so
`./slop eval diff` lists a version change under "Settings that differ". The record also carries
`prompts: {name: {version, sha, frozen}}`, and the diff compares the hashes, so an edit made in a
dirty tree to a not-yet-frozen version still shows up as `prompt answer: v2@<old sha> -> v2@<new sha>`.

`system_prompt(guardrails, version)` in `engines/common.py` stays the one place every engine's
answer instructions come from; it now resolves through the registry, and every engine passes
`settings.prompt_answer`. The engine suffixes (`SEARCH_FIRST`, `FINAL_STEP_HINT`,
`TOOL_INSTRUCTION`) stay in code: they describe each framework's tool protocol, not the
assistant's behaviour, and versioning them separately would multiply the combinations without
a question to answer. The `langgraph` grade and rewrite prompts moved because they are model
behaviour and are worth A/B testing on their own.

The work went in as three commits: a pure move (v1 is the old text, byte for byte), then v2 as
one change, then the `./slop prompts` commands from the stretch goal.

## The code

`src/slop_academy/prompts/__init__.py`, the registry (the prompt files sit next to it, so they
ship with the package):

```python
PROMPTS_DIR = Path(__file__).resolve().parent
LOCK_FILE = PROMPTS_DIR / "prompts.lock"

# Every managed prompt: the placeholders it must contain, and the setting that picks its version.
PLACEHOLDERS: dict[str, frozenset[str]] = {
    "answer": frozenset({"canary"}),
    "grade": frozenset(),
    "rewrite": frozenset(),
}
SETTINGS: dict[str, str] = {name: f"prompt_{name}" for name in PLACEHOLDERS}


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str
    sha256: str
    frozen: bool

    @property
    def sha(self) -> str:
        return self.sha256[:12]  # what experiment records carry

    def render(self, **values: str) -> str:
        return self.text.format(**values) if PLACEHOLDERS[self.name] else self.text


def placeholders(text: str) -> set[str]:
    try:
        return {field for _, field, _, _ in string.Formatter().parse(text) if field is not None}
    except ValueError as exc:
        raise ConfigError(f"malformed placeholder in prompt text: {exc}") from exc


@cache
def load(name: str, version: str) -> Prompt:
    _check_name(name)
    path = PROMPTS_DIR / name / f"{version}.md"
    if not path.is_file():
        known = ", ".join(versions(name)) or "none"
        raise ConfigError(f"unknown version {version!r} of prompt {name!r} (known: {known})")
    text = path.read_text(encoding="utf-8")
    found, wanted = placeholders(text), PLACEHOLDERS[name]
    if found != wanted:
        problems = [f"missing {{{p}}}" for p in sorted(wanted - found)]
        problems += [f"unexpected {{{p}}}" for p in sorted(found - wanted)]
        raise ConfigError(f"prompt {name}@{version}: {', '.join(problems)}")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    locked = read_lock().get(f"{name}@{version}")
    if locked is not None and locked != digest:
        raise ConfigError(
            f"prompt {name}@{version} was edited after it was frozen "
            f"(prompts.lock {locked[:12]}, file {digest[:12]})",
            hint="frozen versions are what earlier runs measured; restore the file and add "
            "the change as a new version",
        )
    return Prompt(name, version, text, digest, frozen=locked is not None)


def resolve(name: str, settings) -> Prompt:
    return load(name, getattr(settings, SETTINGS[name]))


def resolved(settings) -> dict[str, dict]:
    """Version and hash of every managed prompt under these settings, for experiment records."""
    out = {}
    for name in names():
        p = resolve(name, settings)
        out[name] = {"version": p.version, "sha": p.sha, "frozen": p.frozen}
    return out
```

`names()` is `sorted(PLACEHOLDERS)`, `versions(name)` globs `*.md` in the prompt's directory and
sorts `v2` before `v10`, and `read_lock()` parses `prompts.lock`, one `name@version sha256` per
line:

```text
# Frozen prompt versions: name@version and the SHA-256 of its file. ...
answer@v1 2fc7093acba1fcae61b6b519635905a6f93d04595b3b4a5e414ddd2cd82953c7
grade@v1 55b21e580247b761aa363a8ac0e1f5d2f2f96db875e7a4832820f389758d288c
rewrite@v1 c5887deff9e0d4d7f30e7fed8ff552723ad2579a33069200a18befc0707f1dd9
answer@v2 b5ef942f84afdd86f6911f0d210317e8e7a9ba1e73eea346f79a7116cd80410a
```

`answer/v1.md` is the old `SYSTEM_PROMPT` with its backslash line continuations joined, so each
rule is one line; `grade/v1.md` and `rewrite/v1.md` are the old `GRADE_SYSTEM_PROMPT` and
`REWRITE_SYSTEM_PROMPT` the same way. Write them with a script that imports the old constants and
writes `.text` out, not by hand: the trailing newline and the joined lines are exactly where a
hand copy drifts.

`src/slop_academy/engines/common.py`:

```python
from .. import prompts

# The answer instructions live in prompts/answer/<version>.md; SLOP_PROMPT_ANSWER picks the
# version. SYSTEM_PROMPT is v1's template, kept for code that wants the default text.
SYSTEM_PROMPT = prompts.load("answer", "v1").text


def system_prompt(guardrails: Guardrails, version: str = "v1") -> str:
    """The answer instructions at `version`, with the guardrails' canary filled in."""
    return prompts.load("answer", version).render(canary=guardrails.canary)
```

Every caller passes the setting: `system_prompt(self.rt.guardrails, self.settings.prompt_answer)`
in `chain.py`, `langgraph_rag.py`, `lc_agent.py` and the PydanticAI search agent and structurer;
`_instruction(guardrails, version)` in `engines/adk/agent.py`. In `langgraph_rag.py` the grade and
rewrite templates become `prompts.resolve("grade", self.settings).text` and
`prompts.resolve("rewrite", self.settings).text`, and the old constants stay as the v1 text for
anything that imports them.

`src/slop_academy/config.py`: three settings, validated on load so a typo fails before a run
starts rather than at the first question.

```python
    # Prompt versions (files under src/slop_academy/prompts/<name>/), recorded with every run.
    prompt_answer: str = "v1"
    prompt_grade: str = "v1"
    prompt_rewrite: str = "v1"

    @field_validator("prompt_answer", "prompt_grade", "prompt_rewrite")
    @classmethod
    def _check_prompt(cls, v: str, info) -> str:
        from . import prompts
        from .errors import ConfigError

        try:
            prompts.load(info.field_name.removeprefix("prompt_"), v)
        except ConfigError as exc:
            raise ValueError(str(exc)) from exc
        return v
```

`src/slop_academy/evals/experiments.py`: `"prompt_answer"`, `"prompt_grade"` and
`"prompt_rewrite"` join `SETTING_KEYS`, `experiment_record()` adds
`"prompts": prompts.resolved(settings)`, and `settings_differences()` also reports every prompt
whose hash differs:

```python
    pa = (a or {}).get("prompts") or {}
    pb = (b or {}).get("prompts") or {}
    for name in sorted(set(pa) | set(pb)):
        if (pa.get(name) or {}).get("sha") != (pb.get(name) or {}).get("sha"):
            out[f"prompt {name}"] = (_prompt_label(pa.get(name)), _prompt_label(pb.get(name)))
    return out


def _prompt_label(entry: dict[str, Any] | None) -> str | None:
    return f"{entry.get('version')}@{entry.get('sha')}" if entry else None
```

Records written before the change have no `prompts` key and still diff; the pre-move record
shows `prompt answer: None -> 'v1@2fc7093acba1'`.

`answer/v2.md` changes one line, the citation rule. v1 says:

```text
- Cite every excerpt you rely on by its id. For each citation, copy a short span (under 25 words) verbatim from that excerpt as the quote.
```

v2 says:

```text
- Cite every excerpt you rely on by its id. Each quote is checked against its excerpt word for word, so copy it exactly: one contiguous span of 5 to 20 words from a single sentence, the excerpt's own words in the excerpt's own order. Do not paraphrase, summarise, fix grammar, drop words, add "..." or join pieces of different sentences. When in doubt, quote fewer words.
```

The idea is a single one: the model is told why the quote must be exact and what the usual ways
of breaking it are. The failure it targets is the one `citations_valid` catches, a "quote" that
is a paraphrase or a splice of two sentences.

`src/slop_academy/cli.py`: a `prompts` sub-app with `list` (every version, its short hash,
whether it is frozen, and a `*` on the one the settings pick) and `show NAME[@VERSION]` (the
stored text with placeholders unfilled, the header on stderr so the text can be piped):

```python
@prompts_app.command("show", epilog=examples("./slop prompts show answer", "./slop prompts show answer@v2"))
def prompts_show(prompt: Annotated[str, typer.Argument(help="NAME or NAME@VERSION ...")]) -> None:
    """Print a prompt's text exactly as stored, placeholders unfilled."""
    from . import prompts

    name, _, version = prompt.partition("@")
    p = prompts.load(name, version) if version else prompts.resolve(name, settings())
    err.print(f"{p.name}@{p.version}  sha {p.sha}  {'frozen' if p.frozen else 'not frozen'}")
    console.print(p.text, end="", markup=False, highlight=False, soft_wrap=True)
```

`tests/test_prompts.py` holds the old prompts as literal strings and checks:

- `test_v1_reproduces_the_old_prompts_byte_for_byte`: `load("answer", "v1").text` equals the old
  `SYSTEM_PROMPT` literal (and the same for grade and rewrite), and `system_prompt()` renders
  the same string as the old `.format(canary=...)`. This is the proof that the move changes
  nothing, before any model runs.
- `test_every_packaged_version_loads_and_is_frozen`: every shipped version is in `prompts.lock`
  with a matching hash, so editing a version a stored baseline used fails the suite.
- `test_unknown_version_and_name_fail_with_the_known_versions`,
  `test_placeholders_must_match_exactly` (missing `{canary}`, an extra `{question}`, while literal `{{braces}}` pass),
  `test_hash_and_editing_a_frozen_version`: against a temporary prompts directory.
- `test_setting_picks_the_version_and_rejects_unknown_ones`: `SLOP_PROMPT_ANSWER=v999` fails in
  `Settings()`.
- `test_record_carries_prompt_hashes_and_the_diff_names_an_edit`: the record's `prompts` entry,
  and an edited hash under the same version name showing up in `settings_differences()`.
- `test_v2_changes_only_the_citation_rule`: v1 and v2 differ in exactly one line.
- `test_every_engine_answers_with_the_configured_version`: all five engines, with fake models,
  load `answer@v2` when the setting says so and never v1.
- `test_prompts_list_and_show`: the CLI output.

## Measurement

All runs are `chain` with the budgeted 4B instruct model as both the chat model and the judge,
`slop-nomic-embed-text` for embeddings, at the default temperature. Every diff below is
`./slop eval diff A B` (B minus A, paired over shared case ids, 95% bootstrap interval).

**The pure move.** `lab33-premove` is 80 golden cases run from a checkout before the move;
`lab33-answer-v1` is the first 150 golden cases after it. Paired on the 80 shared cases:

| metric | before the move | v1 from files | difference |
|---|---|---|---|
| citations ok | 0.60 | 0.67 | +0.07 [-0.03, +0.16], no detectable difference |
| coverage | 0.71 | 0.73 | +0.02 [-0.02, +0.05], no detectable difference |
| faithful | 0.85 | 0.85 | +0.00 [-0.01, +0.02], no detectable difference |
| refusal ok | 0.96 | 0.95 | -0.01 [-0.04, +0.00], no detectable difference |
| hit@5, MRR | 0.84, 0.70 | 0.84, 0.70 | +0.00 [+0.00, +0.00] |

The retrieval rows are identical case by case (same `retrieved_ids` on all 80), so everything
that moved is generation sampling: 15 citation checks flipped (10 to pass, 5 to fail), one
answer became a refusal, and 18 cases took a different number of `generate_retry` steps, which
is the "Path changes" table. A second check against a 258-case `chain` run made from the same
pre-move commit, paired on the 150 cases they share, gives citations ok -0.01 [-0.06, +0.06],
coverage +0.00 [-0.03, +0.03], faithful -0.00 [-0.02, +0.01], all no detectable difference.
"Settings that differ" names only the new keys, which the older record lacks:

```text
  prompt_answer: None -> 'v1'
  prompt_grade: None -> 'v1'
  prompt_rewrite: None -> 'v1'
  prompt answer: None -> 'v1@2fc7093acba1'
  prompt grade: None -> 'v1@55b21e580247'
  prompt rewrite: None -> 'v1@c5887deff9e0'
```

The byte-for-byte test is the stronger evidence: the model sees the same string. The run pair
shows what "the same" looks like through sampling noise.

**v1 against v2 on golden, twice.** Four runs over the same 150 cases: `lab33-answer-v1`,
`lab33-answer-v2`, then `lab33-answer-v1-rerun` and `lab33-answer-v2-rerun`. In each pair
"Settings that differ" is exactly

```text
  prompt_answer: 'v1' -> 'v2'
  prompt answer: 'v1@2fc7093acba1' -> 'v2@b5ef942f84af'
```

| metric | first pair (v1 -> v2) | rerun pair (v1 -> v2) |
|---|---|---|
| citations ok | 0.73 -> 0.79, +0.06 [-0.01, +0.13], no detectable difference | 0.72 -> 0.82, +0.10 [+0.02, +0.18], v2 better |
| retries per case | 0.68 -> 0.53, -0.15 [-0.30, +0.00], no detectable difference | 0.66 -> 0.46, -0.20 [-0.35, -0.05], v2 better |
| coverage | -0.01 [-0.04, +0.02] | -0.02 [-0.05, +0.02] |
| faithful | +0.00 [-0.02, +0.02] | -0.01 [-0.03, +0.01] |
| refusal ok | +0.01 [-0.02, +0.05] | +0.01 [-0.02, +0.03] |
| hit@5, MRR | +0.00 | +0.00 |

The noise floor, same prompt run twice:

| metric | v1 -> v1 rerun | v2 -> v2 rerun |
|---|---|---|
| citations ok | -0.01 [-0.06, +0.06] | +0.03 [-0.04, +0.09] |
| retries per case | -0.02 [-0.14, +0.10] | -0.07 [-0.19, +0.06] |
| citation checks flipped | 21 (11 to fail, 10 to pass) | 22 (9 to fail, 13 to pass) |
| answered/refused swaps | 3 | 4 |

So a single 150-case pair puts about 20 citation checks in play from sampling alone, and the
first A/B pair's 30 flips (19 to pass, 11 to fail) sit only a little above that. The direction
repeated in the rerun pair (25 to pass, 11 to fail), and pooling the two runs of each version
(per case, the mean over the two v2 runs minus the mean over the two v1 runs, then the same
paired bootstrap over the 150 cases) gives:

| metric | v1 (2 runs) | v2 (2 runs) | difference |
|---|---|---|---|
| citations ok (141 cases with citations scored) | 0.73 | 0.81 | +0.08 [+0.02, +0.14] |
| first attempt passed (no retry) | 0.63 | 0.71 | +0.09 [+0.02, +0.15] |
| retries per case | 0.67 | 0.49 | -0.18 [-0.30, -0.06] |
| faithful | 0.90 | 0.89 | -0.00 [-0.02, +0.01] |
| coverage | 0.80 | 0.79 | -0.02 [-0.04, +0.01] |
| refusal ok | 0.96 | 0.97 | +0.01 [-0.01, +0.04] |

The "first attempt" row is computed from each case's `retries` in `report.json`: `chain` retries
when the answer does not parse or `citation_problems()` finds a quote that is not in its
excerpt, so the final `citations_valid` is measured after up to two repairs and understates
what the prompt changed. Counting the cases that needed no
repair shows the instruction working at the source.

Sizing, with the evals page's rule (about (2s/d)² cases to exclude zero, twice that to do it
reliably): the per-case spread of the citation difference is s ≈ 0.48 for one run per version,
so a true +0.08 needs about 145 cases to clear zero on a lucky draw and about 290 to do it
reliably, more than golden's 258. That is why one 150-case pair landed on "no detectable
difference" and the other on "better". Averaging two runs per version cuts s to 0.39 and the
reliable count to about 200; the 150 here were enough for the pooled interval, not with much
to spare.

**golden-hard.** `lab33-hard-v1` against `lab33-hard-v2`, all 63 cases:

| metric | v1 | v2 | difference |
|---|---|---|---|
| citations ok | 0.72 | 0.67 | -0.05 [-0.19, +0.07], no detectable difference |
| refusal ok | 0.90 | 0.94 | +0.03 [-0.05, +0.11], no detectable difference |
| faithful | 0.62 | 0.60 | -0.02 [-0.05, +0.01], no detectable difference |
| coverage | 0.36 | 0.36 | +0.01 [-0.05, +0.06], no detectable difference |
| latency s | 6.14 | 4.04 | -2.10 [-4.84, +0.02], no detectable difference |

The 12 `hn-` cases (questions the corpus cannot answer) were refused correctly by both
versions, which is expected: v2 does not touch the refusal rule. `citations_valid` is scored
on only 43 of the 63 cases here, with s ≈ 0.43, so detecting
a 0.05 difference would take about 300 cases; this set cannot answer the citation question,
and it does not show harm beyond its noise. Two v1 cases (`hm-01`, `hr-08`) ended in a schema
error after two retries at about 58 seconds each, which is all of the latency row and two of
the `refusal_correct` flips.

**Decision.** For `chain` on the 4B model: promote `answer@v2`. It raises the share of quotes
that pass the verbatim check by about 0.08 and cuts repair calls by a quarter, with no
detectable cost to faithfulness, coverage or refusals on either set. The code keeps
`prompt_answer = "v1"` as the default: the committed baselines in `evals/baseline.json` were
measured with v1, and switching the default is a rebaseline (`make rebaseline` with
`SLOP_PROMPT_ANSWER=v2`) plus the same A/B on the other engines, which these runs do not cover. Until
then, `SLOP_PROMPT_ANSWER=v2` in `.env` turns it on.

Runs behind the tables: `lab33-premove` (80), `lab33-answer-v1`, `lab33-answer-v2`,
`lab33-answer-v1-rerun`, `lab33-answer-v2-rerun` (150 each), `lab33-hard-v1` and
`lab33-hard-v2` (63 each); `./slop eval history -p lab33-` lists them.

## Gotchas

- **The index changed between the two pairs.** The shared index was re-ingested after the first
  pair: 40 of the 150 cases retrieved different chunk ids in the reruns (33 a different set),
  with hit@5 unchanged and MRR within 0.01. Each pair ran on one index, so the pairs stay valid, but v1
  from the first pair against v2 from the second would mix a retrieval change into a prompt
  test. Check `retrieved_ids` case by case before pairing runs from different times: if
  retrieval is meant to be fixed, it should match exactly, and it did within each pair.
- **Latency is not a prompt effect across time.** v1 against its own rerun reported "B better
  by 0.65 s [-1.01, -0.30]": same prompt, different load on the GPU. v2's lower latency is
  real in part (fewer retries, each a full generation), but the latency row of a diff between
  runs made hours apart measures the machine as much as the change.
- **Records written before the change** have no `prompt_*` settings and no `prompts` block; the
  pre-move diff prints six `None -> ...` lines. That is expected, and the reason the hash
  comparison treats a missing entry as "differs".
- **`load()` is cached.** Tests that point `PROMPTS_DIR` at a temporary directory must clear
  `prompts.load.cache_clear()` before and after, or one test's prompt leaks into the next.
- **Frozen means the lock file, not a convention.** Editing `answer/v1.md` by a single
  character fails every engine at import time (`SYSTEM_PROMPT` loads v1 on import) and fails
  `test_every_packaged_version_loads_and_is_frozen`. Keep a draft version out of the lock until
  it is used for a measurement; once a run has used it, add its line.
- **The docs checker knows the command is coming.** `tests/test_docs_commands.py` lists
  `./slop prompts` in `ADDS` for this lab's page (a command the page asks you to build); once the
  command exists, that entry fails as stale and has to go.
- **Run twice before believing one pair.** The first A/B pair alone said "no detectable
  difference"; the second said "better". Neither single pair was wrong; the case count was at
  the edge of what the effect needs.

## What to try next

- The stretch goal's cross-engine A/B: `./slop compare` with `SLOP_PROMPT_ANSWER=v1` and `=v2` as
  two named experiments. The agent engines (`lc-agent`, `pydantic-ai`, `adk`) add their own
  suffixes and a tool loop, and the effect of a quoting rule there is an open question.
- Version the judge rubric through the same registry (`evals/judge_rubric.md` as
  `judge/v1.md`) and record its hash: a rubric edit changes every judged metric and today shows
  only as a dirty tree.
- A v3 that tests a different single idea on the same footing, for example one worked example
  of a good citation, against v2 rather than v1.
- Promote by rebaselining with v2 as the default, and add a check that refuses `--save-baseline`
  when any resolved prompt is not frozen.

## Changelog

- 2026-10-24: `golden-hard` now runs inside a retrieval scope (see
  `docs/evals/dataset-changelog.md`). The golden-hard runs here searched the whole index, so a
  re-run gives different absolute numbers; the paired differences within each run pair stand.
