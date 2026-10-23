"""The study plan covers every lab, exercise and guide page, in the Curriculum screen's order.

The eight-week plan lists every lab and every debugging, review and design exercise exactly
once, one curriculum stage per week, and links every field-guide page, walkthrough and source
reading guide at least once. The four-week track is a subset of the same labs in the same
order, each track week drawing only on the two plan weeks it stands for.
"""

import re
from pathlib import Path

import pytest
import yaml

from test_docs import github_anchor

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PLAN = DOCS / "study-plan.md"
CURRICULUM = DOCS / "labs" / "curriculum.yaml"
LAB_FILES = sorted((DOCS / "labs").glob("[0-9][0-9]-*.md"))
EXERCISE_FILES = sorted(
    p for d in ("", "review", "design") for p in (DOCS / "exercises" / d).glob("[0-9][0-9]-*.md")
)
GUIDE_PAGES = sorted(
    p
    for d in ("", "walkthroughs", "reading-the-source")
    for p in (DOCS / "field-guide" / d).glob("*.md")
    if not (d == "" and p.name == "README.md")
)
CHECKLIST_LAB_RE = re.compile(r"^- \[ \] \[Lab \d+[^\]]*\]\(labs/(\d{2})-[\w-]+\.md\)", re.M)
CHECKLIST_EXERCISE_RE = re.compile(
    r"^- \[ \] \[(?:Exercise|Review|Design) \d+[^\]]*\]\((exercises/[\w/-]+\.md)\)", re.M
)
STAGES_LINE_RE = re.compile(r"^Curriculum stages?: (.+)$", re.M)
LINK_RE = re.compile(r"\]\((?!https?:)([^)#\s]*)(?:#([^)\s]+))?\)")
TRACK_HEADING = "## The four-week track"


def text() -> str:
    return PLAN.read_text(encoding="utf-8")


def eight_weeks_text() -> str:
    return text().split(TRACK_HEADING, 1)[0]


def weeks() -> list[str]:
    parts = re.split(r"^## Week \d+", eight_weeks_text(), flags=re.M)
    return [p.split("\n## ", 1)[0] for p in parts[1:]]


def track_weeks() -> list[str]:
    track = text().split(TRACK_HEADING, 1)[1]
    parts = re.split(r"^### Track week \d+", track, flags=re.M)
    return [p.split("\n## ", 1)[0] for p in parts[1:]]


def week_labs(week: str) -> list[int]:
    return [int(n) for n in CHECKLIST_LAB_RE.findall(week)]


def plan_labs() -> list[int]:
    return [n for week in weeks() for n in week_labs(week)]


def curriculum_stages() -> list[tuple[str, list[int]]]:
    if not CURRICULUM.exists():
        pytest.skip("no docs/labs/curriculum.yaml to check the order against")
    raw = yaml.safe_load(CURRICULUM.read_text(encoding="utf-8"))
    return [(s["title"], [int(entry["lab"]) for entry in s["labs"]]) for s in raw["stages"]]


def test_eight_weeks_each_with_a_checklist():
    found = weeks()
    assert len(found) == 8
    for n, week in enumerate(found, 1):
        assert week.count("- [ ] ") >= 8, f"week {n} has no real checklist"
        assert week_labs(week), f"week {n} has no labs"
        assert CHECKLIST_EXERCISE_RE.search(week), f"week {n} has no exercise"
        assert "slop screener" in week, f"week {n} has no screener session"


def test_every_lab_appears_exactly_once():
    labs = plan_labs()
    assert len(labs) == len(set(labs)), "a lab is listed twice"
    assert sorted(labs) == sorted(int(p.name[:2]) for p in LAB_FILES)


def test_every_exercise_appears_exactly_once():
    listed = [path for week in weeks() for path in CHECKLIST_EXERCISE_RE.findall(week)]
    assert len(listed) == len(set(listed)), "an exercise is listed twice"
    on_disk = sorted(str(p.relative_to(DOCS)) for p in EXERCISE_FILES)
    assert sorted(listed) == on_disk


def test_every_guide_page_walkthrough_and_reading_guide_is_linked():
    linked = {
        (PLAN.parent / target).resolve()
        for target, _ in LINK_RE.findall(eight_weeks_text())
        if target
    }
    missing = [str(p.relative_to(DOCS)) for p in GUIDE_PAGES if p.resolve() not in linked]
    assert not missing, f"the eight-week plan never links: {missing}"


def test_order_matches_the_curriculum():
    order = [lab for _, labs in curriculum_stages() for lab in labs]
    listed = [lab for lab in plan_labs() if lab in order]
    assert listed == order


def test_each_week_covers_whole_stages_and_names_them():
    stages = curriculum_stages()
    for n, week in enumerate(weeks(), 1):
        labs = set(week_labs(week))
        covered = [title for title, stage_labs in stages if labs & set(stage_labs)]
        for title, stage_labs in stages:
            if title in covered:
                assert set(stage_labs) <= labs, f"week {n} splits the stage {title!r}"
        line = STAGES_LINE_RE.search(week)
        assert line, f"week {n} does not say which curriculum stages it covers"
        assert re.findall(r'"([^"]+)"', line.group(1)) == covered


def test_four_week_track_is_a_lighter_subset_in_the_same_order():
    found = track_weeks()
    assert len(found) == 4
    plan_weeks = weeks()
    order = plan_labs()
    track_labs = []
    for n, week in enumerate(found, 1):
        labs = week_labs(week)
        assert labs, f"track week {n} has no labs"
        assert CHECKLIST_EXERCISE_RE.search(week), f"track week {n} has no exercise"
        assert "slop screener" in week, f"track week {n} has no screener session"
        source = set(week_labs(plan_weeks[2 * n - 2])) | set(week_labs(plan_weeks[2 * n - 1]))
        assert set(labs) <= source, (
            f"track week {n} takes labs from outside weeks {2 * n - 1}-{2 * n}"
        )
        exercises = CHECKLIST_EXERCISE_RE.findall(week)
        source_ex = {
            e for w in plan_weeks[2 * n - 2 : 2 * n] for e in CHECKLIST_EXERCISE_RE.findall(w)
        }
        assert set(exercises) <= source_ex, f"track week {n} takes exercises from other weeks"
        track_labs += labs
    assert len(track_labs) == len(set(track_labs))
    assert len(track_labs) <= len(order) // 2, "the four-week track is not lighter"
    assert track_labs == [lab for lab in order if lab in track_labs]


LAB_LINK_RE = re.compile(r"\[(Lab \d+:[^\]]+)\]\(labs/(\d{2}-[\w-]+\.md)\)")
EXERCISE_LINK_RE = re.compile(
    r"\[((?:Exercise|Review|Design) \d+:[^\]]+)\]\((exercises/[\w/-]+\.md)\)"
)
OPTION_RE = re.compile(r"(?:-t|--topic|--style|-s|--difficulty|-d) ([\w-]+)")


def test_link_text_matches_the_lab_and_exercise_titles():
    wrong = []
    plan = text()
    links = [(t, f"labs/{n}") for t, n in LAB_LINK_RE.findall(plan)]
    links += EXERCISE_LINK_RE.findall(plan)
    for title, rel in links:
        heading = (DOCS / rel).read_text(encoding="utf-8").splitlines()[0]
        if heading != f"# {title}":
            wrong.append(f"{rel}: plan says {title!r}, page says {heading!r}")
    assert not wrong, "\n".join(wrong)


def test_links_and_anchors_resolve():
    broken = []
    for target, anchor in LINK_RE.findall(text()):
        page = PLAN if not target else (PLAN.parent / target)
        if not page.exists():
            broken.append(target)
            continue
        if anchor:
            body = page.read_text(encoding="utf-8")
            anchors = {github_anchor(h) for h in re.findall(r"^#{1,4} (.+)$", body, re.M)}
            if anchor not in anchors:
                broken.append(f"{target}#{anchor}")
    assert not broken, f"broken links in the study plan: {broken}"


def test_screener_options_name_real_topics_styles_and_levels():
    from typing import get_args

    from slop_academy.screener.styles import Level, StyleName
    from slop_academy.screener.topics import TOPIC_NAMES

    known = set(TOPIC_NAMES) | set(get_args(StyleName)) | set(get_args(Level))
    commands = re.findall(r"`(slop screener[^`]*)`", text())
    assert len(commands) >= 8
    unknown = [v for c in commands for v in OPTION_RE.findall(c) if v not in known]
    assert not unknown, f"the plan names screener options that do not exist: {unknown}"
