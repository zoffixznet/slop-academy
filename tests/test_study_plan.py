"""The study plan covers every lab once, in the Curriculum screen's order and stages."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "study-plan.md"
CURRICULUM = ROOT / "docs" / "labs" / "curriculum.yaml"
LAB_FILES = sorted((ROOT / "docs" / "labs").glob("[0-9][0-9]-*.md"))
CHECKLIST_LAB_RE = re.compile(r"^- \[ \] \[Lab \d+[^\]]*\]\(labs/(\d{2})-[\w-]+\.md\)", re.M)
STAGES_LINE_RE = re.compile(r"^Curriculum stages?: (.+)$", re.M)


def weeks() -> list[str]:
    parts = re.split(r"^## Week \d+", PLAN.read_text(encoding="utf-8"), flags=re.M)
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


def test_four_weeks_each_with_a_checklist():
    found = weeks()
    assert len(found) == 4
    for n, week in enumerate(found, 1):
        assert week.count("- [ ] ") >= 5, f"week {n} has no real checklist"
        assert week_labs(week), f"week {n} has no labs"
        assert "slop screener" in week, f"week {n} has no screener session"


def test_every_lab_appears_exactly_once():
    labs = plan_labs()
    assert len(labs) == len(set(labs)), "a lab is listed twice"
    assert sorted(labs) == sorted(int(p.name[:2]) for p in LAB_FILES)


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


LAB_LINK_RE = re.compile(r"\[(Lab \d+:[^\]]+)\]\(labs/(\d{2}-[\w-]+\.md)\)")
OPTION_RE = re.compile(r"(?:-t|--topic|--style|-s|--difficulty|-d) ([\w-]+)")


def test_lab_link_text_matches_the_lab_titles():
    wrong = []
    for title, name in LAB_LINK_RE.findall(PLAN.read_text(encoding="utf-8")):
        heading = (ROOT / "docs" / "labs" / name).read_text(encoding="utf-8").splitlines()[0]
        if heading != f"# {title}":
            wrong.append(f"{name}: plan says {title!r}, lab says {heading!r}")
    assert not wrong, "\n".join(wrong)


def test_screener_options_name_real_topics_styles_and_levels():
    from typing import get_args

    from slop_academy.screener.styles import Level, StyleName
    from slop_academy.screener.topics import TOPIC_NAMES

    known = set(TOPIC_NAMES) | set(get_args(StyleName)) | set(get_args(Level))
    commands = re.findall(r"`(slop screener[^`]*)`", PLAN.read_text(encoding="utf-8"))
    assert len(commands) >= 4
    unknown = [v for c in commands for v in OPTION_RE.findall(c) if v not in known]
    assert not unknown, f"the plan names screener options that do not exist: {unknown}"
