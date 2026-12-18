"""The learning path covers every lab, exercise and guide page, in the Curriculum screen's
order, with an estimate on every unit and totals that add up.

docs/learning-path.md has one section per level (`## Level N: title`), and Levels 2 and 3
split into groups (`### Everyone`, `### <Track>, Level N`). Every lab and every debugging,
review and design exercise appears exactly once, every field-guide page, walkthrough and
source reading guide is linked at least once, and each level's groups hold exactly the labs
`docs/labs/curriculum.yaml` gives that level and track, in the same order, with the same
hours and prerequisites. Reading items carry minutes near the pages' length, screener items
name real topics and styles, and every **Time** line, the tracks table and the pace table
add the units up. The field-guide pages and reading guides curriculum.yaml lists for a lab
are assigned as reading on the learner's route before that lab.

START-HERE.md at the repository root quotes the same totals, and docs/study-plan.md, the old
week-based plan, points at the path.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from slop_academy.curriculum import reading_minutes
from test_docs import github_anchor
from test_docs_commands import PLACEHOLDER_RE, Unsupported, commands, parse_slop

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PATH = DOCS / "learning-path.md"
START_HERE = ROOT / "START-HERE.md"
OLD_PLAN = DOCS / "study-plan.md"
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

HOURS = r"(\d+(?:\.\d+)?)"
LEVEL_RE = re.compile(r"^## Level (\d+): (.+)$", re.M)
GROUP_RE = re.compile(r"^### (.+)$", re.M)
ITEM_RE = re.compile(r"^- \[ \] .*(?:\n[ \t]+\S.*)*", re.M)
LAB_RE = re.compile(
    rf"^- \[ \] \[Lab (\d+): ([^\]]+)\]\(labs/(\d{{2}})-[\w-]+\.md\): {HOURS} h hands-on, "
    rf"{HOURS} h GPU(?:; after labs? ([\d, and]+?))?\."
)
PAGE_RE = re.compile(rf"^- \[ \] \[([^\]]+)\]\(([\w-]+\.md)\): {HOURS} h hands-on, {HOURS} h GPU\.")
EXERCISE_RE = re.compile(
    rf"^- \[ \] \[(Exercise|Review|Design) (\d+): ([^\]]+)\]\((exercises/[\w/-]+\.md)\): {HOURS} h\."
)
MINUTES_RE = re.compile(r"^- \[ \] (\d+) min: (.*)$", re.S)
TIME_RE = re.compile(r"^\*\*Time:\*\* (.+)$", re.M)
LEVEL_TOTAL_RE = re.compile(r"^\*\*Level (\d) in total:\*\* (.+)$", re.M)
DONE_RE = re.compile(r"^\*\*Done when:\*\* (.+?)(?=\n\n)", re.M | re.S)
TOTAL_RE = re.compile(
    rf"{HOURS} h of labs plus {HOURS} h of unattended GPU time, {HOURS} h of reading, "
    rf"{HOURS} h of exercises and {HOURS} h of screener sessions: about {HOURS} h at the keyboard\."
)
LINK_RE = re.compile(r"\]\((?!https?:)([^)#\s]*)(?:#([^)\s]+))?\)")
OPTION_RE = re.compile(r"(?:-t|--topic|--style|-s|--difficulty|-d) ([\w-]+)")
TRACK_CELL_RE = re.compile(
    rf"^labs? ([\d, ]+): {HOURS} h \+ {HOURS} h GPU; {HOURS} h at the keyboard$"
)
PACE_ROW_RE = re.compile(
    rf"^\| ([^|]+?) \| {HOURS} h \| {HOURS} h \| (\d+) days? ?[^|]*\| (\d+) evenings? ?[^|]*\|$",
    re.M,
)


# --- parsing the page ------------------------------------------------------------------------


@dataclass
class Unit:
    kind: str  # lab, page, exercise, reading, screener
    text: str
    hours: float = 0  # hands-on hours (labs, page, exercises) or minutes / 60 (the rest)
    gpu: float = 0
    number: int | None = None
    after: list[int] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)  # (target, anchor)


@dataclass
class Group:
    level: int
    track: str | None  # the track's title, None for a level's core
    body: str
    units: list[Unit]

    @property
    def labs(self) -> list[Unit]:
        return [u for u in self.units if u.kind == "lab"]

    def totals(self) -> dict[str, float]:
        labs = sum(u.hours for u in self.units if u.kind in ("lab", "page"))
        gpu = sum(u.gpu for u in self.units if u.kind in ("lab", "page"))
        reading = sum(u.hours for u in self.units if u.kind == "reading")
        exercises = sum(u.hours for u in self.units if u.kind == "exercise")
        screener = sum(u.hours for u in self.units if u.kind == "screener")
        return {
            "labs": labs,
            "gpu": gpu,
            "reading": reading,
            "exercises": exercises,
            "screener": screener,
            "keyboard": labs + reading + exercises + screener,
        }

    def time_line(self) -> str | None:
        m = TIME_RE.search(self.body)
        return m.group(1) if m else None


@dataclass
class Level:
    number: int
    title: str
    body: str
    groups: list[Group]

    def totals(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for g in self.groups:
            for k, v in g.totals().items():
                out[k] = out.get(k, 0) + v
        return out


def text() -> str:
    return PATH.read_text(encoding="utf-8")


def parse_after(value: str | None) -> list[int]:
    return [int(n) for n in re.findall(r"\d+", value or "")]


def parse_unit(item: str) -> Unit:
    flat = " ".join(line.strip() for line in item.splitlines())
    links = LINK_RE.findall(flat)
    if m := LAB_RE.match(flat):
        return Unit(
            "lab",
            flat,
            float(m.group(4)),
            float(m.group(5)),
            int(m.group(1)),
            parse_after(m.group(6)),
            links,
        )
    if m := PAGE_RE.match(flat):
        return Unit("page", flat, float(m.group(3)), float(m.group(4)), links=links)
    if m := EXERCISE_RE.match(flat):
        return Unit("exercise", flat, float(m.group(5)), links=links)
    if m := MINUTES_RE.match(flat):
        kind = "screener" if "slop screener" in flat else "reading"
        return Unit(kind, flat, int(m.group(1)) / 60, links=links)
    raise AssertionError(f"an item without an estimate in the expected form: {flat[:90]}")


def units_in(body: str) -> list[Unit]:
    return [parse_unit(m.group(0)) for m in ITEM_RE.finditer(body)]


def levels() -> list[Level]:
    page = text()
    heads = list(LEVEL_RE.finditer(page))
    out = []
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else page.find("\n## Tracks at a glance")
        body = page[head.end() : end]
        number = int(head.group(1))
        parts = GROUP_RE.split(body)
        if len(parts) == 1:
            groups = [Group(number, None, body, units_in(body))]
        else:
            assert not units_in(parts[0]), f"Level {number} has units outside its groups"
            groups = []
            for title, group_body in zip(parts[1::2], parts[2::2], strict=True):
                track = None if title == "Everyone" else title.removesuffix(f", Level {number}")
                assert track is None or track != title, f"group {title!r} does not name its level"
                groups.append(Group(number, track, group_body, units_in(group_body)))
        out.append(Level(number, head.group(2), body, groups))
    return out


def all_units() -> list[Unit]:
    return [u for level in levels() for g in level.groups for u in g.units]


def plan() -> dict:
    if not CURRICULUM.exists():
        pytest.skip("no docs/labs/curriculum.yaml to check against")
    return yaml.safe_load(CURRICULUM.read_text(encoding="utf-8"))


def plan_groups() -> dict[tuple[int, str | None], list[dict]]:
    """{(level, track title or None): [lab entries]} in the yaml's order."""
    raw = plan()
    titles = {t["key"]: t["title"] for t in raw["tracks"]}
    out: dict[tuple[int, str | None], list[dict]] = {}
    for level in raw["levels"]:
        for entry in level.get("labs") or []:
            key = (int(level["level"]), titles[entry["track"]] if entry.get("track") else None)
            out.setdefault(key, []).append(entry)
    return out


def fmt(hours: float) -> str:
    return f"{round(hours, 1):g}"


def close(a: float, b: float, tolerance: float = 0.3) -> bool:
    return abs(a - b) <= tolerance


# --- coverage --------------------------------------------------------------------------------


# The levels split into a core and one part per track. The levels before them and after them
# (the capstone) are one group for everyone.
TRACKED_LEVELS = (2, 3)


def test_the_levels_and_their_groups():
    found = levels()
    assert [lv.number for lv in found] == [int(lv["level"]) for lv in plan()["levels"]]
    assert [lv.number for lv in found][:4] == [0, 1, 2, 3]
    assert [len(lv.groups) for lv in found] == [
        6 if lv.number in TRACKED_LEVELS else 1 for lv in found
    ]
    for lv in found[2:]:
        assert lv.groups[0].track is None, f"Level {lv.number} does not start with Everyone"
    titles = [t["title"] for t in plan()["tracks"]]
    assert [g.track for g in found[2].groups[1:]] == titles
    assert [g.track for g in found[3].groups[1:]] == titles
    for lv in found:
        for g in lv.groups:
            where = f"Level {lv.number}, {g.track or 'everyone'}"
            assert any(u.kind == "screener" for u in g.units), f"{where} has no screener session"
            assert any(u.kind == "reading" for u in g.units), f"{where} has nothing to read"
            if lv.number:
                assert g.labs, f"{where} has no labs"
            assert g.time_line(), f"{where} has no Time line"
    assert any(u.kind == "page" for u in levels()[0].groups[0].units), (
        "Level 0 does not hold the first-hour page"
    )


def is_learning_guide(u: Unit) -> bool:
    """An item that assigns whole guides. Other items may point into a guide's section."""
    return (
        u.kind == "reading"
        and bool(u.links)
        and all(t.startswith("learn/") and not anchor for t, anchor in u.links)
    )


def test_learning_guides_come_first_and_match_the_curriculum():
    """Every concept guide in docs/learn/ is on the path, each group's guides come before
    anything else in it, and each level's core lists the guides curriculum.yaml gives it, in
    the same order, so `slop curriculum` and the page agree; a track's part of a level lists
    the guides curriculum.yaml gives that track under `track_learn`."""
    raw = {int(lv["level"]): lv for lv in plan()["levels"]}
    keys = {t["title"]: t["key"] for t in plan()["tracks"]}
    wrong, listed = [], []
    for lv in levels():
        for g in lv.groups:
            where = f"Level {lv.number}, {g.track or 'everyone'}"
            names = []
            for i, u in enumerate(g.units):
                if not is_learning_guide(u):
                    continue
                if not all(is_learning_guide(v) for v in g.units[:i]):
                    wrong.append(f"{where}: {u.text[:70]} comes after other units")
                names += [t.removeprefix("learn/") for t, _ in u.links if t.startswith("learn/")]
            listed += names
            if g.track is None:
                expected = raw[lv.number].get("learn") or []
            else:
                expected = (raw[lv.number].get("track_learn") or {}).get(keys[g.track]) or []
            if names != list(expected):
                wrong.append(f"{where}: guides {names}, curriculum.yaml says {expected}")
    on_disk = sorted(p.name for p in (DOCS / "learn").glob("[0-9][0-9]-*.md"))
    if sorted(set(listed)) != on_disk:
        wrong.append(f"guides on disk {on_disk}, on the path {sorted(set(listed))}")
    assert not wrong, "\n".join(wrong)


def test_the_guide_index_names_the_level_and_tracks_of_each_guide():
    """docs/learn/README.md's Level column says where curriculum.yaml puts each guide:
    "Level N" for a level's core, or "Level N, " and the tracks that list it ("RAG depth and
    Agents"), so the index and the path send a reader to the same place."""
    titles = [t["title"] for t in plan()["tracks"]]
    keys = {t["key"]: t["title"] for t in plan()["tracks"]}
    expected = {}
    for lv in plan()["levels"]:
        for name in lv.get("learn") or []:
            expected[name] = f"Level {lv['level']}"
        tracks: dict[str, list[str]] = {}
        for key, names in (lv.get("track_learn") or {}).items():
            for name in names:
                tracks.setdefault(name, []).append(keys[key])
        for name, found in tracks.items():
            found.sort(key=titles.index)
            joined = found[0] if len(found) == 1 else ", ".join(found[:-1]) + " and " + found[-1]
            expected.setdefault(name, f"Level {lv['level']}, {joined}")
    index = (DOCS / "learn" / "README.md").read_text(encoding="utf-8")
    rows = re.findall(
        r"^\| \d+ \| \[[^\]]+\]\(([\w-]+\.md)\) \| [^|]+ \| ([^|]+?) \|$", index, re.M
    )
    assert sorted(name for name, _ in rows) == sorted(expected)
    wrong = [
        f"{name}: {level!r}, expected {expected[name]!r}"
        for name, level in rows
        if level != expected[name]
    ]
    assert not wrong, "\n".join(wrong)


def test_every_lab_appears_exactly_once():
    labs = [u.number for u in all_units() if u.kind == "lab"]
    assert len(labs) == len(set(labs)), "a lab is listed twice"
    assert sorted(labs) == sorted(int(p.name[:2]) for p in LAB_FILES)


def test_every_exercise_appears_exactly_once():
    listed = [u.links[0][0] for u in all_units() if u.kind == "exercise"]
    assert len(listed) == len(set(listed)), "an exercise is listed twice"
    on_disk = sorted(str(p.relative_to(DOCS)) for p in EXERCISE_FILES)
    assert sorted(listed) == on_disk


def test_every_guide_page_walkthrough_and_reading_guide_is_linked():
    linked = {(PATH.parent / target).resolve() for target, _ in LINK_RE.findall(text()) if target}
    missing = [str(p.relative_to(DOCS)) for p in GUIDE_PAGES if p.resolve() not in linked]
    assert not missing, f"the learning path never links: {missing}"


# --- the same labs as the curriculum ---------------------------------------------------------


def test_groups_hold_the_curriculum_labs_in_its_order():
    expected = plan_groups()
    found = {
        (g.level, g.track): [u.number for u in g.labs]
        for lv in levels()
        for g in lv.groups
        if g.labs
    }
    assert found == {k: [e["lab"] for e in v] for k, v in expected.items()}


def test_level_titles_and_done_lines_match_the_curriculum():
    raw = {int(lv["level"]): lv for lv in plan()["levels"]}
    for lv in levels():
        assert lv.title.lower() == raw[lv.number]["title"].lower()
        m = DONE_RE.search(lv.body)
        assert m, f"Level {lv.number} has no Done when line"
        assert " ".join(m.group(1).split()) == " ".join(raw[lv.number]["done"].split())


def test_estimates_and_prerequisites_match_the_curriculum():
    by_lab = {e["lab"]: e for entries in plan_groups().values() for e in entries}
    wrong = []
    for u in all_units():
        if u.kind != "lab":
            continue
        entry = by_lab[u.number]
        hours = entry["hours"]
        if (u.hours, u.gpu) != (float(hours["hands_on"]), float(hours["gpu"])):
            wrong.append(f"lab {u.number}: {u.hours} h + {u.gpu} h GPU, curriculum says {hours}")
        if u.after != [int(n) for n in entry.get("after", [])]:
            wrong.append(f"lab {u.number}: after {u.after}, curriculum says {entry.get('after')}")
    assert not wrong, "\n".join(wrong)


def test_prerequisites_come_earlier_in_the_path():
    seen: set[int] = set()
    for u in all_units():
        if u.kind != "lab":
            continue
        late = [n for n in u.after if n not in seen]
        assert not late, f"lab {u.number} comes before its prerequisite {late}"
        seen.add(u.number)


# --- the estimates themselves ----------------------------------------------------------------


def test_reading_minutes_are_near_the_pages_length():
    """Whole-page items: the minutes stated are within reach of the pages' length. Items that
    link a section (an anchor) or the README read a part, and only need a number."""
    off = []
    for u in all_units():
        if u.kind != "reading" or not u.links:
            continue
        if any(anchor or target.startswith("..") for target, anchor in u.links):
            continue
        pages = {(PATH.parent / target).resolve() for target, _ in u.links}
        computed = sum(reading_minutes(p) for p in pages)
        stated = round(u.hours * 60)
        if abs(stated - computed) > max(15, 0.6 * computed):
            off.append(f"{stated} min stated, about {computed} from the length: {u.text[:70]}")
    assert not off, "\n".join(off)


def test_screener_sessions_name_real_topics_styles_and_levels():
    from typing import get_args

    from slop_academy.screener.styles import Level as Difficulty
    from slop_academy.screener.styles import StyleName
    from slop_academy.screener.topics import TOPIC_NAMES

    known = set(TOPIC_NAMES) | set(get_args(StyleName)) | set(get_args(Difficulty))
    found = re.findall(r"`\./(slop screener[^`]*)`", text())
    assert len(found) >= 12
    unknown = [v for c in found for v in OPTION_RE.findall(c) if v not in known]
    assert not unknown, f"the path names screener options that do not exist: {unknown}"


def test_section_time_lines_add_up():
    wrong = []
    for lv in levels():
        for g in lv.groups:
            m = TOTAL_RE.fullmatch(g.time_line() or "")
            where = f"Level {lv.number}, {g.track or 'everyone'}"
            if not m:
                wrong.append(f"{where}: Time line not in the expected form: {g.time_line()!r}")
                continue
            stated = [float(x) for x in m.groups()]
            t = g.totals()
            expected = [
                t[k] for k in ("labs", "gpu", "reading", "exercises", "screener", "keyboard")
            ]
            if not all(close(a, b) for a, b in zip(stated, expected, strict=True)):
                wrong.append(f"{where}: Time line says {stated}, the units add up to {expected}")
        if len(lv.groups) > 1:
            m = LEVEL_TOTAL_RE.search(lv.body)
            assert m and int(m.group(1)) == lv.number, f"Level {lv.number} has no total line"
            parts = TOTAL_RE.fullmatch(m.group(2))
            assert parts, f"Level {lv.number} total not in the expected form"
            stated = [float(x) for x in parts.groups()]
            t = lv.totals()
            expected = [
                t[k] for k in ("labs", "gpu", "reading", "exercises", "screener", "keyboard")
            ]
            if not all(close(a, b) for a, b in zip(stated, expected, strict=True)):
                wrong.append(
                    f"Level {lv.number} total says {stated}, the groups add up to {expected}"
                )
    assert not wrong, "\n".join(wrong)


def tracks_table() -> dict[str, list[str]]:
    section = text().split("## Tracks at a glance", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| ([^|]+?) \| ([^|]+?) \| ([^|]+?) \|$", section, re.M)
    return {name: [l2, l3] for name, l2, l3 in rows if name not in ("Track", "---")}


def test_tracks_table_matches_the_sections():
    groups = {(g.level, g.track): g for lv in levels() for g in lv.groups if g.track}
    table = tracks_table()
    assert list(table) == [t["title"] for t in plan()["tracks"]]
    wrong = []
    for track, cells in table.items():
        for level, cell in zip((2, 3), cells, strict=True):
            g = groups.get((level, track))
            if g is None:
                if cell != "none yet":
                    wrong.append(f"{track}, Level {level}: no section, but the table says {cell!r}")
                continue
            m = TRACK_CELL_RE.match(cell)
            if not m:
                wrong.append(f"{track}, Level {level}: cell not in the expected form: {cell!r}")
                continue
            labs = [int(n) for n in m.group(1).split(",")]
            t = g.totals()
            stated = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
            if labs != [u.number for u in g.labs] or not all(
                close(a, b)
                for a, b in zip(stated, (t["labs"], t["gpu"], t["keyboard"]), strict=True)
            ):
                wrong.append(f"{track}, Level {level}: {cell!r} does not match the section")
    assert not wrong, "\n".join(wrong)


def pace_rows() -> dict[str, tuple[float, float, int, int]]:
    section = text().split("## Two paces, as examples", 1)[1].split("\n## ", 1)[0]
    return {
        name: (float(keyboard), float(gpu), int(days), int(evenings))
        for name, keyboard, gpu, days, evenings in PACE_ROW_RE.findall(section)
    }


def expected_paces() -> dict[str, tuple[float, float]]:
    """(keyboard hours, GPU hours) for every row the pace table has to carry."""
    found = levels()
    by_level = {lv.number: lv for lv in found}
    core = {n: by_level[n].groups[0].totals() for n in (2, 3)}
    longest = {}
    for n in (2, 3):
        parts = [g for g in by_level[n].groups if g.track]
        longest[n] = max(parts, key=lambda g: g.totals()["keyboard"])
    everything = {k: sum(lv.totals()[k] for lv in found) for k in ("keyboard", "gpu")}
    rows = {
        "Level 0": by_level[0].totals(),
        "Level 1": by_level[1].totals(),
        "Level 2, everyone": core[2],
    }
    rows[f"Level 2, everyone plus {longest[2].track}"] = {
        k: core[2][k] + longest[2].totals()[k] for k in ("keyboard", "gpu")
    }
    rows["Level 3, everyone"] = core[3]
    rows[f"Level 3, everyone plus {longest[3].track}"] = {
        k: core[3][k] + longest[3].totals()[k] for k in ("keyboard", "gpu")
    }
    for lv in found:
        if lv.number > max(TRACKED_LEVELS):
            rows[f"Level {lv.number}"] = lv.totals()
    rows["Everything"] = everything
    return {name: (t["keyboard"], t["gpu"]) for name, t in rows.items()}


def test_pace_table_adds_up():
    found = pace_rows()
    expected = expected_paces()
    assert list(found) == list(expected)
    wrong = []
    for name, (keyboard, gpu) in expected.items():
        k, g, days, evenings = found[name]
        if not (close(k, keyboard) and close(g, gpu)):
            wrong.append(f"{name}: {k} h + {g} h GPU, the sections add up to {keyboard} + {gpu}")
        if days != math.ceil(keyboard / 6) or evenings != math.ceil(keyboard / 3):
            wrong.append(f"{name}: {days} days and {evenings} evenings for {keyboard} h")
    assert not wrong, "\n".join(wrong)


# --- links and titles ------------------------------------------------------------------------


LAB_LINK_RE = re.compile(r"\[(Lab \d+:[^\]]+)\]\(labs/(\d{2}-[\w-]+\.md)\)")
EXERCISE_LINK_RE = re.compile(
    r"\[((?:Exercise|Review|Design) \d+:[^\]]+)\]\((exercises/[\w/-]+\.md)\)"
)


def test_link_text_matches_the_lab_and_exercise_titles():
    wrong = []
    page = text()
    links = [(t, f"labs/{n}") for t, n in LAB_LINK_RE.findall(page)]
    links += EXERCISE_LINK_RE.findall(page)
    for title, rel in links:
        heading = (DOCS / rel).read_text(encoding="utf-8").splitlines()[0]
        if heading != f"# {title}":
            wrong.append(f"{rel}: the path says {title!r}, the page says {heading!r}")
    assert not wrong, "\n".join(wrong)


def broken_links(page: Path) -> list[str]:
    broken = []
    body = page.read_text(encoding="utf-8")
    for target, anchor in LINK_RE.findall(body):
        dest = page if not target else (page.parent / target)
        if not dest.exists():
            broken.append(target)
            continue
        if anchor and dest.suffix == ".md":
            headings = re.findall(r"^#{1,4} (.+)$", dest.read_text(encoding="utf-8"), re.M)
            if anchor not in {github_anchor(h) for h in headings}:
                broken.append(f"{target}#{anchor}")
    return broken


@pytest.mark.parametrize("page", [PATH, START_HERE, OLD_PLAN], ids=lambda p: p.name)
def test_links_and_anchors_resolve(page):
    assert not broken_links(page), f"broken links in {page.name}: {broken_links(page)}"


def test_the_old_plan_points_at_the_path_and_the_glossary():
    body = OLD_PLAN.read_text(encoding="utf-8")
    assert "](learning-path.md)" in body and "](glossary.md)" in body
    assert "- [ ]" not in body, "the old plan still carries a checklist"


# --- START-HERE.md ---------------------------------------------------------------------------


def start_here() -> str:
    return START_HERE.read_text(encoding="utf-8")


def test_start_here_commands_parse():
    bad = []
    for inline in (False, True):
        for cmd in commands(start_here(), inline):
            if cmd[0] != "slop":
                continue
            try:
                parse_slop(cmd[1:], strict=not inline)
            except Unsupported as exc:
                bad.append(f"{' '.join(cmd)}: {exc}")
    assert not bad, "\n".join(bad)
    targets = set(re.findall(r"^([a-zA-Z0-9_-]+):", (ROOT / "Makefile").read_text(), re.M))
    for cmd in commands(start_here()) + commands(start_here(), inline=True):
        if cmd[0] == "make":
            named = {t for t in cmd[1:] if "=" not in t and not t.startswith("-")}
            assert named <= targets, " ".join(cmd)
    assert any(c[:2] == ["make", "setup"] for c in commands(start_here()))
    assert any(not any(PLACEHOLDER_RE.fullmatch(a) for a in c) for c in commands(start_here()))


def test_start_here_quotes_the_paths_totals():
    """The levels-at-a-glance table names each level's hours as the path adds them up: for
    Levels 2 and 3 the shared part, then the shortest and longest track part."""
    body = start_here()
    found = {lv.number: lv for lv in levels()}
    for n in (n for n in found if n not in TRACKED_LEVELS):
        hours = fmt(found[n].totals()["keyboard"])
        assert re.search(rf"^\| Level {n}\b.*\b{re.escape(hours)} h", body, re.M), (n, hours)
    for n in TRACKED_LEVELS:
        shared = fmt(found[n].groups[0].totals()["keyboard"])
        parts = sorted(g.totals()["keyboard"] for g in found[n].groups if g.track)
        low, high = fmt(parts[0]), fmt(parts[-1])
        row = re.search(rf"^\| Level {n}\b.*$", body, re.M)
        assert row, n
        for figure in (shared, low, high):
            assert f"{figure} h" in row.group(0), (n, figure, row.group(0))
    everything = fmt(sum(lv.totals()["keyboard"] for lv in found.values()))
    assert f"{everything} h" in body


def test_start_here_links_the_glossary_the_path_and_the_first_hour():
    body = start_here()
    for target in ("docs/glossary.md", "docs/learning-path.md", "docs/first-hour.md", "README.md"):
        assert f"]({target}" in body, target
    assert body.count("docs/glossary.md#") >= 5, (
        "START-HERE explains its terms through the glossary"
    )
    assert "—" not in body


# --- the reading a lab needs comes before it -------------------------------------------------


def sequence_before(level: int, track: str | None, lab: int) -> list[Unit]:
    """The units a learner on `track` has met by the time they reach `lab`: every group of the
    earlier levels on that route (each level's core, then the track's part), then the units
    that come before the lab in its own level's groups. A lab in a level's core has to work for
    every track, so its route is the cores alone."""
    out: list[Unit] = []
    for lv in levels():
        if lv.number > level:
            break
        for g in lv.groups:
            if g.track is not None and g.track != track:
                continue
            if lv.number < level:
                out.extend(g.units)
                continue
            numbers = [u.number for u in g.labs]
            if lab in numbers:
                at = next(i for i, u in enumerate(g.units) if u.kind == "lab" and u.number == lab)
                out.extend(g.units[:at])
                return out
            out.extend(g.units)
    raise AssertionError(f"lab {lab} is not on the path at Level {level}, {track or 'everyone'}")


def read_pages(units: list[Unit]) -> set[Path]:
    """The pages the reading items among `units` assign, whole or by section."""
    return {
        (PATH.parent / target).resolve()
        for u in units
        if u.kind == "reading"
        for target, _ in u.links
        if target
    }


def reading_gaps() -> list[str]:
    gaps = []
    guides = DOCS / "field-guide"
    for (level, track), entries in plan_groups().items():
        for entry in entries:
            assigned = read_pages(sequence_before(level, track, entry["lab"]))
            needed = [guides / name for name in entry.get("guide", [])]
            needed += [guides / "reading-the-source" / name for name in entry.get("reading", [])]
            for page in needed:
                if page.resolve() not in assigned:
                    where = f"Level {level}, {track or 'everyone'}"
                    gaps.append(
                        f"lab {entry['lab']:02d} ({where}) needs {page.relative_to(DOCS)}, "
                        "which the path does not assign before it"
                    )
    return gaps


def test_the_reading_each_lab_lists_is_assigned_before_the_lab():
    """Every field-guide page and reading guide that curriculum.yaml lists for a lab is a
    reading item on the learner's route to it: an earlier level's core or the same track's
    part, or the lab's own section before the lab."""
    gaps = reading_gaps()
    assert not gaps, f"{len(gaps)} pages read after the lab that needs them:\n" + "\n".join(gaps)
