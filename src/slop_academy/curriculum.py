"""The labs as a curriculum: levels and tracks, a time estimate and the prerequisites of
each lab, the reading that goes with it, the status the user sets on it, and the eval runs
they named after it.

The levels, tracks, estimates and reading come from `docs/labs/curriculum.yaml`; titles come
from each lab file's first heading, and the reading time of a page from its length. Status
lives in the progress database next to the screener's history, in its own table. Experiments
are matched by name: a run named `lab07-...` (or exactly `lab07`) belongs to lab 7, so
`slop eval run -x lab07-adk-workflow` is all it takes.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .config import Settings, checkout_root
from .errors import SlopError

STATUSES = ("not-started", "attempted", "done")
STATUS_LABELS = {"not-started": "Not started", "attempted": "Attempted", "done": "Done"}
UNPLACED_LEVEL = "Not yet placed"
CORE_LABEL = "Everyone"  # the labs of a level that belong to no track
WORDS_PER_MINUTE = 160  # technical prose with code blocks reads slowly
MINUTES_STEP = 5

_LAB_FILE = re.compile(r"^(\d{2})-[a-z0-9-]+\.md$")
_EXPERIMENT = re.compile(r"^lab0*(\d{1,3})(?:-|$)", re.IGNORECASE)
_TITLE = re.compile(r"^#\s+Lab\s+\d+:\s*(.+?)\s*$", re.IGNORECASE)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS lab_status (
    lab INTEGER PRIMARY KEY,
    status TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""


class CurriculumError(SlopError):
    exit_code = 2


@dataclass(frozen=True)
class DocLink:
    title: str
    path: str  # relative to the docs dir, for example "field-guide/evals.md"
    minutes: int = 0  # reading time from the page's length
    coming: bool = False  # a planned concept guide that is not written yet


@dataclass(frozen=True)
class Track:
    key: str
    title: str
    why: str = ""


@dataclass(frozen=True)
class Experiment:
    run: str  # the run directory name, which the Evals screen links to
    name: str
    created: str
    labels: list[str]
    datasets: list[str]
    note: str = ""


@dataclass
class Lab:
    number: int
    title: str
    path: str  # relative to the docs dir
    level: int | None  # None for a lab the plan does not place
    level_title: str
    track: Track | None = None  # None for a level's core
    hours_hands_on: float = 0
    hours_gpu: float = 0
    after: list[int] = field(default_factory=list)  # prerequisite labs
    guide: list[DocLink] = field(default_factory=list)
    reading: list[DocLink] = field(default_factory=list)
    learn: list[DocLink] = field(default_factory=list)  # concept guides to read before the lab
    note: str = ""
    solution: str | None = None  # the solution notes, when the repository has them
    status: str = "not-started"
    updated_at: float | None = None
    experiments: list[Experiment] = field(default_factory=list)

    @property
    def code(self) -> str:
        return f"{self.number:02d}"

    @property
    def status_label(self) -> str:
        return STATUS_LABELS[self.status]

    @property
    def place(self) -> str:
        """Where the lab sits: `Level 2, RAG depth` or `Level 1`."""
        if self.level is None:
            return self.level_title
        return f"Level {self.level}, {self.track.title}" if self.track else f"Level {self.level}"

    @property
    def time_label(self) -> str:
        """`3 h hands-on, 1 h unattended GPU`, or empty for a lab with no estimate."""
        if not self.hours_hands_on and not self.hours_gpu:
            return ""
        return f"{hours(self.hours_hands_on)} hands-on, {hours(self.hours_gpu)} unattended GPU"

    @property
    def after_label(self) -> str:
        """`after labs 01 and 04`, or empty."""
        if not self.after:
            return ""
        codes = [f"{n:02d}" for n in self.after]
        if len(codes) == 1:
            return f"after lab {codes[0]}"
        return f"after labs {', '.join(codes[:-1])} and {codes[-1]}"


def hours(value: float) -> str:
    """`0.5 h`, `3 h`."""
    return f"{value:g} h"


@dataclass
class Level:
    number: int | None  # None for the unplaced group
    title: str
    why: str = ""
    done: str = ""
    page: DocLink | None = None  # a level that is a page rather than labs (Level 0)
    labs: list[Lab] = field(default_factory=list)
    learn: list[DocLink] = field(default_factory=list)  # concept guides to read first
    # the guides that open one track's part of the level, by track key
    track_learn: dict[str, list[DocLink]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"Level {self.number}" if self.number is not None else ""

    @property
    def heading(self) -> str:
        return f"{self.label}: {self.title}" if self.label else self.title

    def groups(self) -> list[tuple[Track | None, list[Lab]]]:
        """The level's labs split into the core (first) and each track's part, in the order
        the tracks first appear."""
        order: list[Track | None] = [None]
        by_track: dict[str | None, list[Lab]] = {None: []}
        for lab in self.labs:
            key = lab.track.key if lab.track else None
            if key not in by_track:
                order.append(lab.track)
                by_track[key] = []
            by_track[key].append(lab)
        return [
            (t, by_track[t.key if t else None]) for t in order if by_track[t.key if t else None]
        ]

    def hours(self) -> tuple[float, float]:
        """(hands-on, unattended GPU) over the level's labs."""
        return (
            sum(lab.hours_hands_on for lab in self.labs),
            sum(lab.hours_gpu for lab in self.labs),
        )


@dataclass
class Curriculum:
    levels: list[Level]
    tracks: list[Track] = field(default_factory=list)

    @property
    def labs(self) -> list[Lab]:
        return [lab for level in self.levels for lab in level.labs]

    def lab(self, number: int) -> Lab | None:
        return next((lab for lab in self.labs if lab.number == number), None)

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(STATUSES, 0)
        for lab in self.labs:
            out[lab.status] += 1
        return out

    def next_lab(self) -> Lab | None:
        """The lab to work on next: the first one in progress, else the first not started."""
        labs = self.labs
        return next((lab for lab in labs if lab.status == "attempted"), None) or next(
            (lab for lab in labs if lab.status == "not-started"), None
        )

    def to_dict(self) -> dict[str, Any]:
        nxt = self.next_lab()
        return {
            "counts": self.counts(),
            "next": nxt.number if nxt else None,
            "tracks": [t.__dict__ for t in self.tracks],
            "levels": [level_dict(level) for level in self.levels],
        }


def level_dict(level: Level) -> dict[str, Any]:
    hands_on, gpu = level.hours()
    return {
        "level": level.number,
        "title": level.title,
        "why": level.why,
        "done": level.done,
        "page": level.page.__dict__ if level.page else None,
        "learn": [link.__dict__ for link in level.learn],
        "track_learn": {
            key: [link.__dict__ for link in links] for key, links in level.track_learn.items()
        },
        "hours": {"hands_on": hands_on, "gpu": gpu},
        "labs": [lab_dict(lab) for lab in level.labs],
    }


def lab_dict(lab: Lab) -> dict[str, Any]:
    return {
        "number": lab.number,
        "title": lab.title,
        "path": lab.path,
        "level": lab.level,
        "level_title": lab.level_title,
        "track": lab.track.key if lab.track else None,
        "track_title": lab.track.title if lab.track else None,
        "hours": {"hands_on": lab.hours_hands_on, "gpu": lab.hours_gpu},
        "after": list(lab.after),
        "status": lab.status,
        "updated_at": lab.updated_at,
        "note": lab.note,
        "learn": [link.__dict__ for link in lab.learn],
        "guide": [link.__dict__ for link in lab.guide],
        "reading": [link.__dict__ for link in lab.reading],
        "solution": lab.solution,
        "experiments": [e.__dict__ for e in lab.experiments],
    }


# --- docs -------------------------------------------------------------------------------------


def docs_dir() -> Path | None:
    """The repository's docs directory, or None when not running from a source checkout."""
    root = checkout_root()
    if root is None or not (root / "docs" / "labs").is_dir():
        return None
    return root / "docs"


def require_docs_dir(docs: Path | None = None) -> Path:
    docs = docs or docs_dir()
    if docs is None or not (docs / "labs").is_dir():
        raise CurriculumError(
            "the lab documents were not found",
            hint="run `slop` from a clone of the repository; the labs live in its docs/labs/",
        )
    return docs


def doc_title(path: Path) -> str:
    """A page's first markdown heading, or its file name when it has none."""
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("# "):
                    return line[2:].strip()
    except OSError:
        pass
    return path.stem.replace("-", " ")


def reading_minutes(path: Path) -> int:
    """How long the page takes to read, from its length, in steps of five minutes."""
    try:
        words = len(path.read_text(encoding="utf-8").split())
    except OSError:
        return 0
    return max(MINUTES_STEP, MINUTES_STEP * round(words / WORDS_PER_MINUTE / MINUTES_STEP))


def _lab_title(path: Path) -> str:
    first = doc_title(path)
    m = _TITLE.match("# " + first)
    title = m.group(1) if m else first
    return title[:1].upper() + title[1:]


def lab_files(docs: Path) -> dict[int, Path]:
    out = {}
    for path in sorted((docs / "labs").glob("*.md")):
        m = _LAB_FILE.match(path.name)
        if m:
            out[int(m.group(1))] = path
    return out


def _link(docs: Path, rel: str) -> DocLink | None:
    path = docs / rel
    if not path.is_file():
        return None
    return DocLink(title=doc_title(path), path=rel, minutes=reading_minutes(path))


def _links(docs: Path, base: str, names: list[str] | None) -> list[DocLink]:
    links = (_link(docs, f"{base}/{name}") for name in names or [])
    return [link for link in links if link is not None]


_STATED_MINUTES = re.compile(r"\b[Aa]bout (\d+) minutes\b")
_PLANNED_ROW = re.compile(r"^\| (\d+) \| (.+?) \(coming\) \| (\d+) min \|", re.M)


def _planned_guides(docs: Path) -> dict[int, tuple[str, int]]:
    """{number: (title, minutes)} of the concept guides docs/learn/README.md lists as coming."""
    try:
        index = (docs / "learn" / "README.md").read_text(encoding="utf-8")
    except OSError:
        return {}
    return {int(n): (title, int(m)) for n, title, m in _PLANNED_ROW.findall(index)}


def _learn_links(docs: Path, names: list[str] | None) -> list[DocLink]:
    """The concept guides `names` (file names under docs/learn/): the written ones as links, the
    ones the guides index still lists as coming marked so, and any other name dropped."""
    planned = _planned_guides(docs)
    out = []
    for name in names or []:
        link = _link(docs, f"learn/{name}")
        if link is not None:
            # a guide states its own reading time near the top; its code and output blocks
            # make the length-based estimate run long
            head = (docs / link.path).read_text(encoding="utf-8")[:600]
            if stated := _STATED_MINUTES.search(head):
                link = DocLink(title=link.title, path=link.path, minutes=int(stated.group(1)))
        if link is None and (m := re.match(r"(\d+)-", name)) and int(m.group(1)) in planned:
            title, minutes = planned[int(m.group(1))]
            link = DocLink(title=title, path=f"learn/{name}", minutes=minutes, coming=True)
        if link is not None:
            out.append(link)
    return out


def _hours(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def load_plan(docs: Path) -> Curriculum:
    """The curriculum as the docs describe it, with every lab "not started"."""
    files = lab_files(docs)
    plan_file = docs / "labs" / "curriculum.yaml"
    raw = yaml.safe_load(plan_file.read_text(encoding="utf-8")) if plan_file.is_file() else {}
    raw = raw if isinstance(raw, dict) else {}
    tracks: dict[str, Track] = {}
    for entry in raw.get("tracks") or []:
        key = str(entry.get("key") or "")
        if key:
            tracks[key] = Track(
                key=key, title=str(entry.get("title") or key), why=str(entry.get("why") or "")
            )
    levels: list[Level] = []
    placed: set[int] = set()

    def make(number: int, level: int | None, level_title: str, entry: dict[str, Any]) -> Lab:
        path = files[number]
        solution = docs / "labs" / "solutions" / path.name
        raw_hours = entry.get("hours") or {}
        raw_hours = raw_hours if isinstance(raw_hours, dict) else {}
        return Lab(
            number=number,
            title=_lab_title(path),
            path=f"labs/{path.name}",
            level=level,
            level_title=level_title,
            track=tracks.get(str(entry.get("track") or "")),
            hours_hands_on=_hours(raw_hours.get("hands_on")),
            hours_gpu=_hours(raw_hours.get("gpu")),
            after=[int(n) for n in entry.get("after") or [] if int(n) in files],
            guide=_links(docs, "field-guide", entry.get("guide")),
            reading=_links(docs, "field-guide/reading-the-source", entry.get("reading")),
            learn=_learn_links(docs, entry.get("learn")),
            note=str(entry.get("note") or ""),
            solution=f"labs/solutions/{path.name}" if solution.is_file() else None,
        )

    for raw_level in raw.get("levels") or []:
        number = raw_level.get("level")
        number = int(number) if number is not None else None
        title = str(raw_level.get("title") or "")
        page = _link(docs, str(raw_level["page"])) if raw_level.get("page") else None
        learn = _learn_links(docs, raw_level.get("learn"))
        raw_tracks = raw_level.get("track_learn") or {}
        track_learn = {
            str(key): links
            for key, names in (raw_tracks.items() if isinstance(raw_tracks, dict) else [])
            if str(key) in tracks and (links := _learn_links(docs, names))
        }
        labs = []
        for entry in raw_level.get("labs") or []:
            lab = int(entry["lab"])
            if lab in files and lab not in placed:
                placed.add(lab)
                labs.append(make(lab, number, title, entry))
        if labs or page or learn:
            levels.append(
                Level(
                    number=number,
                    title=title,
                    why=str(raw_level.get("why") or ""),
                    done=str(raw_level.get("done") or ""),
                    page=page,
                    labs=labs,
                    learn=learn,
                    track_learn=track_learn,
                )
            )
    rest = [make(n, None, UNPLACED_LEVEL, {}) for n in sorted(files) if n not in placed]
    if rest:
        levels.append(
            Level(number=None, title=UNPLACED_LEVEL, why="Labs without a place yet.", labs=rest)
        )
    return Curriculum(levels=levels, tracks=list(tracks.values()))


# --- status -----------------------------------------------------------------------------------


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    return conn


def read_statuses(path: Path) -> dict[int, tuple[str, float]]:
    """`{lab: (status, updated_at)}` for every lab the user has marked."""
    if not path.exists():
        return {}
    conn = _connect(path)
    try:
        rows = conn.execute("SELECT lab, status, updated_at FROM lab_status").fetchall()
    finally:
        conn.close()
    return {lab: (status, updated) for lab, status, updated in rows if status in STATUSES}


def set_status(path: Path, lab: int, status: str) -> None:
    if status not in STATUSES:
        raise CurriculumError(
            f"unknown status {status!r}", hint=f"use one of: {', '.join(STATUSES)}"
        )
    conn = _connect(path)
    try:
        with conn:
            if status == "not-started":
                conn.execute("DELETE FROM lab_status WHERE lab = ?", (lab,))
            else:
                conn.execute(
                    "INSERT INTO lab_status (lab, status, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(lab) DO UPDATE SET status = excluded.status, "
                    "updated_at = excluded.updated_at",
                    (lab, status, time.time()),
                )
    finally:
        conn.close()


# --- experiments ------------------------------------------------------------------------------


def experiment_lab(name: str | None) -> int | None:
    """The lab an experiment name belongs to: `lab07-rerank` and `lab7` both mean lab 7."""
    m = _EXPERIMENT.match(name or "")
    return int(m.group(1)) if m else None


def lab_experiments(settings: Settings) -> dict[int, list[Experiment]]:
    from .services import list_eval_runs

    out: dict[int, list[Experiment]] = {}
    for run in list_eval_runs(settings):  # newest first
        number = experiment_lab(run.experiment)
        if number is None or run.experiment is None:
            continue
        out.setdefault(number, []).append(
            Experiment(
                run=run.name,
                name=run.experiment,
                created=run.created,
                labels=run.labels,
                datasets=run.datasets,
                note=run.note,
            )
        )
    return out


# --- the whole picture ------------------------------------------------------------------------


def load(settings: Settings, docs: Path | None = None) -> Curriculum:
    """The curriculum with the user's statuses and experiments filled in."""
    plan = load_plan(require_docs_dir(docs))
    statuses = read_statuses(settings.progress_db)
    experiments = lab_experiments(settings)
    for lab in plan.labs:
        if lab.number in statuses:
            lab.status, lab.updated_at = statuses[lab.number]
        lab.experiments = experiments.get(lab.number, [])
    return plan


def parse_lab(value: str | int) -> int:
    """`7`, `07`, `lab07` and `lab-07` all name lab 7."""
    text = str(value).strip().lower().removeprefix("lab").lstrip("-_ ")
    if not text.isdigit():
        raise CurriculumError(
            f"not a lab number: {value!r}", hint="for example `./slop curriculum 7`"
        )
    return int(text)
