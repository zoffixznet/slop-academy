"""The labs as a curriculum: a recommended order, the reading that goes with each lab, the
status the user sets on each one, and the eval runs they named after it.

The order and the reading come from `docs/labs/curriculum.yaml`; titles come from each lab
file's first heading. Status lives in the progress database next to the screener's history,
in its own table. Experiments are matched by name: a run named `lab07-...` (or exactly
`lab07`) belongs to lab 7, so `slop eval run -x lab07-adk-workflow` is all it takes.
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
UNPLACED_STAGE = "Not yet placed"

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
    stage: str
    guide: list[DocLink] = field(default_factory=list)
    reading: list[DocLink] = field(default_factory=list)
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


@dataclass
class Stage:
    title: str
    why: str
    labs: list[Lab]


@dataclass
class Curriculum:
    stages: list[Stage]

    @property
    def labs(self) -> list[Lab]:
        return [lab for stage in self.stages for lab in stage.labs]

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
            "stages": [
                {"title": s.title, "why": s.why, "labs": [lab_dict(lab) for lab in s.labs]}
                for s in self.stages
            ],
        }


def lab_dict(lab: Lab) -> dict[str, Any]:
    return {
        "number": lab.number,
        "title": lab.title,
        "path": lab.path,
        "stage": lab.stage,
        "status": lab.status,
        "updated_at": lab.updated_at,
        "note": lab.note,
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


def _links(docs: Path, base: str, names: list[str] | None) -> list[DocLink]:
    out = []
    for name in names or []:
        path = docs / base / name
        if path.is_file():
            out.append(DocLink(title=doc_title(path), path=f"{base}/{name}"))
    return out


def load_plan(docs: Path) -> Curriculum:
    """The curriculum as the docs describe it, with every lab "not started"."""
    files = lab_files(docs)
    plan_file = docs / "labs" / "curriculum.yaml"
    raw = yaml.safe_load(plan_file.read_text(encoding="utf-8")) if plan_file.is_file() else {}
    stages: list[Stage] = []
    placed: set[int] = set()

    def make(number: int, stage: str, entry: dict[str, Any]) -> Lab:
        path = files[number]
        solution = docs / "labs" / "solutions" / path.name
        return Lab(
            number=number,
            title=_lab_title(path),
            path=f"labs/{path.name}",
            stage=stage,
            guide=_links(docs, "field-guide", entry.get("guide")),
            reading=_links(docs, "field-guide/reading-the-source", entry.get("reading")),
            note=str(entry.get("note") or ""),
            solution=f"labs/solutions/{path.name}" if solution.is_file() else None,
        )

    for raw_stage in (raw or {}).get("stages") or []:
        title = str(raw_stage.get("title") or "")
        labs = []
        for entry in raw_stage.get("labs") or []:
            number = int(entry["lab"])
            if number in files and number not in placed:
                placed.add(number)
                labs.append(make(number, title, entry))
        if labs:
            stages.append(Stage(title=title, why=str(raw_stage.get("why") or ""), labs=labs))
    rest = [make(n, UNPLACED_STAGE, {}) for n in sorted(files) if n not in placed]
    if rest:
        stages.append(
            Stage(title=UNPLACED_STAGE, why="Labs without a place in the order yet.", labs=rest)
        )
    return Curriculum(stages=stages)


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
            f"not a lab number: {value!r}", hint="for example `slop curriculum 7`"
        )
    return int(text)
