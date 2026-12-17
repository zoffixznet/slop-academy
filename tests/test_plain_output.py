"""Output meant for programs stays plain text when colour is forced.

CI services and some shells set FORCE_COLOR, which makes Rich colour everything it prints,
even into a pipe. A `--json` result has to parse anyway, and the test suite clears the setting
so the output it matches is the same everywhere (see `pytest_configure` in conftest.py).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from slop_academy.cli import app

ROOT = Path(__file__).resolve().parents[1]


def run_cli(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """`slop ARGS` in a fresh process with FORCE_COLOR=1, as a CI runner would start it."""
    env = {k: v for k, v in os.environ.items() if k != "NO_COLOR"}
    env |= {"FORCE_COLOR": "1", "SLOP_DATA_DIR": str(tmp_path / "data")}
    return subprocess.run(
        [sys.executable, "-c", "from slop_academy.cli import app; app()", *args],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_json_output_is_plain_when_colour_is_forced(tmp_path):
    shown = run_cli(tmp_path, "curriculum")
    assert shown.returncode == 0, shown.stderr
    assert "\x1b[" in shown.stdout, "FORCE_COLOR did not take effect, so the check proves nothing"
    as_json = run_cli(tmp_path, "curriculum", "--json")
    assert as_json.returncode == 0, as_json.stderr
    assert "\x1b" not in as_json.stdout
    assert json.loads(as_json.stdout)["levels"]


def test_the_suite_runs_without_forced_colour():
    assert "FORCE_COLOR" not in os.environ and os.environ.get("NO_COLOR") == "1"
    res = CliRunner().invoke(app, ["curriculum"])
    assert res.exit_code == 0 and "\x1b" not in res.output


def test_json_never_goes_through_rich():
    """Rich's print_json highlights when colour is on; JSON output uses plain print."""
    cli = (ROOT / "src" / "slop_academy" / "cli.py").read_text(encoding="utf-8")
    assert not re.search(r"\.print_json\(", cli)
