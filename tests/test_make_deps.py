"""`make deps` on a system missing every tool: the install lines it prints suit the platform,
and on macOS it never reaches for apt-get or sudo."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAKE = shutil.which("make")

pytestmark = pytest.mark.skipif(MAKE is None, reason="make is not installed")


def deps(tmp_path: Path, system: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run `make deps` with a PATH holding only a `uname` that reports `system`, so git,
    curl, make, uv, Ollama and sudo all look missing."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uname = bin_dir / "uname"
    uname.write_text(f"#!/bin/sh\necho {system}\n")
    uname.chmod(0o755)
    return subprocess.run(
        [MAKE, "-s", "-f", str(ROOT / "Makefile"), "deps", *args],
        cwd=tmp_path,
        env={"PATH": str(bin_dir), "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_linux_gets_the_apt_get_line_and_the_ollama_script(tmp_path):
    res = deps(tmp_path, "Linux", "DRY_RUN=1")
    assert res.returncode == 0, res.stderr
    assert "sudo apt-get install -y git curl make" in res.stdout
    assert "https://ollama.com/install.sh" in res.stdout


def test_macos_gets_xcode_and_brew_and_the_ollama_app_never_apt_get(tmp_path):
    # Without DRY_RUN, the Linux branch would try sudo, which is not on this PATH.
    res = deps(tmp_path, "Darwin")
    assert res.returncode == 0, res.stderr
    assert "xcode-select --install (or brew install git curl make)" in res.stdout
    assert "https://ollama.com/download" in res.stdout
    assert "apt-get" not in res.stdout + res.stderr
    assert "ollama.com/install.sh" not in res.stdout
