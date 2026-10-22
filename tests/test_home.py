"""Where settings and data come from: SLOP_HOME, the source checkout, or the XDG data dir."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from slop_academy import config
from slop_academy.config import Settings, checkout_root, slop_home

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "slop"


@pytest.fixture
def no_home(monkeypatch):
    monkeypatch.delenv("SLOP_HOME", raising=False)
    monkeypatch.delenv("SLOP_DATA_DIR", raising=False)


def test_checkout_root_is_the_repo():
    assert checkout_root() == ROOT


def test_slop_home_env_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("SLOP_HOME", str(tmp_path / "h"))
    assert slop_home() == (tmp_path / "h").resolve()


def test_checkout_home_from_another_directory(no_home, monkeypatch, tmp_path):
    """Run from anywhere, a checkout install reads the checkout's .env and data dir."""
    fake_checkout = tmp_path / "checkout"
    fake_checkout.mkdir()
    (fake_checkout / ".env").write_text("SLOP_TOP_K=9\nSLOP_CHAT_MODEL=ollama:tiny:1b\n")
    (fake_checkout / "slop.toml").write_text("fetch_k = 33\n")
    elsewhere = tmp_path / "somewhere" / "else"
    elsewhere.mkdir(parents=True)
    (elsewhere / ".env").write_text("SLOP_TOP_K=1\n")  # a stray .env in the cwd is ignored
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(config, "checkout_root", lambda: fake_checkout)

    s = Settings()
    assert s.top_k == 9 and s.chat.name == "tiny:1b" and s.fetch_k == 33
    assert s.data_path == fake_checkout / "data"


def test_real_checkout_is_the_default_home(no_home, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert slop_home() == ROOT
    assert Settings().data_dir == ROOT / "data"


def test_installed_package_uses_xdg_data_home(no_home, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "checkout_root", lambda: None)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert slop_home() == tmp_path / "xdg" / "slop-academy"
    assert Settings().data_path == (tmp_path / "xdg" / "slop-academy" / "data").resolve()

    monkeypatch.delenv("XDG_DATA_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert slop_home() == tmp_path / "home" / ".local" / "share" / "slop-academy"


def test_relative_data_dir_in_env_resolves_against_cwd(monkeypatch, tmp_path):
    monkeypatch.setenv("SLOP_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SLOP_DATA_DIR", "mine")
    monkeypatch.chdir(tmp_path)
    assert Settings().data_path == tmp_path / "mine"


def test_relative_data_dir_in_home_files_resolves_against_home(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("SLOP_DATA_DIR=state\n")
    monkeypatch.setenv("SLOP_HOME", str(home))
    monkeypatch.delenv("SLOP_DATA_DIR")
    monkeypatch.chdir(tmp_path)
    assert Settings().data_path == home / "state"

    (home / ".env").unlink()
    (home / "slop.toml").write_text('data_dir = "other"\n')
    assert Settings().data_path == home / "other"


# --- the ./slop launcher ------------------------------------------------------------------


def _run(cmd, cwd, env_extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLOP_")}
    env.update(env_extra or {})
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.slow
@pytest.mark.skipif(not (ROOT / ".venv" / "bin" / "slop").exists(), reason="no project venv")
def test_launcher_runs_from_any_directory_through_a_symlink(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("SLOP_DATA_DIR=state\n")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "slop").symlink_to(LAUNCHER)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    proc = _run([str(bindir / "slop"), "progress", "--json"], elsewhere, {"SLOP_HOME": str(home)})
    assert proc.returncode == 0, proc.stderr
    assert "weak_spots" in proc.stdout
    assert (home / "state" / "logs").is_dir()  # the home's .env was honoured
    assert not (elsewhere / "data").exists()  # nothing created in the cwd


def test_launcher_without_venv_says_to_install(tmp_path):
    fake = tmp_path / "checkout"
    fake.mkdir()
    shutil.copy(LAUNCHER, fake / "slop")
    proc = _run([str(fake / "slop"), "--help"], tmp_path)
    assert proc.returncode != 0
    assert "make install" in proc.stderr and len(proc.stderr.strip().splitlines()) == 1
