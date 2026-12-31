"""Pytest session setup.

The starter repository's tests/fixtures/ directory was empty (mini_archive was
missing). If — and only if — the fixture archive is absent, build the
deterministic mini fixture from scripts/build_mini_archive.py. If an official
fixture is already present, it is left untouched.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "mini_archive"


def _ensure_fixture():
    if FIXTURE_DIR.exists() and any(FIXTURE_DIR.iterdir()):
        return
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_mini_archive  # type: ignore

    build_mini_archive.build()


def pytest_configure(config):
    _ensure_fixture()
