"""Shared test setup: the dev venv ships cmake; expose it to subprocesses."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _cmake_on_path():
    venv_bin = Path(__file__).resolve().parents[4] / ".venv" / "bin"
    if venv_bin.is_dir() and (venv_bin / "cmake").exists():
        os.environ["PATH"] = f"{venv_bin}:{os.environ.get('PATH', '')}"
    yield
