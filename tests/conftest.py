"""Shared test fixtures.

pytest's `tmp_path` creates nested numbered directories, which this sandbox
denies; a unique flat directory under the workspace does the same job.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

_BASE = Path(__file__).resolve().parent / "_tmp"


@pytest.fixture
def tmp_dir() -> Path:
    d = _BASE / uuid.uuid4().hex[:12]
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def reelith_exe() -> Path:
    """The built console script, wherever this platform put it.

    Windows gets Scripts/reelith.exe, POSIX gets bin/reelith. Hardcoding the
    Windows path made CI on ubuntu-latest fail with FileNotFoundError.
    """
    root = Path(__file__).resolve().parents[1]
    for rel in ("Scripts/reelith.exe", "Scripts/reelith", "bin/reelith"):
        exe = root / ".venv" / rel
        if exe.exists():
            return exe
    pytest.skip("reelith entrypoint not built")
