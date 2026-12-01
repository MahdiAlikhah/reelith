"""The Rust extension must import and agree on a version.

The version is read from pyproject.toml rather than hardcoded: a literal here
turns every release bump into a red CI run that has nothing to do with the
change.
"""

import tomllib
from pathlib import Path

from reelith import _engine


def test_extension_imports():
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert _engine.version() == project["project"]["version"]


def test_server_advertises_the_package_version():
    """The MCP `serverInfo.version` must not drift from the released version.

    It used to be a hardcoded "0.0.1" that nobody noticed for two releases.
    """
    from reelith.server import create_server

    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert create_server().version == project["project"]["version"]

