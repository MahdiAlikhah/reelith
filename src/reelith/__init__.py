"""reelith — local MCP Letterboxd recommendation agent."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("reelith")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0"
