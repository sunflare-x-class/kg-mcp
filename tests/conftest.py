"""Every test, and every server a test starts, runs this checkout's ``src/``.

The venv's editable install points at one checkout. In a git worktree, a stdio server started
without an explicit ``env`` would therefore test the other checkout (the SDK passes on neither
``PYTHONPATH`` nor ``sys.path``).
"""

from __future__ import annotations

from pathlib import Path

import mcp.client.stdio as mcp_stdio

import kg_mcp

SRC = Path(__file__).resolve().parents[1] / "src"
_default_environment = mcp_stdio.get_default_environment


def _environment_with_src() -> dict[str, str]:
    return {**_default_environment(), "PYTHONPATH": str(SRC)}


mcp_stdio.get_default_environment = _environment_with_src


def pytest_report_header() -> str:
    return f"kg_mcp loaded from: {kg_mcp.__file__}"


def pytest_sessionstart() -> None:
    assert Path(kg_mcp.__file__).resolve().is_relative_to(SRC), kg_mcp.__file__
