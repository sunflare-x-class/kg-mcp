"""v0.4.1-b: scope values that mean "everything", and symbol plus line numbers, are answered.

Run over real stdio sessions: the engine never sees these raw arguments (the SDK's argument
models would reject ``""`` first).
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from kg_mcp.tools._budget import payload_size
from kg_mcp.workspace import normalize_scope_argument
from tests._v040_helpers import call, follow, payload_of, server, write_tree

FILES = {
    "pkg/__init__.py": "",
    "pkg/a.py": "class Base:\n    def run(self):\n        return 1\n",
    "pkg/b.py": "from pkg.a import Base\n\n\nclass Leaf(Base):\n    pass\n",
    "tools/t.py": "import pkg.a\n",
}

#: Every tool with ``within``, with its other arguments.
SCOPED_CALLS: dict[str, dict[str, Any]] = {
    "kg_importers": {"node_id": "pkg/a.py"},
    "kg_imports": {"node_id": "pkg/b.py"},
    "kg_subclasses": {"node_id": "pkg/a.py:Base"},
    "kg_bases": {"node_id": "pkg/b.py:Leaf"},
    "kg_rank": {"by": "importers"},
    "kg_packages": {},
    "kg_search_nodes": {"node_type": "file"},
    "kg_analyze_blast_radius": {"node_id": "pkg/a.py"},
    "kg_read_symbol": {"symbol": "Base.run"},
}


def _in_session(root: Path, body: Callable[[Any], Any]) -> None:
    """Run ``body(call)`` against a real stdio server on ``root``; ``call`` -> (is_error, payload)."""

    async def _run() -> None:
        src = Path(__file__).resolve().parents[1] / "src"
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kg_mcp.server", "--db-path", "g.json", "--workspace-root", str(root)],
            cwd=str(root),
            env={**os.environ, "PYTHONPATH": str(src)},
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                async def _call(tool: str, args: dict[str, Any]) -> tuple[bool, Any]:
                    raw = await session.call_tool(tool, args)
                    if raw.is_error:
                        return True, "\n".join(getattr(b, "text", "") for b in raw.content)
                    return False, payload_of(raw)

                await body(_call)

    asyncio.run(_run())


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    write_tree(repo, FILES)
    mcp, _ctx = server(repo)
    assert call(mcp, "kg_sync_python_ast", {"root_dir": "."})["ok"] is True
    return repo


def test_every_scoped_tool_is_covered(tmp_path: Path) -> None:
    mcp, _ctx = server(tmp_path)
    scoped = {
        info.name
        for info in mcp._tool_manager.list_tools()
        if {"within", "id_prefix"} & set(info.parameters["properties"])
    }
    assert scoped == set(SCOPED_CALLS)


def test_whole_project_scopes_mean_no_scope(root: Path) -> None:
    async def body(call_tool: Any) -> None:
        for tool, args in SCOPED_CALLS.items():
            _err, plain = await call_tool(tool, args)
            assert plain["ok"] is True and "input_corrections" not in plain, (tool, plain)
            for value in ("", "  ", ".", "./", str(root), f"{root}/"):
                err, res = await call_tool(tool, {**args, "within": value})
                assert err is False, (tool, value, res)
                [correction] = res.pop("input_corrections")
                assert repr(value) in correction and "whole project" in correction
                assert res == plain, (tool, value)

    _in_session(root, body)


def test_absolute_path_inside_the_workspace_becomes_relative(root: Path) -> None:
    async def body(call_tool: Any) -> None:
        for tool, args in SCOPED_CALLS.items():
            _err, plain = await call_tool(tool, {**args, "within": "pkg/"})
            for value in (f"{root}/pkg/", f"{root}/pkg", f"{root}/tools/../pkg/"):
                err, res = await call_tool(tool, {**args, "within": value})
                assert err is False, (tool, value, res)
                corrections = res.pop("input_corrections")
                assert repr(value) in corrections[0] and "relative" in corrections[0]
                assert res == plain, (tool, value)

    _in_session(root, body)


def test_unknown_scopes_are_still_errors(root: Path) -> None:
    async def body(call_tool: Any) -> None:
        for tool, args in SCOPED_CALLS.items():
            for value in ("nope/", "/nope/pkg/", f"{root}-other/pkg/", "/", f"{root}/nope/", ".."):
                err, res = await call_tool(tool, {**args, "within": value})
                assert err is False and res["ok"] is False, (tool, value, res)
                assert res["error_type"] == "ScopeNotFoundError", (tool, value)
        # An absolute path from elsewhere still names the folder it probably means.
        _err, res = await call_tool("kg_rank", {"by": "importers", "within": "/elsewhere/pkg/"})
        assert "pkg" in " ".join(res["candidates"])
        err, text = await call_tool("kg_rank", {"by": "importers", "id_prefix": ""})
        assert err is True and "use 'within' instead of 'id_prefix'" in text
        err, _text = await call_tool("kg_rank", {"by": "importers", "within": "x" * 513})
        assert err is True

    _in_session(root, body)


def test_symbol_with_lines_returns_the_symbol(root: Path) -> None:
    async def body(call_tool: Any) -> None:
        for args in ({"symbol": "Base.run"}, {"symbol": "Base.run", "file_path": "pkg/a.py"}):
            _err, plain = await call_tool("kg_read_symbol", args)
            for lines in ({"start_line": 1}, {"end_line": 2}, {"start_line": 900, "end_line": 901}):
                err, res = await call_tool("kg_read_symbol", {**args, **lines})
                assert err is False, res
                [correction] = res.pop("input_corrections")
                assert "start_line/end_line ignored" in correction
                assert res == plain and "return 1" in res["source"]

        # A .py path given as symbol means the file, so its lines count.
        for args in ({"file_path": "pkg/a.py"}, {"symbol": "pkg/a.py"}):
            _err, res = await call_tool("kg_read_symbol", {**args, "start_line": 2, "end_line": 2})
            assert res["mode"] == "lines" and res["source"] == "2\t    def run(self):"
            assert "input_corrections" not in res

    _in_session(root, body)


def test_long_symbol_leaves_room_for_the_notes(tmp_path: Path) -> None:
    """A body cut to the response limit must still fit once corrections and scan notes are added."""
    body = "".join(f"    attribute_{i:04} = {i}\n" for i in range(600))
    write_tree(tmp_path, {"pkg/big.py": f"class Big:\n{body}", "pkg/bad.py": "class Big(:\n"})
    mcp, ctx = server(tmp_path, max_response_chars=4_000)
    for nid in ("pkg/big.py", "pkg/bad.py"):
        ctx.graph.add_node(nid, "file")
    for args in (
        {"start_line": 2, "end_line": 3},
        {"file_path": "pkg/big.py", "start_line": 2},
        {"within": "pkg"},
        {"within": str(tmp_path)},
    ):
        res = call(mcp, "kg_read_symbol", {"symbol": "Big", **args})
        assert res["ok"] is True and res["input_corrections"], (args, res)
        assert res["source_truncated"] is True and "attribute_0000" in res["source"]
        assert payload_size(res) <= 4_000
        follow(mcp, res)
    scanned = call(mcp, "kg_read_symbol", {"symbol": "Big"})
    assert scanned["files_unparsable"] == 1 and payload_size(scanned) <= 4_000


def test_correction_survives_telemetry_and_paging(tmp_path: Path) -> None:
    """The dropped scope must not come back in next_call, and stays visible next to it."""
    mcp, ctx = server(tmp_path)
    for name in "abc":
        ctx.graph.add_node(f"pkg/{name}.py", "file")
    res = call(mcp, "kg_search_nodes", {"node_type": "file", "within": ".", "limit": 2})
    assert res["input_corrections"]
    assert res["next_call"]["args"] == {"node_type": "file", "limit": 2, "offset": 2}


def test_scope_argument_through_a_symlink(tmp_path: Path) -> None:
    real = tmp_path / "real"
    (real / "pkg").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    workspace = real.resolve()
    assert normalize_scope_argument(str(link), workspace)[0] is None
    assert normalize_scope_argument(f"{link}/pkg/", workspace)[0] == "pkg/"
    for value in ("pkg/", "./pkg", "pkg", "/", "bad\x00", "/bad\x00"):
        assert normalize_scope_argument(value, workspace) == (value, None)
