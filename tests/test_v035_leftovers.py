"""Tests for v0.3.5 leftover fixes (F1-F6)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver.exceptions import ToolError

from kg_mcp.server import create_server


async def _call(mcp: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    raw = await mcp.call_tool(name, arguments or {})
    if isinstance(raw, tuple):
        if len(raw) > 1 and isinstance(raw[1], dict):
            return raw[1].get("result", raw[1])
        text = "\n".join(getattr(b, "text", str(b)) for b in raw[0])
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    if getattr(raw, "structuredContent", None) is not None:
        sc = raw.structuredContent
        if isinstance(sc, dict) and set(sc.keys()) == {"result"}:
            return sc["result"]
        return sc
    texts = [
        b.text for b in getattr(raw, "content", []) if getattr(b, "type", None) == "text"
    ]
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except json.JSONDecodeError:
        return joined


def _seed_f1(tmp_path: Path, *, log_path: Path | None = None) -> tuple[Any, Any]:
    mcp, ctx = create_server(db_path=tmp_path / "f1.json", log_path=log_path)
    ctx.graph.add_node("pkg/a.py", "file", "A")
    ctx.graph.add_node("pkg/b.py", "file", "B")
    ctx.graph.add_edge("pkg/b.py", "pkg/a.py", "depends_on")
    ctx.storage.save(ctx.graph)
    return mcp, ctx


def test_f1_tool_manager_wrapper_installed(tmp_path: Path) -> None:
    mcp, _ctx = _seed_f1(tmp_path)
    assert getattr(mcp._tool_manager.call_tool, "_kg_telemetry_wrapped", False) is True


def test_f1_unknown_arguments_rejected_with_replacements(tmp_path: Path) -> None:
    log_path = tmp_path / "f1_tel.jsonl"
    mcp, ctx = _seed_f1(tmp_path, log_path=log_path)

    async def _run() -> None:
        cases = [
            ("kg_search_nodes", {"scope_prefix": "pkg/"}, "within"),
            ("kg_search_nodes", {"neighbor_prefix": "pkg/"}, "count_outside"),
            ("kg_search_nodes", {"relation": "depends_on"}, "relations"),
            ("kg_analyze_blast_radius", {"node_id": "pkg/a.py", "id_prefix": "pkg/"}, "within"),
            ("kg_importers", {"node_id": "pkg/a.py", "depth": 3}, "transitive=True"),
        ]
        for tool_name, args, expected_hint in cases:
            with pytest.raises(ToolError) as exc_info:
                await _call(mcp, tool_name, args)
            msg = str(exc_info.value)
            assert expected_hint in msg, (tool_name, msg)
            assert "Accepted arguments:" in msg

        # Valid call still succeeds
        ok_res = await _call(mcp, "kg_search_nodes", {"within": "pkg/"})
        assert ok_res["ok"] is True and ok_res["count"] == 2

        # Mutating tool rejects unknown args and leaves graph unchanged
        rev_before = ctx.graph.revision
        with pytest.raises(ToolError, match="Unknown argument"):
            await _call(
                mcp,
                "kg_add_node",
                {"node_id": "pkg/c.py", "node_type": "file", "extra_arg": 123},
            )
        assert ctx.graph.revision == rev_before
        assert "pkg/c.py" not in ctx.graph._nodes

    try:
        asyncio.run(_run())
    finally:
        ctx.telemetry.close()

    events = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(events) == 7
    assert [e["error_type"] for e in events[:5]] == ["UnknownArgumentError"] * 5
    assert events[5]["ok"] is True
    assert events[6]["error_type"] == "UnknownArgumentError"


def test_f1_live_stdio_rejects_unknown_argument(tmp_path: Path) -> None:
    db_path = tmp_path / "stdio_f1.json"
    mcp, ctx = _seed_f1(tmp_path)
    ctx.storage.path = db_path
    ctx.storage.save(ctx.graph)
    repo_root = Path(__file__).resolve().parents[1]

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kg_mcp.server", "--db-path", str(db_path)],
            cwd=str(repo_root),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                bad = await session.call_tool("kg_search_nodes", {"scope_prefix": "pkg/"})
                assert bad.is_error is True
                text = "\n".join(getattr(b, "text", "") for b in bad.content)
                assert "scope_prefix" in text
                assert "within" in text

                good = await session.call_tool("kg_search_nodes", {"within": "pkg/"})
                assert good.is_error is False

    asyncio.run(_run())
