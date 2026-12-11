"""v0.3.6-c: slimmer kg_search_nodes and next_call to kg_rank on removed parameters."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.server import create_server
from kg_mcp.tools import ToolError


def _call(mcp: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
    raw = asyncio.run(mcp.call_tool(name, args))
    if isinstance(raw, tuple):
        for item in raw:
            if isinstance(item, dict):
                return item
    if hasattr(raw, "structuredContent") and raw.structuredContent:
        sc = raw.structuredContent
        return sc["result"] if isinstance(sc, dict) and "result" in sc else sc
    content = getattr(raw, "content", raw)
    for block in content:
        text = getattr(block, "text", None)
        if text:
            return json.loads(text)
    raise AssertionError(f"Unexpected tool result for {name}: {raw!r}")


def _extract_next_call(msg: str) -> dict[str, Any]:
    marker = "next_call="
    assert marker in msg, msg
    raw_json = msg.split(marker, 1)[1].strip()
    return json.loads(raw_json)


def test_kg_search_nodes_removed_params_schema_and_next_call(tmp_path: Path) -> None:
    mcp, ctx = create_server(db_path=tmp_path / "slim.json", workspace_root=tmp_path)
    ctx.graph.add_node("pkg/a.py", "file", "A")
    ctx.graph.add_node("pkg/b.py", "file", "B")
    ctx.graph.add_edge("pkg/b.py", "pkg/a.py", "depends_on")
    ctx.graph.add_node("pkg/a.py:Base", "class", "Base")
    ctx.graph.add_node("pkg/b.py:Sub", "class", "Sub")
    ctx.graph.add_edge("pkg/b.py:Sub", "pkg/a.py:Base", "inherits_from")

    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    props = set(tools["kg_search_nodes"].input_schema["properties"])
    for removed in (
        "min_degree",
        "max_degree",
        "sort_by",
        "relations",
        "count_outside",
        "include_cycle_fallback",
    ):
        assert removed not in props
    for kept in ("query", "node_type", "within", "has_relation", "missing_relation", "limit"):
        assert kept in props

    # Removed parameters give a next_call to kg_rank that runs as written
    cases = [
        {"sort_by": "in_degree", "within": "pkg/", "limit": 5},
        {"min_degree": 2, "node_type": "class", "sort_by": "out_degree"},
        {"relations": ["inherits_from"], "max_degree": 3},
        {"count_outside": True, "within": "pkg/"},
        {"include_cycle_fallback": False},
    ]
    for bad_args in cases:
        with pytest.raises(ToolError) as exc_info:
            asyncio.run(mcp.call_tool("kg_search_nodes", bad_args))
        nc = _extract_next_call(str(exc_info.value))
        assert nc["tool"] == "kg_rank"
        res = _call(mcp, nc["tool"], nc["args"])
        assert res["ok"] is True


def test_kg_search_nodes_kept_params_work_without_descriptions(tmp_path: Path) -> None:
    mcp, ctx = create_server(db_path=tmp_path / "slim2.json", workspace_root=tmp_path)
    ctx.graph.add_node("pkg/a.py", "file", "Secret description")
    ctx.graph.add_node("pkg/b.py", "file", "Other description")
    ctx.graph.add_edge("pkg/b.py", "pkg/a.py", "depends_on")

    res = _call(mcp, "kg_search_nodes", {"query": "a.py", "node_type": "file", "within": "pkg/"})
    assert res["ok"] is True
    assert res["count"] == 1
    assert res["matches"][0]["id"] == "pkg/a.py"
    assert "description" not in res["matches"][0]
