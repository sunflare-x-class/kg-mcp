"""v0.3.3-b: --read-only server mode (tool set, storage guarantee, live stdio)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from kg_mcp.models import InternalToolError
from kg_mcp.server import create_server
from kg_mcp.storage import GraphStorage
from tests._v033_golden_cases import build_cycle_free_graph

GRAPH_READ_TOOLS = {
    "kg_list_schema",
    "kg_get_node",
    "kg_search_nodes",
    "kg_topological_sort",
    "kg_importers",
    "kg_imports",
    "kg_subclasses",
    "kg_bases",
    "kg_rank",
    "kg_packages",
    "kg_analyze_blast_radius",
    "kg_graph_stats",
    "kg_find_path",
    "kg_trace_requirement_coverage",
    "kg_export_context",
}
#: --read-only: 15 graph tools + kg_read_symbol (15 with --no-source-tools).
READ_ONLY_TOOLS = GRAPH_READ_TOOLS | {"kg_read_symbol"}
MUTATING_TOOLS = {
    "kg_add_node",
    "kg_remove_node",
    "kg_add_edge",
    "kg_remove_edge",
    "kg_relink_node",
    "kg_upsert_batch",
    "kg_update_node",
    "kg_sync_python_ast",
}

#: Valid arguments for every read-only tool (the live test requires full coverage).
TOOL_ARGS: dict[str, dict[str, Any]] = {
    "kg_list_schema": {},
    "kg_get_node": {"node_id": "pkg/__init__.py", "include_edges": "full"},
    "kg_search_nodes": {"has_relation": "depends_on", "within": "pkg/"},
    "kg_topological_sort": {"relation": "depends_on"},
    "kg_importers": {"node_id": "pkg/__init__.py"},
    "kg_imports": {"node_id": "pkg/models.py"},
    "kg_subclasses": {"node_id": "pkg/models.py:Base"},
    "kg_bases": {"node_id": "pkg/models.py:Child"},
    "kg_rank": {"by": "importers"},
    "kg_packages": {"within": "pkg/", "depth": 2},
    "kg_analyze_blast_radius": {"node_id": "pkg/__init__.py"},
    "kg_graph_stats": {},
    "kg_find_path": {"source": "pkg/models.py", "target": "pkg/__init__.py"},
    "kg_trace_requirement_coverage": {"requirement_id": "REQ-1"},
    "kg_export_context": {"seed_node_id": "pkg/core.py"},
    "kg_read_symbol": {"symbol": "helper"},
}


def _payload(raw: Any) -> Any:
    structured = getattr(raw, "structuredContent", None)
    if structured is None:
        structured = getattr(raw, "structured_content", None)
    if structured is not None:
        if isinstance(structured, dict) and set(structured) == {"result"}:
            return structured["result"]
        return structured
    text = "\n".join(
        block.text for block in getattr(raw, "content", []) if getattr(block, "type", None) == "text"
    )
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _fingerprint(path: Path) -> tuple[str, int]:
    return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns


def _seed_db(tmp_path: Path) -> Path:
    db = tmp_path / "graph.json"
    _mcp, ctx = create_server(db_path=db, workspace_root=tmp_path)
    build_cycle_free_graph(ctx.graph)
    ctx.storage.save(ctx.graph)
    (tmp_path / "pkg").mkdir(exist_ok=True)
    (tmp_path / "pkg" / "util.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    return db


def _tool_names(mcp: Any) -> set[str]:
    return {tool.name for tool in asyncio.run(mcp.list_tools())}


def _live_session(
    tmp_path: Path,
    args: list[str],
    env: dict[str, str] | None = None,
    call_all: bool = False,
) -> tuple[set[str], dict[str, Any]]:
    async def _run() -> tuple[set[str], dict[str, Any]]:
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kg_mcp.server", "--workspace-root", str(tmp_path), *args],
            cwd=str(tmp_path),
            env={**os.environ, "PYTHONPATH": src_dir, **(env or {})},
        )
        results: dict[str, Any] = {}
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                listed = await session.list_tools()
                names = {tool.name for tool in listed.tools}
                if call_all:
                    for name in sorted(names):
                        raw = await session.call_tool(name, TOOL_ARGS[name])
                        results[name] = _payload(raw)
        return names, results

    return asyncio.run(_run())


def test_in_process_tool_sets(tmp_path: Path) -> None:
    default_mcp, default_ctx = create_server(db_path=tmp_path / "d.json", workspace_root=tmp_path)
    ro_mcp, ro_ctx = create_server(
        db_path=tmp_path / "r.json", workspace_root=tmp_path, read_only=True
    )
    assert _tool_names(ro_mcp) == READ_ONLY_TOOLS
    assert _tool_names(default_mcp) == READ_ONLY_TOOLS | MUTATING_TOOLS
    assert ro_ctx.read_only is True and ro_ctx.storage.read_only is True
    assert default_ctx.read_only is False
    assert set(TOOL_ARGS) == READ_ONLY_TOOLS


def test_live_read_only_session_never_touches_db(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    before = _fingerprint(db)
    names, results = _live_session(tmp_path, ["--read-only", "--db-path", str(db)], call_all=True)
    assert names == READ_ONLY_TOOLS
    assert not names & MUTATING_TOOLS
    for name, result in results.items():
        if isinstance(result, dict):
            assert result.get("ok") is True, (name, result)
        else:
            assert result.startswith("# "), name  # kg_export_context Markdown
    symbol = results["kg_read_symbol"]
    assert symbol["found"] is True and symbol["in_graph"] is True
    assert symbol["file"] == "pkg/util.py" and "return 1" in symbol["source"]
    assert _fingerprint(db) == before
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".graph.json")) == []


def test_live_default_mode_lists_all_tools(tmp_path: Path) -> None:
    names, _ = _live_session(tmp_path, ["--db-path", str(tmp_path / "x.json")])
    assert names == READ_ONLY_TOOLS | MUTATING_TOOLS
    assert len(names) == 24


def test_live_no_source_tools(tmp_path: Path) -> None:
    db = str(tmp_path / "x.json")
    names, _ = _live_session(tmp_path, ["--read-only", "--no-source-tools", "--db-path", db])
    assert names == GRAPH_READ_TOOLS and len(names) == 15
    names, _ = _live_session(
        tmp_path, ["--db-path", db], env={"KG_MCP_NO_SOURCE_TOOLS": "1"}
    )
    assert names == GRAPH_READ_TOOLS | MUTATING_TOOLS


def test_env_flag_enables_read_only(tmp_path: Path) -> None:
    db = tmp_path / "missing.json"
    names, _ = _live_session(tmp_path, ["--db-path", str(db)], env={"KG_MCP_READ_ONLY": "1"})
    assert names == READ_ONLY_TOOLS
    assert not db.exists()


def test_missing_db_is_not_created(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    db = tmp_path / "nested" / "absent.json"
    with caplog.at_level("WARNING", logger="kg_mcp"):
        mcp, ctx = create_server(db_path=db, workspace_root=tmp_path, read_only=True)
    assert "does not exist" in caplog.text
    assert ctx.graph.list_nodes() == []
    stats = _payload(asyncio.run(mcp.call_tool("kg_graph_stats", {})))
    assert stats["ok"] is True and stats["total_nodes"] == 0
    assert not db.exists() and not db.parent.exists()


def test_read_only_storage_refuses_writes(tmp_path: Path) -> None:
    db = _seed_db(tmp_path)
    before = _fingerprint(db)
    _mcp, ctx = create_server(db_path=db, workspace_root=tmp_path, read_only=True)
    with pytest.raises(InternalToolError, match="read-only"):
        ctx.storage.save(ctx.graph)
    with pytest.raises(InternalToolError, match="read-only"):
        ctx.storage.create_snapshot(ctx.graph, snapshot_dir=tmp_path)
    # A mutation routed through the context is rolled back, never persisted.
    with pytest.raises(Exception):
        with ctx.graph.lock:
            ctx.commit_in_place(
                lambda: (ctx.graph.add_node("new.py", "file"), lambda: ctx.graph._discard_node("new.py"))
            )
    assert "new.py" not in {n.id for n in ctx.graph.list_nodes()}
    assert _fingerprint(db) == before
    assert GraphStorage(db).read_only is False
