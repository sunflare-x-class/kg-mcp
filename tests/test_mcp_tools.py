"""Tests for MCP tool surface, persistence wiring, and live stdio transport."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver.exceptions import ToolError

from kg_mcp.models import GraphValidationError
from kg_mcp.server import create_server


def _extract_tool_payload(result: Any) -> Any:
    """Parse JSON or plain text from an MCP CallToolResult."""
    if getattr(result, "structuredContent", None) is not None:
        structured = result.structuredContent
        if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
            return structured["result"]
        return structured

    texts = [
        block.text
        for block in getattr(result, "content", [])
        if getattr(block, "type", None) == "text"
    ]
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except json.JSONDecodeError:
        return joined


async def _call_tool_in_process(mcp: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Invoke a registered tool directly on MCPServer without spawning a subprocess."""
    raw = await mcp.call_tool(name, arguments or {})
    if isinstance(raw, tuple):
        # Some mcp versions return (content_list, structured_dict)
        content_blocks = raw[0]
        if len(raw) > 1 and isinstance(raw[1], dict):
            return raw[1].get("result", raw[1])
        text = "\n".join(getattr(b, "text", str(b)) for b in content_blocks)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    if isinstance(raw, list):
        text = "\n".join(getattr(b, "text", str(b)) for b in raw)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return _extract_tool_payload(raw)


def test_all_twelve_tools_and_auto_persistence(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "mcp_tools_state.json"
        mcp, _ctx = create_server(db_path=db_path)

        schema = await _call_tool_in_process(mcp, "kg_list_schema")
        assert schema["ok"] is True
        assert set(schema["active_packs"]) == {
            "structural",
            "dependency",
            "reasoning",
            "associative",
        }

        # Add nodes and requirements
        assert (await _call_tool_in_process(mcp, "kg_add_node", {
            "node_id": "Req_Main",
            "node_type": "requirement",
            "description": "Root requirement",
        }))["ok"] is True
        assert (await _call_tool_in_process(mcp, "kg_add_node", {
            "node_id": "Req_Sub",
            "node_type": "requirement",
            "description": "Sub requirement",
        }))["ok"] is True
        assert (await _call_tool_in_process(mcp, "kg_add_node", {
            "node_id": "api.py",
            "node_type": "file",
            "description": "API module",
        }))["ok"] is True
        assert (await _call_tool_in_process(mcp, "kg_add_node", {
            "node_id": "db.py",
            "node_type": "file",
            "description": "DB module",
        }))["ok"] is True

        # Wire edges
        await _call_tool_in_process(mcp, "kg_add_edge", {
            "source": "Req_Sub", "target": "Req_Main", "relation": "part_of"
        })
        await _call_tool_in_process(mcp, "kg_add_edge", {
            "source": "api.py", "target": "Req_Sub", "relation": "implements"
        })
        await _call_tool_in_process(mcp, "kg_add_edge", {
            "source": "api.py", "target": "db.py", "relation": "depends_on"
        })
        await _call_tool_in_process(mcp, "kg_add_edge", {
            "source": "api.py", "target": "db.py", "relation": "calls"
        })
        # Cross-layer loop succeeds
        cross = await _call_tool_in_process(mcp, "kg_add_edge", {
            "source": "db.py", "target": "api.py", "relation": "notifies"
        })
        assert cross["ok"] is True

        # Same-layer cycle fails cleanly without traceback
        cycle_err = await _call_tool_in_process(mcp, "kg_add_edge", {
            "source": "db.py", "target": "api.py", "relation": "depends_on"
        })
        assert cycle_err["ok"] is False
        assert cycle_err["error_type"] == "CycleDetectedError"
        assert cycle_err["cycle_path"] == ["db.py", "api.py", "db.py"]
        assert "Traceback" not in cycle_err["error"]

        # Analytical tools
        topo = await _call_tool_in_process(mcp, "kg_topological_sort", {"relation": "depends_on"})
        assert topo["order"] == ["db.py", "api.py"]

        importers = await _call_tool_in_process(mcp, "kg_importers", {"node_id": "db.py"})
        assert importers["results"] == ["api.py"]
        assert importers["count"] == 1

        imports = await _call_tool_in_process(mcp, "kg_imports", {"node_id": "api.py"})
        assert imports["results"] == ["db.py"]
        assert imports["count"] == 1

        blast = await _call_tool_in_process(mcp, "kg_analyze_blast_radius", {"node_id": "db.py"})
        assert blast["direct_impacts"] == ["api.py"]

        cov = await _call_tool_in_process(mcp, "kg_trace_requirement_coverage", {
            "requirement_id": "Req_Main"
        })
        assert cov["is_fully_covered"] is True
        assert cov["coverage_percent"] == 100.0

        md = await _call_tool_in_process(mcp, "kg_export_context", {
            "seed_node_id": "api.py", "max_hops": 1
        })
        assert "# Context Subgraph (ranked and truncated, not exhaustive): api.py (max_hops=1)" in md

        bad_md = await _call_tool_in_process(mcp, "kg_export_context", {
            "seed_node_id": "missing_node", "max_hops": 1
        })
        assert bad_md["ok"] is False
        assert bad_md["error_type"] == "NodeNotFoundError"

        stats = await _call_tool_in_process(mcp, "kg_graph_stats")
        assert stats["total_nodes"] == 4
        assert stats["total_edges"] == 5

        # Remove edge and node, verifying cleanup + persistence across server restart
        rem_edge = await _call_tool_in_process(mcp, "kg_remove_edge", {
            "source": "db.py", "target": "api.py", "relation": "notifies"
        })
        assert rem_edge["ok"] is True

        rem_node = await _call_tool_in_process(mcp, "kg_remove_node", {"node_id": "db.py"})
        assert rem_node["ok"] is True
        assert rem_node["removed_edges_count"] == 2

        # Restart server from persisted JSON
        restarted_mcp, _ = create_server(db_path=db_path)
        restarted_stats = await _call_tool_in_process(restarted_mcp, "kg_graph_stats")
        assert restarted_stats["total_nodes"] == 3
        assert restarted_stats["total_edges"] == 2

    asyncio.run(_run())


def test_live_stdio_mcp_server_end_to_end(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "stdio_graph.json"
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "kg_mcp.server",
                "--db-path",
                str(db_path),
                "--layers",
                "structural,dependency",
            ],
            env={**os.environ, "PYTHONPATH": src_dir},
        )

        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                tools_resp = await session.list_tools()
                tool_names = {tool.name for tool in tools_resp.tools}
                expected_tools = {
                    "kg_add_node",
                    "kg_remove_node",
                    "kg_add_edge",
                    "kg_remove_edge",
                    "kg_list_schema",
                    "kg_upsert_batch",
                    "kg_get_node",
                    "kg_update_node",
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
                    "kg_sync_python_ast",
                    "kg_relink_node",
                    "kg_read_symbol",
                }
                assert tool_names == expected_tools
                assert len(tool_names) == 24

                schema = _extract_tool_payload(await session.call_tool("kg_list_schema", {}))
                assert schema["active_packs"] == ["structural", "dependency"]

                await session.call_tool(
                    "kg_add_node",
                    {"node_id": "Frontend", "node_type": "component", "description": "UI"},
                )
                await session.call_tool(
                    "kg_add_node",
                    {"node_id": "Backend", "node_type": "component", "description": "API"},
                )
                await session.call_tool(
                    "kg_add_edge",
                    {"source": "Frontend", "target": "Backend", "relation": "calls"},
                )

                # Same-layer cycle blocked over live stdio
                rejected = _extract_tool_payload(
                    await session.call_tool(
                        "kg_add_edge",
                        {"source": "Backend", "target": "Frontend", "relation": "calls"},
                    )
                )
                assert rejected["ok"] is False
                assert rejected["error_type"] == "CycleDetectedError"

                # Cross-layer loop allowed over live stdio
                allowed = _extract_tool_payload(
                    await session.call_tool(
                        "kg_add_edge",
                        {"source": "Backend", "target": "Frontend", "relation": "notifies"},
                    )
                )
                assert allowed["ok"] is True

                # kg_find_path success, unreachable, and validation errors over live stdio
                found = _extract_tool_payload(
                    await session.call_tool(
                        "kg_find_path",
                        {"source": "Frontend", "target": "Backend", "relations": ["calls"]},
                    )
                )
                assert found["ok"] is True
                assert found["found"] is True
                assert found["shortest_hops"] == 1
                assert found["paths"][0]["nodes"] == ["Frontend", "Backend"]

                unreach = _extract_tool_payload(
                    await session.call_tool(
                        "kg_find_path",
                        {"source": "Backend", "target": "Frontend", "relations": ["calls"]},
                    )
                )
                assert unreach["ok"] is True
                assert unreach["found"] is False
                assert unreach["paths"] == []

                bad_dir = _extract_tool_payload(
                    await session.call_tool(
                        "kg_find_path",
                        {"source": "Frontend", "target": "Backend", "direction": "invalid"},
                    )
                )
                assert bad_dir["ok"] is False
                assert bad_dir["error_type"] == "GraphValidationError"

                bad_node = _extract_tool_payload(
                    await session.call_tool(
                        "kg_find_path",
                        {"source": "Missing", "target": "Backend"},
                    )
                )
                assert bad_node["ok"] is False
                assert bad_node["error_type"] == "NodeNotFoundError"

        assert db_path.exists()
        persisted = json.loads(db_path.read_text(encoding="utf-8"))
        assert len(persisted["nodes"]) == 2
        assert len(persisted["edges"]) == 2

    asyncio.run(_run())


def test_v2_mcp_tools_batch_rollback_and_node_ops(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "v2_tools.json"
        mcp, _ctx = create_server(db_path=db_path)

        # Initial transactional upsert -> single persist creates file
        batch_ok = await _call_tool_in_process(
            mcp,
            "kg_upsert_batch",
            {
                "nodes": [
                    {"node_id": "Req_Top", "node_type": "requirement", "description": "Top"},
                    {"node_id": "./src/a.py", "node_type": "file", "description": "A"},
                    {"node_id": "src/b.py", "node_type": "file", "description": "B"},
                ],
                "edges": [
                    {"source": "src/a.py", "target": "src/b.py", "relation": "depends_on"},
                    {"source": "src/a.py", "target": "Req_Top", "relation": "implements"},
                ],
            },
        )
        assert batch_ok == {
            "ok": True,
            "nodes_created": 3,
            "nodes_updated": 0,
            "edges_created": 2,
            "edges_updated": 0,
        }
        before_text = db_path.read_text(encoding="utf-8")

        # Mid-batch CycleDetectedError must perform ZERO disk writes
        batch_fail = await _call_tool_in_process(
            mcp,
            "kg_upsert_batch",
            {
                "nodes": [{"node_id": "src/c.py", "node_type": "file"}],
                "edges": [
                    {"source": "src/b.py", "target": "src/a.py", "relation": "depends_on"},
                ],
            },
        )
        assert batch_fail["ok"] is False
        assert batch_fail["error_type"] == "CycleDetectedError"
        assert batch_fail["batch_item_kind"] == "edge"
        assert batch_fail["batch_item_index"] == 0
        assert batch_fail["cycle_path"] == ["src/b.py", "src/a.py", "src/b.py"]
        assert db_path.read_text(encoding="utf-8") == before_text

        # Inspect, update, search, and test-aware requirement coverage
        details = await _call_tool_in_process(mcp, "kg_get_node", {"node_id": ".\\src/a.py"})
        assert details["ok"] is True
        assert details["id"] == "src/a.py"
        assert "depends_on" in details["outgoing"]
        assert details["degree_summary"]["total"] == 2

        summary_only = await _call_tool_in_process(
            mcp, "kg_get_node", {"node_id": "src/a.py", "include_edges": "summary"}
        )
        assert summary_only["ok"] is True
        assert summary_only["incoming"] == {}
        assert summary_only["edges_omitted"]["total"] == 2

        bad_inc = await _call_tool_in_process(
            mcp, "kg_get_node", {"node_id": "src/a.py", "include_edges": "invalid"}
        )
        assert bad_inc["ok"] is False
        assert bad_inc["error_type"] == "GraphValidationError"

        updated = await _call_tool_in_process(
            mcp,
            "kg_update_node",
            {"node_id": "src/a.py", "description": "A v2", "metadata": {"owner": "core"}},
        )
        assert updated["ok"] is True
        assert updated["node"]["description"] == "A v2"

        searched = await _call_tool_in_process(mcp, "kg_search_nodes", {"query": "core"})
        assert searched["ok"] is True
        assert [m["id"] for m in searched["matches"]] == ["src/a.py"]
        assert "total_degree" in searched["matches"][0]
        assert "parent_id" in searched["matches"][0]

        topo_sub = await _call_tool_in_process(
            mcp,
            "kg_topological_sort",
            {"relation": "depends_on", "subset_nodes": ["src/a.py", "src/b.py"]},
        )
        assert topo_sub["ok"] is True
        assert topo_sub["order"] == ["src/b.py", "src/a.py"]

        blast_compact = await _call_tool_in_process(
            mcp,
            "kg_analyze_blast_radius",
            {"node_id": "src/b.py", "compact": True},
        )
        assert blast_compact["ok"] is True
        assert "affected_by_hop" in blast_compact
        assert "affected_nodes" not in blast_compact

        cov_untested = await _call_tool_in_process(
            mcp,
            "kg_trace_requirement_coverage",
            {"requirement_id": "Req_Top", "require_tests": True},
        )
        assert cov_untested["ok"] is True
        assert cov_untested["is_fully_covered"] is False
        assert cov_untested["untested_gaps"] == ["Req_Top"]

        exported = await _call_tool_in_process(
            mcp,
            "kg_export_context",
            {
                "seed_node_id": "src/a.py",
                "max_hops": 2,
                "exclude_relations": ["implements"],
                "direction": "outgoing",
                "max_nodes": 5,
            },
        )
        assert "src/b.py" in exported
        assert "Req_Top" not in exported

        # Actionable truncation footer and clean ranking_mode validation error via MCP tool
        trunc_export = await _call_tool_in_process(
            mcp,
            "kg_export_context",
            {
                "seed_node_id": "src/a.py",
                "max_hops": 2,
                "direction": "outgoing",
                "max_nodes": 1,
                "ranking_mode": "multipath",
            },
        )
        assert "Truncated at max_nodes=1 (2 nodes omitted; top omitted: Req_Top, src/b.py)" in trunc_export

        bad_rank = await _call_tool_in_process(
            mcp,
            "kg_export_context",
            {
                "seed_node_id": "src/a.py",
                "ranking_mode": "invalid_rank",
            },
        )
        assert isinstance(bad_rank, dict)
        assert bad_rank["error_type"] == "GraphValidationError"
        assert "Traceback" not in bad_rank["error"]

        req_focus = await _call_tool_in_process(
            mcp,
            "kg_export_context",
            {
                "seed_node_id": "src/a.py",
                "max_hops": 1,
                "focus": "requirements",
            },
        )
        assert req_focus.index("`Req_Top` [requirement, hop=1]") < req_focus.index(
            "`src/b.py` [file, hop=1]"
        )

        bad_focus = await _call_tool_in_process(
            mcp,
            "kg_export_context",
            {
                "seed_node_id": "src/a.py",
                "focus": "invalid_focus",
            },
        )
        assert isinstance(bad_focus, dict)
        assert bad_focus["error_type"] == "GraphValidationError"
        assert "Traceback" not in bad_focus["error"]

        affinity_export = await _call_tool_in_process(
            mcp,
            "kg_export_context",
            {
                "seed_node_id": "src/a.py",
                "max_hops": 2,
                "ranking_mode": "affinity",
                "target_dampening_alpha": 0.75,
            },
        )
        assert "`src/b.py` [file, hop=1]" in affinity_export

        # v0.3.1-e: the tool schema bounds alpha to [0, 4]; the SDK rejects it before the body.
        with pytest.raises(ToolError, match="target_dampening_alpha"):
            await _call_tool_in_process(
                mcp,
                "kg_export_context",
                {
                    "seed_node_id": "src/a.py",
                    "ranking_mode": "affinity",
                    "target_dampening_alpha": -1.0,
                },
            )
        # The engine keeps its own validation for library callers.
        with pytest.raises(GraphValidationError):
            _ctx.graph.export_llm_context(
                "src/a.py", ranking_mode="affinity", target_dampening_alpha=-1.0
            )

    asyncio.run(_run())
