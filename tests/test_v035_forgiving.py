"""Tests for v0.3.5 S1 (forgiving inputs) and S2 (forgiving node IDs)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from kg_mcp.limits import MAX_HOPS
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


def _seed_graph(tmp_path: Path) -> Any:
    async def _setup() -> Any:
        mcp, _ = create_server(db_path=tmp_path / "g.json")
        nodes = [
            {"node_id": "pkg/sub/alpha.py", "node_type": "file", "description": "Alpha"},
            {"node_id": "pkg/sub/beta.py", "node_type": "file", "description": "Beta"},
            {"node_id": "pkg/other/gamma.py", "node_type": "file", "description": "Gamma"},
            {"node_id": "pkg/other/not_alpha.py", "node_type": "file", "description": "NotAlpha"},
            {"node_id": "pkg/sub/alpha.py:BaseModel", "node_type": "class", "description": "Base"},
            {"node_id": "pkg/sub/beta.py:ChildModel", "node_type": "class", "description": "Child"},
            {"node_id": "pkg/sub/alpha.py:Dup", "node_type": "class", "description": "Dup1"},
            {"node_id": "pkg/other/gamma.py:Dup", "node_type": "class", "description": "Dup2"},
        ]
        edges = [
            {"source": "pkg/sub/beta.py", "target": "pkg/sub/alpha.py", "relation": "depends_on"},
            {
                "source": "pkg/sub/beta.py:ChildModel",
                "target": "pkg/sub/alpha.py:BaseModel",
                "relation": "inherits_from",
            },
        ]
        res = await _call(mcp, "kg_upsert_batch", {"nodes": nodes, "edges": edges})
        assert res["ok"] is True
        return mcp

    return asyncio.run(_setup())


def test_s1_forgiving_read_inputs(tmp_path: Path) -> None:
    mcp = _seed_graph(tmp_path)

    async def _run() -> None:
        # node_type case-insensitive + has_relation alias + limit clamped
        res = await _call(
            mcp,
            "kg_search_nodes",
            {
                "node_type": "Class",
                "limit": 500,
                "has_relation": "subclass_of",
            },
        )
        assert res["ok"] is True
        assert res["count"] == 2
        assert "input_corrections" in res
        corrs = " | ".join(res["input_corrections"])
        assert "node_type" in corrs
        assert "limit 500 → 200" in corrs
        assert "inherits_from" in corrs

        rank_res = await _call(mcp, "kg_rank", {"by": "SUBCLASSES", "top": "500"})
        assert rank_res["ok"] is True
        assert "input_corrections" in rank_res
        rank_corrs = " | ".join(rank_res["input_corrections"])
        assert "by" in rank_corrs and "top 500 → 200" in rank_corrs

        # numeric string + clamped max_hops + relation alias 'imports'
        blast = await _call(
            mcp,
            "kg_analyze_blast_radius",
            {"node_id": "pkg/sub/alpha.py", "max_hops": "50", "relations": "imports"},
        )
        assert blast["ok"] is True
        assert blast["total_affected"] >= 1
        assert any("max_hops" in c for c in blast["input_corrections"])
        assert any("depends_on" in c for c in blast["input_corrections"])

        # direction case-insensitive + exclude_relations string + max_hops string
        path_res = await _call(
            mcp,
            "kg_find_path",
            {
                "source": "pkg/sub/beta.py",
                "target": "pkg/sub/alpha.py",
                "direction": "OUTGOING",
                "relations": "extends,imports",
                "max_hops": "3",
            },
        )
        assert path_res["ok"] is True
        assert path_res["found"] is True
        assert any("direction" in c for c in path_res["input_corrections"])

        # subset_nodes comma-separated string + relation alias
        topo = await _call(
            mcp,
            "kg_topological_sort",
            {
                "relation": "imports",
                "subset_nodes": "pkg/sub/alpha.py, pkg/sub/beta.py",
            },
        )
        assert topo["ok"] is True
        assert topo["relation"] == "depends_on"
        assert topo["count"] == 2
        assert any("subset_nodes" in c for c in topo["input_corrections"])

        # seed_node_id <-> node_id alias
        node_res = await _call(
            mcp, "kg_get_node", {"seed_node_id": "pkg/sub/alpha.py", "edge_limit": "5"}
        )
        assert node_res["ok"] is True
        assert node_res["id"] == "pkg/sub/alpha.py"
        assert "seed_node_id → node_id" in node_res["input_corrections"]

        exp_res = await _call(mcp, "kg_export_context", {"node_id": "pkg/sub/alpha.py"})
        assert isinstance(exp_res, str)
        assert "pkg/sub/alpha.py" in exp_res

    asyncio.run(_run())


def test_s2_forgiving_node_id_resolution_and_ambiguity(tmp_path: Path) -> None:
    mcp = _seed_graph(tmp_path)

    async def _run() -> None:
        # Exact: no resolved_from
        exact = await _call(mcp, "kg_get_node", {"node_id": "pkg/sub/alpha.py"})
        assert exact["ok"] is True
        assert "resolved_from" not in exact

        # Normalised: ./pkg/sub/alpha.py -> pkg/sub/alpha.py
        norm = await _call(mcp, "kg_get_node", {"node_id": "./pkg/sub/alpha.py"})
        assert norm["ok"] is True
        assert norm["id"] == "pkg/sub/alpha.py"
        assert norm["resolved_from"] == "./pkg/sub/alpha.py"

        # Unique path suffix on '/' boundary: alpha.py -> pkg/sub/alpha.py
        # (must NOT match pkg/other/not_alpha.py!)
        suffix = await _call(mcp, "kg_get_node", {"node_id": "alpha.py"})
        assert suffix["ok"] is True
        assert suffix["id"] == "pkg/sub/alpha.py"
        assert suffix["resolved_from"] == "alpha.py"

        # Unique class name: BaseModel -> pkg/sub/alpha.py:BaseModel
        cls_res = await _call(mcp, "kg_get_node", {"node_id": "BaseModel"})
        assert cls_res["ok"] is True
        assert cls_res["id"] == "pkg/sub/alpha.py:BaseModel"
        assert cls_res["resolved_from"] == "BaseModel"

        # Ambiguous class name: Dup -> 2 candidates, picks none
        amb_cls = await _call(mcp, "kg_get_node", {"node_id": "Dup"})
        assert amb_cls["ok"] is False
        assert amb_cls["error_type"] == "NodeNotFoundError"
        assert amb_cls["candidates"] == [
            "pkg/other/gamma.py:Dup",
            "pkg/sub/alpha.py:Dup",
        ]

        # Ambiguous path suffix: >10 candidates capped at 10
        many_nodes = [
            {"node_id": f"d{i:02d}/shared.py", "node_type": "file", "description": f"S{i}"}
            for i in range(12)
        ]
        await _call(mcp, "kg_upsert_batch", {"nodes": many_nodes})
        amb_sfx = await _call(mcp, "kg_get_node", {"node_id": "shared.py"})
        assert amb_sfx["ok"] is False
        assert amb_sfx["error_type"] == "NodeNotFoundError"
        assert len(amb_sfx["candidates"]) == 10

    asyncio.run(_run())


def test_mutating_tools_stay_strict(tmp_path: Path) -> None:
    mcp = _seed_graph(tmp_path)

    async def _run() -> None:
        # node_type='Class' rejected on kg_add_node
        bad_type = await _call(
            mcp,
            "kg_add_node",
            {"node_id": "pkg/new.py:X", "node_type": "Class", "description": "X"},
        )
        assert bad_type["ok"] is False
        assert bad_type["error_type"] == "GraphValidationError"

        # bare class name not resolved on kg_update_node
        bad_update = await _call(
            mcp,
            "kg_update_node",
            {"node_id": "BaseModel", "description": "Updated"},
        )
        assert bad_update["ok"] is False
        assert bad_update["error_type"] == "NodeNotFoundError"

        # relation alias 'imports' not coerced on kg_add_edge
        bad_rel = await _call(
            mcp,
            "kg_add_edge",
            {"source": "pkg/other/gamma.py", "target": "pkg/sub/alpha.py", "relation": "imports"},
        )
        assert bad_rel["ok"] is False
        assert bad_rel["error_type"] == "RelationNotFoundError"

        # seed_node_id alias rejected on mutating tool
        try:
            await _call(
                mcp,
                "kg_update_node",
                {"seed_node_id": "pkg/sub/alpha.py", "description": "Nope"},
            )
            raised = False
        except Exception:
            raised = True
        assert raised is True

    asyncio.run(_run())
