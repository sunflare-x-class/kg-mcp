"""Tests for v0.3.5 S3 (honest search counts) and S4 (within scoping)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from kg_mcp.server import create_server


async def _call(mcp: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    raw = await mcp.call_tool(name, arguments or {})
    if isinstance(raw, tuple):
        if len(raw) > 1 and isinstance(raw[1], dict):
            return raw[1].get("result", raw[1])
        text = "\n".join(getattr(b, "text", str(b)) for b in raw[0])
        return json.loads(text)
    if getattr(raw, "structuredContent", None) is not None:
        sc = raw.structuredContent
        if isinstance(sc, dict) and set(sc.keys()) == {"result"}:
            return sc["result"]
        return sc
    texts = [
        b.text for b in getattr(raw, "content", []) if getattr(b, "type", None) == "text"
    ]
    return json.loads("\n".join(texts))


def test_s3_honest_search_counts_for_file_and_class(tmp_path: Path) -> None:
    async def _run() -> None:
        mcp, _ = create_server(db_path=tmp_path / "g.json")
        await _call(
            mcp,
            "kg_upsert_batch",
            {
                "nodes": [
                    {
                        "node_id": "pkg/models.py:Metadata",
                        "node_type": "class",
                        "description": "Metadata class",
                    },
                    {
                        "node_id": "pkg/models.py:Other",
                        "node_type": "class",
                        "description": "Holds Metadata reference",
                    },
                    {
                        "node_id": "pkg/meta_file.py",
                        "node_type": "file",
                        "description": "File",
                    },
                    {
                        "node_id": "pkg/other_file.py",
                        "node_type": "file",
                        "description": "Touches meta_file",
                    },
                    {
                        "node_id": "REQ-1",
                        "node_type": "requirement",
                        "description": "Metadata requirement",
                    },
                ]
            },
        )

        # Class search defaults to name-only + reports description_only_matches
        cls_res = await _call(
            mcp, "kg_search_nodes", {"query": "Metadata", "node_type": "class"}
        )
        assert cls_res["total_matches"] == 1
        assert [m["id"] for m in cls_res["matches"]] == ["pkg/models.py:Metadata"]
        assert cls_res["description_only_matches"] == 1

        # Explicit query_fields="all" forces old behaviour
        cls_all = await _call(
            mcp,
            "kg_search_nodes",
            {"query": "Metadata", "node_type": "class", "query_fields": "all"},
        )
        assert cls_all["total_matches"] == 2
        assert "description_only_matches" not in cls_all

        # File search defaults to name-only + reports description_only_matches
        file_res = await _call(
            mcp, "kg_search_nodes", {"query": "meta_file", "node_type": "file"}
        )
        assert file_res["total_matches"] == 1
        assert [m["id"] for m in file_res["matches"]] == ["pkg/meta_file.py"]
        assert file_res["description_only_matches"] == 1

        # Non-file/class node_type still searches all fields
        req_res = await _call(
            mcp, "kg_search_nodes", {"query": "Metadata", "node_type": "requirement"}
        )
        assert req_res["total_matches"] == 1
        assert "description_only_matches" not in req_res

    asyncio.run(_run())


def test_s4_within_replaces_prefixes_across_tools(tmp_path: Path) -> None:
    async def _run() -> None:
        (tmp_path / "pkg").mkdir()
        (tmp_path / "tests").mkdir()
        (tmp_path / "pkg" / "core.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
        (tmp_path / "tests" / "t.py").write_text("def helper():\n    return 2\n", encoding="utf-8")

        mcp, _ = create_server(db_path=tmp_path / "g.json", workspace_root=tmp_path)
        await _call(
            mcp,
            "kg_upsert_batch",
            {
                "nodes": [
                    {"node_id": "pkg/__init__.py", "node_type": "file"},
                    {"node_id": "pkg/a.py", "node_type": "file"},
                    {"node_id": "pkg/b.py", "node_type": "file"},
                    {"node_id": "tests/t1.py", "node_type": "file"},
                ],
                "edges": [
                    {"source": "pkg/a.py", "target": "pkg/__init__.py", "relation": "depends_on"},
                    {"source": "pkg/b.py", "target": "pkg/__init__.py", "relation": "depends_on"},
                    {"source": "tests/t1.py", "target": "pkg/__init__.py", "relation": "depends_on"},
                ],
            },
        )

        # kg_search_nodes: within limits both nodes and neighbors (in_degree=2, not 3)
        hubs = await _call(
            mcp,
            "kg_search_nodes",
            {
                "node_type": "file",
                "relations": ["depends_on"],
                "within": "pkg/",
                "sort_by": "in_degree",
            },
        )
        init = next(m for m in hubs["matches"] if m["id"] == "pkg/__init__.py")
        assert init["in_degree"] == 2
        assert "scope_hint" not in hubs

        # count_outside=True counts tests/t1.py as well
        hubs_out = await _call(
            mcp,
            "kg_search_nodes",
            {
                "node_type": "file",
                "relations": ["depends_on"],
                "within": "pkg/",
                "count_outside": True,
                "sort_by": "in_degree",
            },
        )
        init_out = next(m for m in hubs_out["matches"] if m["id"] == "pkg/__init__.py")
        assert init_out["in_degree"] == 3
        assert "scope_hint" in hubs_out

        # kg_analyze_blast_radius: within excludes tests/t1.py
        blast = await _call(
            mcp,
            "kg_analyze_blast_radius",
            {"node_id": "pkg/__init__.py", "within": "pkg/"},
        )
        assert blast["total_affected"] == 2
        assert "tests/t1.py" not in blast["direct_impacts"]

        # kg_read_symbol: within scopes to pkg/
        sym = await _call(
            mcp, "kg_read_symbol", {"symbol": "helper", "within": "pkg/"}
        )
        assert sym["found"] is True
        assert sym["file"] == "pkg/core.py"

    asyncio.run(_run())
