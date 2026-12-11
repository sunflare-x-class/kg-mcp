"""v0.3.6-b: batch node_ids, combine='each'|'all', unknown IDs per item, limit of 50."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.server import create_server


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


def _seed(tmp_path: Path) -> tuple[Any, Any]:
    mcp, ctx = create_server(db_path=tmp_path / "batch.json", workspace_root=tmp_path)
    g = ctx.graph
    g.add_node("pkg", "module", "Package root")
    for fid in ("pkg/a.py", "pkg/b.py", "pkg/both.py", "pkg/only_a.py", "pkg/top.py"):
        g.add_node(fid, "file", f"File {fid}")
        g.add_edge(fid, "pkg", "part_of")
    g.add_edge("pkg/both.py", "pkg/a.py", "depends_on")
    g.add_edge("pkg/both.py", "pkg/b.py", "depends_on")
    g.add_edge("pkg/only_a.py", "pkg/a.py", "depends_on")
    g.add_edge("pkg/top.py", "pkg/both.py", "depends_on")

    for cid in ("pkg/a.py:BaseA", "pkg/b.py:BaseB", "pkg/both.py:SubBoth", "pkg/only_a.py:SubA"):
        g.add_node(cid, "class", f"Class {cid}")
    g.add_edge("pkg/both.py:SubBoth", "pkg/a.py:BaseA", "inherits_from")
    g.add_edge("pkg/both.py:SubBoth", "pkg/b.py:BaseB", "inherits_from")
    g.add_edge("pkg/only_a.py:SubA", "pkg/a.py:BaseA", "inherits_from")
    return mcp, ctx


def test_lineage_combine_all_intersection_and_each(tmp_path: Path) -> None:
    mcp, _ = _seed(tmp_path)

    # Files that import both A and B -> pkg/both.py
    direct_all = _call(
        mcp,
        "kg_importers",
        {"node_ids": ["pkg/a.py", "pkg/b.py"], "combine": "all"},
    )
    assert direct_all["ok"] is True
    assert direct_all["combine"] == "all"
    assert direct_all["results"] == ["pkg/both.py"]
    assert direct_all["count"] == 1
    assert direct_all["complete"] is True

    # Transitive intersection includes pkg/top.py as well
    trans_all = _call(
        mcp,
        "kg_importers",
        {"node_ids": ["pkg/a.py", "pkg/b.py"], "combine": "all", "transitive": True},
    )
    assert trans_all["results"] == ["pkg/both.py", "pkg/top.py"]

    # Class subclasses intersection
    sub_all = _call(
        mcp,
        "kg_subclasses",
        {"node_ids": ["pkg/a.py:BaseA", "pkg/b.py:BaseB"], "combine": "all"},
    )
    assert sub_all["results"] == ["pkg/both.py:SubBoth"]

    # combine="each" returns per-node results
    each = _call(
        mcp,
        "kg_importers",
        {"node_ids": ["pkg/a.py", "pkg/b.py"], "combine": "each"},
    )
    assert each["combine"] == "each"
    assert each["count"] == 2
    assert each["complete"] is True
    by_id = {item["node_id"]: item for item in each["results"]}
    assert by_id["pkg/a.py"]["results"] == ["pkg/both.py", "pkg/only_a.py"]
    assert by_id["pkg/b.py"]["results"] == ["pkg/both.py"]


def test_lineage_unknown_ids_reported_per_item(tmp_path: Path) -> None:
    mcp, _ = _seed(tmp_path)

    each = _call(
        mcp,
        "kg_importers",
        {"node_ids": ["pkg/a.py", "pkg/missing.py"], "combine": "each"},
    )
    assert each["ok"] is True
    assert each["complete"] is False
    assert each["errors_count"] == 1
    assert each["results"][0]["ok"] is True
    assert each["results"][1]["ok"] is False
    assert each["results"][1]["node_id"] == "pkg/missing.py"
    assert each["results"][1]["error_type"] == "NodeNotFoundError"

    all_res = _call(
        mcp,
        "kg_importers",
        {"node_ids": ["pkg/a.py", "pkg/missing.py"], "combine": "all"},
    )
    assert all_res["ok"] is True
    assert all_res["complete"] is False
    assert all_res["results"] == []
    assert len(all_res["errors"]) == 1
    assert all_res["errors"][0]["node_id"] == "pkg/missing.py"


def test_batch_get_node_summaries_and_unknown_ids(tmp_path: Path) -> None:
    mcp, _ = _seed(tmp_path)

    res = _call(
        mcp,
        "kg_get_node",
        {"node_ids": ["pkg/a.py", "pkg/missing.py", "pkg/both.py"]},
    )
    assert res["ok"] is True
    assert res["count"] == 3
    assert res["complete"] is False
    assert res["errors_count"] == 1

    first, second, third = res["results"]
    assert first["id"] == "pkg/a.py"
    assert first["node_type"] == "file"
    assert first["parent_id"] == "pkg"
    assert "degree_summary" in first
    assert "incoming" not in first
    assert "outgoing" not in first
    assert "description" not in first

    assert second["id"] == "pkg/missing.py"
    assert second["ok"] is False
    assert second["error_type"] == "NodeNotFoundError"

    assert third["id"] == "pkg/both.py"
    assert third["degree_summary"]["out"]["depends_on"] == 2


def test_batch_limit_of_50(tmp_path: Path) -> None:
    mcp, ctx = _seed(tmp_path)
    for i in range(51):
        ctx.graph.add_node(f"pkg/n{i}.py", "file", f"Node {i}")

    ok_50 = _call(mcp, "kg_get_node", {"node_ids": [f"pkg/n{i}.py" for i in range(50)]})
    assert ok_50["ok"] is True and ok_50["count"] == 50

    ok_lin_50 = _call(
        mcp, "kg_importers", {"node_ids": [f"pkg/n{i}.py" for i in range(50)], "combine": "each"}
    )
    assert ok_lin_50["ok"] is True and ok_lin_50["count"] == 50

    with pytest.raises(Exception):
        asyncio.run(mcp.call_tool("kg_get_node", {"node_ids": [f"pkg/n{i}.py" for i in range(51)]}))
    with pytest.raises(Exception):
        asyncio.run(mcp.call_tool("kg_importers", {"node_ids": [f"pkg/n{i}.py" for i in range(51)]}))
