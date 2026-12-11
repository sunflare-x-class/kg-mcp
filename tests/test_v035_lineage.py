"""Tests for v0.3.5 B1 (intent-named lineage tools)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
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


def _setup_repo(tmp_path: Path, *, max_response_chars: int = 8000) -> Any:
    async def _run() -> Any:
        mcp, _ = create_server(
            db_path=tmp_path / "g.json",
            max_response_chars=max_response_chars,
        )
        nodes = [
            {"node_id": "pkg/a.py", "node_type": "file"},
            {"node_id": "pkg/b.py", "node_type": "file"},
            {"node_id": "pkg/c.py", "node_type": "file"},
            {"node_id": "pkg/d.py", "node_type": "file"},
            {"node_id": "pkg/a.py:Base", "node_type": "class"},
            {"node_id": "pkg/b.py:Mid", "node_type": "class"},
            {"node_id": "pkg/c.py:Leaf", "node_type": "class"},
        ]
        edges = [
            # d -> b -> a, c -> a
            {"source": "pkg/b.py", "target": "pkg/a.py", "relation": "depends_on"},
            {"source": "pkg/c.py", "target": "pkg/a.py", "relation": "depends_on"},
            {"source": "pkg/d.py", "target": "pkg/b.py", "relation": "depends_on"},
            # cycle fallback: a -> d via related_to(reason='cycle_fallback')
            {
                "source": "pkg/a.py",
                "target": "pkg/d.py",
                "relation": "related_to",
                "metadata": {"reason": "cycle_fallback", "original_relation": "depends_on"},
            },
            # Leaf -> Mid -> Base
            {"source": "pkg/b.py:Mid", "target": "pkg/a.py:Base", "relation": "inherits_from"},
            {"source": "pkg/c.py:Leaf", "target": "pkg/b.py:Mid", "relation": "inherits_from"},
        ]
        res = await _call(mcp, "kg_upsert_batch", {"nodes": nodes, "edges": edges})
        assert res["ok"] is True
        return mcp

    return asyncio.run(_run())


def test_old_lineage_tools_absent(tmp_path: Path) -> None:
    mcp = _setup_repo(tmp_path)

    async def _run() -> None:
        names = {t.name for t in await mcp.list_tools()}
        assert "kg_get_ancestors" not in names
        assert "kg_get_descendants" not in names
        assert {"kg_importers", "kg_imports", "kg_subclasses", "kg_bases"} <= names
        for old in ("kg_get_ancestors", "kg_get_descendants"):
            with pytest.raises(ToolError, match="Unknown tool"):
                await mcp.call_tool(old, {"node_id": "pkg/a.py", "relation": "depends_on"})

    asyncio.run(_run())


def test_four_lineage_tools_direct_transitive_empty_cycle(tmp_path: Path) -> None:
    mcp = _setup_repo(tmp_path)

    async def _run() -> None:
        # 1. kg_importers: direct & transitive & cycle_fallback
        imp_d = await _call(mcp, "kg_importers", {"node_id": "pkg/a.py"})
        assert imp_d["ok"] is True
        assert imp_d["depth"] == "direct"
        assert imp_d["results"] == ["pkg/b.py", "pkg/c.py"]
        assert imp_d["count"] == 2
        assert imp_d["total_all_depths"] == 3
        assert imp_d["complete"] is True
        assert imp_d["answer"] == "files that import pkg/a.py"

        imp_t = await _call(mcp, "kg_importers", {"node_id": "pkg/a.py", "transitive": True})
        assert imp_t["depth"] == "all"
        assert imp_t["by_depth"] == {"1": ["pkg/b.py", "pkg/c.py"], "2": ["pkg/d.py"]}
        assert imp_t["count"] == 3
        assert imp_t["complete"] is True

        # cycle_fallback: pkg/d.py has incoming cycle_fallback from pkg/a.py (and transitively b, c)
        imp_cycle = await _call(mcp, "kg_importers", {"node_id": "pkg/d.py"})
        assert imp_cycle["results"] == ["pkg/a.py"]
        assert "pkg/a.py" in imp_cycle["via_cycle_fallback"]

        # 2. kg_imports: direct & transitive & empty
        imps_d = await _call(mcp, "kg_imports", {"node_id": "pkg/d.py"})
        assert imps_d["results"] == ["pkg/b.py"]
        assert imps_d["total_all_depths"] == 2  # b, a (d is seed)
        imps_t = await _call(mcp, "kg_imports", {"node_id": "pkg/d.py", "transitive": True})
        assert imps_t["by_depth"] == {"1": ["pkg/b.py"], "2": ["pkg/a.py"]}

        # empty
        empty_imps = await _call(mcp, "kg_imports", {"node_id": "pkg/c.py"})
        assert empty_imps["results"] == ["pkg/a.py"]
        empty_base = await _call(mcp, "kg_bases", {"node_id": "pkg/a.py:Base"})
        assert empty_base["count"] == 0
        assert empty_base["results"] == []
        assert empty_base["answer"] == "classes that pkg/a.py:Base inherits from"

        # 3. kg_subclasses: direct & transitive & empty
        sub_d = await _call(mcp, "kg_subclasses", {"node_id": "pkg/a.py:Base"})
        assert sub_d["results"] == ["pkg/b.py:Mid"]
        assert sub_d["total_all_depths"] == 2
        sub_t = await _call(mcp, "kg_subclasses", {"node_id": "pkg/a.py:Base", "transitive": True})
        assert sub_t["by_depth"] == {"1": ["pkg/b.py:Mid"], "2": ["pkg/c.py:Leaf"]}
        assert sub_t["count"] == 2

        empty_sub = await _call(mcp, "kg_subclasses", {"node_id": "pkg/c.py:Leaf"})
        assert empty_sub["count"] == 0
        assert empty_sub["answer"] == "classes that inherit from pkg/c.py:Leaf"

        # 4. kg_bases: direct & transitive
        base_d = await _call(mcp, "kg_bases", {"node_id": "pkg/c.py:Leaf"})
        assert base_d["results"] == ["pkg/b.py:Mid"]
        assert base_d["total_all_depths"] == 2
        base_t = await _call(mcp, "kg_bases", {"node_id": "pkg/c.py:Leaf", "transitive": True})
        assert base_t["by_depth"] == {"1": ["pkg/b.py:Mid"], "2": ["pkg/a.py:Base"]}
        assert base_t["count"] == 2

    asyncio.run(_run())


def test_wrong_node_type_errors(tmp_path: Path) -> None:
    mcp = _setup_repo(tmp_path)

    async def _run() -> None:
        # kg_subclasses & kg_bases on a file list that file's classes
        for cls_tool in ("kg_subclasses", "kg_bases"):
            err = await _call(mcp, cls_tool, {"node_id": "pkg/a.py"})
            assert err["ok"] is False
            assert err["error_type"] == "GraphValidationError"
            assert "pkg/a.py:Base" in err["error"]
            assert err["next_call"] == {"tool": cls_tool, "args": {"node_id": "pkg/a.py:Base"}}

        # kg_importers & kg_imports on a class name its file
        for file_tool in ("kg_importers", "kg_imports"):
            err = await _call(mcp, file_tool, {"node_id": "pkg/a.py:Base"})
            assert err["ok"] is False
            assert err["error_type"] == "GraphValidationError"
            assert "pkg/a.py" in err["error"]
            assert err["next_call"] == {"tool": file_tool, "args": {"node_id": "pkg/a.py"}}

    asyncio.run(_run())


@pytest.mark.parametrize(
    "tool,node_type,relation,reverse",
    [
        ("kg_importers", "file", "depends_on", True),
        ("kg_imports", "file", "depends_on", False),
        ("kg_subclasses", "class", "inherits_from", True),
        ("kg_bases", "class", "inherits_from", False),
    ],
)
def test_all_four_lineage_tools_cycle_empty_and_truncated(
    tmp_path: Path,
    tool: str,
    node_type: str,
    relation: str,
    reverse: bool,
) -> None:
    async def _run() -> None:
        mcp, _ = create_server(db_path=tmp_path / f"{tool}.json", max_response_chars=4000)
        suffix = ":C" if node_type == "class" else ""
        seed = f"pkg/target.py{suffix}"
        isolated = f"pkg/isolated.py{suffix}"
        nodes = [
            {"node_id": seed, "node_type": node_type},
            {"node_id": isolated, "node_type": node_type},
        ]
        edges: list[dict[str, Any]] = []
        for i in range(150):
            other = f"pkg/peer_{i:03d}_with_a_long_path_name.py{suffix}"
            nodes.append({"node_id": other, "node_type": node_type})
            src, tgt = (other, seed) if reverse else (seed, other)
            if i == 0:
                edges.append(
                    {
                        "source": src,
                        "target": tgt,
                        "relation": "related_to",
                        "metadata": {"reason": "cycle_fallback", "original_relation": relation},
                    }
                )
            else:
                edges.append({"source": src, "target": tgt, "relation": relation})

        await _call(mcp, "kg_upsert_batch", {"nodes": nodes, "edges": edges})

        # Empty
        empty = await _call(mcp, tool, {"node_id": isolated})
        assert empty["count"] == 0 and empty["results"] == [] and empty["complete"] is True

        # Cycle + truncated (direct)
        trunc = await _call(mcp, tool, {"node_id": seed})
        assert trunc["ok"] is True
        assert trunc["truncated"] is True
        assert trunc["complete"] is False
        assert trunc["count"] == 150
        assert len(trunc["results"]) < 150
        assert f"pkg/peer_000_with_a_long_path_name.py{suffix}" in trunc["via_cycle_fallback"]

        # Cycle + truncated (transitive)
        trunc_t = await _call(mcp, tool, {"node_id": seed, "transitive": True})
        assert trunc_t["truncated"] is True
        assert trunc_t["complete"] is False
        assert trunc_t["count"] == 150

    asyncio.run(_run())
