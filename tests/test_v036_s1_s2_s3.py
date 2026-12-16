"""v0.3.6-d: S1 compact responses, S2 executable next_call hints, S3 function requests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from kg_mcp.limits import CORE_DEFAULT_MAX_RESPONSE_CHARS, DEFAULT_MAX_RESPONSE_CHARS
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
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text(
        "class Base:\n    def run(self):\n        return 1\n\n"
        "def helper_one():\n    return 2\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "b.py").write_text(
        "class Sub:\n    def run(self):\n        return 3\n\n"
        "def helper_two():\n    return 4\n",
        encoding="utf-8",
    )
    mcp, ctx = create_server(db_path=tmp_path / "s123.json", workspace_root=tmp_path)
    g = ctx.graph
    g.add_node("pkg/a.py", "file", "A")
    g.add_node("pkg/b.py", "file", "B")
    g.add_node("pkg/a.py:Base", "class", "Base")
    g.add_node("pkg/b.py:Sub", "class", "Sub")
    g.add_edge("pkg/b.py", "pkg/a.py", "depends_on")
    g.add_edge("pkg/b.py:Sub", "pkg/a.py:Base", "inherits_from")
    return mcp, ctx


def test_s1_compact_schema_and_core_budget_default(tmp_path: Path) -> None:
    mcp, _ = _seed(tmp_path)
    compact = _call(mcp, "kg_list_schema", {})
    assert compact["ok"] is True
    assert "id_conventions" not in compact
    assert isinstance(compact["relations"]["depends_on"], str)

    detailed = _call(mcp, "kg_list_schema", {"detail": True})
    assert detailed["ok"] is True
    assert "id_conventions" in detailed
    assert isinstance(detailed["relations"]["depends_on"], dict)
    assert len(json.dumps(compact)) < len(json.dumps(detailed)) / 2

    core_mcp, core_ctx = create_server(
        db_path=tmp_path / "core.json", workspace_root=tmp_path, profile="core"
    )
    full_mcp, full_ctx = create_server(
        db_path=tmp_path / "full.json", workspace_root=tmp_path, profile="full"
    )
    assert core_ctx.max_response_chars == CORE_DEFAULT_MAX_RESPONSE_CHARS == 12_000
    assert full_ctx.max_response_chars == DEFAULT_MAX_RESPONSE_CHARS == 60_000
    _ = core_mcp, full_mcp


def test_s1_truncation_always_sets_complete_false_and_omitted(tmp_path: Path) -> None:
    mcp, ctx = create_server(
        db_path=tmp_path / "trunc.json",
        workspace_root=tmp_path,
        max_response_chars=4_000,
    )
    for i in range(150):
        ctx.graph.add_node(f"pkg/mod_{i:03d}_very_long_filename_for_budget.py", "file", f"F{i}")

    res = _call(mcp, "kg_search_nodes", {"node_type": "file", "limit": 150})
    assert res["ok"] is True
    assert res["truncated"] is True
    assert res["complete"] is False
    assert res["truncation"]["omitted_total"] > 0
    assert res["truncation"]["omitted"]["matches"] > 0


def test_s2_every_next_call_executes_as_written(tmp_path: Path) -> None:
    mcp, _ = _seed(tmp_path)

    next_calls: list[dict[str, Any]] = [
        _call(mcp, "kg_importers", {"node_id": "pkg/a.py:Base"})["next_call"],
        _call(mcp, "kg_imports", {"node_id": "pkg/b.py:Sub"})["next_call"],
        _call(mcp, "kg_subclasses", {"node_id": "pkg/a.py"})["next_call"],
        _call(mcp, "kg_bases", {"node_id": "pkg/b.py"})["next_call"],
        # Empty direction with opposite edges
        _call(mcp, "kg_subclasses", {"node_id": "pkg/b.py:Sub"})["next_call"],
        # Symbol multiple matches
        _call(mcp, "kg_read_symbol", {"symbol": "run"})["next_call"],
        # Symbol not found exact -> substring or suggestion
        _call(mcp, "kg_read_symbol", {"symbol": "helper"})["next_call"],
        _call(mcp, "kg_read_symbol", {"symbol": "helper_on"})["next_call"],
        # Function request without a name (with a name, v0.4.3 answers it directly)
        _call(mcp, "kg_search_nodes", {"node_type": "function"})["next_call"],
    ]

    for nc in next_calls:
        assert isinstance(nc, dict)
        assert isinstance(nc.get("tool"), str) and nc["tool"].startswith("kg_")
        assert isinstance(nc.get("args"), dict)
        follow = _call(mcp, nc["tool"], nc["args"])
        assert follow["ok"] is True, (nc, follow)


def test_s3_function_and_method_requests(tmp_path: Path) -> None:
    mcp, _ = _seed(tmp_path)
    for nt in ("function", "method", "FUNCTION"):
        # v0.4.3: a name is looked up in the source and answered directly, no next_call needed
        res = _call(mcp, "kg_search_nodes", {"node_type": nt, "query": "helper_one"})
        assert res["ok"] is True
        assert res["matches"] == []
        assert res["complete"] is True
        assert "next_call" not in res
        assert [(s["name"], s["file"], s["line"]) for s in res["symbols"]] == [
            ("helper_one", "pkg/a.py", 5)
        ]
        # a part of a name: no node and no exact symbol, so similar names are listed
        res = _call(mcp, "kg_search_nodes", {"node_type": nt, "query": "helper"})
        assert res["matches"] == [] and res["complete"] is True and "next_call" not in res
        assert res["similar_symbols"] == {
            "total": 2, "names": ["pkg/a.py:helper_one", "pkg/b.py:helper_two"],
        }
        # no name: the old pointer to kg_read_symbol stays
        res = _call(mcp, "kg_search_nodes", {"node_type": nt})
        assert res["matches"] == [] and res["complete"] is True
        assert res["next_call"] == {
            "tool": "kg_read_symbol",
            "args": {"match": "substring", "symbol": "_"},
        }
        follow = _call(mcp, res["next_call"]["tool"], res["next_call"]["args"])
        assert follow["ok"] is True and follow["found"] is True

    # Graph-only deployment (source_tools=False) must not emit next_call to kg_read_symbol
    graph_only_mcp, _ = create_server(
        db_path=tmp_path / "graph_only.json",
        workspace_root=tmp_path,
        source_tools=False,
    )
    for query in ("x", None):
        args = {"node_type": "function", **({"query": query} if query else {})}
        res_no_src = _call(graph_only_mcp, "kg_search_nodes", args)
        assert res_no_src["ok"] is True
        assert "next_call" not in res_no_src
        assert "symbols" not in res_no_src and "similar_symbols" not in res_no_src
        assert "Only files and classes are indexed" in res_no_src["note"]
