"""v0.3.4: lineage depth signals (direct / max_depth), path-as-symbol in kg_read_symbol, guidance."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from kg_mcp.guidance import MAX_INSTRUCTIONS_CHARS, SERVER_INSTRUCTIONS
from kg_mcp.server import create_server

M = "pkg/m.py"


def _payload(raw: Any) -> Any:
    structured = getattr(raw, "structuredContent", None)
    if structured is None:
        structured = getattr(raw, "structured_content", None)
    if structured is not None:
        if isinstance(structured, dict) and set(structured) == {"result"}:
            return structured["result"]
        return structured
    return json.loads("\n".join(b.text for b in raw.content if getattr(b, "type", None) == "text"))


def _call(mcp: Any, name: str, args: dict[str, Any]) -> Any:
    return _payload(asyncio.run(mcp.call_tool(name, args)))


def _server(tmp_path: Path) -> tuple[Any, Any]:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "m.py").write_text(
        "class Base:\n    pass\n\n\nclass A(Base):\n    pass\n\n\nclass B(Base):\n    pass\n\n\n"
        "class C(A, B):\n    pass\n\n\nclass D(C):\n    pass\n",
        encoding="utf-8",
    )
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "x.py").write_text("from pkg.m import Base\n", encoding="utf-8")
    mcp, ctx = create_server(db_path=tmp_path / "g.json", workspace_root=root)
    assert _call(mcp, "kg_sync_python_ast", {})["ok"] is True
    return mcp, ctx


def test_ancestors_report_direct_and_max_depth(tmp_path: Path) -> None:
    mcp, _ctx = _server(tmp_path)
    direct = _call(mcp, "kg_subclasses", {"node_id": f"{M}:Base"})
    assert direct["depth"] == "direct"
    assert direct["results"] == [f"{M}:A", f"{M}:B"]
    assert direct["total_all_depths"] == 4
    assert direct["complete"] is True

    all_hops = _call(mcp, "kg_subclasses", {"node_id": f"{M}:Base", "transitive": True})
    assert all_hops["depth"] == "all"
    assert all_hops["count"] == 4
    assert all_hops["by_depth"] == {
        "1": [f"{M}:A", f"{M}:B"],
        "2": [f"{M}:C"],
        "3": [f"{M}:D"],
    }


def test_descendants_report_direct_and_max_depth(tmp_path: Path) -> None:
    mcp, _ctx = _server(tmp_path)
    direct = _call(mcp, "kg_bases", {"node_id": f"{M}:D"})
    assert direct["results"] == [f"{M}:C"]
    assert direct["total_all_depths"] == 4
    all_hops = _call(mcp, "kg_bases", {"node_id": f"{M}:D", "transitive": True})
    assert all_hops["by_depth"] == {
        "1": [f"{M}:C"],
        "2": [f"{M}:A", f"{M}:B"],
        "3": [f"{M}:Base"],
    }
    imports = _call(mcp, "kg_imports", {"node_id": "pkg/x.py"})
    assert imports["results"] == [M] and imports["total_all_depths"] == 1


def test_empty_lineage_has_no_depth_keys(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path)
    res = _call(mcp, "kg_bases", {"node_id": f"{M}:Base"})
    assert res["count"] == 0 and res["results"] == [] and res["total_all_depths"] == 0
    assert "classes that pkg/m.py:Base inherits from" == res["answer"]
    engine_res = ctx.graph.get_lineage(f"{M}:Base", "inherits_from", "descendants")
    assert "kg_subclasses" in engine_res["hint"]


def test_read_symbol_accepts_file_path_as_symbol(tmp_path: Path) -> None:
    mcp, _ctx = _server(tmp_path)
    for symbol in (M, "./pkg/m.py"):
        res = _call(mcp, "kg_read_symbol", {"symbol": symbol})
        assert res["ok"] is True and res["mode"] == "outline" and res["file"] == M, res
        assert [s["qualified_name"] for s in res["symbols"]] == ["Base", "A", "B", "C", "D"]
    same = _call(mcp, "kg_read_symbol", {"symbol": M, "file_path": M})
    assert same["mode"] == "outline"
    clash = _call(mcp, "kg_read_symbol", {"symbol": M, "file_path": "pkg/x.py"})
    assert clash["ok"] is False and "conflicts" in clash["error"]
    lines = _call(mcp, "kg_read_symbol", {"symbol": M, "start_line": 5, "end_line": 6})
    assert lines["source"] == "5\tclass A(Base):\n6\t    pass"
    # Qualified names are still symbols.
    assert _call(mcp, "kg_read_symbol", {"symbol": "C"})["kind"] == "class"


def test_guidance_explains_direct_and_depth() -> None:
    assert len(SERVER_INSTRUCTIONS) <= MAX_INSTRUCTIONS_CHARS
    assert "direct by default; pass transitive=True" in SERVER_INSTRUCTIONS
    assert "Per-node depth" in SERVER_INSTRUCTIONS and "kg_analyze_blast_radius" in SERVER_INSTRUCTIONS
